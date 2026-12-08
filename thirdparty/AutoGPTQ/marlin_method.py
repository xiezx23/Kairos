import torch
import numpy as np
import kairos_cuda_accel
from utils.perf_eval import timer
from kairos.quantization import *
from thirdparty.AutoGPTQ.w4a16_linear import W4A16Linear_Marlin

@torch.no_grad()
def quantize_tensor_int4_marlin(x, group_size = -1):
    x_shape = x.shape    
    if group_size < 0:
        x = x.reshape(-1, x_shape[-1])
    else:
        # assert x_shape[-1] % group_size == 0
        x = x.reshape(-1, group_size)
    x = x.to(torch.float32)
    max_int = 7; max_q = 15
    max_val = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
    scale   = (max_val / max_int).to(torch.float16)
    x.div_(scale).round_()
    return x.reshape(x_shape).to(torch.int8), {
        'scale':scale, 'group_size':group_size}

# Precompute permutations for Marlin weight and scale shuffling
def _get_perms():
    perm = []
    for i in range(32):
        perm1 = []
        col = i // 4
        for block in [0, 1]:
            for row in [
                2 * (i % 4),
                2 * (i % 4) + 1,
                2 * (i % 4 + 4),
                2 * (i % 4 + 4) + 1,
            ]:
                perm1.append(16 * row + col + 8 * block)
        for j in range(4):
            perm.extend([p + 256 * j for p in perm1])

    perm = np.array(perm)
    interleave = np.array([0, 2, 4, 6, 1, 3, 5, 7])
    perm = perm.reshape((-1, 8))[:, interleave].ravel()
    perm = torch.from_numpy(perm)
    scale_perm = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single = []
    for i in range(4):
        scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return perm, scale_perm, scale_perm_single

_perm, _, _scale_perm_single = _get_perms()

# def pack_int_marlin(weight, scales):
#     maxq = 2**4 -1; tile = 16
#     shape = weight.shape
#     weight = weight.view(-1, 128)
#     unpacked_qweight = torch.round(weight / scales).view(shape)
#     unpacked_qweight += (maxq + 1) // 2
#     unpacked_qweight = torch.clamp(unpacked_qweight, 0, maxq)
def pack_int_marlin(unpacked_qweight, scales):
    maxq = 2**4 -1; tile = 16
    outfeatures, infeatures = unpacked_qweight.shape
    unpacked_qweight += (maxq + 1) // 2
    unpacked_qweight.clamp_(0, maxq)
    w = unpacked_qweight.T.to(torch.int32)
    w = w.reshape((infeatures // tile, tile, outfeatures // tile, tile))
    w = w.permute((0, 2, 1, 3))
    w = w.reshape((infeatures // tile, outfeatures * tile))
    res = w
    res = res.reshape((-1, _perm.numel()))[:, _perm].reshape(res.shape)
    q = np.zeros((res.shape[0], res.shape[1] // 8), dtype=np.uint32)
    res = res.cpu().numpy().astype(np.uint32)
    for i in range(8):
        q |= res[:, i::8] << 4 * i
    q = torch.from_numpy(q.astype(np.int32)).to(w.device)
    s = scales.t()
    s = s.reshape((-1, len(_scale_perm_single)))[:, _scale_perm_single]
    s = s.reshape((-1, outfeatures)).contiguous()
    return q, s

if __name__ == '__main__':
    shape_list = [(1024, 4096), (4096, 4096), (4096, 14336), (14336, 4096)] # Llama-3 8B
    # shape_list = [(1024, 4096)] # Llama-3 8B

    for w in shape_list:
        N = w[0]; K = w[1]
        print(f'N={N} K={K}')
        torchLinear   = torch.nn.Linear(in_features=K, out_features=N, bias=False, dtype=torch.float16).cuda()
        qlinear_w4a16_marlin = W4A16Linear_Marlin.from_module(torchLinear, 'cuda')
        weight_tensor = torchLinear.weight.data

        """ Step1: Quantize weight from fp16 to int8.   """
        N, K = weight_tensor.shape
        weight_i8, q_config1 = quantize_tensor_int8(weight_tensor, max_int=127)
        scale_1 = q_config1['scale']
        """ Step2: Quantize weight from int8 to uint4.  """
        # weight_i4, q_config2 = quantize_tensor_int4(weight_i8, q_type = 'S', group_size=128)
        weight_i4, q_config2 = quantize_tensor_int4_marlin(weight_tensor, group_size=128)
        scale_2 = q_config2['scale']

        deq_weight_i8 = dequantize_tensor_int4(weight_i4, scale_2, q_type = 'S', group_size=128).to(torch.int8)

        # 按 marlin 格式打包的4比特权重，每8个元素存放在一个 int32 中
        packed_weight_i4, packed_scale_2 = pack_int_marlin(weight_i4.clone(), scale_2)
        
        # 对按MARLIN格式打包的 4比特权重反量化成 8比特的中间张量（deq_weight_i8）
        deq_weight_i8_cuda = kairos_cuda_accel.dequant_marlin_int4_to_int8(
            packed_weight_i4, scale_2, 128, True)
        deq_weight_i8_cuda_packed_scale = kairos_cuda_accel.dequant_marlin_int4_to_int8(
            packed_weight_i4, packed_scale_2, 128, True)
        assert torch.equal(deq_weight_i8, deq_weight_i8_cuda)
        assert torch.equal(deq_weight_i8_cuda, deq_weight_i8_cuda_packed_scale)

        output_buffer = torch.empty_like(deq_weight_i8)
        for _ in range(20):
            kairos_cuda_accel.dequant_marlin_int4_to_int8(
                output_buffer, packed_weight_i4, scale_2, 128, True)

        n = 200
        with timer('marlin int4 -> int8 depack (cuda)', n=n):
            for _ in range(n):
                kairos_cuda_accel.dequant_marlin_int4_to_int8(
                    output_buffer, packed_weight_i4, scale_2, 128, True)
        print('-' * 30)
