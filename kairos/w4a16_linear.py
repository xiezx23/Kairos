import torch
import awq_backend
import kairos_cuda_accel
from utils.color_print import *

from thirdparty.AWQ.awq_method import quant_weight_awq, calculate_zeros_width
from thirdparty.AWQ.awq_method import pack_int_awq, trans_qfactor_layout_awq

        
class W4A16Linear_v1(torch.nn.Module):
    @torch.no_grad
    def __init__(self, in_features, out_features, bias, device, group_size = -1):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        if group_size == -1:
            group_size = out_features
        self.group_size   = group_size
        buffer_kwargs = {"device" : device, "dtype": torch.float16}
        if self.group_size < 0:
            self.group_size = in_features
        h = calculate_zeros_width(in_features, self.group_size) * 8
        # self.register_buffer(
        #     "qweight",  torch.empty(
        #         (out_features//4, in_features),
        #         dtype=torch.int16,
        #         device=device))
        # self.register_buffer(
        #     "scales",    torch.empty(
        #         (h, out_features),**buffer_kwargs))
        # self.register_buffer(
        #     "scaled_zeros",  torch.empty(
        #         (h, out_features),**buffer_kwargs))
        if bias:
            self.register_buffer(
                "bias", torch.empty((out_features), **buffer_kwargs))
        else:
            self.bias = None

    @classmethod
    def from_module(cls, linear, device, return_dtype=torch.float16, init_only=False, name = ''):
        q_linear = cls(
            linear.in_features, linear.out_features, 
            linear.bias is not None, device, group_size = 128)
        q_linear.qweight, q_linear.scales, q_linear.scaled_zeros = \
            quant_weight_awq(linear.weight.data.clone(), q_linear.group_size)
        if linear.bias is not None:
            q_linear.bias = linear.bias.clone().half()
        print(q_linear.qweight.shape , q_linear.scales.shape, q_linear.scaled_zeros.shape)
        return q_linear
    
    @torch.no_grad
    def forward(self, input:torch.Tensor) -> torch.Tensor:
        shape = input.shape
        input = input.view(-1, shape[-1])
        batch_token_len = input.shape[-2] # input.numel() // input.shape[-1]
        if batch_token_len <= 8:
            out = awq_backend.gemv_forward_cuda_new(
                input, self.qweight, self.scales, self.scaled_zeros,
                batch_token_len, self.out_features, self.in_features, self.group_size)
        else:
            out = awq_backend.gemm_forward_cuda_new(
                input, self.qweight, self.scales, self.scaled_zeros)
        out = out + self.bias if self.bias is not None else out
        return out.view(shape[0], shape[1], -1)
    
    
class W4A16Linear_v2(torch.nn.Module):
    @torch.no_grad
    def __init__(self, in_features, out_features, bias, device, group_size = -1):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        if group_size == -1:
            group_size = out_features
        self.group_size   = group_size
        buffer_kwargs = {"device" : device, "dtype": torch.float16}
        if self.group_size < 0:
            self.group_size = in_features
        h = calculate_zeros_width(in_features, self.group_size) * 8
        self.register_buffer(
            "qweight",  torch.empty(
                (out_features//4, in_features),
                dtype=torch.int16,
                device=device))
        self.register_buffer(
            "scales",    torch.empty(
                (h, out_features),**buffer_kwargs))
        self.register_buffer(
            "scaled_zeros",  torch.empty(
                (h, out_features),**buffer_kwargs))
        if bias:
            self.register_buffer(
                "bias", torch.empty((out_features), **buffer_kwargs))
        else:
            self.bias = None

    @classmethod
    def from_module(cls, linear, device, return_dtype=torch.float16, init_only=False, name = ''):
        q_linear = cls(
            linear.in_features, linear.out_features, 
            linear.bias is not None, device, group_size = 128)
        q_linear.qweight, q_linear.scales, q_linear.scaled_zeros = \
            quant_weight_awq(linear.weight.data.clone(), q_linear.group_size)
        if linear.bias is not None:
            q_linear.bias = linear.bias.clone().half()
        print(q_linear.qweight.shape , q_linear.scales.shape, q_linear.scaled_zeros.shape)
        return q_linear
    
    @torch.no_grad
    def forward(self, input:torch.Tensor) -> torch.Tensor:
        shape = input.shape
        input = input.view(-1, shape[-1])
        batch_token_len = input.shape[-2] # input.numel() // input.shape[-1]
        if batch_token_len <= 8:
            out = awq_backend.gemv_forward_cuda_new(
                input, self.qweight, self.scales, self.scaled_zeros,
                batch_token_len, self.out_features, self.in_features, self.group_size)
        else:
            out = awq_backend.gemm_forward_cuda_new(
                input, self.qweight, self.scales, self.scaled_zeros)
        out = out + self.bias if self.bias is not None else out
        return out.view(shape[0], shape[1], -1)

from utils.perf_eval import timer
K = 4096; N = 1024; n = 500
M = [1,2,4,8,16]
print_flag = True
torchLinear   = torch.nn.Linear(in_features=K, out_features=N, bias=False, dtype=torch.float16).cuda()
linear_v1 = W4A16Linear_v1.from_module(torchLinear, 'cuda')
linear_v2 = W4A16Linear_v2.from_module(torchLinear, 'cuda')

for m in M:
    print("m = ", m)
    input_tensor = torch.randn((1, m, K), dtype=torch.float16, device = 'cuda')
    for _ in range(200): # preheating kernel
        out = linear_v1(input_tensor)
    with timer('v1', n=n, print_flag=print_flag):
        for _ in range(n):
            out = linear_v1(input_tensor)
    for _ in range(200): # preheating kernel
        out = linear_v2(input_tensor)
    with timer('v2', n=n, print_flag=print_flag):
        for _ in range(n):
            out = linear_v2(input_tensor)
    print("*"*20)