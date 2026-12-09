import torch
import numpy as np
import matplotlib.pyplot as plt
from kairos.quantization import *
from utils.command_parser import parser
from utils.perf_eval import timer
from utils.color_print import *

from thirdparty.SmoothQuant.w8a8_linear import W8A8Linear

from thirdparty.AWQ.w4a16_linear import W4A16Linear_AWQ
from thirdparty.AutoGPTQ.w4a16_linear import W4A16Linear_Marlin

from thirdparty.Qserve.w4a8_linear import W4A8Linear
from thirdparty.QQQ.w4a8_linear import W4A8Linear_QQQ

from kairos.dynamic_linear_v2 import DynamicLinear
from kairos.perf_profiler_v2 import Profiler

# 设置全局字体和样式
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'text.usetex': False,  # 如果系统支持 LaTeX 可改为 True
    'figure.dpi': 150,
    # 'figure.figsize': (12, 8)
    'figure.figsize': (8, 5)
})

torch.manual_seed(seed=10)
if torch.cuda.is_available():
    torch.cuda.manual_seed(10)

# input_len = [1, 4, 8, 1024*16, 1024*32, 1024*64]
# input_len_s = ['1', '4', '8', '16k', '32k', '64k']

input_len = [1, 2, 4, 8, 16, 4096, 8192, 16*1024, 32*1024]
input_len_s = ['1', '2', '4', '8', '16', '4k', '8k', '16k', '32k']

kernel_name_list = ['Pytorch   FP16','Qserve    W4A8','QQQ       W4A8', 'AWQ      W4A16', 'Marlin   W4A16', 'SmoothQ   W8A8', 'Dynamic Linear']

args = parser.parse_args()
model_type = args.model_type
if model_type == 'llama':
    save_path = 'tmp/llama_com_qlinear.pt'
    prof_path = './prof_llama/'
    shape_list = [(1024, 4096), (4096, 4096), (4096, 14336), (14336, 4096)] # Llama-3 8B
    corresponding_fig = 'fig_12(a)_'
elif model_type == 'llama70':
    save_path = 'tmp/llama70_com_qlinear.pt'
    prof_path = './prof_llama70/'
    shape_list = [(1024 , 8192), (8192, 8192), (8192, 28672), (28672, 8192)] # Llama-3 70B
    corresponding_fig = 'fig_12(c)_'
else: assert 0, print('Unknown model:', model_type)

if args.profiling: # profiling the LUT
    DynamicLinear.prof = Profiler(shape_list)
    DynamicLinear.prof.profiling()
    DynamicLinear.prof.save(prof_path)

DynamicLinear.prof = Profiler(shape_list)
DynamicLinear.prof.load(prof_path)

comp_type_list = ['W4A16 GEMM', 'W4A16 GEMV', 'W8A8 GEMM', 'w8a16_gemm', 'w8a16_gemv', 'FP16 GEMM']

record = [[] for i in range(len(kernel_name_list))]

def relative_error(target, current):
    return (target - current).abs().to(torch.float32).sum() / (target).abs().to(torch.float32).sum()

def check_output(target, current):
    re = relative_error(target, current).item()*100
    if (re >= 20 or re != re):
        print(color_text('red', f'RE  to Full Precision   : {re:3.2f} %'))

def test(proj_name, K, N, bias):
    # M = 1024 + 1
    torchLinear   = torch.nn.Linear(in_features=K, out_features=N, bias=bias, dtype=torch.float16).cuda()
    qlinear_w4a8_qserve  = W4A8Linear.from_module(torchLinear, 'cuda')
    qlinear_w4a8_qqq     = W4A8Linear_QQQ.from_module(torchLinear)
    qlinear_w4a16_awq    = W4A16Linear_AWQ.from_module(torchLinear, 'cuda')
    qlinear_w4a16_marlin = W4A16Linear_Marlin.from_module(torchLinear)
    qlinear_w8a8_awq     = W8A8Linear.from_module(torchLinear, 'cuda')
    dlinear  = DynamicLinear.from_module(torchLinear, 'cuda')

    print_flag = True
    linear_list = [torchLinear, qlinear_w4a8_qserve, qlinear_w4a8_qqq, qlinear_w4a16_awq, qlinear_w4a16_marlin, qlinear_w8a8_awq, dlinear]

    # Preheat Kernels
    preheat_time = 100
    # for m in input_len:
    #     # Create input matrices
    #     input_tensor = torch.randn((m, K), dtype=torch.float16, device = 'cuda')
    #     for linear in linear_list:
    #         for _ in range(preheat_time):
    #             out = linear(input_tensor)
            
    n = 300
    recordList = [[] for _ in range(len(kernel_name_list))]
    for midx in range(len(input_len)):
        m = input_len[midx]
        if print_flag:
            print('input M: ', m)
            comp_type = DynamicLinear.prof.get_comp_type((N,K), m)
            print(f'N: {N} K: {K} Bias:{bias} Use:{comp_type}')
        input_tensor = torch.randn((1,m, K), dtype=torch.float16, device = 'cuda')
        for i in range(len(linear_list)):
            torch.cuda.empty_cache()
            # Preheat Kernels
            for _ in range(preheat_time):
                out = linear_list[i](input_tensor)
            with timer(kernel_name_list[i], n=n, recordList=recordList[i], print_flag=print_flag):
                for _ in range(n):
                    out = linear_list[i](input_tensor)
    for i in range(len(kernel_name_list)):
        record[i].append(recordList[i])
    return

if __name__ == '__main__':
    w_shape_proj = ['k_proj, v_proj', 'q_proj',
                'o_proj', 'gate_proj, up_proj', 'down_proj']
    # w_shape = [(1024, 4096), (4096, 4096), (4096, 14336), (14336, 4096)] # Llama-3 8B
    w_shape = shape_list
    if 1:
        for i in range(len(w_shape)):
            print('-'*20)
            print(w_shape_proj[i])
            s = w_shape[i]
            test(w_shape_proj[i], s[1], s[0], False)
            print('#' * 30)
        torch.save(record, save_path)
    else:
        record = torch.load(save_path)

    sum_lat = []
    for i in range(len(kernel_name_list)):
        sum_latency = []
        for j in range(len(record[0][0])):
            sum_latency.append(record[i][0][j] * 2 + record[i][1][j]* 2 + record[i][2][j] * 2 + record[i][3][j])
        sum_lat.append(sum_latency)
    
    '''
    Select the best static format for each layer
    record[kenerl_type][shape][M]
    kernel_layer_i = arg_min(Σ_m speedup(record[k][i][m]))
    '''
    print('-'*20)
    best_kernel_for_shape = {}
    for s_i in range(4):
        max_sum_speedup = 0; max_shape_id = 0
        for i in range(0, len(kernel_name_list)-1):
            cur_sum_speedup = 0
            for j in range(len(record[0][0])):
                cur_sum_speedup +=  record[0][s_i][j]/record[i][s_i][j]
            if cur_sum_speedup > max_sum_speedup:
                max_sum_speedup = cur_sum_speedup
                max_shape_id = i
        best_kernel_for_shape[s_i] = max_shape_id
        print(f'Best kernel for shape ({shape_list[s_i][0]}, {shape_list[s_i][1]}): {kernel_name_list[max_shape_id]}')
    print('-'*20)
    BSL = []
    for j in range(len(record[0][0])):
        BSL.append(record[best_kernel_for_shape[0]][0][j] * 2 + record[best_kernel_for_shape[1]][1][j]* 2\
             + record[best_kernel_for_shape[2]][2][j] * 2 + record[best_kernel_for_shape[3]][3][j])
    
    def cal_average_speedup(a,b):
        s = 0
        for idx in range(len(a)):
            s += a[idx] / b[idx]
        return s/len(a)
    sp2qserve = cal_average_speedup(sum_lat[1][1:5], sum_lat[6][1:5])
    sp2awq = cal_average_speedup(sum_lat[3][1:5], sum_lat[6][1:5])
    sp2marlin = cal_average_speedup(sum_lat[4][1:5], sum_lat[6][1:5])
    sp2smq = cal_average_speedup(sum_lat[5][1:5], sum_lat[6][1:5])
    print(f"Speedup to qserve {sp2qserve}")
    print(f"Speedup to awq {sp2awq}")
    print(f"Speedup to marlin {sp2marlin}")
    print(f"Speedup to smq {sp2smq}")
    sp2bsl = cal_average_speedup(BSL[1:5], sum_lat[6][1:5])
    print(f"Speedup to BSL {sp2bsl}")
    print('--------------------------')
    sp2qserve = cal_average_speedup(sum_lat[1][5:9], sum_lat[6][5:9])
    sp2awq = cal_average_speedup(sum_lat[3][5:9], sum_lat[6][5:9])
    sp2marlin = cal_average_speedup(sum_lat[4][5:9], sum_lat[6][5:9])
    sp2smq = cal_average_speedup(sum_lat[5][5:9], sum_lat[6][5:9])
    print(f"Speedup to qserve {sp2qserve}")
    print(f"Speedup to awq {sp2awq}")
    print(f"Speedup to marlin {sp2marlin}")
    print(f"Speedup to smq {sp2smq}")
    sp2bsl = cal_average_speedup(BSL[5:9], sum_lat[6][5:9])
    print(f"Speedup to BSL {sp2bsl}")
    print('--------------------------')
    
    plt.figure(figsize=(6, 2))
    font = {'style': 'normal', 'weight': 'bold', 'size': 18}
    x = [i for i in range(len(input_len))][0:4]

    p = np.arange(len(x))
    width = 0.17

    plt.subplot(1,2,1)
    plt.bar(p - 2.5*width, sum_lat[4][1:5], width, label='W4A16 (MARLIN)', color='#00ccff')
    plt.bar(p - 1.5*width, sum_lat[3][1:5], width, label='W4A16 (AWQ)', color='#2c7bb6')
    plt.bar(p - 0.5*width, sum_lat[1][1:5],  width, label='W4A8 (Qserve)',  color='#fdae61')
    plt.bar(p + 0.5*width, sum_lat[5][1:5],  width, label='W8A8 (SmoothQuant)',  color='#abd9e9')
    plt.bar(p + 1.5*width, sum_lat[6][1:5],       width, label='Kairos',         color='#d7191c')
    # plt.bar(p + 2.5*width, BSL[1:5],       width, label='BSL',         color='g')
    plt.legend(ncol=5, loc='upper left', fontsize=7, handletextpad=0.3, columnspacing=0.7, handlelength=1, bbox_to_anchor=(-0.05, 1.15), frameon=False)

    plt.ylabel('Latency', fontsize=12)
    # plt.xlabel('Input dimension M', fontsize=12)
    plt.xticks(x, input_len_s[1:5])
    plt.grid(axis='y', alpha=0.3)

    plt.subplot(1,2,2)
    plt.bar(p - 2.5*width, sum_lat[4][5:9], width, label='W4A16 (MARLIN)', color='#00ccff')
    plt.bar(p - 1.5*width, sum_lat[3][5:9], width, label='W4A16 (AWQ)', color='#2c7bb6')
    plt.bar(p - 0.5*width, sum_lat[1][5:9],  width, label='W4A8 (Qserve)',  color='#fdae61')
    plt.bar(p + 0.5*width, sum_lat[5][5:9],  width, label='W8A8 (SmoothQuant)',  color='#abd9e9')
    plt.bar(p + 1.5*width, sum_lat[6][5:9],       width, label='Kairos',         color='#d7191c')
    # plt.bar(p + 2.5*width, BSL[5:9],       width, label='BSL',         color='g')

    plt.xlabel('Input dimension M', fontsize=12)
    plt.xticks(x, input_len_s[5:9])
    


    plt.grid(axis='y', alpha=0.3)
    # plt.tight_layout()
    # plt.savefig('./images/com_qlinear/fig_compound_gemm.pdf', dpi=150)
    # plt.savefig('tmp.png', dpi=150)
    plt.savefig('eval_result/'+corresponding_fig+'_compound_linear_perf_'+model_type+'.png', dpi=150)
    # plt.savefig('./images/com_qlinear/fig_compound_gemm_'+model_type+'.png', dpi=150)
    # plt.show()
