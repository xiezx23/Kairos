from utils.util import load_json
import matplotlib.pyplot as plt
import numpy as np
from utils.color_print import color_text

model_type = ['llama']
# model_type = ['qwen']
# model_type = ['llama', 'qwen']
model_name = ['LLaMa3 8B']
# model_name = ['Qwen2.5 7B']
# model_name = ['LLaMa3 8B', 'Qwen2.5 7B']
quant_type = ['W8A8Linear', 'W4A16Linear', 'W4A16Linear_Marlin', 'W4A8Linear', 'W4A8Linear_QQQ', 'DynamicLinear', 'None', 'PMPD', 'Best-Static']
# quant_type = ['W8A8Linear', 'W4A16Linear', 'W4A16Linear_Marlin', 'W4A8Linear', 'W4A8Linear_QQQ', 'None']

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'text.usetex': False,  # 如果系统支持 LaTeX 可改为 True
    'figure.dpi': 150,
    # 'figure.figsize': (8, 5)
})

for idx in range(len(model_type)):
    plt.figure(figsize=(16,4))
    # plt.figure()
    font = {'style': 'normal', 'weight': 'bold', 'size': 12}

    model = model_type[idx]
    result_list = [[] for _ in range(len(quant_type))]
    TTFT = [[] for _ in range(len(quant_type))]
    TPOT = [[] for _ in range(len(quant_type))]
    TTL = [[] for _ in range(len(quant_type))]
    VRAM = [[] for _ in range(len(quant_type))]
    TMP = [[] for _ in range(len(quant_type))]
    TOTAL = [[] for _ in range(len(quant_type))]

    input_len = load_json('./result/end2end_batch_record/test_batch.json')

    for i in range(len(quant_type)):
        result_list[i] = load_json('./result/end2end_batch_record/'+model+'_'+quant_type[i]+'.json')
        # print(len(result_list[i]))
        for res in result_list[i]:
            TTFT[i].append(res[0])
            TPOT[i].append(res[1])
            TTL[i].append(res[2])
            VRAM[i].append(res[3])
            TMP[i].append(0)
            TOTAL[i].append(0)
        
    # plt.subplot(1,3,1)
    plt.subplot2grid((1, 8), (0, 0), colspan=2)
    plt.xlabel('Batch Size')
    plt.ylabel('TTFT (ms)')
    width = 0.13
    break_width = 0.15

    OUTPUT_CAT = -1
    categories = input_len[0:5]
    x = np.arange(len(categories))

    def norm(a, b):
        for idx in range(min(len(a), len(b))):
            a[idx] = a[idx] / b[idx]

    def divide(a, b):
        for idx in range(min(len(a), len(b))):
            a[idx] =  b[idx] / a[idx]
            
    for i in range(len(quant_type)):
        if (i == 6): continue
        norm(TTL[i], TTL[6])
    
    def print_list(name:str, tlist, less=True):
        print(f'----------{name}----------')
        print(' '*20, end=' ')
        for m in categories:
            print(f'{m:11d}', end=' ')
        print('    Avg.')
        for k in range(len(quant_type)):
            if k == 6: continue
            print(f'{quant_type[k]:18s}', end=':  ')
            sum_speedup = 0
            for j in range(len(tlist[k][0:5])):
                if less: spd = tlist[k][j]/tlist[5][j]
                else:    spd = tlist[5][j]/tlist[k][j]
                sum_speedup += spd
                print(f'{tlist[k][j]:5.2F}({spd:3.2F})', end=' ')
            print(f'  ({sum_speedup/len(categories):3.2F})')
    
    print_list('TTFT', TTFT)
    print_list('TPOT', TPOT)
    print_list('TTL', TTL, False)
    
    plt.plot(x,   TTFT[0][0:5], '-ok', linewidth=2, label = 'TensorRT-LLM W8A8')
    plt.plot(x,   TTFT[1][0:5], '-o', linewidth=2, color = '#2E75B6', label = 'TensorRT-LLM W4A16')
    plt.plot(x,   TTFT[2][0:5], 's--', linewidth=2, color = '#2E75B6', label = 'MARLIN W4A16')
    plt.plot(x,   TTFT[3][0:5], '-og', linewidth=2, label = 'Qserve W4A8')
    plt.plot(x,   TTFT[4][0:5], 's--g', linewidth=2, label = 'QQQ W4A8')
    # plt.plot(x,  TTFT[6][0:5], '-oy', linewidth=2, label = 'FP16 by cuBLAS')
    plt.plot(x,   TTFT[5][0:5], '-or', linewidth=2, label = 'Kairos 4-bit')
    plt.plot(x,   TTFT[7][0:5], '-oy', linewidth=2, label = 'PMPD 4-bit')
    plt.plot(x,   TTFT[8][0:5], ':*c', linewidth=2, label = 'Static-Best')
    plt.xticks(x, categories)
    plt.yticks()
    plt.legend(ncol=1, loc='upper left', handletextpad=0.3, columnspacing=0.5, handlelength=1, frameon=False)
    # plt.legend(ncol=6, loc='upper left', fontsize=14, handletextpad=0.3, columnspacing=0.7, handlelength=1, bbox_to_anchor=(0.35, 1.15), frameon=False)

        
    # plt.subplot(1,3,2)
    plt.subplot2grid((1, 8), (0, 2), colspan=2)
    plt.xlabel('Batch Size')
    plt.ylabel('TPOT (ms)')
    categories = input_len[0:5]
    width = 0.13
    break_width = 0.15
    x = np.arange(len(categories))

    plt.plot(x,   TPOT[0][0:5], '-ok', linewidth=2, label = 'TensorRT-LLM W8A8')
    plt.plot(x,   TPOT[1][0:5], '-o', linewidth=2, color = '#2E75B6', label = 'TensorRT-LLM W4A16')
    plt.plot(x,   TPOT[2][0:5], 's--', linewidth=2, color = '#2E75B6', label = 'MARLIN W4A16')
    plt.plot(x,   TPOT[3][0:5], '-og', linewidth=2, label = 'Qserve W4A8')
    plt.plot(x,   TPOT[4][0:5], 's--g', linewidth=2, label = 'QQQ W4A8')
    # plt.plot(x,  TPOT[6][0:5], '-oy', linewidth=2, label = 'FP16 by cuBLAS')
    plt.plot(x,   TPOT[5][0:5], '-or', linewidth=2, label = 'Kairos 4-bit')
    plt.plot(x,   TPOT[7][0:5], '-oy', linewidth=2, label = 'PMPD 4-bit')
    plt.plot(x,   TPOT[8][0:5], ':*c', linewidth=2, label = 'Static-Best')
    plt.xticks(x, categories)
    plt.yticks()

    
    # plt.subplot(1,3,3)
    plt.subplot2grid((1, 8), (0, 4), colspan=4)
    plt.xlabel('Batch Size')
    plt.ylabel('Speedup of Throughput')
    categories = input_len[0:5]
    # categories.append('avg')
    width = 0.11
    break_width = 0.11
    x = np.arange(len(categories))

    plt.bar(x-break_width*3,   TTL[0][0:5],  width=width, color = '#033146',edgecolor='k', label = 'TensorRT-LLM W8A8')
    plt.bar(x-break_width*2,   TTL[1][0:5],  width=width, color = '#006697',edgecolor='k', label = 'TensorRT-LLM W4A16', hatch = 'oo')
    plt.bar(x-break_width,     TTL[2][0:5],  width=width, color = '#B1DFF2',edgecolor='k', label = 'MARLIN W4A16', hatch = '-|-|-|')
    plt.bar(x,                 TTL[3][0:5],  width=width, color = 'g',edgecolor='k', label = 'Qserve W4A8', hatch = 'oo')
    plt.bar(x+break_width,     TTL[4][0:5],  width=width, color = '#66FF99',edgecolor='k', label = 'QQQ W4A8', hatch = '-|-|-|')
    # plt.bar(x+break_width*3,   TTL[6][0:5],  width=width, color = '#3CBF8D',edgecolor='k', label = 'FP16 by cuBLAS')
    plt.bar(x+break_width*2,   TTL[7][0:5],  width=width, color = 'y',edgecolor='k', label = 'PMPD 4-bit')
    plt.bar(x+break_width*3,   TTL[8][0:5],  width=width, color = 'c',edgecolor='k', label = 'Best-Static')
    plt.bar(x+break_width*4,   TTL[5][0:5],  width=width, color = 'r',edgecolor='k', label = 'Kairos 4-bit')
    plt.xticks(x, categories, fontsize=12)
    plt.yticks(fontsize=12)
    plt.ylim(0.75)
    plt.legend(handletextpad=0.3, columnspacing=0.7, handlelength=1, ncol=2, frameon=False, loc='upper left')
    
    plt.tight_layout()
    # plt.show()
    plt.savefig(f'./tmp.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'./end2end_batch.pdf', format='pdf', dpi=300, bbox_inches='tight')
    # plt.savefig(f'./images/e2e_batch/end2end_batch.png', format='png', dpi=300, bbox_inches='tight')


# for i in range(len(input_len)):
#     l = input_len[i]
#     total = []
#     for j in range(len(quant_type)):
#         total.append(TTFT[j][i] + 50 * TPOT[j][i])
 
#     if l == 8192 or l == 16*1024:
#         print('=' * 30)
#         print('Batch Size:', l)
#         print(color_text('red', f'Accel Ratio to SmoothQ(W8A8): {(total[0]/total[5]):.2f}  {(TTFT[0][i]/TTFT[5][i]):.2f}'))   
#         print(color_text('gre', f'Accel Ratio to AWQ   (W4A16): {(total[1]/total[5]):.2f}  {(TTFT[1][i]/TTFT[5][i]):.2f}'))
#         print(color_text('red', f'Accel Ratio to Marlin(W4A16): {(total[2]/total[5]):.2f}  {(TTFT[2][i]/TTFT[5][i]):.2f}'))
#         print(color_text('red', f'Accel Ratio to Qserve (W4A8): {(total[3]/total[5]):.2f}  {(TTFT[3][i]/TTFT[5][i]):.2f}'))    
#         print(color_text('gre', f'Accel Ratio to QQQ    (W4A8): {(total[4]/total[5]):.2f}  {(TTFT[4][i]/TTFT[5][i]):.2f}'))    
#         print(color_text('gre', f'Accel Ratio to Full prec.   : {(total[6]/total[5]):.2f}  {(TTFT[6][i]/TTFT[5][i]):.2f}'))
#         print('=' * 30)
