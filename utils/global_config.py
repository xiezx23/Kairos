import torch
from utils.color_print import *

device_name = torch.cuda.get_device_name(0)
print("In device:", color_text('gre', device_name))
device = 'cuda'
model_root_path  = '/data/share/models'
dataset_root_path = "/data/share/datasets"
# model_path_qwen2 = model_root_path+'/Qwen/Qwen2.5-7B-Instruct'
model_path_qwen2 = model_root_path+'/Qwen/Qwen2___5-7B-Instruct'
model_path_llama = model_root_path+'/LLM-Research/Meta-Llama-3-8B'
try:
    import kairos_cuda_accel
    enable_accel = True
except ImportError:
    assert('You should compile the kernel for kairos.')
    kairos_cuda_accel = None
    enable_accel = False

""" _quant_strategy = ['W8A8Linear', 'W4A16Linear', 'W4A8Linear', 'DynamicLinear', 'SwitchLinear'] """
_quant_strategy = 'DynamicLinear' # A global variable for kairos.
def set_quant_strategy(new_strategy):
    global _quant_strategy
    _quant_strategy = new_strategy
def get_quant_strategy():
    return _quant_strategy
