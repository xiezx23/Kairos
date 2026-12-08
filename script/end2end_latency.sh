mkdir log/
mkdir log/end2end/

echo Test LLaMa-3-8B
python -m kairos.main --model_type llama --quant_strategy None --test_type seq --full 1 > log/end2end/None_llama.log
python -m kairos.main --model_type llama --quant_strategy W8A8Linear --test_type seq > log/end2end/W8A8Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A16Linear --test_type seq > log/end2end/W4A16Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A16Linear_Marlin --test_type seq > log/end2end/W4A16Linear_Marlin_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A8Linear --test_type seq > log/end2end/W4A8Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A8Linear_QQQ --test_type seq > log/end2end/W4A8Linear_QQQ_llama.log
python -m kairos.main --model_type llama --quant_strategy DynamicLinear --test_type seq --profiling True > log/end2end/DynamicLinear_llama.log
python -m kairos.main --model_type llama --quant_strategy Best-Static --version 1 --test_type seq > log/end2end/Best-Static_llama.log

# python eval/show_end2end.py