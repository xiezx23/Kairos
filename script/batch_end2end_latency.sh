mkdir log/
mkdir log/end2end_batch/

echo Test LLaMa-3-8B
python -m kairos.main --model_type llama --quant_strategy None --full 1 > log/end2end_batch/None_llama.log
python -m kairos.main --model_type llama --quant_strategy W8A8Linear > log/end2end_batch/W8A8Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A16Linear > log/end2end_batch/W4A16Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A16Linear_Marlin > log/end2end_batch/W4A16Linear_Marlin_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A8Linear > log/end2end_batch/W4A8Linear_llama.log
python -m kairos.main --model_type llama --quant_strategy W4A8Linear_QQQ > log/end2end_batch/W4A8Linear_QQQ_llama.log
python -m kairos.main --model_type llama --quant_strategy DynamicLinear > log/end2end_batch/DynamicLinear_llama.log
python -m kairos.main --model_type llama --quant_strategy Best-Static > log/end2end_batch/Best-Static_llama.log
# python -m kairos.main_ablation --model_ty--quant_strategy SwitchLinear pe llama > log/end2end_batch/SwitchLinear_llama.log

# python eval/show_end2end.py