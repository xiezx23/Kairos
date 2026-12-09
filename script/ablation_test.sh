mkdir eval_result
python -m eval.best_static_per_layer
python eval/draw_hist_tokens.py --break_y --y_break_low 10 --y_break_high 960 --linear_x