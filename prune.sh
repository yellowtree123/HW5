# python   main.py    \
# --model_name_or_path llama-7b-hf     \
# --Lamda 0.08 \
# --Hyper_m 5 \
# --model llama-7b-hf     \
# --prune_method sparsegpt     \
# --sparsity_ratio 0.5 \
# --sparsity_type "4:8"  \
# --save save_test/

python   main.py    \
--model_name_or_path llama-7b-hf     \
--Lamda 0.08 \
--Hyper_m 5 \
--model llama-7b-hf    \
--prune_method wanda     \
--sparsity_ratio 0.7 \
--sparsity_type unstructured \
--save save_test/