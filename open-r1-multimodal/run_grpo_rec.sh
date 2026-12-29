#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
dataset="${DATASET:-ChestX-ray8}"
data_root="${DATA_ROOT:-../datasets}"
annotations="${ANNOTATIONS:-$data_root/$dataset/train.json}"
run_name="${RUN_NAME:-MedGround-R1-$dataset}"
if [[ ! -r "$annotations" ]]; then
    echo "Missing training annotations: $annotations. Set DATA_ROOT or ANNOTATIONS." >&2
    exit 1
fi

python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-4}" \
    src/open_r1/grpo_rec.py \
    --deepspeed local_scripts/zero3.json \
    --output_dir "output/$run_name" \
    --model_name_or_path "${MODEL_NAME_OR_PATH:-Qwen/Qwen2.5-VL-7B-Instruct}" \
    --dataset_name "$annotations" \
    --image_root "$data_root" \
    --reward_funcs accuracy format medclip \
    --remove_unused_columns false \
    --max_prompt_length 4096 \
    --max_completion_length 256 \
    --num_generations 4 \
    --beta 0.04 \
    --learning_rate 1e-6 \
    --max_steps 5000 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --report_to none \
    --gradient_checkpointing true \
    --attn_implementation flash_attention_2 \
    --run_name "$run_name" \
    --save_steps 100 \
    --save_only_model true \
    "$@"
