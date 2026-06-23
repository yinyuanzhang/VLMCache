#!/bin/bash

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}
NPROC_PER_NODE=1 # <--- 临时修改为1，用于单GPU调试
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0"}

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
llm=Qwen/Qwen2.5-VL-3B-Instruct  # Using HuggingFace model ID

# Training hyperparameters
lr=${LR:-2e-7}
batch_size=${BATCH_SIZE:-1}
grad_accum_steps=${GRAD_ACCUM_STEPS:-4}
max_steps=${MAX_STEPS:-1}

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration
datasets=${DATASETS:-smoke_images}

# Output configuration
METHOD_TYPE=${METHOD_TYPE:-vlmcache}
run_name=${RUN_NAME:-"qwen-vl-${METHOD_TYPE}-debug"}
output_dir=${OUTPUT_DIR:-./output}
TRAIN_YOLO_MODEL_PATH=${TRAIN_YOLO_MODEL_PATH:-/home/zyy/LLaVA/checkpoints/yolov/yolov8l-seg.pt}
MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}
VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-0}
VLMCACHE_EXCHANGE_ENABLED=${VLMCACHE_EXCHANGE_ENABLED:-False}
VLMCACHE_EXCHANGE_NUM_HEADS=${VLMCACHE_EXCHANGE_NUM_HEADS:-8}
VLMCACHE_EXCHANGE_DROPOUT=${VLMCACHE_EXCHANGE_DROPOUT:-0.0}
VLMCACHE_EXCHANGE_GATE_INIT=${VLMCACHE_EXCHANGE_GATE_INIT:-0.0}
VLMCACHE_EXCHANGE_MAX_BG_TOKENS=${VLMCACHE_EXCHANGE_MAX_BG_TOKENS:-0}
VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT:-False}
VLMCACHE_EXCHANGE_CHECKPOINT_PATH=${VLMCACHE_EXCHANGE_CHECKPOINT_PATH:-}
VLMCACHE_EXCHANGE_SAVE_PATH=${VLMCACHE_EXCHANGE_SAVE_PATH:-}
VLMCACHE_TRAINABLE_DELTA_SAVE_PATH=${VLMCACHE_TRAINABLE_DELTA_SAVE_PATH:-}
VLMCACHE_EXCHANGE_OPTIONAL_ARGS=""
if [[ -n "${VLMCACHE_EXCHANGE_CHECKPOINT_PATH}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_exchange_checkpoint_path ${VLMCACHE_EXCHANGE_CHECKPOINT_PATH}"
fi
if [[ -n "${VLMCACHE_EXCHANGE_SAVE_PATH}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_exchange_save_path ${VLMCACHE_EXCHANGE_SAVE_PATH}"
fi
if [[ -n "${VLMCACHE_TRAINABLE_DELTA_SAVE_PATH}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_trainable_delta_save_path ${VLMCACHE_TRAINABLE_DELTA_SAVE_PATH}"
fi
TUNE_MM_VISION=${TUNE_MM_VISION:-False}
TUNE_MM_MLP=${TUNE_MM_MLP:-False}
TUNE_MM_LLM=${TUNE_MM_LLM:-True}
TUNE_MM_LLM_LAYERS=${TUNE_MM_LLM_LAYERS:-}
TUNE_MM_LLM_LM_HEAD=${TUNE_MM_LLM_LM_HEAD:-False}
TUNE_MM_LLM_EMBED_TOKENS=${TUNE_MM_LLM_EMBED_TOKENS:-False}
TUNE_MM_LLM_NORM=${TUNE_MM_LLM_NORM:-False}
TUNE_VLMCACHE_EXCHANGE=${TUNE_VLMCACHE_EXCHANGE:-False}
SAVE_STRATEGY=${SAVE_STRATEGY:-no}
SAVE_STEPS=${SAVE_STEPS:-1000}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-True}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}

# Training arguments
# 注意：这里需要移除 --deepspeed 参数，因为单进程调试时可能不方便处理 DeepSpeed
# 如果你想在单进程下也使用 DeepSpeed 调试，需要确保 DeepSpeed 在单进程模式下也能初始化
# 但对于 'unexpected keyword argument' 这种代码逻辑错误，可以先不带 DeepSpeed
args="
    --model_name_or_path "${llm}" \
    --method_type ${METHOD_TYPE} \
    --cache_mode read_only \
    --mask_windows_granularity_size ${MASK_WINDOWS_GRANULARITY_SIZE} \
    --vlmcache_halo_radius ${VLMCACHE_HALO_RADIUS} \
    --vlmcache_exchange_enabled ${VLMCACHE_EXCHANGE_ENABLED} \
    --vlmcache_exchange_num_heads ${VLMCACHE_EXCHANGE_NUM_HEADS} \
    --vlmcache_exchange_dropout ${VLMCACHE_EXCHANGE_DROPOUT} \
    --vlmcache_exchange_gate_init ${VLMCACHE_EXCHANGE_GATE_INIT} \
    --vlmcache_exchange_max_bg_tokens ${VLMCACHE_EXCHANGE_MAX_BG_TOKENS} \
    --vlmcache_exchange_zero_init_output ${VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT} \
    ${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision ${TUNE_MM_VISION} \
    --tune_mm_mlp ${TUNE_MM_MLP} \
    --tune_mm_llm ${TUNE_MM_LLM} \
    --tune_mm_llm_layers "${TUNE_MM_LLM_LAYERS}" \
    --tune_mm_llm_lm_head ${TUNE_MM_LLM_LM_HEAD} \
    --tune_mm_llm_embed_tokens ${TUNE_MM_LLM_EMBED_TOKENS} \
    --tune_mm_llm_norm ${TUNE_MM_LLM_NORM} \
    --tune_vlmcache_exchange ${TUNE_VLMCACHE_EXCHANGE} \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 0.5 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy "no" \
    --save_strategy ${SAVE_STRATEGY} \
    --save_steps ${SAVE_STEPS} \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing ${GRADIENT_CHECKPOINTING} \
    --dataloader_num_workers ${DATALOADER_NUM_WORKERS} \
    --run_name ${run_name} \
    --report_to none \
    --max_steps ${max_steps} \
    --skip_final_save True \
    --train_yolo_model_path "${TRAIN_YOLO_MODEL_PATH}"
"

# Launch training (临时改为直接运行 python，以便调试)
# torchrun --nproc_per_node=${NPROC_PER_NODE} \
#          --master_addr=${MASTER_ADDR} \
#          --master_port=${MASTER_PORT} \
#          ${entry_file} ${args}
cd "$(dirname "$0")/.."
python ${entry_file} ${args}
