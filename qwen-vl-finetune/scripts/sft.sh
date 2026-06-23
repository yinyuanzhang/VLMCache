#!/bin/bash

if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_PREFIX}" == "/opt/anaconda3" ]]; then
    qwen2_env_prefix=${QWEN2_ENV_PREFIX:-/data/yinyuan/conda_env/qwen2}
    if [[ -x "${qwen2_env_prefix}/bin/python" ]]; then
        export CONDA_PREFIX=${qwen2_env_prefix}
        export CONDA_DEFAULT_ENV=qwen2
        export PATH="${CONDA_PREFIX}/bin:${PATH}"
    fi
fi

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# 默认按当前容器可见 GPU 自动启动；如需固定卡号，可外部传入 CUDA_VISIBLE_DEVICES/NPROC_PER_NODE。
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        gpu_count=$(nvidia-smi --list-gpus | wc -l | tr -d ' ')
        if [[ "${gpu_count}" -gt 0 ]]; then
            CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((gpu_count - 1)))
        else
            CUDA_VISIBLE_DEVICES=0
        fi
    else
        CUDA_VISIBLE_DEVICES=0
    fi
fi
export CUDA_VISIBLE_DEVICES
visible_gpu_count=$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")
NPROC_PER_NODE=${NPROC_PER_NODE:-${visible_gpu_count}}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export LD_LIBRARY_PATH=/data/zyy/cuda-11.8/libcurand/targets/x86_64-linux/lib:${LD_LIBRARY_PATH}
if [[ -z "${OUTPUT_FINETUNE_ROOT:-}" ]]; then
    if [[ -d /data/outputs && -w /data/outputs ]]; then
        OUTPUT_FINETUNE_ROOT=/data/outputs/finetune
    else
        OUTPUT_FINETUNE_ROOT=/data/yinyuan/output_finetune
    fi
fi
export OUTPUT_FINETUNE_ROOT
export TMPDIR=${TMPDIR:-${OUTPUT_FINETUNE_ROOT}/tmp}
export WANDB_DIR=${WANDB_DIR:-${OUTPUT_FINETUNE_ROOT}/wandb}
export YOLO_CONFIG_DIR=${YOLO_CONFIG_DIR:-${OUTPUT_FINETUNE_ROOT}/ultralytics_config}
export MPLCONFIGDIR=${MPLCONFIGDIR:-${OUTPUT_FINETUNE_ROOT}/mpl_config}
mkdir -p "${TMPDIR}" "${WANDB_DIR}" "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}"


# locate libmpi_cxx
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576

# DeepSpeed configuration
# VLMCache 训练结束后需要直接保存可推理加载的 HF 权重，因此默认使用
# stage3_gather_16bit_weights_on_model_save=true 的 ZeRO-3 配置。
deepspeed=${DEEPSPEED_CONFIG:-./scripts/zero3_vlmcache.json}

# Model configuration
if [[ -n "${MODEL_NAME_OR_PATH:-}" ]]; then
    llm=${MODEL_NAME_OR_PATH}
elif [[ -n "${VLM_QWEN25_MODEL_PATH:-}" ]]; then
    llm=${VLM_QWEN25_MODEL_PATH}
elif [[ -d /data/models/Qwen2.5-VL-3B-Instruct ]]; then
    llm=/data/models/Qwen2.5-VL-3B-Instruct
else
    llm=Qwen/Qwen2.5-VL-3B-Instruct  # Using HuggingFace model ID
fi

# Training hyperparameters
lr=${LR:-2e-7}
batch_size=${BATCH_SIZE:-1}
grad_accum_steps=${GRAD_ACCUM_STEPS:-16}
max_steps=${MAX_STEPS:--1}
num_train_epochs=${NUM_TRAIN_EPOCHS:-0.5}

# Training entry point
entry_file=qwenvl/train/train_qwen.py
if [[ -n "${TORCHRUN_BIN:-}" ]]; then
    torchrun_bin=${TORCHRUN_BIN}
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/torchrun" ]]; then
    torchrun_bin=${CONDA_PREFIX}/bin/torchrun
else
    torchrun_bin=$(command -v torchrun)
fi
if [[ -n "${PYTHON_BIN:-}" ]]; then
    python_bin=${PYTHON_BIN}
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    python_bin=${CONDA_PREFIX}/bin/python
else
    python_bin=$(command -v python)
fi

# Dataset configuration
datasets=${DATASETS:-llava}

# Output configuration
METHOD_TYPE=${METHOD_TYPE:-vlmcache}
run_name=${RUN_NAME:-"qwen-vl-${METHOD_TYPE}-sft"}
output_dir=${OUTPUT_DIR:-${OUTPUT_FINETUNE_ROOT}}

# VLMCache training uses read_only split-ViT semantics; no cache is written/read.
if [[ -z "${TRAIN_YOLO_MODEL_PATH:-}" ]]; then
    if [[ -n "${VLM_YOLO_MODEL_PATH:-}" ]]; then
        TRAIN_YOLO_MODEL_PATH=${VLM_YOLO_MODEL_PATH}
    elif [[ -f /data/yolo/yolov8l-seg.pt ]]; then
        TRAIN_YOLO_MODEL_PATH=/data/yolo/yolov8l-seg.pt
    else
        TRAIN_YOLO_MODEL_PATH=/home/zyy/LLaVA/checkpoints/yolov/yolov8l-seg.pt
    fi
fi
MASK_WINDOWS_GRANULARITY_SIZE=${MASK_WINDOWS_GRANULARITY_SIZE:-4}
VLMCACHE_HALO_RADIUS=${VLMCACHE_HALO_RADIUS:-0}
VLMCACHE_EXCHANGE_ENABLED=${VLMCACHE_EXCHANGE_ENABLED:-False}
VLMCACHE_EXCHANGE_NUM_HEADS=${VLMCACHE_EXCHANGE_NUM_HEADS:-8}
VLMCACHE_EXCHANGE_DROPOUT=${VLMCACHE_EXCHANGE_DROPOUT:-0.0}
VLMCACHE_EXCHANGE_GATE_INIT=${VLMCACHE_EXCHANGE_GATE_INIT:-0.0}
VLMCACHE_EXCHANGE_MAX_BG_TOKENS=${VLMCACHE_EXCHANGE_MAX_BG_TOKENS:-0}
VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_EXCHANGE_ZERO_INIT_OUTPUT:-False}
VLMCACHE_EXCHANGE_CHECKPOINT_PATH=${VLMCACHE_EXCHANGE_CHECKPOINT_PATH:-}
VLMCACHE_EXCHANGE_INIT_SOURCE=${VLMCACHE_EXCHANGE_INIT_SOURCE:-random}
VLMCACHE_EXCHANGE_SAVE_PATH=${VLMCACHE_EXCHANGE_SAVE_PATH:-}
VLMCACHE_VISUAL_REFINE_ENABLED=${VLMCACHE_VISUAL_REFINE_ENABLED:-False}
VLMCACHE_VISUAL_REFINE_GATE_INIT=${VLMCACHE_VISUAL_REFINE_GATE_INIT:-0.1}
VLMCACHE_VISUAL_REFINE_INIT_SOURCE=${VLMCACHE_VISUAL_REFINE_INIT_SOURCE:-last_block}
VLMCACHE_VISUAL_EXCHANGE_ENABLED=${VLMCACHE_VISUAL_EXCHANGE_ENABLED:-False}
VLMCACHE_VISUAL_EXCHANGE_LAYERS=${VLMCACHE_VISUAL_EXCHANGE_LAYERS:-fullatt}
VLMCACHE_VISUAL_EXCHANGE_NUM_HEADS=${VLMCACHE_VISUAL_EXCHANGE_NUM_HEADS:-16}
VLMCACHE_VISUAL_EXCHANGE_DROPOUT=${VLMCACHE_VISUAL_EXCHANGE_DROPOUT:-0.0}
VLMCACHE_VISUAL_EXCHANGE_GATE_INIT=${VLMCACHE_VISUAL_EXCHANGE_GATE_INIT:-0.0}
VLMCACHE_VISUAL_EXCHANGE_MAX_BG_TOKENS=${VLMCACHE_VISUAL_EXCHANGE_MAX_BG_TOKENS:-0}
VLMCACHE_VISUAL_EXCHANGE_ZERO_INIT_OUTPUT=${VLMCACHE_VISUAL_EXCHANGE_ZERO_INIT_OUTPUT:-False}
VLMCACHE_VISUAL_EXCHANGE_INIT_SOURCE=${VLMCACHE_VISUAL_EXCHANGE_INIT_SOURCE:-vit_same}
VLMCACHE_TRAINABLE_DELTA_SAVE_PATH=${VLMCACHE_TRAINABLE_DELTA_SAVE_PATH:-}
VLMCACHE_TRAINABLE_DELTA_LOAD_PATH=${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH:-}
VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS=${VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS:-}
VLMCACHE_TRAINABLE_DELTA_SAVE_DIR=${VLMCACHE_TRAINABLE_DELTA_SAVE_DIR:-}
VLMCACHE_VISUAL_DISTILL_ENABLED=${VLMCACHE_VISUAL_DISTILL_ENABLED:-False}
VLMCACHE_VISUAL_DISTILL_WEIGHT=${VLMCACHE_VISUAL_DISTILL_WEIGHT:-1.0}
VLMCACHE_VISUAL_DISTILL_FOREGROUND_ONLY=${VLMCACHE_VISUAL_DISTILL_FOREGROUND_ONLY:-True}
VLMCACHE_VISUAL_DISTILL_ONLY=${VLMCACHE_VISUAL_DISTILL_ONLY:-False}
VLMCACHE_LOGITS_DISTILL_ENABLED=${VLMCACHE_LOGITS_DISTILL_ENABLED:-False}
VLMCACHE_LOGITS_DISTILL_WEIGHT=${VLMCACHE_LOGITS_DISTILL_WEIGHT:-1.0}
VLMCACHE_LOGITS_DISTILL_TEMPERATURE=${VLMCACHE_LOGITS_DISTILL_TEMPERATURE:-1.0}
VLMCACHE_LOGITS_DISTILL_ONLY=${VLMCACHE_LOGITS_DISTILL_ONLY:-False}
VLMCACHE_HIDDEN_DISTILL_ENABLED=${VLMCACHE_HIDDEN_DISTILL_ENABLED:-False}
VLMCACHE_HIDDEN_DISTILL_WEIGHT=${VLMCACHE_HIDDEN_DISTILL_WEIGHT:-1.0}
VLMCACHE_HIDDEN_DISTILL_LAYER=${VLMCACHE_HIDDEN_DISTILL_LAYER:-1}
VLMCACHE_HIDDEN_DISTILL_TOKEN_SCOPE=${VLMCACHE_HIDDEN_DISTILL_TOKEN_SCOPE:-answer}
VLMCACHE_HIDDEN_DISTILL_ONLY=${VLMCACHE_HIDDEN_DISTILL_ONLY:-False}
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
if [[ -n "${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_trainable_delta_load_path ${VLMCACHE_TRAINABLE_DELTA_LOAD_PATH}"
fi
if [[ -n "${VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_trainable_delta_save_steps ${VLMCACHE_TRAINABLE_DELTA_SAVE_STEPS}"
fi
if [[ -n "${VLMCACHE_TRAINABLE_DELTA_SAVE_DIR}" ]]; then
    VLMCACHE_EXCHANGE_OPTIONAL_ARGS="${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} --vlmcache_trainable_delta_save_dir ${VLMCACHE_TRAINABLE_DELTA_SAVE_DIR}"
fi
TUNE_MM_VISION=${TUNE_MM_VISION:-False}
TUNE_MM_MLP=${TUNE_MM_MLP:-False}
TUNE_MM_LLM=${TUNE_MM_LLM:-True}
TUNE_MM_LLM_LAYERS=${TUNE_MM_LLM_LAYERS:-}
TUNE_MM_LLM_LAYER_ARGS=""
if [[ -n "${TUNE_MM_LLM_LAYERS}" ]]; then
    TUNE_MM_LLM_LAYER_ARGS="--tune_mm_llm_layers ${TUNE_MM_LLM_LAYERS}"
fi
TUNE_MM_LLM_LM_HEAD=${TUNE_MM_LLM_LM_HEAD:-False}
TUNE_MM_LLM_EMBED_TOKENS=${TUNE_MM_LLM_EMBED_TOKENS:-False}
TUNE_MM_LLM_NORM=${TUNE_MM_LLM_NORM:-False}
TUNE_VLMCACHE_EXCHANGE=${TUNE_VLMCACHE_EXCHANGE:-False}
TUNE_VLMCACHE_VISUAL_REFINE=${TUNE_VLMCACHE_VISUAL_REFINE:-False}
TUNE_VLMCACHE_VISUAL_EXCHANGE=${TUNE_VLMCACHE_VISUAL_EXCHANGE:-False}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
SAVE_STEPS=${SAVE_STEPS:-100000}
SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-False}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-True}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}
DATALOADER_PERSISTENT_WORKERS=${DATALOADER_PERSISTENT_WORKERS:-False}
DATA_FLATTEN=${DATA_FLATTEN:-True}
REPORT_TO=${REPORT_TO:-wandb}

# Training arguments
args="
    --deepspeed ${deepspeed} \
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
	    --vlmcache_exchange_init_source ${VLMCACHE_EXCHANGE_INIT_SOURCE} \
	    --vlmcache_visual_refine_enabled ${VLMCACHE_VISUAL_REFINE_ENABLED} \
	    --vlmcache_visual_refine_gate_init ${VLMCACHE_VISUAL_REFINE_GATE_INIT} \
	    --vlmcache_visual_refine_init_source ${VLMCACHE_VISUAL_REFINE_INIT_SOURCE} \
	    --vlmcache_visual_exchange_enabled ${VLMCACHE_VISUAL_EXCHANGE_ENABLED} \
	    --vlmcache_visual_exchange_layers ${VLMCACHE_VISUAL_EXCHANGE_LAYERS} \
	    --vlmcache_visual_exchange_num_heads ${VLMCACHE_VISUAL_EXCHANGE_NUM_HEADS} \
	    --vlmcache_visual_exchange_dropout ${VLMCACHE_VISUAL_EXCHANGE_DROPOUT} \
	    --vlmcache_visual_exchange_gate_init ${VLMCACHE_VISUAL_EXCHANGE_GATE_INIT} \
	    --vlmcache_visual_exchange_max_bg_tokens ${VLMCACHE_VISUAL_EXCHANGE_MAX_BG_TOKENS} \
	    --vlmcache_visual_exchange_zero_init_output ${VLMCACHE_VISUAL_EXCHANGE_ZERO_INIT_OUTPUT} \
	    --vlmcache_visual_exchange_init_source ${VLMCACHE_VISUAL_EXCHANGE_INIT_SOURCE} \
	    --vlmcache_visual_distill_enabled ${VLMCACHE_VISUAL_DISTILL_ENABLED} \
	    --vlmcache_visual_distill_weight ${VLMCACHE_VISUAL_DISTILL_WEIGHT} \
	    --vlmcache_visual_distill_foreground_only ${VLMCACHE_VISUAL_DISTILL_FOREGROUND_ONLY} \
	    --vlmcache_visual_distill_only ${VLMCACHE_VISUAL_DISTILL_ONLY} \
	    --vlmcache_logits_distill_enabled ${VLMCACHE_LOGITS_DISTILL_ENABLED} \
	    --vlmcache_logits_distill_weight ${VLMCACHE_LOGITS_DISTILL_WEIGHT} \
	    --vlmcache_logits_distill_temperature ${VLMCACHE_LOGITS_DISTILL_TEMPERATURE} \
	    --vlmcache_logits_distill_only ${VLMCACHE_LOGITS_DISTILL_ONLY} \
	    --vlmcache_hidden_distill_enabled ${VLMCACHE_HIDDEN_DISTILL_ENABLED} \
	    --vlmcache_hidden_distill_weight ${VLMCACHE_HIDDEN_DISTILL_WEIGHT} \
	    --vlmcache_hidden_distill_layer ${VLMCACHE_HIDDEN_DISTILL_LAYER} \
	    --vlmcache_hidden_distill_token_scope ${VLMCACHE_HIDDEN_DISTILL_TOKEN_SCOPE} \
	    --vlmcache_hidden_distill_only ${VLMCACHE_HIDDEN_DISTILL_ONLY} \
	    ${VLMCACHE_EXCHANGE_OPTIONAL_ARGS} \
	    --dataset_use ${datasets} \
	    --data_flatten ${DATA_FLATTEN} \
	    --tune_mm_vision ${TUNE_MM_VISION} \
	    --tune_mm_mlp ${TUNE_MM_MLP} \
	    --tune_mm_llm ${TUNE_MM_LLM} \
	    ${TUNE_MM_LLM_LAYER_ARGS} \
	    --tune_mm_llm_lm_head ${TUNE_MM_LLM_LM_HEAD} \
	    --tune_mm_llm_embed_tokens ${TUNE_MM_LLM_EMBED_TOKENS} \
	    --tune_mm_llm_norm ${TUNE_MM_LLM_NORM} \
	    --tune_vlmcache_exchange ${TUNE_VLMCACHE_EXCHANGE} \
	    --tune_vlmcache_visual_refine ${TUNE_VLMCACHE_VISUAL_REFINE} \
	    --tune_vlmcache_visual_exchange ${TUNE_VLMCACHE_VISUAL_EXCHANGE} \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs ${num_train_epochs} \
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
    --max_steps ${max_steps} \
	    --skip_final_save ${SKIP_FINAL_SAVE} \
	    --dataloader_num_workers ${DATALOADER_NUM_WORKERS} \
	    --dataloader_persistent_workers ${DATALOADER_PERSISTENT_WORKERS} \
	    --run_name ${run_name} \
	    --report_to ${REPORT_TO} \
	    --train_yolo_model_path "${TRAIN_YOLO_MODEL_PATH}"
	"


# Launch training
echo "[sft] python=${python_bin}"
echo "[sft] torchrun=${torchrun_bin}"
"${torchrun_bin}" --nproc_per_node=${NPROC_PER_NODE} \
                  --master_addr=${MASTER_ADDR} \
                  --master_port=${MASTER_PORT} \
                  ${entry_file} ${args}
