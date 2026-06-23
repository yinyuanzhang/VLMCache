# qwen-vl-finetune/train_qwen.py

import os
import logging
import pathlib
import torch
import transformers
import json
from typing import Dict
import shutil
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
repo_root = project_root.parent
eval_root = repo_root / "evaluation" / "mmmu"
for path in (project_root, eval_root):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import qwenvl.train.trainer
from qwenvl.train.trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    AutoTokenizer, AutoProcessor, Qwen2VLImageProcessor, Trainer, AutoConfig
)

from vlmcache.config import (
    CACHE_MODE_READ_ONLY,
    METHOD_VLMCACHE,
    build_vlmcache_runtime_config,
    normalize_cache_mode,
    normalize_method_type,
)

from qwen2_vl.qwen25vl.custom_qwen_generation import (
    CustomQwen2_5_VLForConditionalGeneration as VLMCacheQwen25VLForConditionalGeneration,
)
from qwen2_vl.qwen2vl.custom_qwen_generation import (
    CustomQwen2_VLForConditionalGeneration as VLMCacheQwen2VLForConditionalGeneration,
)

from qwenvl.data.data_qwen import make_supervised_data_module
from qwenvl.data.data_qwen_packed import make_supervised_data_module_packed
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

# =========================================================================

import torch.multiprocessing as mp # 导入 multiprocessing 模块

# try:
#     # 显式设置 expandable_segments 为 False
#     torch.cuda.memory._set_allocator_settings('expandable_segments:False')
#     print("PyTorch CUDA 分配器设置：expandable_segments 已设置为 False。")
# except Exception as e:
#     print(f"警告：无法设置 CUDA 分配器选项：{e}")

# 关键步骤：在任何 PyTorch 或 multiprocessing 相关代码之前设置启动方法
# 这必须在 DataLoader 或任何 CUDA 操作之前完成。
try:
    mp.set_start_method('spawn', force=True)
    print("多进程启动方法已设置为 'spawn'。")
except RuntimeError:
    # 如果已经设置过（例如被某个库设置），这里会捕获错误，可以忽略
    print("多进程启动方法已设置。")
# =========================================================================


local_rank = None

def is_rank0():
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0


def rank0_print(*args):
    if is_rank0():
        print(*args)

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def _clone_parameter_for_save(param: torch.nn.Parameter) -> torch.Tensor | None:
    if not hasattr(param, "ds_id"):
        return param.detach().cpu().clone()

    try:
        import deepspeed
    except ImportError as exc:
        raise RuntimeError("Saving ZeRO-partitioned trainable delta requires deepspeed.") from exc

    with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
        if is_rank0():
            return param.detach().cpu().clone()
    return None


def save_trainable_delta(
    model: torch.nn.Module,
    checkpoint_path: str | None,
    metadata: dict | None = None,
) -> None:
    if not checkpoint_path:
        return

    state_dict = {}
    loaded_delta_keys = set(getattr(model, "_vlmcache_loaded_delta_keys", set()))
    for name, param in model.named_parameters():
        if not param.requires_grad and name not in loaded_delta_keys:
            continue
        value = _clone_parameter_for_save(param)
        if value is not None:
            state_dict[name] = value

    if not is_rank0():
        return

    path = Path(checkpoint_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "vlmcache_trainable_delta_v1",
            "state_dict": state_dict,
            "num_tensors": len(state_dict),
            "metadata": metadata or {},
        },
        path,
    )


def load_trainable_delta(model: torch.nn.Module, checkpoint_path: str | None) -> None:
    if not checkpoint_path:
        return

    path = Path(checkpoint_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"VLMCache trainable delta checkpoint not found: {path}")

    payload = torch.load(path, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Invalid or empty trainable delta checkpoint: {path}")

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "Trainable delta contains unexpected parameter names: "
            f"{incompatible.unexpected_keys[:10]}"
        )
    model._vlmcache_loaded_delta_keys = set(state_dict.keys())
    rank0_print(f"Loaded trainable delta from {path} ({len(state_dict)} tensors)")


def _parse_delta_save_steps(step_spec: str) -> list[int]:
    steps = []
    for part in (step_spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        step = int(part)
        if step <= 0:
            raise ValueError(f"Delta save steps must be positive, got {step}.")
        steps.append(step)
    return sorted(set(steps))


def _default_delta_save_dir(model_args, training_args) -> str:
    if model_args.vlmcache_trainable_delta_save_dir:
        return model_args.vlmcache_trainable_delta_save_dir
    if model_args.vlmcache_trainable_delta_save_path:
        return str(Path(model_args.vlmcache_trainable_delta_save_path).expanduser().parent / "trainable_delta_steps")
    return str(Path(training_args.output_dir).expanduser() / "trainable_delta_steps")


class TrainableDeltaCheckpointCallback(transformers.TrainerCallback):
    def __init__(self, steps: list[int], save_dir: str):
        self.steps = set(steps)
        self.save_dir = Path(save_dir).expanduser()
        self.saved_steps: set[int] = set()

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if step not in self.steps or step in self.saved_steps:
            return control

        model = kwargs.get("model")
        if model is None:
            return control

        unwrapped = unwrap_model(model)
        save_path = self.save_dir / f"step-{step:06d}.pt"
        save_trainable_delta(
            unwrapped,
            str(save_path),
            metadata={"global_step": step, "output_dir": str(args.output_dir)},
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        rank0_print(f"Saved trainable delta snapshot at step {step} to {save_path}")
        self.saved_steps.add(step)
        return control


def set_module_trainable(module, trainable: bool):
    for p in module.parameters():
        p.requires_grad = trainable


def _parse_llm_layer_spec(spec: str, num_layers: int) -> list[int]:
    spec = (spec or "").strip().lower()
    if not spec:
        return []
    if spec == "all":
        return list(range(num_layers))
    if spec.startswith(("last:", "top:")):
        count = int(spec.split(":", 1)[1])
        if count <= 0:
            return []
        if count > num_layers:
            raise ValueError(f"Requested {count} LLM layers, but model only has {num_layers}.")
        return list(range(num_layers - count, num_layers))

    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"Invalid descending LLM layer range: {part!r}")
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))

    invalid = [idx for idx in sorted(selected) if idx < 0 or idx >= num_layers]
    if invalid:
        raise ValueError(f"Invalid LLM layer indices {invalid}; valid range is 0-{num_layers - 1}.")
    return sorted(selected)


def set_partial_llm_trainable(model_args, model):
    layer_spec = (getattr(model_args, "tune_mm_llm_layers", "") or "").strip()
    if not layer_spec:
        return

    llm = model.model
    if not hasattr(llm, "layers"):
        raise ValueError("Partial LLM tuning requires model.model.layers.")

    # 先冻结完整 LLM，再只打开指定 decoder layers。这样可以探索“只适配上层语义”
    # 是否足以吸收 bg-first / split-ViT 分布偏移，避免 full LLM CE 过度拉偏 yes/no 边界。
    set_module_trainable(llm, False)
    selected_layers = _parse_llm_layer_spec(layer_spec, len(llm.layers))
    for idx in selected_layers:
        set_module_trainable(llm.layers[idx], True)

    if hasattr(llm, "embed_tokens"):
        set_module_trainable(llm.embed_tokens, bool(model_args.tune_mm_llm_embed_tokens))
    if hasattr(llm, "norm"):
        set_module_trainable(llm.norm, bool(model_args.tune_mm_llm_norm))
    set_module_trainable(model.lm_head, bool(model_args.tune_mm_llm_lm_head))

    rank0_print(
        "[LLM partial tuning] "
        f"layers={selected_layers if selected_layers else 'None'}, "
        f"embed_tokens={model_args.tune_mm_llm_embed_tokens}, "
        f"norm={model_args.tune_mm_llm_norm}, "
        f"lm_head={model_args.tune_mm_llm_lm_head}"
    )


def unwrap_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def set_model(model_args, model):
    set_module_trainable(model.visual, model_args.tune_mm_vision)
    set_module_trainable(model.visual.merger, model_args.tune_mm_mlp)
    # LLM side means the complete language model path: decoder backbone + lm_head.
    set_module_trainable(model.model, model_args.tune_mm_llm)
    set_module_trainable(model.lm_head, model_args.tune_mm_llm)
    set_partial_llm_trainable(model_args, model)
    if getattr(model, "vlmcache_exchange", None) is not None:
        set_module_trainable(model.vlmcache_exchange, model_args.tune_vlmcache_exchange)
    if (
        getattr(model.visual, "vlmcache_visual_refine_block", None) is not None
        and getattr(model.visual, "vlmcache_visual_refine_gate", None) is not None
    ):
        set_module_trainable(model.visual.vlmcache_visual_refine_block, model_args.tune_vlmcache_visual_refine)
        model.visual.vlmcache_visual_refine_gate.requires_grad = bool(model_args.tune_vlmcache_visual_refine)
    if getattr(model.visual, "vlmcache_visual_exchange_modules", None) is not None:
        set_module_trainable(
            model.visual.vlmcache_visual_exchange_modules,
            bool(model_args.tune_vlmcache_visual_exchange),
        )


def infer_model_type(model_name_or_path: str) -> str:
    model_path = model_name_or_path.lower()
    if "qwen2.5" in model_path or "qwen25" in model_path or "qwen2_5" in model_path:
        return "qwen2.5vl"
    return "qwen2vl"


def build_training_vlmcache_config(model_args):
    cache_mode = normalize_cache_mode(model_args.cache_mode)
    if cache_mode != CACHE_MODE_READ_ONLY:
        raise ValueError("VLMCache training only supports cache_mode=read_only.")

    config = build_vlmcache_runtime_config(
        model_path=model_args.model_name_or_path,
        # Dataset value only feeds cache path/query-key defaults. Training read_only never touches cache.
        dataset="pope",
        method_type=METHOD_VLMCACHE,
        cache_mode=CACHE_MODE_READ_ONLY,
        similarity_threshold=0.0,
        use_lightweight_query_key=False,
        query_key_extractor_type="resnet18",
        pooling_type="avg",
        is_flexible_route=False,
        mask_windows_granularity_size=model_args.mask_windows_granularity_size,
        vlmcache_halo_radius=model_args.vlmcache_halo_radius,
        vlmcache_exchange_enabled=model_args.vlmcache_exchange_enabled,
        vlmcache_exchange_num_heads=model_args.vlmcache_exchange_num_heads,
        vlmcache_exchange_dropout=model_args.vlmcache_exchange_dropout,
        vlmcache_exchange_gate_init=model_args.vlmcache_exchange_gate_init,
        vlmcache_exchange_max_bg_tokens=model_args.vlmcache_exchange_max_bg_tokens,
        vlmcache_exchange_zero_init_output=model_args.vlmcache_exchange_zero_init_output,
        vlmcache_exchange_checkpoint_path=model_args.vlmcache_exchange_checkpoint_path,
        vlmcache_exchange_init_source=model_args.vlmcache_exchange_init_source,
        vlmcache_visual_refine_enabled=model_args.vlmcache_visual_refine_enabled,
        vlmcache_visual_refine_gate_init=model_args.vlmcache_visual_refine_gate_init,
        vlmcache_visual_refine_init_source=model_args.vlmcache_visual_refine_init_source,
        vlmcache_visual_exchange_enabled=model_args.vlmcache_visual_exchange_enabled,
        vlmcache_visual_exchange_layers=model_args.vlmcache_visual_exchange_layers,
        vlmcache_visual_exchange_num_heads=model_args.vlmcache_visual_exchange_num_heads,
        vlmcache_visual_exchange_dropout=model_args.vlmcache_visual_exchange_dropout,
        vlmcache_visual_exchange_gate_init=model_args.vlmcache_visual_exchange_gate_init,
        vlmcache_visual_exchange_max_bg_tokens=model_args.vlmcache_visual_exchange_max_bg_tokens,
        vlmcache_visual_exchange_zero_init_output=model_args.vlmcache_visual_exchange_zero_init_output,
        vlmcache_visual_exchange_init_source=model_args.vlmcache_visual_exchange_init_source,
        cache_root=None,
    )
    generation_config = config.to_generation_config()
    generation_config.update(
        {
            "vlmcache_visual_distill_enabled": model_args.vlmcache_visual_distill_enabled,
            "vlmcache_visual_distill_weight": model_args.vlmcache_visual_distill_weight,
            "vlmcache_visual_distill_foreground_only": model_args.vlmcache_visual_distill_foreground_only,
            "vlmcache_visual_distill_only": model_args.vlmcache_visual_distill_only,
            "vlmcache_logits_distill_enabled": model_args.vlmcache_logits_distill_enabled,
            "vlmcache_logits_distill_weight": model_args.vlmcache_logits_distill_weight,
            "vlmcache_logits_distill_temperature": model_args.vlmcache_logits_distill_temperature,
            "vlmcache_logits_distill_only": model_args.vlmcache_logits_distill_only,
            "vlmcache_hidden_distill_enabled": model_args.vlmcache_hidden_distill_enabled,
            "vlmcache_hidden_distill_weight": model_args.vlmcache_hidden_distill_weight,
            "vlmcache_hidden_distill_layer": model_args.vlmcache_hidden_distill_layer,
            "vlmcache_hidden_distill_token_scope": model_args.vlmcache_hidden_distill_token_scope,
            "vlmcache_hidden_distill_only": model_args.vlmcache_hidden_distill_only,
        }
    )
    return generation_config


def load_image_processor(model_name_or_path: str, model_type: str):
    if model_type == "qwen2.5vl":
        return AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True).image_processor
    return Qwen2VLImageProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    method_type = normalize_method_type(model_args.method_type)
    if model_args.use_image_segmentation:
        rank0_print("Legacy --use_image_segmentation=True detected; using method_type=vlmcache.")
        method_type = METHOD_VLMCACHE
    model_args.method_type = method_type

    data_args.method_type = method_type
    data_args.use_image_segmentation = method_type == METHOD_VLMCACHE
    if data_args.yolo_model_path:
        data_args.train_yolo_model_path = data_args.yolo_model_path
    data_args.yolo_model_path = data_args.train_yolo_model_path
    if method_type == METHOD_VLMCACHE:
        if data_args.data_packing:
            raise ValueError("VLMCache training does not support data_packing yet; use gradient accumulation instead.")
        if data_args.data_flatten and training_args.per_device_train_batch_size != 1:
            raise ValueError(
                "VLMCache batch training needs standard batch layout. "
                "Set --data_flatten False when --per_device_train_batch_size > 1."
            )
    
    # Initialize tokenizer first as it's needed for both model loading paths
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    data_args.model_type = infer_model_type(model_args.model_name_or_path)
    data_args.image_processor = load_image_processor(model_args.model_name_or_path, data_args.model_type)

    if method_type == METHOD_VLMCACHE:
        rank0_print("Loading VLMCache training model (read_only split-ViT semantics)...")
        custom_config = build_training_vlmcache_config(model_args)
        config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
        custom_model_cls = (
            VLMCacheQwen25VLForConditionalGeneration
            if data_args.model_type == "qwen2.5vl"
            else VLMCacheQwen2VLForConditionalGeneration
        )
        model = custom_model_cls.from_pretrained(
            model_args.model_name_or_path,
            my_cache_config=custom_config,
            config=config,
            cache_dir=training_args.cache_dir,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        )
        if hasattr(model, "prepare_vlmcache_exchange_after_pretrained_load"):
            model.prepare_vlmcache_exchange_after_pretrained_load()
        load_trainable_delta(model, model_args.vlmcache_trainable_delta_load_path)
        rank0_print(
            f"[训练配置] method=vlmcache, cache_mode=read_only, model_type={data_args.model_type}, "
            f"train_yolo={data_args.yolo_model_path}, halo_radius={model_args.vlmcache_halo_radius}, "
            f"exchange={model_args.vlmcache_exchange_enabled}, "
            f"tune_exchange={model_args.tune_vlmcache_exchange}, "
            f"zero_init_output={model_args.vlmcache_exchange_zero_init_output}, "
            f"init_source={model_args.vlmcache_exchange_init_source}, "
            f"visual_refine={model_args.vlmcache_visual_refine_enabled}, "
            f"tune_visual_refine={model_args.tune_vlmcache_visual_refine}, "
            f"visual_exchange={model_args.vlmcache_visual_exchange_enabled}, "
            f"tune_visual_exchange={model_args.tune_vlmcache_visual_exchange}, "
            f"visual_exchange_layers={model_args.vlmcache_visual_exchange_layers}, "
            f"visual_distill={model_args.vlmcache_visual_distill_enabled}, "
            f"visual_distill_only={model_args.vlmcache_visual_distill_only}, "
            f"logits_distill={model_args.vlmcache_logits_distill_enabled}, "
            f"logits_distill_only={model_args.vlmcache_logits_distill_only}, "
            f"hidden_distill={model_args.vlmcache_hidden_distill_enabled}, "
            f"hidden_distill_layer={model_args.vlmcache_hidden_distill_layer}, "
            f"hidden_distill_scope={model_args.vlmcache_hidden_distill_token_scope}, "
            f"hidden_distill_only={model_args.vlmcache_hidden_distill_only}, "
            f"llm_layers={model_args.tune_mm_llm_layers or 'legacy'}, "
            f"delta_load={bool(model_args.vlmcache_trainable_delta_load_path)}, "
            f"delta_save={bool(model_args.vlmcache_trainable_delta_save_path)}"
        )

    else:
        rank0_print("Loading native training model...")
        if data_args.model_type == "qwen2.5vl":
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            )
        else:
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                attn_implementation=attn_implementation,
                torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            )
        rank0_print(f"[训练配置] method=native, model_type={data_args.model_type}")

    if data_args.data_flatten:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    set_model(model_args, model)

    if is_rank0():
        if hasattr(model.visual, "print_trainable_parameters"):
            model.visual.print_trainable_parameters()
        if hasattr(model.model, "print_trainable_parameters"):
            model.model.print_trainable_parameters()
    
    if data_args.data_packing:
        data_module = make_supervised_data_module_packed(tokenizer=tokenizer, data_args=data_args)
    else:
        data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args, training_args=training_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )
    delta_save_steps = _parse_delta_save_steps(model_args.vlmcache_trainable_delta_save_steps)
    if delta_save_steps:
        delta_save_dir = _default_delta_save_dir(model_args, training_args)
        trainer.add_callback(TrainableDeltaCheckpointCallback(delta_save_steps, delta_save_dir))
        rank0_print(f"Will save trainable delta snapshots at steps {delta_save_steps} to {delta_save_dir}")

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    if not training_args.skip_final_save:
        trainer.save_state()
        data_args.image_processor.save_pretrained(training_args.output_dir)

    model.config.use_cache = True

    if model_args.vlmcache_exchange_save_path:
        if not model_args.vlmcache_exchange_enabled:
            raise ValueError("--vlmcache_exchange_save_path requires --vlmcache_exchange_enabled True.")
        unwrapped = unwrap_model(trainer.model)
        if not hasattr(unwrapped, "save_vlmcache_exchange"):
            raise ValueError("Current model does not support saving VLMCache exchange weights.")
        exchange_save_path = model_args.vlmcache_exchange_save_path if is_rank0() else None
        unwrapped.save_vlmcache_exchange(exchange_save_path)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        rank0_print(f"Saved VLMCache exchange adapter to {model_args.vlmcache_exchange_save_path}")

    if model_args.vlmcache_trainable_delta_save_path:
        unwrapped = unwrap_model(trainer.model)
        save_trainable_delta(unwrapped, model_args.vlmcache_trainable_delta_save_path, metadata={"global_step": trainer.state.global_step})
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
        rank0_print(f"Saved trainable delta to {model_args.vlmcache_trainable_delta_save_path}")

    if not training_args.skip_final_save:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    else:
        rank0_print("skip_final_save=True; smoke run finished without writing full model weights.")


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
