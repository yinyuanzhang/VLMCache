import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    method_type: str = field(
        default="native",
        metadata={"help": "Training method: native or vlmcache. segmentation-cache is kept as a legacy alias."},
    )
    cache_mode: str = field(
        default="read_only",
        metadata={"help": "VLMCache training only supports read_only semantics."},
    )
    tune_mm_llm: bool = field(default=False)
    tune_mm_llm_layers: str = field(
        default="",
        metadata={
            "help": (
                "Optional partial LLM tuning layer spec. Examples: 'last:4', 'top:4', "
                "'20-27', '0,3,7-9'. Empty keeps the legacy tune_mm_llm behavior."
            )
        },
    )
    tune_mm_llm_lm_head: bool = field(
        default=False,
        metadata={"help": "When tune_mm_llm_layers is set, also train lm_head."},
    )
    tune_mm_llm_embed_tokens: bool = field(
        default=False,
        metadata={"help": "When tune_mm_llm_layers is set, also train LLM input embeddings."},
    )
    tune_mm_llm_norm: bool = field(
        default=False,
        metadata={"help": "When tune_mm_llm_layers is set, also train final LLM norm if present."},
    )
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    mask_windows_granularity_size: int = field(
        default=4,
        metadata={"help": "VLMCache mask window granularity for Qwen2-VL experiments."},
    )
    vlmcache_halo_radius: int = field(
        default=0,
        metadata={
            "help": (
                "Qwen2.5-VL VLMCache read_only foreground-context halo radius. "
                "0 keeps the original split-ViT training behavior."
            )
        },
    )
    vlmcache_exchange_enabled: bool = field(
        default=False,
        metadata={"help": "Enable foreground-to-background exchange module for VLMCache read_only training."},
    )
    tune_vlmcache_exchange: bool = field(
        default=False,
        metadata={"help": "Train only the VLMCache exchange module when it is enabled."},
    )
    vlmcache_exchange_num_heads: int = field(
        default=8,
        metadata={"help": "Number of heads for the VLMCache exchange cross-attention."},
    )
    vlmcache_exchange_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout for the VLMCache exchange cross-attention."},
    )
    vlmcache_exchange_gate_init: float = field(
        default=0.0,
        metadata={"help": "Initial residual gate for VLMCache exchange. 0.0 keeps the module initially identity."},
    )
    vlmcache_exchange_max_bg_tokens: int = field(
        default=0,
        metadata={"help": "Max background tokens visible to VLMCache exchange. 0 means no limit."},
    )
    vlmcache_exchange_zero_init_output: bool = field(
        default=False,
        metadata={"help": "Zero initialize exchange out_proj for identity-start residual adapter training."},
    )
    vlmcache_exchange_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional VLMCache exchange checkpoint to load before training."},
    )
    vlmcache_exchange_init_source: str = field(
        default="random",
        metadata={"help": "Exchange init source: random, llm_first, llm_last, or llm_layer:<index>."},
    )
    vlmcache_exchange_save_path: Optional[str] = field(
        default=None,
        metadata={"help": "Save only the VLMCache exchange adapter to this path after training."},
    )
    vlmcache_visual_refine_enabled: bool = field(
        default=False,
        metadata={"help": "Enable one extra full-attention ViT refine block before merger; foreground output only."},
    )
    vlmcache_visual_refine_gate_init: float = field(
        default=0.1,
        metadata={"help": "Initial residual gate for VLMCache visual refine."},
    )
    vlmcache_visual_refine_init_source: str = field(
        default="last_block",
        metadata={"help": "Visual refine init source: last_block or random."},
    )
    tune_vlmcache_visual_refine: bool = field(
        default=False,
        metadata={"help": "Train only the VLMCache visual refine block/gate when enabled."},
    )
    vlmcache_visual_exchange_enabled: bool = field(
        default=False,
        metadata={"help": "Enable lightweight foreground-to-background exchange inside Qwen2.5-VL ViT blocks."},
    )
    tune_vlmcache_visual_exchange: bool = field(
        default=False,
        metadata={"help": "Train only the VLMCache visual exchange module(s) when enabled."},
    )
    vlmcache_visual_exchange_layers: str = field(
        default="fullatt",
        metadata={"help": "Vision layers for internal exchange: fullatt, last, last:N, comma list, or ranges."},
    )
    vlmcache_visual_exchange_num_heads: int = field(default=16)
    vlmcache_visual_exchange_dropout: float = field(default=0.0)
    vlmcache_visual_exchange_gate_init: float = field(default=0.0)
    vlmcache_visual_exchange_max_bg_tokens: int = field(default=0)
    vlmcache_visual_exchange_zero_init_output: bool = field(default=False)
    vlmcache_visual_exchange_init_source: str = field(
        default="vit_same",
        metadata={"help": "Vision exchange init source: vit_same, vit_last, vit_layer:<index>, or random."},
    )
    vlmcache_trainable_delta_save_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Save all trainable parameters to this small delta checkpoint. Useful for "
                "partial LLM/exchange experiments without writing the full 3B model."
            )
        },
    )
    vlmcache_trainable_delta_load_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Load a previously saved trainable delta before training. This is used "
                "to continue from stage-1 visual fusion into stage-2 LLM SFT."
            )
        },
    )
    vlmcache_trainable_delta_save_steps: str = field(
        default="",
        metadata={
            "help": (
                "Comma-separated global steps for saving trainable delta snapshots, "
                "for example '200,500,1000,1500,2000'."
            )
        },
    )
    vlmcache_trainable_delta_save_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Directory for step-wise trainable delta snapshots. If empty, snapshots "
                "are saved next to vlmcache_trainable_delta_save_path under trainable_delta_steps/."
            )
        },
    )
    vlmcache_visual_distill_enabled: bool = field(
        default=False,
        metadata={"help": "Use native ViT visual-token distillation for VLMCache read_only training."},
    )
    vlmcache_visual_distill_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for native ViT visual-token distillation loss."},
    )
    vlmcache_visual_distill_foreground_only: bool = field(
        default=True,
        metadata={"help": "Distill foreground visual tokens only; background tokens remain cacheable."},
    )
    vlmcache_visual_distill_only: bool = field(
        default=False,
        metadata={"help": "Skip LLM CE loss and train only with visual-token distillation."},
    )
    vlmcache_logits_distill_enabled: bool = field(
        default=False,
        metadata={"help": "Use native Qwen2.5-VL logits as a teacher for VLMCache read_only training."},
    )
    vlmcache_logits_distill_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for native-teacher logits KL distillation."},
    )
    vlmcache_logits_distill_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for native-teacher logits KL distillation."},
    )
    vlmcache_logits_distill_only: bool = field(
        default=False,
        metadata={"help": "Skip answer CE and train only with native-teacher logits distillation."},
    )
    vlmcache_hidden_distill_enabled: bool = field(
        default=False,
        metadata={"help": "Use native Qwen2.5-VL hidden states as a teacher for VLMCache read_only training."},
    )
    vlmcache_hidden_distill_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for native-teacher hidden-state MSE distillation."},
    )
    vlmcache_hidden_distill_layer: int = field(
        default=1,
        metadata={"help": "Hidden-state tuple index used for VLMCache hidden distillation."},
    )
    vlmcache_hidden_distill_token_scope: str = field(
        default="answer",
        metadata={"help": "Token scope for hidden distillation: foreground_image, image, answer, or all."},
    )
    vlmcache_hidden_distill_only: bool = field(
        default=False,
        metadata={"help": "Skip answer CE and train only with native-teacher hidden-state distillation."},
    )
    # Legacy switch. Prefer --method_type vlmcache for new runs.
    use_image_segmentation: bool = field(
        default=False, metadata={"help": "Whether to use image segmentation during training."}
    )

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frame_pixels: int = field(default=32 * 28 * 28)
    video_min_frame_pixels: int = field(default=4 * 28 * 28)
    # Inference keeps dataset-specific detectors; training can use a stronger segmentor.
    train_yolo_model_path: Optional[str] = field(
        default='/home/zyy/LLaVA/checkpoints/yolov/yolov8l-seg.pt',
        metadata={"help": "YOLO segmentation checkpoint used by VLMCache training."}
    )
    # Legacy name. If set, it overrides train_yolo_model_path for backward compatibility.
    yolo_model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Legacy YOLO path argument. Prefer train_yolo_model_path."}
    )

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    skip_final_save: bool = field(
        default=False,
        metadata={"help": "Skip final model/state save for smoke tests."},
    )
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
