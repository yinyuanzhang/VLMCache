import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig

from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast

from typing import Optional, List, Union, Tuple

from .custom_qwen_vision_transformer import CustomQwen2_5_VisionTransformerPretrainedModel 
from .vlmcache_exchange import VLMCacheForegroundBackgroundExchange

from torch.nn import CrossEntropyLoss

from vlmcache.config import (
    CACHE_MODE_READ_ONLY,
    CACHE_MODE_READ_LOAD_WRITE,
    CACHE_MODE_WRITE_ONLY,
    VLMCACHE_ABLATION_CURRENT,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
    VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
    VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER,
    cache_mode_reads_cache,
    cache_mode_writes_cache,
    normalize_cache_mode,
    normalize_method_type,
    normalize_vlmcache_ablation_mode,
)
from ..vlmcache_helpers import (
    assemble_flexible_route_sequence,
    assemble_vlmcache_sequence,
    build_vlmcache_query_key,
    image_token_lengths,
    new_vlmcache_stats,
    print_and_reset_vlmcache_stats,
    record_vlmcache_lengths,
    reorder_vlmcache_image_tokens,
)


class CustomQwen2_5_VLForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    def __init__(self, config: Qwen2_5_VLConfig, my_cache_config: dict = None):
        super().__init__(config)
        self.visual = CustomQwen2_5_VisionTransformerPretrainedModel._from_config(config.vision_config)

        # VLMCache runtime state.
        self.use_image_segmentation = my_cache_config.get("use_image_segmentation", "False")
        self.cache_mode = normalize_cache_mode(my_cache_config.get("cache_mode", CACHE_MODE_WRITE_ONLY))
        self.similarity_threshold = my_cache_config.get("similarity_threshold", 0)
        self.method_type = normalize_method_type(my_cache_config.get("method_type", "vlmcache"))
        self.pooling_type = my_cache_config.get("pooling_type", "avg")
        self.vlmcache_ablation_mode = normalize_vlmcache_ablation_mode(
            my_cache_config.get("vlmcache_ablation_mode", VLMCACHE_ABLATION_CURRENT)
        )
        self.vlmcache_halo_radius = int(my_cache_config.get("vlmcache_halo_radius", 0))
        if self.vlmcache_halo_radius < 0:
            raise ValueError("vlmcache_halo_radius must be >= 0")
        self.visual.vlmcache_halo_radius = self.vlmcache_halo_radius
        self.mask_windows_granularity_size = int(my_cache_config.get("mask_windows_granularity_size", 4))
        self.visual.set_mask_windows_granularity_size(self.mask_windows_granularity_size)
        self.vlmcache_visual_refine_enabled = bool(my_cache_config.get("vlmcache_visual_refine_enabled", False))
        if self.vlmcache_visual_refine_enabled:
            self.visual.enable_vlmcache_visual_refine(
                gate_init=float(my_cache_config.get("vlmcache_visual_refine_gate_init", 0.1)),
                init_source=str(my_cache_config.get("vlmcache_visual_refine_init_source", "last_block")),
            )
            print(
                "Initialized VLMCache visual refine module "
                f"(gate_init={float(my_cache_config.get('vlmcache_visual_refine_gate_init', 0.1))}, "
                f"init_source={str(my_cache_config.get('vlmcache_visual_refine_init_source', 'last_block'))})"
            )
        self.vlmcache_visual_exchange_enabled = bool(my_cache_config.get("vlmcache_visual_exchange_enabled", False))
        if self.vlmcache_visual_exchange_enabled:
            self.visual.enable_vlmcache_visual_exchange(
                layers=str(my_cache_config.get("vlmcache_visual_exchange_layers", "fullatt")),
                num_heads=int(my_cache_config.get("vlmcache_visual_exchange_num_heads", 16)),
                dropout=float(my_cache_config.get("vlmcache_visual_exchange_dropout", 0.0)),
                gate_init=float(my_cache_config.get("vlmcache_visual_exchange_gate_init", 0.0)),
                max_bg_tokens=int(my_cache_config.get("vlmcache_visual_exchange_max_bg_tokens", 0)),
                zero_init_output=bool(my_cache_config.get("vlmcache_visual_exchange_zero_init_output", False)),
                init_source=str(my_cache_config.get("vlmcache_visual_exchange_init_source", "vit_same")),
            )
            print(
                "Initialized VLMCache visual exchange module "
                f"(layers={str(my_cache_config.get('vlmcache_visual_exchange_layers', 'fullatt'))}, "
                f"gate_init={float(my_cache_config.get('vlmcache_visual_exchange_gate_init', 0.0))}, "
                f"init_source={str(my_cache_config.get('vlmcache_visual_exchange_init_source', 'vit_same'))})"
            )
        self.vlmcache_exchange_enabled = bool(my_cache_config.get("vlmcache_exchange_enabled", False))
        self.vlmcache_exchange_gate_init = float(my_cache_config.get("vlmcache_exchange_gate_init", 0.0))
        self.vlmcache_exchange_zero_init_output = bool(my_cache_config.get("vlmcache_exchange_zero_init_output", False))
        self.vlmcache_exchange_checkpoint_path = my_cache_config.get("vlmcache_exchange_checkpoint_path")
        self.vlmcache_exchange_init_source = str(my_cache_config.get("vlmcache_exchange_init_source", "random") or "random").strip().lower()
        self.vlmcache_exchange = None
        if self.vlmcache_exchange_enabled:
            self.vlmcache_exchange = VLMCacheForegroundBackgroundExchange(
                hidden_size=config.hidden_size,
                num_heads=int(my_cache_config.get("vlmcache_exchange_num_heads", 8)),
                dropout=float(my_cache_config.get("vlmcache_exchange_dropout", 0.0)),
                gate_init=self.vlmcache_exchange_gate_init,
                max_bg_tokens=int(my_cache_config.get("vlmcache_exchange_max_bg_tokens", 0)),
                zero_init_output=self.vlmcache_exchange_zero_init_output,
            )
            print("Initialized VLMCache foreground-to-background exchange module")
        self.vlmcache_visual_distill_enabled = bool(
            my_cache_config.get("vlmcache_visual_distill_enabled", False)
        )
        self.vlmcache_visual_distill_weight = float(my_cache_config.get("vlmcache_visual_distill_weight", 1.0))
        self.vlmcache_visual_distill_foreground_only = bool(
            my_cache_config.get("vlmcache_visual_distill_foreground_only", True)
        )
        self.vlmcache_visual_distill_only = bool(my_cache_config.get("vlmcache_visual_distill_only", False))
        if self.vlmcache_visual_distill_weight < 0:
            raise ValueError("vlmcache_visual_distill_weight must be >= 0")
        if self.vlmcache_visual_distill_enabled:
            print(
                "Initialized VLMCache native-visual distillation "
                f"(weight={self.vlmcache_visual_distill_weight}, "
                f"foreground_only={self.vlmcache_visual_distill_foreground_only}, "
                f"distill_only={self.vlmcache_visual_distill_only})"
            )
        self.vlmcache_logits_distill_enabled = bool(
            my_cache_config.get("vlmcache_logits_distill_enabled", False)
        )
        self.vlmcache_logits_distill_weight = float(my_cache_config.get("vlmcache_logits_distill_weight", 1.0))
        self.vlmcache_logits_distill_temperature = float(
            my_cache_config.get("vlmcache_logits_distill_temperature", 1.0)
        )
        self.vlmcache_logits_distill_only = bool(my_cache_config.get("vlmcache_logits_distill_only", False))
        if self.vlmcache_logits_distill_weight < 0:
            raise ValueError("vlmcache_logits_distill_weight must be >= 0")
        if self.vlmcache_logits_distill_temperature <= 0:
            raise ValueError("vlmcache_logits_distill_temperature must be > 0")
        if self.vlmcache_logits_distill_enabled:
            print(
                "Initialized VLMCache native-logits distillation "
                f"(weight={self.vlmcache_logits_distill_weight}, "
                f"temperature={self.vlmcache_logits_distill_temperature}, "
                f"distill_only={self.vlmcache_logits_distill_only})"
            )
        self.vlmcache_hidden_distill_enabled = bool(
            my_cache_config.get("vlmcache_hidden_distill_enabled", False)
        )
        self.vlmcache_hidden_distill_weight = float(my_cache_config.get("vlmcache_hidden_distill_weight", 1.0))
        self.vlmcache_hidden_distill_layer = int(my_cache_config.get("vlmcache_hidden_distill_layer", 1))
        self.vlmcache_hidden_distill_token_scope = str(
            my_cache_config.get("vlmcache_hidden_distill_token_scope", "answer")
        )
        self.vlmcache_hidden_distill_only = bool(my_cache_config.get("vlmcache_hidden_distill_only", False))
        if self.vlmcache_hidden_distill_weight < 0:
            raise ValueError("vlmcache_hidden_distill_weight must be >= 0")
        if self.vlmcache_hidden_distill_token_scope not in {"foreground_image", "image", "answer", "all"}:
            raise ValueError(
                "vlmcache_hidden_distill_token_scope must be one of "
                "{'foreground_image', 'image', 'answer', 'all'}"
            )
        if self.vlmcache_hidden_distill_enabled:
            print(
                "Initialized VLMCache native-hidden distillation "
                f"(weight={self.vlmcache_hidden_distill_weight}, "
                f"layer={self.vlmcache_hidden_distill_layer}, "
                f"token_scope={self.vlmcache_hidden_distill_token_scope}, "
                f"distill_only={self.vlmcache_hidden_distill_only})"
            )

        self.controller = None

        # 轻量 query_key 只在读/写缓存时需要；read_only 是纯双流 ViT baseline。
        requested_lightweight_query_key = my_cache_config.get("use_lightweight_query_key", False)
        self.cache_uses_query_key = cache_mode_reads_cache(self.cache_mode) or cache_mode_writes_cache(self.cache_mode)
        self.use_lightweight_query_key = requested_lightweight_query_key and self.cache_uses_query_key
        self.query_key_extractor = None

        if self.use_lightweight_query_key:
            from ..lightweight_query_key_extractor import create_query_key_extractor
            extractor_type = my_cache_config.get("query_key_extractor_type", "resnet18")
            dataset_type = my_cache_config.get("dataset", "general")
            self.query_key_extractor = create_query_key_extractor(
                extractor_type=extractor_type,
                output_dim=None,  # 使用backbone原生特征维度（推荐）
                target_size=224,
                patch_size=config.vision_config.patch_size,
                spatial_merge_size=config.vision_config.spatial_merge_size,
                pretrained=True,
                freeze_backbone=True,
                pooling_type=self.pooling_type,
                dataset_type=dataset_type,
            )
            self.query_key_extractor.eval()
            print(f"Initialized lightweight query_key extractor: {extractor_type} (native feature dim)")

        # flexible_route 只在轻量 query_key 时启用。
        self.is_flexible_route = my_cache_config.get("is_flexible_route", False)
        if self.is_flexible_route and not requested_lightweight_query_key:
            raise ValueError("is_flexible_route requires use_lightweight_query_key=True")
        if self.is_flexible_route:
            print(f"Flexible route enabled: cache miss will fallback to native Qwen2.5-VL forward")

        self.stats = new_vlmcache_stats()

    def _should_apply_vlmcache_exchange(self, use_image_segmentation: bool) -> bool:
        return (
            self.vlmcache_exchange is not None
            and use_image_segmentation
            and self.cache_mode == CACHE_MODE_READ_ONLY
            and self.vlmcache_ablation_mode == VLMCACHE_ABLATION_CURRENT
        )

    def _maybe_apply_vlmcache_exchange(
        self,
        image_embeds: torch.Tensor,
        final_is_foreground_mask: torch.Tensor,
        use_image_segmentation: bool,
    ) -> torch.Tensor:
        if not self._should_apply_vlmcache_exchange(use_image_segmentation):
            return image_embeds
        return self.vlmcache_exchange(image_embeds, final_is_foreground_mask)

    @staticmethod
    def _is_distributed_rank0() -> bool:
        return (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )

    @staticmethod
    def _write_parameter_value_(param: torch.nn.Parameter, value: float) -> None:
        if not hasattr(param, "ds_id"):
            param.fill_(value)
            return

        try:
            import deepspeed
        except ImportError as exc:
            raise RuntimeError("Writing ZeRO-partitioned VLMCache exchange parameters requires deepspeed.") from exc

        with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
            if CustomQwen2_5_VLForConditionalGeneration._is_distributed_rank0():
                param.fill_(value)

    @staticmethod
    def _copy_parameter_tensor_(param: torch.nn.Parameter, value: torch.Tensor) -> None:
        if not hasattr(param, "ds_id"):
            if tuple(param.shape) != tuple(value.shape):
                raise ValueError(f"Cannot copy tensor with shape {tuple(value.shape)} into parameter {tuple(param.shape)}")
            value = value.to(device=param.device, dtype=param.dtype)
            param.copy_(value)
            return

        try:
            import deepspeed
        except ImportError as exc:
            raise RuntimeError("Writing ZeRO-partitioned VLMCache exchange parameters requires deepspeed.") from exc

        with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
            if CustomQwen2_5_VLForConditionalGeneration._is_distributed_rank0():
                if tuple(param.shape) != tuple(value.shape):
                    raise ValueError(
                        f"Cannot copy tensor with shape {tuple(value.shape)} into parameter {tuple(param.shape)}"
                    )
                value = value.to(device=param.device, dtype=param.dtype)
                param.copy_(value)

    @staticmethod
    def _clone_parameter_tensor_(param: torch.nn.Parameter) -> torch.Tensor:
        if not hasattr(param, "ds_id"):
            return param.detach().clone()

        try:
            import deepspeed
        except ImportError as exc:
            raise RuntimeError("Reading ZeRO-partitioned VLMCache exchange parameters requires deepspeed.") from exc

        with deepspeed.zero.GatheredParameters([param]):
            return param.detach().clone()

    def _compute_vlmcache_visual_distill_loss(
        self,
        *,
        student_image_embeds: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        final_is_foreground_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Align split-ViT visual tokens to native full-image ViT tokens.

        消融结果显示主要偏移来自 split ViT。这个 loss 直接在偏移发生的位置
        对齐 native 视觉 token，避免用答案级 CE 重新塑形 LLM 的 yes/no 边界。
        """
        with torch.no_grad():
            teacher_image_embeds = self.visual(
                pixel_values=pixel_values,
                grid_thw=image_grid_thw,
            )

        if teacher_image_embeds.shape != student_image_embeds.shape:
            raise ValueError(
                "Native/student visual token shapes do not match: "
                f"teacher={tuple(teacher_image_embeds.shape)}, student={tuple(student_image_embeds.shape)}"
            )

        if self.vlmcache_visual_distill_foreground_only:
            fg_mask = final_is_foreground_mask.to(device=student_image_embeds.device, dtype=torch.bool)
            if fg_mask.numel() != student_image_embeds.shape[0]:
                raise ValueError(
                    "Foreground mask length must match visual token count for distillation: "
                    f"mask={fg_mask.numel()}, tokens={student_image_embeds.shape[0]}"
                )
            if not bool(fg_mask.any().item()):
                return self._zero_loss_with_trainable_graph(student_image_embeds)
            student_image_embeds = student_image_embeds[fg_mask]
            teacher_image_embeds = teacher_image_embeds.to(student_image_embeds.device)[fg_mask]
        else:
            teacher_image_embeds = teacher_image_embeds.to(student_image_embeds.device)

        loss = F.mse_loss(student_image_embeds.float(), teacher_image_embeds.float())
        return loss * self.vlmcache_visual_distill_weight

    def _zero_loss_with_trainable_graph(self, reference: torch.Tensor) -> torch.Tensor:
        """Return zero loss while keeping a graph to trainable adapters.

        LLaVA 图片中可能没有 YOLO 前景。foreground-only visual distill 此时应跳过
        该样本，但当主干全部冻结、只训练 adapter 时，纯 0 loss 没有 grad_fn，会让
        DeepSpeed backward 失败。这里给每个 trainable 参数挂一条 zero-valued 边。
        """
        zero = reference.sum() * 0.0
        for param in self.parameters():
            if not param.requires_grad:
                continue
            zero = zero + param.reshape(-1)[:1].sum().to(device=reference.device, dtype=reference.dtype) * 0.0
        return zero

    def _compute_vlmcache_logits_distill_loss(
        self,
        *,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """KL-align answer-token logits to native Qwen2.5-VL.

        只在 labels 有效的位置做蒸馏，和 CE 的 shift 位置一致。这样直接约束
        yes/no 输出分布，同时避免对整段图像 token 的完整 vocab logits 做 KL。
        """
        shift_labels = labels[..., 1:].contiguous()
        valid_mask = shift_labels != -100
        if not bool(valid_mask.any().item()):
            return student_logits.sum() * 0.0

        student_selected = student_logits[..., :-1, :].contiguous()[valid_mask]
        teacher_selected = teacher_logits[..., :-1, :].contiguous().to(student_logits.device)[valid_mask]
        temperature = self.vlmcache_logits_distill_temperature

        student_log_probs = F.log_softmax(student_selected.float() / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_selected.float() / temperature, dim=-1)
        loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
        return loss * (temperature * temperature) * self.vlmcache_logits_distill_weight

    def _select_vlmcache_hidden_layer(
        self,
        hidden_states: Tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        layer = self.vlmcache_hidden_distill_layer
        if layer < 0:
            layer = len(hidden_states) + layer
        if layer < 0 or layer >= len(hidden_states):
            raise ValueError(
                "vlmcache_hidden_distill_layer out of range: "
                f"layer={self.vlmcache_hidden_distill_layer}, available=0..{len(hidden_states) - 1}"
            )
        return hidden_states[layer]

    def _align_teacher_hidden_to_vlmcache_order(
        self,
        *,
        teacher_hidden: torch.Tensor,
        input_ids: torch.LongTensor,
        final_is_foreground_mask: torch.Tensor,
    ) -> torch.Tensor:
        image_indices = (input_ids[0] == self.config.image_token_id).nonzero(as_tuple=True)[0]
        fg_mask = final_is_foreground_mask.to(device=teacher_hidden.device, dtype=torch.bool)
        if image_indices.numel() != fg_mask.numel():
            raise ValueError(
                "Image token count must match foreground mask for hidden distillation: "
                f"tokens={image_indices.numel()}, mask={fg_mask.numel()}"
            )

        aligned = teacher_hidden.clone()
        teacher_image_hidden = teacher_hidden.index_select(1, image_indices.to(teacher_hidden.device))
        teacher_image_hidden = torch.cat(
            [teacher_image_hidden[:, ~fg_mask, :], teacher_image_hidden[:, fg_mask, :]],
            dim=1,
        )
        aligned[:, image_indices.to(teacher_hidden.device), :] = teacher_image_hidden
        return aligned

    def _compute_vlmcache_hidden_distill_loss(
        self,
        *,
        student_hidden_states: Tuple[torch.Tensor, ...],
        teacher_hidden_states: Tuple[torch.Tensor, ...],
        input_ids: torch.LongTensor,
        labels: Optional[torch.LongTensor],
        final_is_foreground_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Align native/vlmcache LLM hidden states at a selected layer.

        visual-token 蒸馏证明 halo=2 的前景 ViT 输出已基本对齐；这里改为约束
        LLM 已消费 bg-first/fg-after 序列后的 hidden state，提供比最终 logits 更密集的信号。
        """
        student_hidden = self._select_vlmcache_hidden_layer(student_hidden_states)
        teacher_hidden = self._select_vlmcache_hidden_layer(teacher_hidden_states).to(student_hidden.device)
        teacher_hidden = self._align_teacher_hidden_to_vlmcache_order(
            teacher_hidden=teacher_hidden,
            input_ids=input_ids,
            final_is_foreground_mask=final_is_foreground_mask,
        )

        scope = self.vlmcache_hidden_distill_token_scope
        if scope in {"foreground_image", "image"}:
            image_indices = (input_ids[0] == self.config.image_token_id).nonzero(as_tuple=True)[0]
            if image_indices.numel() == 0:
                return student_hidden.sum() * 0.0
            selected_indices = image_indices.to(student_hidden.device)
            student_selected = student_hidden.index_select(1, selected_indices)
            teacher_selected = teacher_hidden.index_select(1, selected_indices)
            if scope == "foreground_image":
                fg_mask = final_is_foreground_mask.to(device=student_hidden.device, dtype=torch.bool)
                if not bool(fg_mask.any().item()):
                    return student_hidden.sum() * 0.0
                # Student image span is bg-first after reorder, so foreground occupies the tail.
                num_bg = int((~fg_mask).sum().item())
                student_selected = student_selected[:, num_bg:, :]
                teacher_selected = teacher_selected[:, num_bg:, :]
        elif scope == "answer":
            if labels is None:
                return student_hidden.sum() * 0.0
            answer_mask = labels.to(student_hidden.device) != -100
            if not bool(answer_mask.any().item()):
                return student_hidden.sum() * 0.0
            student_selected = student_hidden[answer_mask]
            teacher_selected = teacher_hidden[answer_mask]
        elif scope == "all":
            student_selected = student_hidden
            teacher_selected = teacher_hidden
        else:
            raise ValueError(f"Unsupported hidden distillation token scope: {scope}")

        loss = F.mse_loss(student_selected.float(), teacher_selected.float())
        return loss * self.vlmcache_hidden_distill_weight

    def _native_teacher_forward_for_logits(
        self,
        *,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        pixel_values: Optional[torch.Tensor],
        pixel_values_videos: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor],
        video_grid_thw: Optional[torch.LongTensor],
        second_per_grid_ts: Optional[torch.Tensor],
    ) -> torch.Tensor:
        with torch.no_grad():
            teacher_outputs = super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=None,
                labels=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                rope_deltas=None,
                cache_position=None,
                second_per_grid_ts=second_per_grid_ts,
            )
        return teacher_outputs.logits

    def _native_teacher_forward_for_hidden(
        self,
        *,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor],
        pixel_values: Optional[torch.Tensor],
        pixel_values_videos: Optional[torch.FloatTensor],
        image_grid_thw: Optional[torch.LongTensor],
        video_grid_thw: Optional[torch.LongTensor],
        second_per_grid_ts: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, ...]:
        with torch.no_grad():
            teacher_outputs = super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=None,
                labels=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                rope_deltas=None,
                cache_position=None,
                second_per_grid_ts=second_per_grid_ts,
            )
        return teacher_outputs.hidden_states

    def _vlmcache_exchange_state_dict_for_save(self) -> dict:
        module = self.vlmcache_exchange
        has_zero_params = any(hasattr(param, "ds_id") for param in module.parameters())
        if not has_zero_params:
            return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}

        try:
            import deepspeed
        except ImportError as exc:
            raise RuntimeError("Saving ZeRO-partitioned VLMCache exchange weights requires deepspeed.") from exc

        rank0 = self._is_distributed_rank0()
        state_dict = {}

        for name, param in module.named_parameters():
            # ZeRO-3 keeps large parameters partitioned. Gather before cloning, otherwise
            # adapter checkpoints may contain empty tensors for attention matrices.
            with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                if rank0:
                    state_dict[name] = param.detach().cpu().clone()

        if rank0:
            for name, buffer in module.named_buffers():
                state_dict[name] = buffer.detach().cpu().clone()

        return state_dict

    def save_vlmcache_exchange(self, checkpoint_path: str | None) -> None:
        if self.vlmcache_exchange is None:
            raise ValueError("Cannot save VLMCache exchange because it is not initialized.")
        state_dict = self._vlmcache_exchange_state_dict_for_save()
        if checkpoint_path is None:
            return
        path = Path(checkpoint_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": state_dict,
                "config": {
                    "hidden_size": self.config.hidden_size,
                    "cache_mode": self.cache_mode,
                    "vlmcache_halo_radius": self.vlmcache_halo_radius,
                    "vlmcache_ablation_mode": self.vlmcache_ablation_mode,
                },
            },
            path,
        )

    def load_vlmcache_exchange(self, checkpoint_path: str) -> None:
        if self.vlmcache_exchange is None:
            raise ValueError("Cannot load VLMCache exchange because it is not initialized.")
        path = Path(checkpoint_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"VLMCache exchange checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu")
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        incompatible = self.vlmcache_exchange.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Invalid VLMCache exchange checkpoint: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        print(f"Loaded VLMCache exchange checkpoint from {path}")

    def _resolve_vlmcache_exchange_init_layer(self):
        source = self.vlmcache_exchange_init_source
        if source in {"", "none", "random"}:
            return None, source
        if not hasattr(self.model, "layers"):
            raise ValueError("LLM-initialized VLMCache exchange requires model.model.layers.")

        layers = self.model.layers
        if source == "llm_first":
            layer_idx = 0
        elif source == "llm_last":
            layer_idx = len(layers) - 1
        elif source.startswith("llm_layer:"):
            layer_idx = int(source.split(":", 1)[1])
            if layer_idx < 0:
                layer_idx += len(layers)
        else:
            raise ValueError(
                "vlmcache_exchange_init_source must be random, none, llm_first, llm_last, "
                "or llm_layer:<index>."
            )
        if layer_idx < 0 or layer_idx >= len(layers):
            raise ValueError(f"Invalid LLM layer index {layer_idx}; valid range is 0-{len(layers) - 1}.")
        return layers[layer_idx], f"llm_layer:{layer_idx}"

    @staticmethod
    def _repeat_gqa_projection_to_mha(weight: torch.Tensor, num_heads: int, head_dim: int, target_rows: int) -> torch.Tensor:
        if weight.shape[0] == target_rows:
            return weight
        kv_heads = weight.shape[0] // head_dim
        if kv_heads <= 0 or kv_heads * head_dim != weight.shape[0]:
            raise ValueError(f"Cannot infer KV heads from projection shape {tuple(weight.shape)} and head_dim={head_dim}.")
        if num_heads % kv_heads != 0:
            raise ValueError(f"Cannot repeat {kv_heads} KV heads to {num_heads} attention heads.")
        return (
            weight.reshape(kv_heads, head_dim, weight.shape[1])
            .repeat_interleave(num_heads // kv_heads, dim=0)
            .reshape(target_rows, weight.shape[1])
        )

    @staticmethod
    def _repeat_gqa_bias_to_mha(bias: torch.Tensor, num_heads: int, head_dim: int, target_rows: int) -> torch.Tensor:
        if bias.shape[0] == target_rows:
            return bias
        kv_heads = bias.shape[0] // head_dim
        if kv_heads <= 0 or kv_heads * head_dim != bias.shape[0]:
            raise ValueError(f"Cannot infer KV heads from bias shape {tuple(bias.shape)} and head_dim={head_dim}.")
        if num_heads % kv_heads != 0:
            raise ValueError(f"Cannot repeat {kv_heads} KV heads to {num_heads} attention heads.")
        return bias.reshape(kv_heads, head_dim).repeat_interleave(num_heads // kv_heads, dim=0).reshape(target_rows)

    def initialize_vlmcache_exchange_from_llm(self) -> None:
        if self.vlmcache_exchange is None:
            return
        layer, resolved_source = self._resolve_vlmcache_exchange_init_layer()
        if layer is None:
            return

        attn = getattr(layer, "self_attn", None)
        if attn is None:
            raise ValueError(f"{resolved_source} does not have self_attn.")

        exchange_attn = self.vlmcache_exchange.cross_attn
        embed_dim = exchange_attn.embed_dim
        num_heads = int(getattr(attn, "num_heads", self.config.num_attention_heads))
        head_dim = int(getattr(attn, "head_dim", embed_dim // num_heads))
        if exchange_attn.num_heads != num_heads:
            print(
                "Warning: LLM-initialized VLMCache exchange uses "
                f"{exchange_attn.num_heads} heads, but source LLM attention has {num_heads} heads."
            )

        q_weight = self._clone_parameter_tensor_(attn.q_proj.weight)
        k_weight = self._repeat_gqa_projection_to_mha(
            self._clone_parameter_tensor_(attn.k_proj.weight),
            num_heads,
            head_dim,
            embed_dim,
        )
        v_weight = self._repeat_gqa_projection_to_mha(
            self._clone_parameter_tensor_(attn.v_proj.weight),
            num_heads,
            head_dim,
            embed_dim,
        )
        q_bias = self._clone_parameter_tensor_(attn.q_proj.bias)
        k_bias = self._repeat_gqa_bias_to_mha(
            self._clone_parameter_tensor_(attn.k_proj.bias),
            num_heads,
            head_dim,
            embed_dim,
        )
        v_bias = self._repeat_gqa_bias_to_mha(
            self._clone_parameter_tensor_(attn.v_proj.bias),
            num_heads,
            head_dim,
            embed_dim,
        )
        o_weight = self._clone_parameter_tensor_(attn.o_proj.weight)

        if tuple(q_weight.shape) != (embed_dim, embed_dim):
            raise ValueError(f"Unexpected q_proj shape for {resolved_source}: {tuple(q_weight.shape)}")
        if tuple(o_weight.shape) != (embed_dim, embed_dim):
            raise ValueError(
                f"Unexpected o_proj shape for {resolved_source}: "
                f"{tuple(o_weight.shape)} vs {(embed_dim, embed_dim)}"
            )

        with torch.no_grad():
            self._copy_parameter_tensor_(exchange_attn.in_proj_weight, torch.cat([q_weight, k_weight, v_weight], dim=0))
            self._copy_parameter_tensor_(exchange_attn.in_proj_bias, torch.cat([q_bias, k_bias, v_bias], dim=0))
            self._copy_parameter_tensor_(exchange_attn.out_proj.weight, o_weight)
            self._write_parameter_value_(exchange_attn.out_proj.bias, 0.0)
        print(f"Initialized VLMCache exchange attention from {resolved_source}")

    def reset_vlmcache_exchange_parameters(self) -> None:
        if self.vlmcache_exchange is None:
            return
        with torch.no_grad():
            self._write_parameter_value_(self.vlmcache_exchange.gate, self.vlmcache_exchange_gate_init)
            if self.vlmcache_exchange_zero_init_output:
                self._write_parameter_value_(self.vlmcache_exchange.cross_attn.out_proj.weight, 0.0)
                self._write_parameter_value_(self.vlmcache_exchange.cross_attn.out_proj.bias, 0.0)
        if self.vlmcache_exchange_zero_init_output:
            print("Reset VLMCache exchange out_proj to zero after pretrained load")

    def prepare_vlmcache_exchange_after_pretrained_load(self) -> None:
        """Re-apply exchange init/load after HF from_pretrained handles missing keys."""
        if hasattr(self.visual, "initialize_vlmcache_visual_refine_after_pretrained_load"):
            self.visual.initialize_vlmcache_visual_refine_after_pretrained_load()
        if hasattr(self.visual, "initialize_vlmcache_visual_exchange_after_pretrained_load"):
            self.visual.initialize_vlmcache_visual_exchange_after_pretrained_load()
        if self.vlmcache_exchange is None:
            return
        if self.vlmcache_exchange_checkpoint_path:
            self.load_vlmcache_exchange(self.vlmcache_exchange_checkpoint_path)
        else:
            self.initialize_vlmcache_exchange_from_llm()
            self.reset_vlmcache_exchange_parameters()
    
    def print_and_reset_stats(self):
        """打印并重置 VLMCache 统计信息。"""
        self.stats = print_and_reset_vlmcache_stats(
            self.stats,
            getattr(self, "similarity_threshold", None),
        )
            
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        # 接收外部传入的标志和mask
        use_image_segmentation: bool = True,
        is_foreground_mask: Optional[torch.Tensor] = None, # 直接接收已经处理好的 mask
        raw_image_tensor: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2_5_VLCausalLMOutputWithPast]:

        # flexible_route 未命中时需要原始 attention_mask 回退 native。
        original_attention_mask = attention_mask
        native_teacher_position_ids = position_ids
        native_teacher_pixel_values = pixel_values
        native_teacher_pixel_values_videos = pixel_values_videos

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        flexible_route_payload = None
        precomputed_cache_lookup = None
        vlmcache_visual_distill_loss = None
        vlmcache_logits_distill_loss = None
        vlmcache_hidden_distill_loss = None
        vlmcache_hidden_final_is_foreground_mask = None

        def _image_token_lengths():
            return image_token_lengths(input_ids, self.config.image_token_id)

        def _record_no_cache_stats():
            _, system_len, img_len, query_len = _image_token_lengths()
            record_vlmcache_lengths(self.stats, "no_cache", system_len, img_len, query_len)

        def _record_with_cache_stats(recomputed_img_len: int):
            _, system_len, _, query_len = _image_token_lengths()
            record_vlmcache_lengths(self.stats, "with_cache", system_len, recomputed_img_len, query_len)

        if inputs_embeds is None:
            inputs_embeds = self.model.embed_tokens(input_ids)
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.dtype)

                read_only_ablation = (
                    use_image_segmentation
                    and self.cache_mode == CACHE_MODE_READ_ONLY
                    and self.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT
                    and is_foreground_mask is not None
                )

                if read_only_ablation:
                    layout = self.visual.build_vlmcache_layout(
                        image_grid_thw,
                        is_foreground_mask,
                        pixel_values.device,
                    )
                    final_is_foreground_mask = layout["final_is_foreground_mask"]
                    num_bg_logical = layout["num_bg_logical"]

                    if self.vlmcache_ablation_mode in {
                        VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
                        VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
                        VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
                    }:
                        # 消融：视觉塔保持官方 native 编码，仅保留 mask 布局用于后续是否重排。
                        image_embeds = self.visual(
                            pixel_values=pixel_values,
                            grid_thw=image_grid_thw,
                        )
                    elif self.vlmcache_ablation_mode == VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER:
                        # 消融：保留分离式 ViT 编码，但后面不做 bg-first/fg-after LLM 重排。
                        image_embeds, final_is_foreground_mask, num_bg_logical = self.visual(
                            pixel_values=pixel_values,
                            grid_thw=image_grid_thw,
                            is_foreground_mask=is_foreground_mask,
                        )
                    else:
                        raise ValueError(f"Unsupported VLMCache ablation mode: {self.vlmcache_ablation_mode}")

                    n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                    n_image_features = image_embeds.shape[0]
                    if n_image_tokens != n_image_features:
                        raise ValueError(
                            f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                        )

                    mask = input_ids == self.config.image_token_id
                    mask_unsqueezed = mask.unsqueeze(-1)
                    mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                    image_mask = mask_expanded.to(inputs_embeds.device)

                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

                elif (
                    use_image_segmentation
                    and cache_mode_reads_cache(self.cache_mode)
                    and self.use_lightweight_query_key
                    and is_foreground_mask is not None
                ):
                    layout = self.visual.build_vlmcache_layout(image_grid_thw, is_foreground_mask, pixel_values.device)
                    final_is_foreground_mask = layout["final_is_foreground_mask"]
                    num_bg_logical = layout["num_bg_logical"]

                    query_key = self.query_key_extractor(
                        raw_image_tensor,
                        final_is_foreground_mask,
                        image_grid_thw,
                    )
                    cached_bg_tokens, cached_bg_pos_ids = self.controller.faiss_cache.search_feature(
                        query_key,
                        self.similarity_threshold,
                    )
                    self.stats['cache_searches'] += 1
                    precomputed_cache_lookup = {
                        "query_key": query_key,
                        "cached_bg_tokens": cached_bg_tokens,
                        "cached_bg_pos_ids": cached_bg_pos_ids,
                    }

                    if cached_bg_tokens is None:
                        if self.is_flexible_route:
                            print("[Flexible Route] Cache miss detected - falling back to native Qwen2.5-VL forward before split ViT")
                            _record_no_cache_stats()
                            _, _, native_img_len, _ = _image_token_lengths()
                            _record_with_cache_stats(native_img_len)
                            return super().forward(
                                input_ids=input_ids,
                                attention_mask=original_attention_mask,
                                position_ids=None,
                                past_key_values=past_key_values,
                                inputs_embeds=None,
                                labels=labels,
                                use_cache=use_cache,
                                output_attentions=output_attentions,
                                output_hidden_states=output_hidden_states,
                                return_dict=return_dict,
                                pixel_values=pixel_values,
                                pixel_values_videos=pixel_values_videos,
                                image_grid_thw=image_grid_thw,
                                video_grid_thw=video_grid_thw,
                                rope_deltas=rope_deltas,
                                cache_position=cache_position,
                                second_per_grid_ts=second_per_grid_ts,
                            )
                        print("[VLMCache] Cache miss detected - running full split ViT")
                        image_embeds, final_is_foreground_mask, num_bg_logical = self.visual(
                            pixel_values=pixel_values,
                            grid_thw=image_grid_thw,
                            is_foreground_mask=is_foreground_mask,
                        )
                        n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                        n_image_features = image_embeds.shape[0]
                        if n_image_tokens != n_image_features:
                            raise ValueError(
                                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                            )
                        mask = input_ids == self.config.image_token_id
                        mask_unsqueezed = mask.unsqueeze(-1)
                        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                        image_mask = mask_expanded.to(inputs_embeds.device)
                        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
                        # 未命中时继续走后面的普通 read_load 拼接逻辑，但不重复查询 cache。
                        continue_image_processing = False
                    else:
                        continue_image_processing = True

                    if continue_image_processing:
                        self.stats['cache_hits'] += 1
                        print("[VLMCache] Cache hit detected - running foreground-only ViT")
                        foreground_embeds, final_is_foreground_mask, num_bg_logical = self.visual(
                            pixel_values=pixel_values,
                            grid_thw=image_grid_thw,
                            is_foreground_mask=is_foreground_mask,
                            foreground_only=True,
                        )
                        flexible_route_payload = {
                            "foreground_embeds": foreground_embeds,
                            "cached_bg_tokens": cached_bg_tokens,
                            "cached_bg_pos_ids": cached_bg_pos_ids,
                            "final_is_foreground_mask": final_is_foreground_mask,
                            "num_bg_logical": num_bg_logical,
                        }
                else:
                    image_embeds, final_is_foreground_mask, num_bg_logical = self.visual(
                        pixel_values=pixel_values,
                        grid_thw=image_grid_thw, # 图像的grid_thw
                        is_foreground_mask=is_foreground_mask # 传递给视觉模型
                    )
                    image_embeds = self._maybe_apply_vlmcache_exchange(
                        image_embeds,
                        final_is_foreground_mask,
                        use_image_segmentation,
                    )
                    vlmcache_hidden_final_is_foreground_mask = final_is_foreground_mask
                    if (
                        self.training
                        and self.vlmcache_visual_distill_enabled
                        and self.cache_mode == CACHE_MODE_READ_ONLY
                        and use_image_segmentation
                    ):
                        vlmcache_visual_distill_loss = self._compute_vlmcache_visual_distill_loss(
                            student_image_embeds=image_embeds,
                            pixel_values=pixel_values,
                            image_grid_thw=image_grid_thw,
                            final_is_foreground_mask=final_is_foreground_mask,
                        )

                    # image_embeds_float32 = image_embeds.float()
                    # print("image_embeds_float32 Hash:", hash(image_embeds_float32.cpu().numpy().tobytes()))

                    n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                    n_image_features = image_embeds.shape[0]
                    if n_image_tokens != n_image_features:
                        raise ValueError(
                            f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                        )

                    mask = input_ids == self.config.image_token_id
                    mask_unsqueezed = mask.unsqueeze(-1)
                    mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                    image_mask = mask_expanded.to(inputs_embeds.device)

                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if (
                self.training
                and self.vlmcache_visual_distill_only
                and vlmcache_visual_distill_loss is not None
            ):
                if not return_dict:
                    return (vlmcache_visual_distill_loss,)
                return Qwen2_5_VLCausalLMOutputWithPast(
                    loss=vlmcache_visual_distill_loss,
                    logits=None,
                    past_key_values=None,
                    hidden_states=None,
                    attentions=None,
                    rope_deltas=self.rope_deltas,
                )

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )

                mask = input_ids == self.config.video_token_id
                mask_unsqueezed = mask.unsqueeze(-1)
                mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
                video_mask = mask_expanded.to(inputs_embeds.device)

                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # if we get 4D attention mask we cannot calculate rope deltas anymore. TODO @raushan fixme
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    second_per_grid_ts,
                    attention_mask,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        # print("Position IDs - 1 - Hash:", hash(position_ids.cpu().numpy().tobytes()))

        if flexible_route_payload is not None:
            inputs_embeds, position_ids, attention_mask, recomputed_img_len = assemble_flexible_route_sequence(
                input_ids=input_ids,
                image_token_id=self.config.image_token_id,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                final_is_foreground_mask=flexible_route_payload["final_is_foreground_mask"],
                cached_bg_tokens=flexible_route_payload["cached_bg_tokens"],
                cached_bg_pos_ids=flexible_route_payload["cached_bg_pos_ids"],
                foreground_embeds=flexible_route_payload["foreground_embeds"],
            )

            _record_no_cache_stats()
            _record_with_cache_stats(recomputed_img_len)

            # 后续普通 VLMCache 分支不再处理本轮图像；LLM 输入已经构造完成。
            pixel_values = None

        # VLMCache 将图像 token 重排为背景在前、前景在后，同时保持原始 position_ids。
        preserve_original_image_order = (
            self.cache_mode == CACHE_MODE_READ_ONLY
            and self.vlmcache_ablation_mode
            in {
                VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
                VLMCACHE_ABLATION_SPLIT_VIT_ORIGINAL_ORDER,
            }
        )
        if use_image_segmentation and pixel_values is not None and not preserve_original_image_order:
            inputs_embeds, position_ids, attention_mask = reorder_vlmcache_image_tokens(
                input_ids=input_ids,
                image_token_id=self.config.image_token_id,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                final_is_foreground_mask=final_is_foreground_mask,
                preserve_original_causal_mask=(
                    self.vlmcache_ablation_mode == VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL
                ),
            )

        # 每个新生成任务开始时记录原始输入长度，便于比较 native / VLMCache。
        if pixel_values is not None:
            _record_no_cache_stats()

        # 缓存替换逻辑。
        if use_image_segmentation and pixel_values is not None and cache_mode_reads_cache(self.cache_mode):
            # --- 步骤 1: 缓存搜索与决策 ---
            # a. 从已重排后的完整序列中提取新图片的前景和背景
            # image_embeds 本身仍是原始逻辑顺序；bg-first 顺序体现在 inputs_embeds 的图像槽位中。
            image_indices_for_cache = (input_ids[0] == self.config.image_token_id).nonzero(as_tuple=True)[0]
            new_bg_tokens = inputs_embeds[0, image_indices_for_cache[:num_bg_logical], :]
            new_fg_tokens = inputs_embeds[0, image_indices_for_cache[num_bg_logical:], :]

            # b. 搜索缓存
            if precomputed_cache_lookup is not None:
                query_key = precomputed_cache_lookup["query_key"]
                cached_bg_tokens = precomputed_cache_lookup["cached_bg_tokens"]
                cached_bg_pos_ids = precomputed_cache_lookup["cached_bg_pos_ids"]
            else:
                query_key = build_vlmcache_query_key(
                    use_lightweight_query_key=self.use_lightweight_query_key,
                    query_key_extractor=self.query_key_extractor,
                    raw_image_tensor=raw_image_tensor,
                    final_is_foreground_mask=final_is_foreground_mask,
                    image_grid_thw=image_grid_thw,
                    bg_tokens=new_bg_tokens,
                    phase="read-load",
                )

            if precomputed_cache_lookup is None:
                cached_bg_tokens, cached_bg_pos_ids = self.controller.faiss_cache.search_feature(query_key, self.similarity_threshold)
                # 记录缓存搜索统计
                self.stats['cache_searches'] += 1

            cache_hit = False
            if cached_bg_tokens is not None:
                cache_hit = True
                self.stats['cache_hits'] += 1

            # flexible_route: 缓存未命中时回退到原生 forward。
            if not cache_hit and self.is_flexible_route:
                print(f"[Flexible Route] Cache miss detected - Falling back to native Qwen2.5-VL forward")

                # flexible_route 未命中时也记录 with_cache 统计。
                # 因为虽然走原生流程，但仍然是"开启缓存模式"下的未命中情况
                # 需要统计：平均需要重新计算的图像 token 数（全部）
                _, system_len, img_len, query_len = _image_token_lengths()

                record_vlmcache_lengths(self.stats, "with_cache", system_len, img_len, query_len)

                # 直接调用父类原生 forward，不传自定义参数
                return super().forward(
                    input_ids=input_ids,
                    attention_mask=original_attention_mask,  # 使用保存的原始 attention_mask
                    position_ids=None,  # 让父类重新计算
                    past_key_values=past_key_values,
                    inputs_embeds=None,  # 让父类重新计算
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    rope_deltas=rope_deltas,
                    cache_position=cache_position,
                    second_per_grid_ts=second_per_grid_ts,
                )
            # 在缓存决策后统计 VLMCache 模式下的重算长度。
            if cache_hit:
                # 缓存命中，只需要计算前景token
                recomp_img_len = new_fg_tokens.shape[0]
            else:
                # 缓存未命中，需要计算所有图像token
                recomp_img_len = new_bg_tokens.shape[0] + new_fg_tokens.shape[0]

            _, system_len, _, query_len = _image_token_lengths()
            
            record_vlmcache_lengths(self.stats, "with_cache", system_len, recomp_img_len, query_len)

            inputs_embeds, position_ids, attention_mask = assemble_vlmcache_sequence(
                input_ids=input_ids,
                image_token_id=self.config.image_token_id,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                num_bg_logical=num_bg_logical,
                cache_hit=cache_hit,
                cached_bg_tokens=cached_bg_tokens,
                cached_bg_pos_ids=cached_bg_pos_ids,
            )



            # 4. 写入缓存逻辑 (暂不实现)
            if self.cache_mode == CACHE_MODE_READ_LOAD_WRITE and not cache_hit:
                pass


        # 如果是 write-only 模式，只写入不读取
        elif use_image_segmentation and pixel_values is not None and self.cache_mode == CACHE_MODE_WRITE_ONLY:
            image_indices = (input_ids[0] == self.config.image_token_id).nonzero(as_tuple=True)[0]
            new_bg_tokens = inputs_embeds[0, image_indices[:num_bg_logical], :]

            query_key = build_vlmcache_query_key(
                use_lightweight_query_key=self.use_lightweight_query_key,
                query_key_extractor=self.query_key_extractor,
                raw_image_tensor=raw_image_tensor,
                final_is_foreground_mask=final_is_foreground_mask,
                image_grid_thw=image_grid_thw,
                bg_tokens=new_bg_tokens,
                phase="write-only",
            )

            bg_indices_in_seq = image_indices[:num_bg_logical]
            new_bg_pos_ids = position_ids[..., bg_indices_in_seq]

            self.controller.faiss_cache.add_feature(query_key, new_bg_tokens, new_bg_pos_ids)
        # VLMCache path ends here; below is the standard language model forward result.

        model_output_hidden_states = (
            output_hidden_states
            or (
                self.training
                and self.vlmcache_hidden_distill_enabled
                and self.cache_mode == CACHE_MODE_READ_ONLY
                and use_image_segmentation
            )
        )

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=model_output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None and not self.vlmcache_logits_distill_only and not self.vlmcache_hidden_distill_only:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
        if (
            self.training
            and self.vlmcache_logits_distill_enabled
            and self.cache_mode == CACHE_MODE_READ_ONLY
            and use_image_segmentation
            and labels is not None
            and native_teacher_pixel_values is not None
        ):
            teacher_logits = self._native_teacher_forward_for_logits(
                input_ids=input_ids,
                attention_mask=original_attention_mask,
                position_ids=native_teacher_position_ids,
                pixel_values=native_teacher_pixel_values,
                pixel_values_videos=native_teacher_pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
            )
            vlmcache_logits_distill_loss = self._compute_vlmcache_logits_distill_loss(
                student_logits=logits,
                teacher_logits=teacher_logits,
                labels=labels,
            )
            loss = vlmcache_logits_distill_loss if loss is None else loss + vlmcache_logits_distill_loss
        if (
            self.training
            and self.vlmcache_hidden_distill_enabled
            and self.cache_mode == CACHE_MODE_READ_ONLY
            and use_image_segmentation
            and native_teacher_pixel_values is not None
            and outputs.hidden_states is not None
            and vlmcache_hidden_final_is_foreground_mask is not None
        ):
            teacher_hidden_states = self._native_teacher_forward_for_hidden(
                input_ids=input_ids,
                attention_mask=original_attention_mask,
                position_ids=native_teacher_position_ids,
                pixel_values=native_teacher_pixel_values,
                pixel_values_videos=native_teacher_pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
            )
            vlmcache_hidden_distill_loss = self._compute_vlmcache_hidden_distill_loss(
                student_hidden_states=outputs.hidden_states,
                teacher_hidden_states=teacher_hidden_states,
                input_ids=input_ids,
                labels=labels,
                final_is_foreground_mask=vlmcache_hidden_final_is_foreground_mask,
            )
            loss = vlmcache_hidden_distill_loss if loss is None else loss + vlmcache_hidden_distill_loss
        if vlmcache_visual_distill_loss is not None:
            loss = vlmcache_visual_distill_loss if loss is None else loss + vlmcache_visual_distill_loss

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
