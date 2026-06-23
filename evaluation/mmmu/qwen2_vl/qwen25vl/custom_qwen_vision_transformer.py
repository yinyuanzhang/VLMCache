import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
    Qwen2_5_VLVisionBlock,
    Qwen2_5_VLVisionConfig,
)

from typing import Optional, List, Union, Tuple

import torch.nn.functional as F

from .vlmcache_exchange import VLMCacheVisionForegroundBackgroundExchange

# 导入 Qwen2.5-VL 相关的 VisionBlock, VisionRotaryEmbedding, PatchEmbed 等组件
# 确保你能访问到 Qwen2.5-VL 库中用于计算ROPE和处理Patch Embedding的内部工具函数或类

class CustomQwen2_5_VisionTransformerPretrainedModel(Qwen2_5_VisionTransformerPretrainedModel):
    def __init__(self, config: Qwen2_5_VLVisionConfig, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        # 保持原始 __init__ 逻辑，确保所有子模块都已初始化
        self.mask_windows_granularity_size = 4
        self.vlmcache_halo_radius = 0
        self.vlmcache_visual_refine_enabled = False
        self.vlmcache_visual_refine_init_source = "last_block"
        self.vlmcache_visual_refine_block = None
        self.vlmcache_visual_refine_gate = None
        self.vlmcache_visual_exchange_enabled = False
        self.vlmcache_visual_exchange_layer_spec = "fullatt"
        self.vlmcache_visual_exchange_init_source = "vit_same"
        self.vlmcache_visual_exchange_layers: set[int] = set()
        self.vlmcache_visual_exchange_modules = torch.nn.ModuleDict()

    def set_mask_windows_granularity_size(self, size: int) -> None:
        size = int(size)
        if size <= 0:
            raise ValueError("mask_windows_granularity_size must be > 0")
        self.mask_windows_granularity_size = size

    def enable_vlmcache_visual_refine(
        self,
        *,
        gate_init: float = 0.1,
        init_source: str = "last_block",
    ) -> None:
        """启用 ViT 后的一层全局 refine：只采纳前景输出，背景 token 保持不变。"""
        self.vlmcache_visual_refine_enabled = True
        self.vlmcache_visual_refine_init_source = (init_source or "last_block").strip().lower()
        if self.vlmcache_visual_refine_block is None:
            self.vlmcache_visual_refine_block = Qwen2_5_VLVisionBlock(
                self.config,
                self.config._attn_implementation,
            )
        if self.vlmcache_visual_refine_gate is None:
            self.vlmcache_visual_refine_gate = torch.nn.Parameter(torch.tensor(float(gate_init)))
        else:
            with torch.no_grad():
                self.vlmcache_visual_refine_gate.fill_(float(gate_init))

    def initialize_vlmcache_visual_refine_after_pretrained_load(self) -> None:
        if not self.vlmcache_visual_refine_enabled or self.vlmcache_visual_refine_block is None:
            return
        source = self.vlmcache_visual_refine_init_source
        if source in {"last", "last_block", "vit_last"}:
            self._copy_vlmcache_visual_refine_from_block(self.blocks[-1])
            print("Initialized VLMCache visual refine block from ViT last block")
        elif source in {"random", "none"}:
            print("Using randomly initialized VLMCache visual refine block")
        else:
            raise ValueError("vlmcache_visual_refine_init_source must be last_block or random.")

    @staticmethod
    def _is_distributed_rank0() -> bool:
        return (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )

    def _copy_vlmcache_visual_refine_from_block(self, source_block: torch.nn.Module) -> None:
        target_block = self.vlmcache_visual_refine_block
        if target_block is None:
            return

        source_params = dict(source_block.named_parameters())
        for name, target_param in target_block.named_parameters():
            source_param = source_params[name]
            if tuple(source_param.shape) != tuple(target_param.shape):
                raise ValueError(
                    f"Visual refine init shape mismatch for {name}: "
                    f"source={tuple(source_param.shape)}, target={tuple(target_param.shape)}"
                )
            if not hasattr(target_param, "ds_id") and not hasattr(source_param, "ds_id"):
                with torch.no_grad():
                    target_param.copy_(source_param.to(device=target_param.device, dtype=target_param.dtype))
                continue

            try:
                import deepspeed
            except ImportError as exc:
                raise RuntimeError("Initializing ZeRO-partitioned visual refine requires deepspeed.") from exc

            with deepspeed.zero.GatheredParameters([source_param, target_param], modifier_rank=0):
                if self._is_distributed_rank0():
                    with torch.no_grad():
                        target_param.copy_(source_param.to(device=target_param.device, dtype=target_param.dtype))

        source_buffers = dict(source_block.named_buffers())
        for name, target_buffer in target_block.named_buffers():
            source_buffer = source_buffers[name]
            target_buffer.copy_(source_buffer.to(device=target_buffer.device, dtype=target_buffer.dtype))

    def _parse_vlmcache_visual_exchange_layers(self, layer_spec: str) -> list[int]:
        spec = (layer_spec or "fullatt").strip().lower()
        depth = len(self.blocks)
        if spec in {"fullatt", "full_attention", "global"}:
            selected = list(self.fullatt_block_indexes)
        elif spec == "all":
            selected = list(range(depth))
        elif spec in {"last", "final"}:
            selected = [depth - 1]
        elif spec.startswith(("last:", "top:")):
            count = int(spec.split(":", 1)[1])
            selected = list(range(max(0, depth - count), depth))
        else:
            selected = []
            for part in spec.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    start_s, end_s = part.split("-", 1)
                    selected.extend(range(int(start_s), int(end_s) + 1))
                else:
                    selected.append(int(part))

        normalized = []
        for idx in selected:
            if idx < 0:
                idx += depth
            if idx < 0 or idx >= depth:
                raise ValueError(f"Invalid visual exchange layer index {idx}; valid range is 0-{depth - 1}.")
            normalized.append(idx)
        return sorted(set(normalized))

    def enable_vlmcache_visual_exchange(
        self,
        *,
        layers: str = "fullatt",
        num_heads: int = 16,
        dropout: float = 0.0,
        gate_init: float = 0.0,
        max_bg_tokens: int = 0,
        zero_init_output: bool = False,
        init_source: str = "vit_same",
    ) -> None:
        """启用 ViT 内部 bg->fg 轻量交换，默认放在 full-attention block 之后。"""
        self.vlmcache_visual_exchange_enabled = True
        self.vlmcache_visual_exchange_layer_spec = layers or "fullatt"
        self.vlmcache_visual_exchange_init_source = (init_source or "vit_same").strip().lower()
        selected_layers = self._parse_vlmcache_visual_exchange_layers(self.vlmcache_visual_exchange_layer_spec)
        if not selected_layers:
            raise ValueError("vlmcache_visual_exchange_layers selects no layers.")
        self.vlmcache_visual_exchange_layers = set(selected_layers)

        hidden_size = int(self.config.hidden_size)
        for layer_idx in selected_layers:
            key = str(layer_idx)
            if key not in self.vlmcache_visual_exchange_modules:
                self.vlmcache_visual_exchange_modules[key] = VLMCacheVisionForegroundBackgroundExchange(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    gate_init=gate_init,
                    max_bg_tokens=max_bg_tokens,
                    zero_init_output=zero_init_output,
                )
            else:
                with torch.no_grad():
                    self.vlmcache_visual_exchange_modules[key].gate.fill_(float(gate_init))

    def initialize_vlmcache_visual_exchange_after_pretrained_load(self) -> None:
        if not self.vlmcache_visual_exchange_enabled:
            return
        source = self.vlmcache_visual_exchange_init_source
        if source in {"random", "none"}:
            print("Using randomly initialized VLMCache visual exchange module(s)")
            return

        for key, module in self.vlmcache_visual_exchange_modules.items():
            layer_idx = int(key)
            if source in {"vit_same", "same"}:
                source_idx = layer_idx
            elif source in {"vit_last", "last", "last_block"}:
                source_idx = len(self.blocks) - 1
            elif source.startswith("vit_layer:"):
                source_idx = int(source.split(":", 1)[1])
                if source_idx < 0:
                    source_idx += len(self.blocks)
            else:
                raise ValueError(
                    "vlmcache_visual_exchange_init_source must be vit_same, vit_last, "
                    "vit_layer:<index>, random, or none."
                )
            if source_idx < 0 or source_idx >= len(self.blocks):
                raise ValueError(
                    f"Invalid visual exchange init layer {source_idx}; valid range is 0-{len(self.blocks) - 1}."
                )
            module.initialize_from_vision_block(self.blocks[source_idx])
        print(
            "Initialized VLMCache visual exchange module(s) "
            f"layers={sorted(self.vlmcache_visual_exchange_layers)}, init_source={source}"
        )

    def _get_window_metadata(self, grid_thw: torch.Tensor, device: torch.device):
        window_index, cu_window_seqlens = self.get_window_index(grid_thw)
        window_index = window_index.to(device)
        cu_window_seqlens = torch.tensor(
            cu_window_seqlens,
            device=device,
            dtype=torch.int32,
        )
        cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)
        return window_index, cu_window_seqlens

    def _expand_logical_mask_by_granularity(
        self,
        logical_mask: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """按 logical patch 网格聚合 mask。

        任何 granularity x granularity 块内只要出现前景，整个块都作为前景。
        默认 granularity=4 对齐 Qwen2.5-VL 的 ViT window logical 大小，因此保持
        现有 read_only 的 window 级前景语义；granularity=1 则保留最细 logical mask。
        """
        granularity = int(getattr(self, "mask_windows_granularity_size", 4))
        if granularity <= 1:
            return logical_mask

        expanded = torch.zeros_like(logical_mask)
        offset = 0
        for grid_t, grid_h, grid_w in grid_thw:
            grid_t = int(grid_t.item())
            logical_h = int((grid_h // self.spatial_merge_size).item())
            logical_w = int((grid_w // self.spatial_merge_size).item())
            frame_tokens = logical_h * logical_w
            pad_h = (granularity - logical_h % granularity) % granularity
            pad_w = (granularity - logical_w % granularity) % granularity

            for _ in range(grid_t):
                frame_mask = logical_mask[offset : offset + frame_tokens].view(logical_h, logical_w)
                mask_padded = F.pad(frame_mask.float(), (0, pad_w, 0, pad_h), mode="constant", value=0)
                padded_h, padded_w = mask_padded.shape
                blocks = mask_padded.view(
                    padded_h // granularity,
                    granularity,
                    padded_w // granularity,
                    granularity,
                )
                block_votes = blocks.any(dim=3).any(dim=1).float()
                final_mask_padded = torch.repeat_interleave(
                    torch.repeat_interleave(block_votes, granularity, dim=1),
                    granularity,
                    dim=0,
                )
                expanded[offset : offset + frame_tokens] = final_mask_padded[:logical_h, :logical_w].bool().flatten()
                offset += frame_tokens

        if offset != logical_mask.numel():
            raise ValueError(
                "grid_thw does not match logical mask length: "
                f"grid_tokens={offset}, mask={logical_mask.numel()}"
            )
        return expanded

    def _counts_by_frame_from_logical_mask(
        self,
        logical_mask: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> list[int]:
        counts: list[int] = []
        offset = 0
        for grid_t, grid_h, grid_w in grid_thw:
            grid_t = int(grid_t.item())
            logical_h = int((grid_h // self.spatial_merge_size).item())
            logical_w = int((grid_w // self.spatial_merge_size).item())
            frame_tokens = logical_h * logical_w
            for _ in range(grid_t):
                logical_count = int(logical_mask[offset : offset + frame_tokens].sum().item())
                if logical_count > 0:
                    counts.append(logical_count * self.spatial_merge_unit)
                offset += frame_tokens

        if offset != logical_mask.numel():
            raise ValueError(
                "grid_thw does not match logical mask length when building global cu_seqlens: "
                f"grid_tokens={offset}, mask={logical_mask.numel()}"
            )
        return counts

    def _logical_selector_to_raw_indices(
        self,
        raw_start: int,
        logical_selector: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logical_positions = logical_selector.nonzero(as_tuple=True)[0]
        if logical_positions.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        offsets = torch.arange(self.spatial_merge_unit, device=device)
        raw_indices = raw_start + logical_positions[:, None] * self.spatial_merge_unit + offsets[None, :]
        return raw_indices.reshape(-1), logical_positions

    def _build_segmentation_layout(
        self,
        is_foreground_mask: torch.Tensor,
        window_index: torch.Tensor,
        cu_window_seqlens_all: torch.Tensor,
        grid_thw: Optional[torch.Tensor] = None,
    ):
        device = window_index.device
        is_foreground_mask = is_foreground_mask.to(device)
        is_foreground_mask_logical_patch_level = is_foreground_mask.reshape(
            -1, self.spatial_merge_unit
        ).any(dim=-1)

        if is_foreground_mask_logical_patch_level.numel() != window_index.numel():
            raise ValueError(
                "Foreground mask and vision token count do not match: "
                f"mask={is_foreground_mask_logical_patch_level.numel()}, tokens={window_index.numel()}"
            )
        if grid_thw is None:
            raise ValueError("grid_thw is required for Qwen2.5-VL VLMCache layout.")

        final_is_foreground_mask = self._expand_logical_mask_by_granularity(
            is_foreground_mask_logical_patch_level,
            grid_thw,
        )
        is_foreground_mask_window_ordered = final_is_foreground_mask[window_index]
        cu_window_seqlens_logical = (cu_window_seqlens_all // self.spatial_merge_unit).tolist()
        cu_window_seqlens_all_list = cu_window_seqlens_all.tolist()
        num_total_windows = len(cu_window_seqlens_logical) - 1

        window_infos = []
        base_fg_by_window = []

        for i in range(num_total_windows):
            logical_start = cu_window_seqlens_logical[i]
            logical_end = cu_window_seqlens_logical[i + 1]
            raw_start = cu_window_seqlens_all_list[i]
            raw_end = cu_window_seqlens_all_list[i + 1]

            original_logical_indices = window_index[logical_start:logical_end]
            is_fg_window = bool(is_foreground_mask_window_ordered[logical_start:logical_end].any().item())
            foreground_selector = final_is_foreground_mask[original_logical_indices]
            window_infos.append(
                (
                    raw_start,
                    raw_end,
                    original_logical_indices,
                    foreground_selector,
                )
            )
            base_fg_by_window.append(is_fg_window)

        fg_context_by_window = list(base_fg_by_window)
        halo_radius = int(getattr(self, "vlmcache_halo_radius", 0))
        if halo_radius > 0 and any(base_fg_by_window):
            window_coords = self._get_nonempty_window_coordinates(grid_thw)
            if len(window_coords) != num_total_windows:
                raise ValueError(
                    "Window coordinate count does not match VLMCache layout: "
                    f"coords={len(window_coords)}, windows={num_total_windows}"
                )
            coord_to_index = {coord: idx for idx, coord in enumerate(window_coords)}
            window_bounds = {}
            for image_idx, temporal_idx, window_h, window_w in window_coords:
                key = (image_idx, temporal_idx)
                max_h, max_w = window_bounds.get(key, (-1, -1))
                window_bounds[key] = (max(max_h, window_h), max(max_w, window_w))

            for idx, is_base_fg in enumerate(base_fg_by_window):
                if not is_base_fg:
                    continue
                image_idx, temporal_idx, window_h, window_w = window_coords[idx]
                max_window_h, max_window_w = window_bounds[(image_idx, temporal_idx)]
                h_begin = max(0, window_h - halo_radius)
                h_end = min(max_window_h, window_h + halo_radius)
                w_begin = max(0, window_w - halo_radius)
                w_end = min(max_window_w, window_w + halo_radius)
                for neighbor_h in range(h_begin, h_end + 1):
                    for neighbor_w in range(w_begin, w_end + 1):
                        neighbor = (
                            image_idx,
                            temporal_idx,
                            neighbor_h,
                            neighbor_w,
                        )
                        neighbor_idx = coord_to_index.get(neighbor)
                        if neighbor_idx is not None:
                            fg_context_by_window[neighbor_idx] = True

        fg_context_indices, fg_indices, bg_indices = [], [], []
        fg_context_output_indices = []
        fg_context_output_logical_positions = []
        fg_original_logical_indices = []
        fg_window_patch_counts, bg_window_patch_counts = [], []
        fg_context_physical_offset = 0
        fg_context_logical_offset = 0
        fg_context_logical_mask = torch.zeros_like(final_is_foreground_mask)

        for i, (raw_start, raw_end, original_logical_indices, foreground_selector) in enumerate(window_infos):
            logical_count = original_logical_indices.numel()
            background_selector = ~foreground_selector

            if fg_context_by_window[i]:
                if halo_radius > 0:
                    context_selector = torch.ones(logical_count, dtype=torch.bool, device=device)
                else:
                    context_selector = foreground_selector
                context_raw_indices, context_logical_positions = self._logical_selector_to_raw_indices(
                    raw_start,
                    context_selector,
                    device,
                )
                if context_raw_indices.numel() > 0:
                    fg_context_indices.append(context_raw_indices)
                    fg_window_patch_counts.append(int(context_raw_indices.numel()))
                    fg_context_logical_mask[original_logical_indices[context_logical_positions]] = True

                foreground_raw_indices, foreground_logical_positions = self._logical_selector_to_raw_indices(
                    raw_start,
                    foreground_selector,
                    device,
                )
                if foreground_raw_indices.numel() > 0:
                    fg_indices.append(foreground_raw_indices)
                    selected_context_positions = context_selector.nonzero(as_tuple=True)[0]
                    local_context_lookup = torch.empty(logical_count, dtype=torch.long, device=device)
                    local_context_lookup[selected_context_positions] = torch.arange(
                        selected_context_positions.numel(),
                        device=device,
                    )
                    foreground_context_logical_positions = local_context_lookup[foreground_logical_positions]
                    foreground_context_physical_positions = (
                        foreground_context_logical_positions[:, None] * self.spatial_merge_unit
                        + torch.arange(self.spatial_merge_unit, device=device)[None, :]
                    ).reshape(-1)
                    fg_context_output_indices.append(
                        fg_context_physical_offset + foreground_context_physical_positions
                    )
                    fg_context_output_logical_positions.append(
                        fg_context_logical_offset + foreground_context_logical_positions
                    )
                    fg_original_logical_indices.append(original_logical_indices[foreground_logical_positions])

                fg_context_physical_offset += int(context_raw_indices.numel())
                fg_context_logical_offset += int(context_logical_positions.numel())

            background_raw_indices, _ = self._logical_selector_to_raw_indices(
                raw_start,
                background_selector,
                device,
            )
            if background_raw_indices.numel() > 0:
                bg_indices.append(background_raw_indices)
                bg_window_patch_counts.append(int(background_raw_indices.numel()))

        foreground_context_indices = (
            torch.cat(fg_context_indices)
            if fg_context_indices
            else torch.empty(0, dtype=torch.long, device=device)
        )
        foreground_indices = (
            torch.cat(fg_indices)
            if fg_indices
            else torch.empty(0, dtype=torch.long, device=device)
        )
        background_indices = (
            torch.cat(bg_indices)
            if bg_indices
            else torch.empty(0, dtype=torch.long, device=device)
        )
        foreground_context_output_indices = (
            torch.cat(fg_context_output_indices)
            if fg_context_output_indices
            else torch.empty(0, dtype=torch.long, device=device)
        )
        foreground_context_output_logical_positions = (
            torch.cat(fg_context_output_logical_positions)
            if fg_context_output_logical_positions
            else torch.empty(0, dtype=torch.long, device=device)
        )
        foreground_original_logical_indices = (
            torch.cat(fg_original_logical_indices)
            if fg_original_logical_indices
            else torch.empty(0, dtype=torch.long, device=device)
        )

        return {
            "window_index": window_index,
            "cu_window_seqlens_all": cu_window_seqlens_all,
            "final_is_foreground_mask": final_is_foreground_mask,
            "num_bg_logical": (~final_is_foreground_mask).sum().item(),
            "foreground_context_indices": foreground_context_indices,
            "foreground_indices": foreground_indices,
            "background_indices": background_indices,
            "foreground_context_output_indices": foreground_context_output_indices,
            "foreground_context_output_logical_positions": foreground_context_output_logical_positions,
            "foreground_original_logical_indices": foreground_original_logical_indices,
            "fg_window_patch_counts": fg_window_patch_counts,
            "bg_window_patch_counts": bg_window_patch_counts,
            "fg_global_patch_counts": self._counts_by_frame_from_logical_mask(
                fg_context_logical_mask,
                grid_thw,
            ),
            "bg_global_patch_counts": self._counts_by_frame_from_logical_mask(
                ~final_is_foreground_mask,
                grid_thw,
            ),
        }

    def _get_nonempty_window_coordinates(self, grid_thw: torch.Tensor):
        """返回与 get_window_index 去掉空窗口后相同顺序的窗口坐标。"""
        window_coordinates = []
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size

        for image_idx, (grid_t, grid_h, grid_w) in enumerate(grid_thw):
            grid_t = int(grid_t.item())
            llm_grid_h = int((grid_h // self.spatial_merge_size).item())
            llm_grid_w = int((grid_w // self.spatial_merge_size).item())
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size

            for temporal_idx in range(grid_t):
                for window_h in range(num_windows_h):
                    for window_w in range(num_windows_w):
                        h_start = window_h * vit_merger_window_size
                        w_start = window_w * vit_merger_window_size
                        if h_start >= llm_grid_h or w_start >= llm_grid_w:
                            continue
                        window_coordinates.append((image_idx, temporal_idx, window_h, window_w))

        return window_coordinates

    def _counts_to_cu_seqlens(self, counts, device: torch.device):
        if not counts:
            return torch.tensor([0], device=device, dtype=torch.int32)
        cumulative = torch.tensor(counts, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        return torch.cat([torch.zeros(1, device=device, dtype=torch.int32), cumulative], dim=0)

    def build_vlmcache_layout(
        self,
        grid_thw: torch.Tensor,
        is_foreground_mask: torch.Tensor,
        device: torch.device,
    ):
        """只计算 VLMCache 的背景/前景布局，不执行 ViT blocks。"""
        window_index, cu_window_seqlens_all = self._get_window_metadata(grid_thw, device)
        return self._build_segmentation_layout(
            is_foreground_mask,
            window_index,
            cu_window_seqlens_all,
            grid_thw,
        )

 
    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Optional[torch.LongTensor] = None,
        is_foreground_mask: Optional[torch.Tensor] = None,
        foreground_only: bool = False,
    ) -> torch.Tensor:
        # 没有 mask 时保持官方视觉塔 forward 行为，用于 native/flexible_route 回退。
        # 当flexible_route调用super().forward()时，原生Qwen2_5_VLForConditionalGeneration
        # 会调用self.visual()但不传is_foreground_mask，此时应返回单个tensor以匹配原生接口
        if is_foreground_mask is None:
            # 调用父类的原生forward，返回单个tensor（不是三元组）
            hidden_states = super().forward(pixel_values, grid_thw)
            return hidden_states

        # 原始输入 pixel_values 已经是 patchified 的 hidden_states
        hidden_states = pixel_values

        # 1. Patch Embedding (如果需要，根据你的ViT输入)
        # 在你的场景下，pixel_values 已经是 patch 嵌入，所以这步可能叫别的名字或不需要
        hidden_states = self.patch_embed(hidden_states)

        # 2. 计算全局RoPE (保持不变，逻辑正确)
        # rotary_pos_emb 是按照原始逻辑顺序排列的
        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        
        # 3. 获取窗口索引和窗口级别的cu_seqlens (保持不变，逻辑正确)
        window_index, cu_window_seqlens_all = self._get_window_metadata(grid_thw, hidden_states.device)
        seq_len = hidden_states.size(0)

        # 4. 根据 window_index 重排 hidden_states 和 rotary_pos_emb (保持不变，逻辑正确)
        hidden_states_reshaped = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden_states_window_ordered = hidden_states_reshaped[window_index, :, :].reshape(seq_len, -1)

        rotary_pos_emb_reshaped = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary_pos_emb_window_ordered = rotary_pos_emb_reshaped[window_index, :, :].reshape(seq_len, -1)

        emb = torch.cat((rotary_pos_emb_window_ordered, rotary_pos_emb_window_ordered), dim=-1)
        position_embeddings_window_ordered = (emb.cos(), emb.sin())

        # 5. 对齐Mask (保持不变，逻辑正确)
        # is_foreground_mask 已经是 per-patch 的 mask
        layout = self._build_segmentation_layout(is_foreground_mask, window_index, cu_window_seqlens_all, grid_thw)
        foreground_indices = layout["foreground_indices"]
        foreground_context_indices = layout["foreground_context_indices"]
        foreground_context_output_indices = layout["foreground_context_output_indices"]
        background_indices = layout["background_indices"]
        final_is_foreground_mask = layout["final_is_foreground_mask"]
        num_bg_logical = layout["num_bg_logical"]
        
        # 提取数据流
        hidden_states_fg = hidden_states_window_ordered[foreground_context_indices]
        pos_emb_fg = (position_embeddings_window_ordered[0][foreground_context_indices], position_embeddings_window_ordered[1][foreground_context_indices])
        
        if foreground_only:
            hidden_states_bg = None
            pos_emb_bg = None
        else:
            hidden_states_bg = hidden_states_window_ordered[background_indices]
            pos_emb_bg = (position_embeddings_window_ordered[0][background_indices], position_embeddings_window_ordered[1][background_indices])

        # *** 关键修正：为前景和背景流分别创建 "窗口" 和 "全局" 两种 cu_seqlens ***
        
        # a) 窗口注意力所需的 cu_seqlens (你的原始实现是正确的)
        cu_seqlens_window_fg = self._counts_to_cu_seqlens(
            layout["fg_window_patch_counts"],
            hidden_states.device,
        )
        cu_seqlens_window_bg = self._counts_to_cu_seqlens(
            layout["bg_window_patch_counts"],
            hidden_states.device,
        )

        # b) 全局注意力所需的 cu_seqlens
        # 对于单张图片，全局cu_seqlens只包含0和总长度。
        #
        # 训练时会配合 ZeRO-3 使用。ZeRO-3 在每个子模块 forward 前会触发参数
        # all-gather，因此所有 rank 必须以完全一致的顺序调用 ViT block。
        # YOLO 分割可能让某些 rank 的前景或背景为空；如果直接跳过空流，会导致
        # 不同 rank 调用 block 的次数不同，引发 NCCL all-gather 超时。这里为空流
        # 放入 1 个 dummy token 来维持调用顺序，最终不会把 dummy 写回真实输出。
        num_fg_patches = hidden_states_fg.shape[0]
        num_bg_patches = 0 if foreground_only else hidden_states_bg.shape[0]
        fg_is_dummy = num_fg_patches == 0
        bg_is_dummy = (not foreground_only) and num_bg_patches == 0

        if fg_is_dummy or bg_is_dummy:
            dummy_hidden_states = hidden_states_window_ordered[:1]
            dummy_pos_emb = (
                position_embeddings_window_ordered[0][:1],
                position_embeddings_window_ordered[1][:1],
            )
            dummy_cu_seqlens = torch.tensor([0, 1], device=hidden_states.device, dtype=torch.int32)

        if fg_is_dummy:
            hidden_states_fg = dummy_hidden_states
            pos_emb_fg = dummy_pos_emb
            cu_seqlens_window_fg = dummy_cu_seqlens
            cu_seqlens_global_fg = dummy_cu_seqlens
        else:
            cu_seqlens_global_fg = torch.tensor([0, num_fg_patches], device=hidden_states.device, dtype=torch.int32)
            cu_seqlens_global_fg = self._counts_to_cu_seqlens(
                layout["fg_global_patch_counts"],
                hidden_states.device,
            )

        if foreground_only:
            cu_seqlens_global_bg = torch.tensor([0, 0], device=hidden_states.device, dtype=torch.int32)
        elif bg_is_dummy:
            hidden_states_bg = dummy_hidden_states
            pos_emb_bg = dummy_pos_emb
            cu_seqlens_window_bg = dummy_cu_seqlens
            cu_seqlens_global_bg = dummy_cu_seqlens
        else:
            cu_seqlens_global_bg = torch.tensor([0, num_bg_patches], device=hidden_states.device, dtype=torch.int32)
            cu_seqlens_global_bg = self._counts_to_cu_seqlens(
                layout["bg_global_patch_counts"],
                hidden_states.device,
            )
        
        # 8. 分别通过 Transformer Blocks (核心修正)
        for layer_num, blk in enumerate(self.blocks):
            # *** 根据层类型选择正确的 cu_seqlens ***
            if layer_num in self.fullatt_block_indexes:
                # 使用全局 cu_seqlens
                cu_seqlens_fg_now = cu_seqlens_global_fg
                cu_seqlens_bg_now = cu_seqlens_global_bg
            else:
                # 使用窗口 cu_seqlens
                cu_seqlens_fg_now = cu_seqlens_window_fg
                cu_seqlens_bg_now = cu_seqlens_window_bg

            # 处理前景流。真实前景为空时也运行 dummy token，保证 ZeRO-3 all-gather 顺序一致。
            if self.gradient_checkpointing and self.training:
                hidden_states_fg = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states_fg, cu_seqlens_fg_now, None, pos_emb_fg
                )
            else:
                hidden_states_fg = blk(hidden_states_fg, cu_seqlens=cu_seqlens_fg_now, position_embeddings=pos_emb_fg)

            # 处理背景流。read_only 训练中真实背景为空时也运行 dummy token；flexible-route
            # 命中缓存时 foreground_only=True，仍然会完全跳过背景 ViT。
            if not foreground_only:
                if self.gradient_checkpointing and self.training:
                    hidden_states_bg = self._gradient_checkpointing_func(
                        blk.__call__, hidden_states_bg, cu_seqlens_bg_now, None, pos_emb_bg
                    )
                else:
                    hidden_states_bg = blk(hidden_states_bg, cu_seqlens=cu_seqlens_bg_now, position_embeddings=pos_emb_bg)

            if (
                self.vlmcache_visual_exchange_enabled
                and not foreground_only
                and layer_num in self.vlmcache_visual_exchange_layers
            ):
                visual_exchange = self.vlmcache_visual_exchange_modules[str(layer_num)]
                exchanged_fg = visual_exchange(hidden_states_fg, hidden_states_bg)
                if fg_is_dummy or bg_is_dummy:
                    hidden_states_fg = hidden_states_fg + exchanged_fg.sum().to(hidden_states_fg.dtype) * 0.0
                else:
                    hidden_states_fg = exchanged_fg

        if foreground_only:
            if not fg_is_dummy:
                fg_merged = self.merger(hidden_states_fg)
                fg_merged = fg_merged[layout["foreground_context_output_logical_positions"]]
                fg_original_logical_indices = layout["foreground_original_logical_indices"]
                fg_original_order = torch.argsort(fg_original_logical_indices)
                fg_merged = fg_merged[fg_original_order]
            else:
                out_dim = self.merger.mlp[-1].out_features
                fg_merged = hidden_states_window_ordered.new_empty((0, out_dim))
            return fg_merged, final_is_foreground_mask, num_bg_logical

        # 9. 合并前景和背景的 hidden_states (保持不变，逻辑正确)
        hidden_states_window_ordered_processed = torch.empty_like(hidden_states_window_ordered)
        if not fg_is_dummy:
            hidden_states_window_ordered_processed[foreground_indices] = hidden_states_fg[foreground_context_output_indices]
        if not bg_is_dummy:
            hidden_states_window_ordered_processed[background_indices] = hidden_states_bg

        if (
            self.vlmcache_visual_refine_enabled
            and self.vlmcache_visual_refine_block is not None
            and not fg_is_dummy
        ):
            cu_seqlens_all = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
                dim=0,
                dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
            )
            cu_seqlens_all = F.pad(cu_seqlens_all, (1, 0), value=0)
            if self.gradient_checkpointing and self.training:
                refined_all = self._gradient_checkpointing_func(
                    self.vlmcache_visual_refine_block.__call__,
                    hidden_states_window_ordered_processed,
                    cu_seqlens_all,
                    None,
                    position_embeddings_window_ordered,
                )
            else:
                refined_all = self.vlmcache_visual_refine_block(
                    hidden_states_window_ordered_processed,
                    cu_seqlens=cu_seqlens_all,
                    position_embeddings=position_embeddings_window_ordered,
                )
            gate = torch.tanh(self.vlmcache_visual_refine_gate).to(refined_all.dtype)
            hidden_states_window_ordered_processed[foreground_indices] = (
                hidden_states_window_ordered_processed[foreground_indices]
                + gate
                * (
                    refined_all[foreground_indices]
                    - hidden_states_window_ordered_processed[foreground_indices]
                )
            )

        # 10. 合并器 (Merger) (保持不变，逻辑正确)
        hidden_states_merged = self.merger(hidden_states_window_ordered_processed)

        # 11. 逆向窗口重排，恢复到原始的 logical patch 顺序 (保持不变，逻辑正确)
        reverse_indices = torch.argsort(window_index)
        hidden_states_final = hidden_states_merged[reverse_indices, :]


        return hidden_states_final, final_is_foreground_mask, num_bg_logical
