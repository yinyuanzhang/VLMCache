import torch
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VisionTransformerPretrainedModel

from typing import Optional, List, Union, Tuple

import torch.nn.functional as F
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLVisionConfig

# 导入 Qwen2.5-VL 相关的 VisionBlock, VisionRotaryEmbedding, PatchEmbed 等组件
# 确保你能访问到 Qwen2.5-VL 库中用于计算ROPE和处理Patch Embedding的内部工具函数或类

class CustomQwen2_VisionTransformerPretrainedModel(Qwen2VisionTransformerPretrainedModel):
    def __init__(self, config: Qwen2VLVisionConfig, *inputs, **kwargs) -> None:
        # 从kwargs中提取mask_windows_granularity_size，避免传递给父类
        mask_windows_granularity_size = kwargs.pop('mask_windows_granularity_size', 4)

        # 调用父类__init__，不包含mask_windows_granularity_size
        super().__init__(config, *inputs, **kwargs)

        # 保持原始 __init__ 逻辑，确保所有子模块都已初始化
        self.mask_windows_granularity_size = mask_windows_granularity_size
        print(f"[Qwen2-VL] mask_windows_granularity_size set to: {self.mask_windows_granularity_size}")

    def _apply_granularity_to_mask(
        self,
        is_foreground_mask: torch.Tensor,
        grid_thw: torch.LongTensor,
    ) -> torch.Tensor:
        """
        根据设定的粒度，统一一个区域块的mask。
        如果一个块内有任何一个前景patch，则整个块都视为前景。
        """
        # 假设处理单张图片
        if grid_thw.shape[0] != 1:
            raise NotImplementedError("Granularity masking supports single image processing only.")
        
        # is_foreground_mask 是一维的 (num_patches,)
        # grid_thw 的形状是 (1, 3)，内容是 [T, H, W]，T通常是1
        _, grid_h, grid_w = grid_thw[0]
        
        # 将一维mask变回二维图像形状
        mask_grid = is_foreground_mask.view(grid_h.item(), grid_w.item())
        
        granularity = self.mask_granularity_size
        pad_h = (granularity - grid_h % granularity) % granularity
        pad_w = (granularity - grid_w % granularity) % granularity
        
        # 对mask进行padding，使其尺寸能被粒度整除
        mask_padded = F.pad(mask_grid.float(), (0, pad_w, 0, pad_h), mode='constant', value=0)
        
        # 使用reshape和any实现高效的块内投票
        ph, pw = mask_padded.shape
        # 将mask重塑成 (H/G, G, W/G, G) 的形式
        blocks = mask_padded.view(ph // granularity, granularity, pw // granularity, granularity)
        
        # 在每个块(G,G)内，只要有1(前景)，结果就为1
        block_votes = blocks.any(dim=3).any(dim=1).float() # 形状 (H/G, W/G)
        
        # 将投票结果放大回padding后的大小
        final_mask_padded = torch.repeat_interleave(
            torch.repeat_interleave(block_votes, granularity, dim=1),
            granularity,
            dim=0
        )
        
        # 裁剪回原始的grid大小，并转换为布尔型
        final_mask_grid = final_mask_padded[:grid_h, :grid_w].bool()
        
        # 展平回一维
        return final_mask_grid.flatten()

    def build_vlmcache_layout(
        self,
        grid_thw: torch.LongTensor,
        is_foreground_mask: torch.Tensor,
        device: torch.device,
    ):
        """只计算 VLMCache 的背景/前景布局，不执行 ViT blocks。"""
        is_foreground_mask = is_foreground_mask.to(device)
        num_patches_per_logical = self.spatial_merge_size * self.spatial_merge_size
        initial_logical_mask = is_foreground_mask.view(-1, num_patches_per_logical).any(dim=1)

        _, grid_h_physical, grid_w_physical = grid_thw[0]
        grid_h_logical = grid_h_physical.item() // self.spatial_merge_size
        grid_w_logical = grid_w_physical.item() // self.spatial_merge_size

        logical_mask_grid = initial_logical_mask.view(grid_h_logical, grid_w_logical)
        granularity = self.mask_windows_granularity_size
        pad_h = (granularity - grid_h_logical % granularity) % granularity
        pad_w = (granularity - grid_w_logical % granularity) % granularity

        mask_padded = F.pad(logical_mask_grid.float(), (0, pad_w, 0, pad_h), mode='constant', value=0)
        ph, pw = mask_padded.shape
        blocks = mask_padded.view(ph // granularity, granularity, pw // granularity, granularity)
        block_votes = blocks.any(dim=3).any(dim=1).float()

        final_mask_padded = torch.repeat_interleave(
            torch.repeat_interleave(block_votes, granularity, dim=1), granularity, dim=0
        )
        final_mask_grid = final_mask_padded[:grid_h_logical, :grid_w_logical].bool()
        final_logical_is_foreground_mask = final_mask_grid.flatten()

        logical_bg_indices = (~final_logical_is_foreground_mask).nonzero(as_tuple=True)[0]
        logical_fg_indices = final_logical_is_foreground_mask.nonzero(as_tuple=True)[0]
        logical_reorder_indices = torch.cat([logical_bg_indices, logical_fg_indices])

        return {
            "final_is_foreground_mask": final_logical_is_foreground_mask,
            "num_bg_logical": len(logical_bg_indices),
            "logical_bg_indices": logical_bg_indices,
            "logical_fg_indices": logical_fg_indices,
            "logical_reorder_indices": logical_reorder_indices,
            "num_patches_per_logical": num_patches_per_logical,
        }


    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: Optional[torch.LongTensor] = None,
        is_foreground_mask: Optional[torch.Tensor] = None,
        foreground_only: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        # 没有 mask 时保持官方视觉塔 forward 行为，用于 native/flexible_route 回退。
        # 当flexible_route调用super().forward()时，原生Qwen2VLForConditionalGeneration
        # 会调用self.visual()但不传is_foreground_mask，此时应返回单个tensor以匹配原生接口
        if is_foreground_mask is None:
            # 调用父类的原生forward，返回单个tensor（不是三元组）
            hidden_states = super().forward(pixel_values, grid_thw)
            return hidden_states

        # 1. Physical Patch Operations (using parent's attributes directly)
        hidden_states = self.patch_embed(pixel_values)

        device = hidden_states.device
        is_foreground_mask = is_foreground_mask.to(device)

        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)        
        position_embeddings = (emb.cos(), emb.sin())

        layout = self.build_vlmcache_layout(grid_thw, is_foreground_mask, device)
        self.num_patches_per_logical = layout["num_patches_per_logical"]
        final_logical_is_foreground_mask = layout["final_is_foreground_mask"]
        logical_bg_indices = layout["logical_bg_indices"]
        logical_fg_indices = layout["logical_fg_indices"]
        logical_reorder_indices = layout["logical_reorder_indices"]

        # 4. Calculate physical patch reorder indices from logical ones
        num_logical_tokens = final_logical_is_foreground_mask.shape[0]
        logical_indices_for_vit = logical_fg_indices if foreground_only else logical_reorder_indices
        physical_reorder_indices = torch.repeat_interleave(
            logical_indices_for_vit, self.num_patches_per_logical
        ) * self.num_patches_per_logical
        offsets = torch.arange(self.num_patches_per_logical, device=device).repeat(len(logical_indices_for_vit))
        physical_reorder_indices += offsets

        # 5. Reorder physical patches and their positional embeddings
        hidden_states = hidden_states[physical_reorder_indices]
        pos_emb_cos = position_embeddings[0][physical_reorder_indices]
        pos_emb_sin = position_embeddings[1][physical_reorder_indices]
        reordered_position_embeddings = (pos_emb_cos, pos_emb_sin)
        
        # 6. Process the reordered stream through Transformer blocks
        num_bg_physical = 0 if foreground_only else len(logical_bg_indices) * self.num_patches_per_logical
        num_total_physical = hidden_states.shape[0]
        if foreground_only:
            cu_seqlens = torch.tensor([0, num_total_physical], device=device, dtype=torch.int32)
        else:
            cu_seqlens = torch.tensor([0, num_bg_physical, num_total_physical], device=device, dtype=torch.int32)
        
        # Loop through the parent's `self.blocks`
        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                # Assuming `_gradient_checkpointing_func` is available or defined
                hidden_states = self._gradient_checkpointing_func(
                    blk.__call__, hidden_states, cu_seqlens, None, reordered_position_embeddings
                )
            else:
                hidden_states = blk(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    position_embeddings=reordered_position_embeddings
                )
        
        # 7. Merge physical patches to logical tokens (using parent's `self.merger`)
        merged_hidden_states = self.merger(hidden_states)
        
        # 8. 【新】在逻辑Token层级上进行切分
        num_bg_logical = len(logical_bg_indices)

        if foreground_only:
            return merged_hidden_states, final_logical_is_foreground_mask, num_bg_logical
        
        # 构建与重排后tokens顺序对应的mask：[背景在前(False), 前景在后(True)]
        total_logical_tokens = len(logical_bg_indices) + len(logical_fg_indices)
        final_reordered_mask = torch.cat([
            torch.zeros(num_bg_logical, dtype=torch.bool, device=device),  # 背景部分
            torch.ones(total_logical_tokens - num_bg_logical, dtype=torch.bool, device=device)  # 前景部分
        ])

        # 逆向 BG/FG 重排，恢复到原始的 logical patch 顺序。
        
        # 1. 计算逻辑 Patch 的原始顺序索引：
        #    logical_reorder_indices 是将原始顺序映射到 BG-FG 顺序的索引。
        #    为了恢复，我们需要它的逆操作。
        logical_reverse_indices = torch.argsort(logical_reorder_indices)
        
        # 2. 应用逆向索引：恢复到原始的逻辑 Patch 顺序
        hidden_states_final_original_order = merged_hidden_states[logical_reverse_indices, :]

        # 3. 恢复 Mask 到原始顺序：
        final_is_foreground_mask_original_order = final_reordered_mask[logical_reverse_indices]
        
        # 4. 返回 Qwen2-VL 期望的格式和内容：
        return hidden_states_final_original_order, final_is_foreground_mask_original_order, num_bg_logical
