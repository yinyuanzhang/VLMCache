from __future__ import annotations

import torch
from torch import nn


class VLMCacheForegroundBackgroundExchange(nn.Module):
    """Let foreground visual tokens query background tokens after split ViT.

    背景 token 保持不变，只给前景 token 加一个可训练 residual。这样 read_only
    可以补回一部分 bg/fg 交互，未来 read_load 命中时也不会破坏“背景可缓存”的约束。
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        gate_init: float = 0.0,
        max_bg_tokens: int = 0,
        zero_init_output: bool = False,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}.")
        if max_bg_tokens < 0:
            raise ValueError("max_bg_tokens must be >= 0.")

        self.max_bg_tokens = int(max_bg_tokens)
        self.fg_norm = nn.LayerNorm(hidden_size)
        self.bg_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.zero_init_output = bool(zero_init_output)
        if self.zero_init_output:
            self.reset_output_projection()
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def reset_output_projection(self) -> None:
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

    def _limit_background_tokens(self, bg_tokens: torch.Tensor) -> torch.Tensor:
        if self.max_bg_tokens <= 0 or bg_tokens.shape[0] <= self.max_bg_tokens:
            return bg_tokens
        keep = torch.linspace(
            0,
            bg_tokens.shape[0] - 1,
            steps=self.max_bg_tokens,
            device=bg_tokens.device,
        ).round().long()
        return bg_tokens.index_select(0, keep)

    def forward(self, image_embeds: torch.Tensor, final_is_foreground_mask: torch.Tensor) -> torch.Tensor:
        if image_embeds.numel() == 0:
            return image_embeds

        fg_mask = final_is_foreground_mask.to(device=image_embeds.device, dtype=torch.bool)
        if fg_mask.numel() != image_embeds.shape[0]:
            raise ValueError(
                "Foreground mask length must match image embeds: "
                f"mask={fg_mask.numel()}, image_embeds={image_embeds.shape[0]}"
            )

        has_fg = bool(fg_mask.any().item())
        has_bg = bool((~fg_mask).any().item())

        # ZeRO-3 训练要求所有 rank 调用子模块顺序一致。空前景/背景时仍用 dummy
        # token 走一遍 cross-attn，但只有真实 fg/bg 都存在时才写回 foreground。
        dummy = image_embeds[:1]
        fg_tokens = image_embeds[fg_mask] if has_fg else dummy
        bg_tokens = image_embeds[~fg_mask] if has_bg else dummy
        bg_tokens = self._limit_background_tokens(bg_tokens)

        attn_out, _ = self.cross_attn(
            query=self.fg_norm(fg_tokens).unsqueeze(0),
            key=self.bg_norm(bg_tokens).unsqueeze(0),
            value=self.bg_norm(bg_tokens).unsqueeze(0),
            need_weights=False,
        )

        if not (has_fg and has_bg):
            # 保持恒等输出，但保留一条到 exchange 参数的 zero-valued 计算图。
            # 否则当 LLM/Vision 全冻结时，空前景/空背景样本会让 loss 没有 grad_fn。
            return image_embeds + attn_out.sum().to(image_embeds.dtype) * 0.0

        updated_fg = fg_tokens + torch.tanh(self.gate).to(attn_out.dtype) * attn_out.squeeze(0)
        output = image_embeds.clone()
        output[fg_mask] = updated_fg
        return output


class VLMCacheVisionForegroundBackgroundExchange(nn.Module):
    """Let foreground ViT hidden states query background hidden states inside the vision tower.

    这个模块放在若干 ViT block 之间，只更新 foreground stream，不更新 background
    stream。相比 halo，它不扩大 foreground ViT 输入覆盖；相比 LLM 前 exchange，它更早
    补回 bg/fg 交互，后续 ViT block 可以继续消化这份信息。
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 16,
        dropout: float = 0.0,
        gate_init: float = 0.0,
        max_bg_tokens: int = 0,
        zero_init_output: bool = False,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}.")
        if max_bg_tokens < 0:
            raise ValueError("max_bg_tokens must be >= 0.")

        self.max_bg_tokens = int(max_bg_tokens)
        self.fg_norm = nn.LayerNorm(hidden_size)
        self.bg_norm = nn.LayerNorm(hidden_size)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.zero_init_output = bool(zero_init_output)
        if self.zero_init_output:
            self.reset_output_projection()
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def reset_output_projection(self) -> None:
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

    def initialize_from_vision_block(self, block: nn.Module) -> None:
        """Initialize cross-attn projections from a Qwen2.5-VL vision self-attn block."""
        attn = getattr(block, "attn", None)
        if attn is None or not hasattr(attn, "qkv") or not hasattr(attn, "proj"):
            raise ValueError("Vision exchange init requires a Qwen2.5-VL vision block with attn.qkv/proj.")

        with torch.no_grad():
            self.cross_attn.in_proj_weight.copy_(attn.qkv.weight.to(self.cross_attn.in_proj_weight))
            self.cross_attn.in_proj_bias.copy_(attn.qkv.bias.to(self.cross_attn.in_proj_bias))
            self.cross_attn.out_proj.weight.copy_(attn.proj.weight.to(self.cross_attn.out_proj.weight))
            self.cross_attn.out_proj.bias.copy_(attn.proj.bias.to(self.cross_attn.out_proj.bias))
            if self.zero_init_output:
                self.reset_output_projection()

    def _limit_background_tokens(self, bg_tokens: torch.Tensor) -> torch.Tensor:
        if self.max_bg_tokens <= 0 or bg_tokens.shape[0] <= self.max_bg_tokens:
            return bg_tokens
        keep = torch.linspace(
            0,
            bg_tokens.shape[0] - 1,
            steps=self.max_bg_tokens,
            device=bg_tokens.device,
        ).round().long()
        return bg_tokens.index_select(0, keep)

    def forward(self, fg_tokens: torch.Tensor, bg_tokens: torch.Tensor) -> torch.Tensor:
        if fg_tokens.numel() == 0 or bg_tokens.numel() == 0:
            return fg_tokens

        limited_bg = self._limit_background_tokens(bg_tokens)
        attn_out, _ = self.cross_attn(
            query=self.fg_norm(fg_tokens).unsqueeze(0),
            key=self.bg_norm(limited_bg).unsqueeze(0),
            value=self.bg_norm(limited_bg).unsqueeze(0),
            need_weights=False,
        )
        return fg_tokens + torch.tanh(self.gate).to(attn_out.dtype) * attn_out.squeeze(0)
