from __future__ import annotations

import torch


def main() -> None:
    """检查 VLMCache bg/fg 重排与 position_ids 的基本不变量。

    这个脚本不加载模型，只模拟 generation.py 中的序列重排规则。它覆盖的核心点是：
    - visual 输出恢复为原图 logical token 顺序；
    - generation 再把图像 token 重排成 bg + fg；
    - 缓存写入必须从重排后的序列中取背景 token，同时取同一批 token 的原始 position_ids。
    """
    text_before = 3
    image_tokens = 6
    text_after = 2
    seq_len = text_before + image_tokens + text_after

    image_token_indices = torch.arange(text_before, text_before + image_tokens)
    final_is_foreground_mask = torch.tensor([False, True, False, True, False, True])
    background_patch_mask = ~final_is_foreground_mask
    num_bg_logical = int(background_patch_mask.sum().item())

    inputs_embeds = torch.arange(seq_len).view(1, seq_len, 1).float()
    position_ids = torch.stack(
        [
            torch.arange(seq_len),
            torch.arange(seq_len) + 100,
            torch.arange(seq_len) + 200,
        ],
        dim=0,
    ).unsqueeze(1)

    bg_image_indices = image_token_indices[background_patch_mask]
    fg_image_indices = image_token_indices[final_is_foreground_mask]
    new_image_order_indices = torch.cat([bg_image_indices, fg_image_indices])

    full_reorder_indices = torch.arange(seq_len)
    full_reorder_indices[image_token_indices] = new_image_order_indices

    reordered_embeds = inputs_embeds[:, full_reorder_indices, :]
    reordered_position_ids = position_ids[..., full_reorder_indices]

    cache_bg_indices = image_token_indices[:num_bg_logical]
    cached_bg_tokens = reordered_embeds[0, cache_bg_indices, 0].long()
    cached_bg_pos = reordered_position_ids[..., cache_bg_indices]

    expected_bg_tokens = bg_image_indices
    expected_bg_pos = position_ids[..., bg_image_indices]

    assert torch.equal(cached_bg_tokens, expected_bg_tokens), (cached_bg_tokens, expected_bg_tokens)
    assert torch.equal(cached_bg_pos, expected_bg_pos), (cached_bg_pos, expected_bg_pos)

    old_wrong_bg_tokens = inputs_embeds[0, image_token_indices[:num_bg_logical], 0].long()
    assert not torch.equal(old_wrong_bg_tokens, expected_bg_tokens), (
        "如果这个断言失败，说明测试样例没有覆盖非连续背景 token。"
    )

    print("VLMCache layout invariant check passed.")
    print(f"background original indices: {expected_bg_tokens.tolist()}")
    print(f"cached bg position_ids shape: {tuple(cached_bg_pos.shape)}")


if __name__ == "__main__":
    main()
