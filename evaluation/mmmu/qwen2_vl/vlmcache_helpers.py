from __future__ import annotations

import torch
import torch.nn.functional as F


def new_vlmcache_stats() -> dict:
    """创建 VLMCache 推理统计结构。

    Qwen2-VL 与 Qwen2.5-VL 的 custom generation 都使用同一套统计字段。
    """
    return {
        "no_cache": {"system_len": [], "img_len": [], "query_len": []},
        "with_cache": {"system_len": [], "img_len": [], "query_len": []},
        "no_cache_count": 0,
        "with_cache_count": 0,
        "cache_hits": 0,
        "cache_searches": 0,
    }


def record_vlmcache_lengths(
    stats: dict,
    bucket: str,
    system_len: int,
    img_len: int,
    query_len: int,
) -> None:
    """记录一次 no_cache 或 with_cache 的 token 长度统计。"""
    stats[bucket]["system_len"].append(system_len)
    stats[bucket]["img_len"].append(img_len)
    stats[bucket]["query_len"].append(query_len)
    stats[f"{bucket}_count"] += 1


def image_token_lengths(input_ids: torch.Tensor, image_token_id: int):
    """返回图像 token 索引，以及 system/image/query 三段长度。"""
    image_token_indices = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
    if image_token_indices.numel() > 0:
        system_len = image_token_indices[0].item()
        img_len = image_token_indices.numel()
        query_len = input_ids.shape[1] - (system_len + img_len)
    else:
        system_len = input_ids.shape[1]
        img_len = 0
        query_len = 0
    return image_token_indices, system_len, img_len, query_len


def print_and_reset_vlmcache_stats(stats: dict, similarity_threshold: float | None = None) -> dict:
    """打印统计信息，并返回一个新的空统计结构。"""
    print("--- VLMCache Statistics ---")

    if similarity_threshold is not None:
        print(f"Similarity Threshold: {similarity_threshold}")

    if stats["cache_searches"] > 0:
        hit_rate = (stats["cache_hits"] / stats["cache_searches"]) * 100
        print(f"Cache Hit Rate: {stats['cache_hits']}/{stats['cache_searches']} ({hit_rate:.2f}%)")
    else:
        print("Cache Hit Rate: No cache searches recorded")

    no_cache_stats = stats["no_cache"]
    if stats["no_cache_count"] > 0:
        avg_no_cache_sys = sum(no_cache_stats["system_len"]) / stats["no_cache_count"]
        avg_no_cache_img = sum(no_cache_stats["img_len"]) / stats["no_cache_count"]
        avg_no_cache_query = sum(no_cache_stats["query_len"]) / stats["no_cache_count"]
        print(f"No Cache (N={stats['no_cache_count']}):")
        print(f"  Avg System Len: {avg_no_cache_sys:.2f}")
        print(f"  Avg Image Len: {avg_no_cache_img:.2f}")
        print(f"  Avg Query Len: {avg_no_cache_query:.2f}")

    with_cache_stats = stats["with_cache"]
    if stats["with_cache_count"] > 0:
        avg_with_cache_sys = sum(with_cache_stats["system_len"]) / stats["with_cache_count"]
        avg_with_cache_img = sum(with_cache_stats["img_len"]) / stats["with_cache_count"]
        avg_with_cache_query = sum(with_cache_stats["query_len"]) / stats["with_cache_count"]
        print(f"With Cache (N={stats['with_cache_count']}):")
        print(f"  Avg System Len: {avg_with_cache_sys:.2f}")
        print(f"  Avg Recomputed Image Len: {avg_with_cache_img:.2f}")
        print(f"  Avg Query Len: {avg_with_cache_query:.2f}")

    print("--- Stats reset ---")
    return new_vlmcache_stats()


def build_vlmcache_query_key(
    *,
    use_lightweight_query_key: bool,
    query_key_extractor,
    raw_image_tensor: torch.Tensor | None,
    final_is_foreground_mask: torch.Tensor,
    image_grid_thw: torch.Tensor,
    bg_tokens: torch.Tensor,
    phase: str,
) -> torch.Tensor:
    """生成用于 Faiss 查询/写入的 query_key。

    优先使用轻量 query_key 提取器；关闭或缺少 raw image 时，回退到历史的
    ViT 背景 token 均值向量。
    """
    if use_lightweight_query_key and query_key_extractor is not None and raw_image_tensor is not None:
        query_key = query_key_extractor(
            raw_image_tensor,
            final_is_foreground_mask,
            image_grid_thw,
        )
        print(f"Using lightweight query_key extractor ({phase})")
        return query_key

    query_key = torch.mean(bg_tokens, dim=0, keepdim=True).float()
    query_key = F.normalize(query_key, p=2, dim=1)
    print(f"Using VIT-based query_key ({phase})")
    return query_key


def reorder_vlmcache_image_tokens(
    *,
    input_ids: torch.Tensor,
    image_token_id: int,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    final_is_foreground_mask: torch.Tensor,
    preserve_original_causal_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """将图像 token 重排为背景在前、前景在后。

    该重排只改变 LLM 输入序列中图像 token 的顺序；每个 token 携带的
    position_ids 仍来自它在原图 logical patch 中的位置。
    """
    batch_size, seq_len, _ = inputs_embeds.shape
    if batch_size != 1 and preserve_original_causal_mask:
        raise NotImplementedError("preserve_original_causal_mask with VLMCache batch reordering is not implemented.")

    final_is_foreground_mask = final_is_foreground_mask.to(input_ids.device)
    mask_offset = 0
    reordered_inputs_embeds = inputs_embeds.clone()
    reordered_position_ids = position_ids.clone()
    reordered_attention_mask = attention_mask.clone() if attention_mask is not None else None
    single_full_reorder_indices = None

    for batch_idx in range(batch_size):
        image_indices = (input_ids[batch_idx] == image_token_id).nonzero(as_tuple=True)[0]
        if image_indices.numel() == 0:
            continue

        sample_mask = final_is_foreground_mask[mask_offset : mask_offset + image_indices.numel()]
        mask_offset += image_indices.numel()
        if sample_mask.numel() != image_indices.numel():
            raise ValueError(
                "Foreground mask length must match image token count for every sample: "
                f"mask_slice={sample_mask.numel()}, image_tokens={image_indices.numel()}"
            )

        bg_image_indices = image_indices[~sample_mask]
        fg_image_indices = image_indices[sample_mask]
        new_image_order_indices = torch.cat([bg_image_indices, fg_image_indices])

        full_reorder_indices = torch.arange(seq_len, device=inputs_embeds.device)
        full_reorder_indices[image_indices.to(inputs_embeds.device)] = new_image_order_indices.to(inputs_embeds.device)
        if batch_size == 1:
            single_full_reorder_indices = full_reorder_indices

        reordered_inputs_embeds[batch_idx] = inputs_embeds[batch_idx, full_reorder_indices, :]
        reordered_position_ids[:, batch_idx, :] = position_ids[:, batch_idx, full_reorder_indices]

        if reordered_attention_mask is not None:
            if attention_mask.ndim == 2:
                reordered_attention_mask[batch_idx] = attention_mask[batch_idx, full_reorder_indices]
            elif attention_mask.ndim == 4:
                reordered_attention_mask[batch_idx] = attention_mask[batch_idx].index_select(
                    1,
                    full_reorder_indices,
                ).index_select(
                    2,
                    full_reorder_indices,
                )
            else:
                raise ValueError(f"Unsupported attention_mask ndim for VLMCache reorder: {attention_mask.ndim}")

    if mask_offset != final_is_foreground_mask.numel():
        raise ValueError(
            "Foreground mask length must match total image token count: "
            f"mask={final_is_foreground_mask.numel()}, consumed={mask_offset}"
        )

    inputs_embeds = reordered_inputs_embeds
    position_ids = reordered_position_ids

    if preserve_original_causal_mask:
        full_reorder_indices = single_full_reorder_indices
        if full_reorder_indices is None:
            return inputs_embeds, position_ids, attention_mask
        source_positions = full_reorder_indices.to(inputs_embeds.device)
        query_source_positions = source_positions.view(seq_len, 1)
        key_source_positions = source_positions.view(1, seq_len)
        allowed = key_source_positions <= query_source_positions

        min_dtype = torch.finfo(inputs_embeds.dtype).min
        causal_mask = torch.zeros((seq_len, seq_len), device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        causal_mask = causal_mask.masked_fill(~allowed, min_dtype)

        if attention_mask is not None:
            if attention_mask.ndim == 2:
                key_padding = attention_mask[:, full_reorder_indices].to(inputs_embeds.device)
                causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
                causal_mask = causal_mask.masked_fill(key_padding[:, None, None, :] == 0, min_dtype)
                return inputs_embeds, position_ids, causal_mask
            if attention_mask.ndim == 4:
                row_index = full_reorder_indices.view(1, 1, seq_len, 1).expand(
                    attention_mask.shape[0],
                    attention_mask.shape[1],
                    seq_len,
                    attention_mask.shape[-1],
                )
                reordered_attention_mask = torch.gather(attention_mask, 2, row_index)

                col_index = full_reorder_indices.view(1, 1, 1, seq_len).expand(
                    attention_mask.shape[0],
                    attention_mask.shape[1],
                    attention_mask.shape[-2],
                    seq_len,
                )
                reordered_attention_mask = torch.gather(reordered_attention_mask, 3, col_index)
                causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
                return inputs_embeds, position_ids, torch.minimum(
                    causal_mask,
                    reordered_attention_mask.to(causal_mask.device, causal_mask.dtype),
                )

        return inputs_embeds, position_ids, causal_mask.unsqueeze(0).unsqueeze(0)

    if attention_mask is None:
        return inputs_embeds, position_ids, attention_mask
    return inputs_embeds, position_ids, reordered_attention_mask


def assemble_vlmcache_sequence(
    *,
    input_ids: torch.Tensor,
    image_token_id: int,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    num_bg_logical: int,
    cache_hit: bool,
    cached_bg_tokens: torch.Tensor | None,
    cached_bg_pos_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 VLMCache 规则重组 LLM 输入序列。

    关键不变量：背景/前景 token 可以重新拼接，但每个视觉 token 的
    position_ids 必须仍对应它在原图中的 logical patch 位置。
    """
    image_indices = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
    first_img_idx = image_indices[0]
    last_img_idx = image_indices[-1]

    text_embeds_before = inputs_embeds[:, :first_img_idx, :]
    text_pos_ids_before = position_ids[..., :first_img_idx]
    text_embeds_after = inputs_embeds[:, last_img_idx + 1:, :]
    text_pos_ids_after = position_ids[..., last_img_idx + 1:]

    fg_indices_in_seq = image_indices[num_bg_logical:]
    fg_embeds_to_use = inputs_embeds[:, fg_indices_in_seq, :]
    fg_pos_ids_to_use = position_ids[..., fg_indices_in_seq]

    if cache_hit:
        if cached_bg_tokens is None or cached_bg_pos_ids is None:
            raise ValueError("cache_hit=True requires cached background tokens and position_ids.")
        bg_embeds_to_use = cached_bg_tokens.to(inputs_embeds.device, inputs_embeds.dtype).unsqueeze(0)
        bg_pos_ids_to_use = cached_bg_pos_ids.to(position_ids.device)
    else:
        bg_indices_in_seq = image_indices[:num_bg_logical]
        bg_embeds_to_use = inputs_embeds[:, bg_indices_in_seq, :]
        bg_pos_ids_to_use = position_ids[..., bg_indices_in_seq]

    new_inputs_embeds = torch.cat(
        [text_embeds_before, bg_embeds_to_use, fg_embeds_to_use, text_embeds_after],
        dim=1,
    )
    new_position_ids = torch.cat(
        [text_pos_ids_before, bg_pos_ids_to_use, fg_pos_ids_to_use, text_pos_ids_after],
        dim=-1,
    )
    new_attention_mask = torch.ones(1, new_inputs_embeds.shape[1], device=new_inputs_embeds.device)

    return new_inputs_embeds, new_position_ids, new_attention_mask


def assemble_flexible_route_sequence(
    *,
    input_ids: torch.Tensor,
    image_token_id: int,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    final_is_foreground_mask: torch.Tensor,
    cached_bg_tokens: torch.Tensor,
    cached_bg_pos_ids: torch.Tensor,
    foreground_embeds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """构造 flexible-route 命中后的最终 LLM 输入。

    flexible-route 命中时不再计算当前图片背景 ViT，只复用缓存背景 tokens，
    当前图片仅计算前景 tokens。缓存背景数量可能和当前图片背景数量不同，
    因此这里按“文本前缀 + 缓存背景 + 当前前景 + 文本后缀”直接组装。
    """
    image_indices = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
    if image_indices.numel() == 0:
        raise ValueError("Flexible route cache hit requires image tokens.")

    final_is_foreground_mask = final_is_foreground_mask.to(image_indices.device)
    fg_indices_in_seq = image_indices[final_is_foreground_mask]
    first_img_idx = image_indices[0]
    last_img_idx = image_indices[-1]

    text_embeds_before = inputs_embeds[:, :first_img_idx, :]
    text_pos_ids_before = position_ids[..., :first_img_idx]
    text_embeds_after = inputs_embeds[:, last_img_idx + 1:, :]
    text_pos_ids_after = position_ids[..., last_img_idx + 1:]

    bg_embeds_to_use = cached_bg_tokens.to(inputs_embeds.device, inputs_embeds.dtype).unsqueeze(0)
    bg_pos_ids_to_use = cached_bg_pos_ids.to(position_ids.device)
    fg_embeds_to_use = foreground_embeds.to(inputs_embeds.device, inputs_embeds.dtype).unsqueeze(0)
    fg_pos_ids_to_use = position_ids[..., fg_indices_in_seq]

    new_inputs_embeds = torch.cat(
        [text_embeds_before, bg_embeds_to_use, fg_embeds_to_use, text_embeds_after],
        dim=1,
    )
    new_position_ids = torch.cat(
        [text_pos_ids_before, bg_pos_ids_to_use, fg_pos_ids_to_use, text_pos_ids_after],
        dim=-1,
    )
    new_attention_mask = torch.ones(1, new_inputs_embeds.shape[1], device=new_inputs_embeds.device)

    return new_inputs_embeds, new_position_ids, new_attention_mask, fg_embeds_to_use.shape[1]
