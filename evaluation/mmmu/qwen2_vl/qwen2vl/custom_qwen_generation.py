import torch

from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLCausalLMOutputWithPast, Qwen2VLForConditionalGeneration, Qwen2VLVisionConfig

from typing import Optional, List, Union, Tuple

from .custom_qwen_vision_transformer import CustomQwen2_VisionTransformerPretrainedModel 

from torch.nn import CrossEntropyLoss

from vlmcache.config import (
    CACHE_MODE_READ_LOAD_WRITE,
    CACHE_MODE_WRITE_ONLY,
    cache_mode_reads_cache,
    cache_mode_writes_cache,
    normalize_cache_mode,
    normalize_method_type,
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


class CustomQwen2_VLForConditionalGeneration(Qwen2VLForConditionalGeneration):
    def __init__(self, config: Qwen2VLVisionConfig, my_cache_config: dict = None):
        super().__init__(config)

        # VLMCache 窗口粒度参数。
        mask_windows_granularity_size = my_cache_config.get("mask_windows_granularity_size", 4) if my_cache_config else 4

        # 传递粒度参数到视觉transformer
        # 注意：不能使用_from_config，因为它不会传递额外的kwargs
        self.visual = CustomQwen2_VisionTransformerPretrainedModel(
            config.vision_config,
            mask_windows_granularity_size=mask_windows_granularity_size
        )

        # VLMCache runtime state.
        self.use_image_segmentation = my_cache_config.get("use_image_segmentation", "False")
        self.cache_mode = normalize_cache_mode(my_cache_config.get("cache_mode", CACHE_MODE_WRITE_ONLY))
        self.similarity_threshold = my_cache_config.get("similarity_threshold", 0)
        self.method_type = normalize_method_type(my_cache_config.get("method_type", "vlmcache"))
        self.pooling_type = my_cache_config.get("pooling_type", "avg")

        self.controller = None

        # 轻量 query_key 只在读/写缓存时需要；read_only 是纯双流 ViT baseline。
        requested_lightweight_query_key = my_cache_config.get("use_lightweight_query_key", False)
        self.cache_uses_query_key = cache_mode_reads_cache(self.cache_mode) or cache_mode_writes_cache(self.cache_mode)
        self.use_lightweight_query_key = requested_lightweight_query_key and self.cache_uses_query_key
        self.query_key_extractor = None

        if self.use_lightweight_query_key:
            from ..lightweight_query_key_extractor import create_query_key_extractor
            extractor_type = my_cache_config.get("query_key_extractor_type", "resnet18")
            self.query_key_extractor = create_query_key_extractor(
                extractor_type=extractor_type,
                output_dim=None,  # 使用backbone原生特征维度（推荐）
                target_size=None,
                patch_size=config.vision_config.patch_size,
                spatial_merge_size=config.vision_config.spatial_merge_size,
                pretrained=True,
                freeze_backbone=True,
                pooling_type = self.pooling_type
            )
            self.query_key_extractor.eval()
            print(f"Initialized lightweight query_key extractor: {extractor_type} (native feature dim)")

        # flexible_route 只在轻量 query_key 时启用。
        self.is_flexible_route = my_cache_config.get("is_flexible_route", False)
        if self.is_flexible_route and not requested_lightweight_query_key:
            raise ValueError("is_flexible_route requires use_lightweight_query_key=True")
        if self.is_flexible_route:
            print(f"Flexible route enabled: cache miss will fallback to native Qwen2VL forward")

        self.stats = new_vlmcache_stats()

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
        # 接收外部传入的标志和mask
        use_image_segmentation: bool = True,
        is_foreground_mask: Optional[torch.Tensor] = None, # 直接接收已经处理好的 mask
        raw_image_tensor: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, Qwen2VLCausalLMOutputWithPast]:

        # flexible_route 未命中时需要原始 attention_mask 回退 native。
        original_attention_mask = attention_mask

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        flexible_route_payload = None
        precomputed_cache_lookup = None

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
                pixel_values = pixel_values.type(self.visual.get_dtype())

                if (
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
                            print("[Flexible Route] Cache miss detected - falling back to native Qwen2-VL forward before split ViT")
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
                        image_mask = (
                            (input_ids == self.config.image_token_id)
                            .unsqueeze(-1)
                            .expand_as(inputs_embeds)
                            .to(inputs_embeds.device)
                        )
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

                    n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                    n_image_features = image_embeds.shape[0]
                    if n_image_tokens != n_image_features:
                        raise ValueError(
                            f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                        )
                    image_mask = (
                        (input_ids == self.config.image_token_id)
                        .unsqueeze(-1)
                        .expand_as(inputs_embeds)
                        .to(inputs_embeds.device)
                    )
                    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.get_dtype())
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )
                video_mask = (
                    (input_ids == self.config.video_token_id)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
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
                    input_ids, image_grid_thw, video_grid_thw, attention_mask
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = cache_position[0] + self.rope_deltas if cache_position is not None else 0
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                    delta = delta.to(position_ids.device)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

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
        if use_image_segmentation and pixel_values is not None:
            inputs_embeds, position_ids, attention_mask = reorder_vlmcache_image_tokens(
                input_ids=input_ids,
                image_token_id=self.config.image_token_id,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                final_is_foreground_mask=final_is_foreground_mask,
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
                print(f"[Flexible Route] Cache miss detected - Falling back to native Qwen2VL forward")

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


        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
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

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen2VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )
