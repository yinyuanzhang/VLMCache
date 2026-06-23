"""Qwen2.5-VL processor adapter for VLMCache.

相对官方 processor，这里只扩展三件事：
1. 支持传入 `masks`，并使用与图片一致的 patch 处理流程；
2. 返回 mask_inputs，供视觉塔构造前景/背景 logical patch mask；
3. 保留 resize 后、patchify 前的原始图像 tensor，用于轻量 query_key。
"""

from typing import List, Union
import torch
import numpy as np
from PIL import Image

# 从 transformers 库导入必要的基类和原始处理器
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput, VideoInput
from transformers.processing_utils import ProcessingKwargs, Unpack, VideosKwargs
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput


from transformers.models.qwen2_5_vl.processing_qwen2_5_vl import Qwen2_5_VLProcessor as OriginalQwen2_5_VLProcessor


# 保持原始的 Kwargs 定义不变
class Qwen2_5_VLVideosProcessorKwargs(VideosKwargs, total=False):
    fps: Union[List[float], float]

class Qwen2_5_VLProcessorKwargs(ProcessingKwargs, total=False):
    videos_kwargs: Qwen2_5_VLVideosProcessorKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
        },
        "videos_kwargs": {"fps": 2.0},
    }

class CustomQwen2_5_VLProcessor(OriginalQwen2_5_VLProcessor):
    """
    自定义的 Qwen2.5-VL 处理器，继承自原始处理器，并仅在 __call__ 方法中添加 masks 参数，
    并将原始 masks 数据包含在返回的 BatchFeature 中。
    可以说，唯一的作用就是将masks与image进行了相同的patch处理。
    """
    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template)


    def __call__(
        self,
        images: ImageInput = None,
        text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
        videos: VideoInput = None,
        masks: ImageInput = None,
        **kwargs: Unpack[Qwen2_5_VLProcessorKwargs],
    ) -> BatchFeature:
        """
        主方法，用于为模型准备一个或多个序列和图像。
        支持 masks 参数，并将原始 masks 数据包含在返回的 BatchFeature 中。
        """
        output_kwargs = self._merge_kwargs(
            Qwen2_5_VLProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        if images is not None:
            # 处理图像（标准流程）
            image_inputs = self.image_processor(images=images, videos=None, **output_kwargs["images_kwargs"])

            # 处理mask（禁用normalize和rescale）
            mask_processing_kwargs = output_kwargs["images_kwargs"].copy()
            mask_processing_kwargs["do_normalize"] = False
            mask_processing_kwargs["do_rescale"] = False
            mask_inputs = self.image_processor(images=masks, videos=None, **mask_processing_kwargs)

            # 保存 resize 后、patchify 前的原始图像 tensor。
            if not isinstance(images, list):
                images = [images]

            raw_image_list = []
            for img in images:
                if isinstance(img, str):
                    img = Image.open(img).convert('RGB')
                elif not isinstance(img, Image.Image):
                    # 如果是其他格式，转换为PIL
                    if isinstance(img, np.ndarray):
                        img = Image.fromarray(img)

                # 手动resize（使用与processor相同的逻辑）
                from qwen_vl_utils import smart_resize
                min_pixels = output_kwargs["images_kwargs"].get("min_pixels", self.image_processor.min_pixels)
                max_pixels = output_kwargs["images_kwargs"].get("max_pixels", self.image_processor.max_pixels)

                h, w = img.height, img.width
                resized_h, resized_w = smart_resize(h, w, factor=self.image_processor.patch_size * self.image_processor.merge_size,
                                                     min_pixels=min_pixels, max_pixels=max_pixels)
                img_resized = img.resize((resized_w, resized_h), resample=Image.BICUBIC)

                # 转换为tensor [C, H, W]，范围 [0, 1]
                img_array = np.array(img_resized).astype(np.float32) / 255.0
                img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)  # [H, W, C] -> [C, H, W]
                raw_image_list.append(img_tensor)

            # Stack成batch
            raw_image_tensor = torch.stack(raw_image_list, dim=0) if len(raw_image_list) > 1 else raw_image_list[0].unsqueeze(0)

            image_grid_thw = image_inputs["image_grid_thw"]
        else:
            image_inputs = {}
            raw_image_tensor = None
            image_grid_thw = None

        if videos is not None:
            videos_inputs = self.image_processor(images=None, videos=videos, **output_kwargs["images_kwargs"])
            video_grid_thw = videos_inputs["video_grid_thw"]

            fps = output_kwargs["videos_kwargs"].pop("fps", 2.0)
            if isinstance(fps, (int, float)):
                second_per_grid_ts = [self.image_processor.temporal_patch_size / fps] * len(video_grid_thw)
            elif hasattr(fps, "__len__") and len(fps) == len(video_grid_thw):
                second_per_grid_ts = [self.image_processor.temporal_patch_size / tmp for tmp in fps]
            else:
                raise ValueError(
                    f"The length of fps ({len(fps) if hasattr(fps, '__len__') else fps}) must be equal to the length of video_grid_thw ({len(video_grid_thw)}) or fps should be a single number."
                )
            videos_inputs.update({"second_per_grid_ts": second_per_grid_ts})

        else:
            videos_inputs = {}
            video_grid_thw = None

        if not isinstance(text, list):
            text = [text]

        if image_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    if index >= len(image_grid_thw):
                        raise IndexError(f"Not enough image_grid_thw entries for image token {index}. Check your input images.")
                    text[i] = text[i].replace(
                        self.image_token,
                        "<|placeholder|>" * (image_grid_thw[index].prod() // merge_length),
                        1,
                    )
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)

        if video_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.video_token in text[i]:
                    if index >= len(video_grid_thw):
                        raise IndexError(f"Not enough video_grid_thw entries for video token {index}. Check your input videos.")
                    text[i] = text[i].replace(
                        self.video_token,
                        "<|placeholder|>" * (video_grid_thw[index].prod() // merge_length),
                        1,
                    )
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.video_token)

        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        # 构建最终的 BatchFeature，并额外保留 raw_image_tensor。
        final_data = {**text_inputs, **image_inputs, **videos_inputs}

        # 添加原始图像tensor（如果存在）
        if raw_image_tensor is not None:
            final_data['raw_image_tensor'] = raw_image_tensor

        return BatchFeature(data=final_data), mask_inputs
