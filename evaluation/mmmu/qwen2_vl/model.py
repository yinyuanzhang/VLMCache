from __future__ import annotations

import os
import warnings
import math
import logging
import re

import torch

from .base import BaseModel
from .prompt import Qwen2VLPromptMixin
from .util import get_rank_and_world_size, get_gpu_memory, auto_split_flag, listinstr

from PIL import Image
from typing import List, Optional
from .yolo_segmentor import YOLOSegmentor
from vlmcache.config import (
    METHOD_NATIVE,
    METHOD_VLMCACHE,
    VLMCACHE_ABLATION_CURRENT,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
    VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL,
    VLMCACHE_ABLATION_NATIVE_VIT_ORIGINAL_ORDER,
    build_vlmcache_runtime_config,
    cache_mode_reads_cache,
    cache_mode_writes_cache,
    describe_cache_mode,
    get_query_key_dim,
    normalize_cache_mode,
    normalize_dataset_name,
    normalize_method_type,
    normalize_vlmcache_ablation_mode,
    resolve_yolo_model_path,
)

def ensure_image_url(image: str) -> str:
    prefixes = ['http://', 'https://', 'file://', 'data:image;']
    if any(image.startswith(prefix) for prefix in prefixes):
        return image
    if os.path.exists(image):
        return 'file://' + image
    raise ValueError(f'Invalid image: {image}')


def ensure_video_url(video: str) -> str:
    prefixes = ['http://', 'https://', 'file://', 'data:video;']
    if any(video.startswith(prefix) for prefix in prefixes):
        return video
    if os.path.exists(video):
        return 'file://' + video
    raise ValueError(f'Invalid video: {video}')


def split_model():
    device_map = {}

    total_gpus = torch.cuda.device_count()
    rank, world_size = get_rank_and_world_size()
    num_gpus = total_gpus // world_size
    # + 8 is virtual layers for the memory of visual
    num_layers = 80 + 8
    num_layers_per_gpu = math.ceil(num_layers / num_gpus)
    num_layers_per_gpu = [num_layers_per_gpu] * num_gpus
    num_layers_per_gpu[0] -= 6
    num_layers_per_gpu[-1] -= 2
    layer_cnt = 0

    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'model.layers.{layer_cnt}'] = rank + i * world_size
            layer_cnt += 1

    last_gpu = rank + (num_gpus - 1) * world_size
    device_map['visual'] = rank
    device_map['model.embed_tokens'] = rank
    device_map['model.norm'] = last_gpu
    device_map['model.rotary_emb'] = last_gpu
    device_map['lm_head'] = last_gpu
    return device_map


class Qwen2VLChat(Qwen2VLPromptMixin, BaseModel):
    INSTALL_REQ = False
    INTERLEAVE = True
    VIDEO_LLM = True

    @staticmethod
    def _load_trainable_delta(model: torch.nn.Module, checkpoint_path: str) -> None:
        path = os.path.expanduser(checkpoint_path)
        if not os.path.exists(path):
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
        print(f"Loaded VLMCache trainable delta from {path} ({len(state_dict)} tensors)")

    def __init__(
        self,
        model_path: str,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_new_tokens=2048,
        top_p=0.001,
        top_k=1,
        temperature=0.01,
        repetition_penalty=1.0,
        use_custom_prompt: bool = True,
        system_prompt: str | None = None,
        post_process: bool = False,  # if True, will try to only extract stuff in the last \boxed{}.
        verbose: bool = False,
        use_image_segmentation: bool = False,
        cache_mode: str | None = None,
        dataset: str | None = None,
        method_type: str = "native",  # "native", "vlmcache"；兼容旧名 "segmentation-cache"
        yolo_model_path: str | None = None,
        cache_root: str | None = None,
        # VLMCache query_key 参数
        use_lightweight_query_key: bool = True,  # 是否启用轻量级query_key提取器
        query_key_extractor_type: str = "resnet18",  # query_key提取器类型
        pooling_type: str = "avg",  # 池化类型：avg, max, avg_max
        similarity_threshold: float = 0.5,  # 相似度阈值
        is_flexible_route: bool = False,  # 是否启用灵活路由（仅在轻量级query_key时有效）
        mask_windows_granularity_size: int = 4,  # 窗口粒度大小，用于mask聚合
        vlmcache_ablation_mode: str = VLMCACHE_ABLATION_CURRENT,  # 只用于 read_only 偏移来源消融
        vlmcache_halo_radius: int = 0,  # Qwen2.5-VL read_only 前景 ViT 的背景上下文窗口半径
        vlmcache_exchange_enabled: bool = False,  # split ViT 后让前景 token 查询背景 token 的轻量模块
        vlmcache_exchange_num_heads: int = 8,
        vlmcache_exchange_dropout: float = 0.0,
        vlmcache_exchange_gate_init: float = 0.0,
        vlmcache_exchange_max_bg_tokens: int = 0,
        vlmcache_exchange_zero_init_output: bool = False,
        vlmcache_exchange_checkpoint_path: str | None = None,
        vlmcache_exchange_init_source: str = "random",
        vlmcache_visual_refine_enabled: bool = False,
        vlmcache_visual_refine_gate_init: float = 0.1,
        vlmcache_visual_refine_init_source: str = "last_block",
        vlmcache_visual_exchange_enabled: bool = False,
        vlmcache_visual_exchange_layers: str = "fullatt",
        vlmcache_visual_exchange_num_heads: int = 16,
        vlmcache_visual_exchange_dropout: float = 0.0,
        vlmcache_visual_exchange_gate_init: float = 0.0,
        vlmcache_visual_exchange_max_bg_tokens: int = 0,
        vlmcache_visual_exchange_zero_init_output: bool = False,
        vlmcache_visual_exchange_init_source: str = "vit_same",
        vlmcache_query_aware_target_route: bool = False,
        vlmcache_low_margin_route: bool = False,
        vlmcache_low_margin_threshold: float = 1.0,
        vlmcache_low_margin_fallback: str = VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST,
        vlmcache_trainable_delta_path: str | None = None,
    ):
        super().__init__(use_custom_prompt=use_custom_prompt)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.generate_kwargs = dict(
            max_new_tokens=max_new_tokens,
            top_p=top_p,
            top_k=top_k,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        self.system_prompt = system_prompt
        self.verbose = verbose
        self.post_process = post_process
        self.fps = 2.0
        self.nframe = 64
        self.FRAME_FACTOR = 2
        rank, world_size = get_rank_and_world_size()
        assert model_path is not None
        self.model_path = model_path
        self.method_type = normalize_method_type(method_type)
        self.cache_mode = normalize_cache_mode(cache_mode)
        self.dataset = normalize_dataset_name(dataset)
        self.vlmcache_ablation_mode = normalize_vlmcache_ablation_mode(vlmcache_ablation_mode)
        self.vlmcache_halo_radius = int(vlmcache_halo_radius)
        if self.vlmcache_halo_radius < 0:
            raise ValueError("vlmcache_halo_radius must be >= 0")
        self.yolo_model_path = (
            resolve_yolo_model_path(self.dataset, yolo_model_path)
            if self.method_type == METHOD_VLMCACHE
            else None
        )
        self.yolo_segmentor = None

        # VLMCache 运行配置集中在 vlmcache.config 中构造，避免 cache 路径、
        # query_key 维度和窗口粒度分散在模型加载逻辑里。
        self.vlmcache_config = build_vlmcache_runtime_config(
            model_path=self.model_path,
            dataset=self.dataset,
            method_type=self.method_type,
            cache_mode=self.cache_mode,
            similarity_threshold=similarity_threshold,
            use_lightweight_query_key=use_lightweight_query_key,
            query_key_extractor_type=query_key_extractor_type,
            pooling_type=pooling_type,
            is_flexible_route=is_flexible_route,
            mask_windows_granularity_size=mask_windows_granularity_size,
            vlmcache_ablation_mode=self.vlmcache_ablation_mode,
            vlmcache_halo_radius=self.vlmcache_halo_radius,
            vlmcache_exchange_enabled=vlmcache_exchange_enabled,
            vlmcache_exchange_num_heads=vlmcache_exchange_num_heads,
            vlmcache_exchange_dropout=vlmcache_exchange_dropout,
            vlmcache_exchange_gate_init=vlmcache_exchange_gate_init,
            vlmcache_exchange_max_bg_tokens=vlmcache_exchange_max_bg_tokens,
            vlmcache_exchange_zero_init_output=vlmcache_exchange_zero_init_output,
            vlmcache_exchange_checkpoint_path=vlmcache_exchange_checkpoint_path,
            vlmcache_exchange_init_source=vlmcache_exchange_init_source,
            vlmcache_visual_refine_enabled=vlmcache_visual_refine_enabled,
            vlmcache_visual_refine_gate_init=vlmcache_visual_refine_gate_init,
            vlmcache_visual_refine_init_source=vlmcache_visual_refine_init_source,
            vlmcache_visual_exchange_enabled=vlmcache_visual_exchange_enabled,
            vlmcache_visual_exchange_layers=vlmcache_visual_exchange_layers,
            vlmcache_visual_exchange_num_heads=vlmcache_visual_exchange_num_heads,
            vlmcache_visual_exchange_dropout=vlmcache_visual_exchange_dropout,
            vlmcache_visual_exchange_gate_init=vlmcache_visual_exchange_gate_init,
            vlmcache_visual_exchange_max_bg_tokens=vlmcache_visual_exchange_max_bg_tokens,
            vlmcache_visual_exchange_zero_init_output=vlmcache_visual_exchange_zero_init_output,
            vlmcache_visual_exchange_init_source=vlmcache_visual_exchange_init_source,
            vlmcache_query_aware_target_route=vlmcache_query_aware_target_route,
            vlmcache_low_margin_route=vlmcache_low_margin_route,
            vlmcache_low_margin_threshold=vlmcache_low_margin_threshold,
            vlmcache_low_margin_fallback=vlmcache_low_margin_fallback,
            cache_root=cache_root,
        )
        self.use_image_segmentation = self.vlmcache_config.use_image_segmentation
        self.vlmcache_query_aware_target_route = self.vlmcache_config.vlmcache_query_aware_target_route
        self.vlmcache_low_margin_route = self.vlmcache_config.vlmcache_low_margin_route
        self.vlmcache_low_margin_threshold = self.vlmcache_config.vlmcache_low_margin_threshold
        self.vlmcache_low_margin_fallback = self.vlmcache_config.vlmcache_low_margin_fallback
        self.vlmcache_trainable_delta_path = vlmcache_trainable_delta_path
        self._yes_token_ids: list[int] | None = None
        self._no_token_ids: list[int] | None = None
        my_cache_config = self.vlmcache_config.to_generation_config()

        print(f"[推理配置] method={self.method_type}, cache_mode={self.cache_mode}, dataset={self.dataset}")
        if self.method_type == METHOD_VLMCACHE:
            print(f"[VLMCache检测器] {self.yolo_model_path}")
            print(f"[VLMCache模式说明] {describe_cache_mode(self.cache_mode)}")
            print(f"[VLMCache缓存路径] {self.vlmcache_config.path}")
            if self.vlmcache_ablation_mode != VLMCACHE_ABLATION_CURRENT:
                print(f"[VLMCache消融模式] {self.vlmcache_ablation_mode}")
            if self.vlmcache_halo_radius > 0:
                print(f"[VLMCache Halo] radius={self.vlmcache_halo_radius} window(s)")
            if self.vlmcache_config.vlmcache_exchange_enabled:
                print(
                    "[VLMCache Exchange] "
                    f"heads={self.vlmcache_config.vlmcache_exchange_num_heads}, "
                    f"gate_init={self.vlmcache_config.vlmcache_exchange_gate_init}, "
                    f"max_bg_tokens={self.vlmcache_config.vlmcache_exchange_max_bg_tokens}, "
                    f"zero_init_output={self.vlmcache_config.vlmcache_exchange_zero_init_output}"
                )
                if self.vlmcache_config.vlmcache_exchange_checkpoint_path:
                    print(f"[VLMCache Exchange权重] {self.vlmcache_config.vlmcache_exchange_checkpoint_path}")
            if self.vlmcache_config.vlmcache_visual_exchange_enabled:
                print(
                    "[VLMCache Visual Exchange] "
                    f"layers={self.vlmcache_config.vlmcache_visual_exchange_layers}, "
                    f"heads={self.vlmcache_config.vlmcache_visual_exchange_num_heads}, "
                    f"gate_init={self.vlmcache_config.vlmcache_visual_exchange_gate_init}, "
                    f"init_source={self.vlmcache_config.vlmcache_visual_exchange_init_source}"
                )
            if self.vlmcache_query_aware_target_route:
                print("[VLMCache Query-aware Route] target miss -> native_vit_bg_first")
            if self.vlmcache_low_margin_route:
                print(
                    "[VLMCache Low-margin Route] "
                    f"target miss + abs(yes-no margin)<{self.vlmcache_low_margin_threshold} "
                    f"-> {self.vlmcache_low_margin_fallback}"
                )

        MODEL_CLS = None

        from transformers import (
            AutoConfig,
            AutoProcessor,
            AutoTokenizer,
            Qwen2VLProcessor,
        )

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        is_qwen2_5_vl = (
            getattr(config, "model_type", None) == "qwen2_5_vl"
            or listinstr(['2.5', '2_5', 'qwen25'], model_path.lower())
        )
        if self.vlmcache_config.vlmcache_exchange_enabled and not is_qwen2_5_vl:
            raise NotImplementedError("vlmcache_exchange is currently implemented for Qwen2.5-VL only.")
        if self.vlmcache_config.vlmcache_visual_exchange_enabled and not is_qwen2_5_vl:
            raise NotImplementedError("vlmcache_visual_exchange is currently implemented for Qwen2.5-VL only.")

        if self.method_type == METHOD_VLMCACHE:
            self.yolo_segmentor = YOLOSegmentor(self.dataset, self.yolo_model_path)

            if is_qwen2_5_vl:
                from .qwen25vl.custom_processor import CustomQwen2_5_VLProcessor as CUSTOM_PROCESSOR_CLS
                BASE_PROCESSOR_CLS =  AutoProcessor
                from .qwen25vl.custom_qwen_generation import CustomQwen2_5_VLForConditionalGeneration as CUSTOM_MODEL_CLS
                print("Configuration set for VLMCache Qwen2.5-VL.")
            else:
                from .qwen2vl.custom_processor import CustomQwen2_VLProcessor as CUSTOM_PROCESSOR_CLS
                BASE_PROCESSOR_CLS =  Qwen2VLProcessor
                from .qwen2vl.custom_qwen_generation import CustomQwen2_VLForConditionalGeneration as CUSTOM_MODEL_CLS
                print("Configuration set for VLMCache Qwen2-VL.")

            # 统一的处理器初始化
            original_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            base_processor = BASE_PROCESSOR_CLS.from_pretrained(model_path, trust_remote_code=True)

            self.processor = CUSTOM_PROCESSOR_CLS(
                image_processor=base_processor.image_processor,
                tokenizer=original_tokenizer,
                chat_template=original_tokenizer.chat_template,
            )
            print(f"Loaded {self.processor.__class__.__name__} for {model_path}")

            attn_implementation = "flash_attention_2"
            if (
                self.vlmcache_ablation_mode == VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL
                or self.vlmcache_low_margin_fallback == VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST_ORIGINAL_CAUSAL
            ):
                # flash-attn 路径不能可靠表达任意 4D additive mask；该模式是诊断消融，
                # 为了严格验证 causal-mask 偏移来源，强制使用 eager attention。
                attn_implementation = "eager"
                print("[VLMCache消融模式] original-causal mask requires eager attention")

            my_custom_model = CUSTOM_MODEL_CLS.from_pretrained(
                model_path,
                my_cache_config=my_cache_config,
                torch_dtype=torch.bfloat16,
                config=config,
                attn_implementation=attn_implementation,
                trust_remote_code=True
            )
            if hasattr(my_custom_model, "prepare_vlmcache_exchange_after_pretrained_load"):
                my_custom_model.prepare_vlmcache_exchange_after_pretrained_load()
            if self.vlmcache_trainable_delta_path:
                self._load_trainable_delta(my_custom_model, self.vlmcache_trainable_delta_path)
            print(f"Instantiated {my_custom_model.__class__.__name__} from pretrained weights.")

            # 统一的设备映射逻辑
            gpu_mems = get_gpu_memory()
            max_gpu_mem = max(gpu_mems) if gpu_mems else -1
            assert max_gpu_mem > 0, "No GPU memory detected or it's not positive."

            if '72b' in self.model_path.lower() or '32b' in self.model_path.lower():
                device_map_arg = split_model()
            elif auto_split_flag():
                assert world_size == 1, 'AUTO_SPLIT only supports world_size=1 for this model size.'
                device_map_arg = 'auto'
            else:
                device_map_arg = 'cuda'

            # 应用设备映射
            if isinstance(device_map_arg, dict):
                from accelerate import dispatch_model
                my_custom_model = dispatch_model(my_custom_model, device_map=device_map_arg)
                print("Custom model dispatched across multiple devices.")
            elif device_map_arg == 'auto':
                # from_pretrained 已经完成权重加载；这里不能 .to("auto")。
                # 对当前推理脚本，auto_split_flag 只表示自动选择可用单卡。
                my_custom_model.to('cuda')
                print("Custom model moved to 'cuda' (auto device request).")
            else:
                my_custom_model.to(device_map_arg)
                print(f"Custom model moved to '{device_map_arg}'.")

            self.model = my_custom_model # .to(torch.bfloat16) 已在from_pretrained中处理
            self.model.eval()
            print(f"Loaded and prepared {self.method_type} model for {model_path}")


        else:
            if is_qwen2_5_vl:
                from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
                MODEL_CLS = Qwen2_5_VLForConditionalGeneration
                self.processor = AutoProcessor.from_pretrained(model_path)
            else:
                from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
                MODEL_CLS = Qwen2VLForConditionalGeneration
                self.processor = Qwen2VLProcessor.from_pretrained(model_path)

            gpu_mems = get_gpu_memory()
            max_gpu_mem = max(gpu_mems) if gpu_mems != [] else -1
            assert max_gpu_mem > 0

            # If only one process and GPU memory is less than 40GB
            if '72b' in self.model_path.lower() or '32b' in self.model_path.lower():
                self.model = MODEL_CLS.from_pretrained(
                    model_path, torch_dtype='auto', device_map=split_model(), attn_implementation='flash_attention_2'
                )
                self.model.eval()
            elif auto_split_flag():
                assert world_size == 1, 'Only support world_size == 1 when AUTO_SPLIT is set for non-72B Qwen2-VL'
                # Will Use All GPUs to run one model
                self.model = MODEL_CLS.from_pretrained(
                    model_path, torch_dtype='auto', device_map='auto', attn_implementation='flash_attention_2'
                )
            else:
                self.model = MODEL_CLS.from_pretrained(
                    model_path, torch_dtype='auto', device_map='cuda:0', attn_implementation='flash_attention_2'
                )
                self.model.eval()

        # 统一的缓存初始化逻辑（放在所有模型加载完成后）
        self.faiss_cache = None
        self.similarity_threshold = similarity_threshold

        if self.method_type == METHOD_VLMCACHE and (
            cache_mode_reads_cache(self.cache_mode) or cache_mode_writes_cache(self.cache_mode)
        ):
            from vlmcache.cache import FaissBackgroundCache

            from transformers import AutoConfig
            cache_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

            # 轻量 query_key 使用 extractor 维度；关闭后回到 ViT/LLM hidden size。
            use_lightweight = self.vlmcache_config.use_lightweight_query_key
            if use_lightweight:
                extractor_type = self.vlmcache_config.query_key_extractor_type
                pooling_type = self.vlmcache_config.pooling_type

                key_dim = get_query_key_dim(extractor_type, pooling_type)
                print(f"Using lightweight query_key with {extractor_type} + {pooling_type} (key_dim={key_dim})")
            else:
                key_dim = cache_config.hidden_size
                print(f"Using VIT-based query_key (key_dim={key_dim})")

            self.faiss_cache = FaissBackgroundCache(
                key_dim=key_dim,
                cache_file_path=self.vlmcache_config.path
            )
            print(f"{self.method_type} method: cache system initialized")

            self.model.controller = self                    

        torch.cuda.empty_cache()

    def set_temp_cache_mode(self, cache_mode):
        """设置cache_mode，用于动态切换缓存模式"""
        cache_mode = normalize_cache_mode(cache_mode)
        self.cache_mode = cache_mode
        if hasattr(self.model, 'cache_mode'):
            self.model.cache_mode = cache_mode
            print(f"Cache_mode set to: {cache_mode}")
        else:
            print("Model does not support cache_mode setting")


    def _prepare_content(self, inputs: list[dict[str, str]], dataset: str | None = None) -> list[dict[str, str]]:
        """
        inputs list[dict[str, str]], each dict has keys: ['type', 'value']
        """
        content = []
        for s in inputs:
            if s['type'] == 'image':
                item = {'type': 'image', 'image': ensure_image_url(s['value'])}
                if dataset == 'OCRBench':
                    item['min_pixels'] = 10 * 10 * 28 * 28
                    warnings.warn(f"OCRBench dataset uses custom min_pixels={item['min_pixels']}")
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
                else:
                    if self.min_pixels is not None:
                        item['min_pixels'] = self.min_pixels
                    if self.max_pixels is not None:
                        item['max_pixels'] = self.max_pixels
            elif s['type'] == 'video':
                item = {'type': 'video', 'video': ensure_video_url(s['value'])}
                if self.fps is not None:
                    item['fps'] = self.fps
                elif self.nframe is not None:
                    import cv2
                    video = cv2.VideoCapture(s['value'])
                    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                    video.release()
                    if frame_count < self.nframe:
                        new_frame_count = frame_count // self.FRAME_FACTOR * self.FRAME_FACTOR
                        print(f"use {new_frame_count} for {s['value']}")
                        item['nframes'] = new_frame_count
                    else:
                        item['nframes'] = self.nframe
            elif s['type'] == 'text':
                item = {'type': 'text', 'text': s['value']}
            else:
                raise ValueError(f"Invalid message type: {s['type']}, {s}")
            content.append(item)
        return content


    def _generate_and_process_mask(self, pil_image: Image.Image, save_path="./segmentation_vis.png") -> Optional[List[Image.Image]]:
            """
            使用 YOLOv8 生成掩码，合并并转换为 PIL.Image 格式。
            返回一个包含合并后掩码 PIL Image 的列表。
            """
            if self.yolo_segmentor is None:
                return None

            # 将 save_path 传递给 YOLOSegmentor 的方法进行可视化
            masks = self.yolo_segmentor.generate_mask(pil_image, save_path=save_path)            
            return masks

    @staticmethod
    def _extract_pope_target_class(question: str) -> str | None:
        first_line = question.split("\n", 1)[0].lower().strip().rstrip("?")
        match = re.search(r"is there (?:a|an) (.*?) in the image", first_line)
        if not match:
            return None
        return match.group(1).strip()

    @staticmethod
    def _target_class_detected(target: str | None, detected_classes: set[str]) -> bool:
        if not target:
            return False
        forms = {target, target.rstrip("s")}
        if target.endswith("ies"):
            forms.add(target[:-3] + "y")
        for detected in detected_classes:
            detected = detected.lower()
            if detected in forms or detected.rstrip("s") in forms:
                return True
        return False

    def _set_runtime_vlmcache_ablation_mode(self, mode: str) -> None:
        self.vlmcache_ablation_mode = normalize_vlmcache_ablation_mode(mode)
        if hasattr(self.model, "vlmcache_ablation_mode"):
            self.model.vlmcache_ablation_mode = self.vlmcache_ablation_mode

    def _maybe_apply_query_aware_target_route(self, question: str) -> None:
        if not self.vlmcache_query_aware_target_route:
            self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_CURRENT)
            return
        if self.dataset != "pope":
            self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_CURRENT)
            return
        target = self._extract_pope_target_class(question)
        detected_classes = getattr(self.yolo_segmentor, "last_detected_classes", set())
        target_detected = self._target_class_detected(target, detected_classes)
        if target and not target_detected:
            self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_NATIVE_VIT_BG_FIRST)
            print(
                "[VLMCache Query-aware Route] "
                f"target='{target}' not detected in {sorted(detected_classes)}; "
                "using native_vit_bg_first for this sample"
            )
        else:
            self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_CURRENT)
            if target:
                print(
                    "[VLMCache Query-aware Route] "
                    f"target='{target}' detected={target_detected}; using current halo path"
                )

    def _first_token_ids(self, variants: list[str]) -> list[int]:
        tokenizer = self.processor.tokenizer
        token_ids = set()
        for text in variants:
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if ids:
                token_ids.add(int(ids[0]))
        return sorted(token_ids)

    def _ensure_yes_no_token_ids(self) -> tuple[list[int], list[int]]:
        if self._yes_token_ids is None:
            self._yes_token_ids = self._first_token_ids(["Yes", "yes", " Yes", " yes"])
        if self._no_token_ids is None:
            self._no_token_ids = self._first_token_ids(["No", "no", " No", " no"])
        return self._yes_token_ids, self._no_token_ids

    @torch.inference_mode()
    def _score_yes_no_margin(self, inputs, generation_kwargs: dict) -> dict[str, float | str]:
        """计算下一 token 的 Yes/No logit margin，用于低置信度二阶段路由。

        这里只传 forward 真正接受的 VLMCache 参数，避免把 max_new_tokens/top_p
        等 generation 参数误传给 forward。
        """
        yes_ids, no_ids = self._ensure_yes_no_token_ids()
        forward_kwargs = {}
        if "is_foreground_mask" in generation_kwargs:
            forward_kwargs["is_foreground_mask"] = generation_kwargs["is_foreground_mask"]

        outputs = self.model(
            **inputs,
            use_cache=False,
            return_dict=True,
            **forward_kwargs,
        )
        logits = outputs.logits[0, -1].float()
        yes_logit = float(logits[yes_ids].max().item())
        no_logit = float(logits[no_ids].max().item())
        margin = yes_logit - no_logit
        del outputs
        torch.cuda.empty_cache()
        return {
            "yes_logit": yes_logit,
            "no_logit": no_logit,
            "margin": margin,
            "pred": "yes" if margin >= 0 else "no",
        }

    def _maybe_apply_low_margin_route(self, question: str, inputs, generation_kwargs: dict) -> None:
        if not self.vlmcache_low_margin_route:
            return
        self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_CURRENT)
        if "is_foreground_mask" not in generation_kwargs:
            return
        if self.dataset != "pope":
            return

        target = self._extract_pope_target_class(question)
        detected_classes = getattr(self.yolo_segmentor, "last_detected_classes", set())
        target_detected = self._target_class_detected(target, detected_classes)
        if not target or target_detected:
            print(
                "[VLMCache Low-margin Route] "
                f"target='{target}' detected={target_detected}; using current halo path"
            )
            return

        score = self._score_yes_no_margin(inputs, generation_kwargs)
        margin = float(score["margin"])
        if abs(margin) < self.vlmcache_low_margin_threshold:
            self._set_runtime_vlmcache_ablation_mode(self.vlmcache_low_margin_fallback)
            print(
                "[VLMCache Low-margin Route] "
                f"target='{target}' not detected in {sorted(detected_classes)}, "
                f"margin={margin:.4f}, pred={score['pred']}; "
                f"using {self.vlmcache_low_margin_fallback} for this sample"
            )
        else:
            print(
                "[VLMCache Low-margin Route] "
                f"target='{target}' not detected, margin={margin:.4f}, "
                "confidence above threshold; using current halo path"
            )

    def _extract_image_names(self, conversations: list) -> list:
        image_names = []
        for conv in conversations:
            if 'content' in conv and isinstance(conv['content'], list):
                for item in conv['content']:
                    if isinstance(item, dict) and 'type' in item and item['type'] == 'image':
                        path = item.get('image', '')
                        if path.startswith('file://'):
                            path = path[7:]
                        
                        if path:
                            # 规范化并分割路径
                            normalized_path = os.path.normpath(path)
                            path_components = normalized_path.split(os.sep)
                            
                            # 确保路径至少有两部分
                            if len(path_components) >= 2:
                                # 取倒数第二项和最后一项
                                last_two_parts = [path_components[-2], path_components[-1]]
                                # 拼接成一个字符串，例如 'v1449_2.png'
                                joined_name = "_".join(last_two_parts)
                                image_names.append(joined_name)
                            else:
                                # 如果路径不足两部分，只取最后一项作为文件名
                                image_names.append(path_components[-1])
                                
        return image_names

    def generate_inner(self, message, dataset=None):
        try:
            from qwen_vl_utils import process_vision_info
        except Exception as err:
            logging.critical("qwen_vl_utils not found, please install it via 'pip install qwen-vl-utils'")
            raise err

        messages = []
        if self.system_prompt is not None:
            messages.append({'role': 'system', 'content': self.system_prompt})
        messages.append({'role': 'user', 'content': self._prepare_content(message, dataset=dataset)})
        if self.verbose:
            print(f'\033[31m{messages}\033[0m')

        generation_kwargs = dict(self.generate_kwargs)
        question_text = messages[-1]['content'][-1]['text']
        text = self.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)   # <|vision_start|><|image_pad|><|vision_end|> 视觉占位符
        images, videos = process_vision_info([messages])  # resize(PIL.Image e.g., 2072,504)
        

        # 根据 method_type 选择不同的处理逻辑
        masks = None
        if self.method_type == METHOD_NATIVE:
            # 原生方法：不进行图像分割，直接处理
            inputs = self.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
            print(f"Using native method - no segmentation")
            
        elif self.method_type == METHOD_VLMCACHE:
            # 图像分割逻辑
            if images: 
                if len(images) > 1:
                    print("Warning: Too many images, using first image only")

                original_image_name = self._extract_image_names(messages)
                base_dir = "./segment"
                os.makedirs(base_dir, exist_ok=True)
                original_image_name = original_image_name[0]
                file_name_without_ext, _ = os.path.splitext(original_image_name)
                base_dir = os.path.join(base_dir, self.dataset, self.method_type)
                os.makedirs(base_dir, exist_ok=True)
                save_path = os.path.join(base_dir, f"segmentation_vis_{file_name_without_ext}.png")

                first_image = images[0]
                masks = self._generate_and_process_mask(first_image, save_path)
                print(f"Using {self.method_type} method - segmentation enabled")
                self._maybe_apply_query_aware_target_route(question_text)
                
                if masks:
                    inputs, mask_inputs = self.processor(text=text, images=images, videos=videos, masks=masks, padding=True, return_tensors='pt')
                    if mask_inputs and 'pixel_values' in mask_inputs:
                        processed_row_mask_to_pass = (mask_inputs.pixel_values.any(dim=1)).int()

                        num_ones = torch.sum(processed_row_mask_to_pass).item()
                        num_zeros = len(processed_row_mask_to_pass) - num_ones
                        total_elements = len(processed_row_mask_to_pass)
                        proportion_ones = num_ones / total_elements
                        print(f"Number of foreground in processed_row_mask: {num_ones}")
                        print(f"Number of background in processed_row_mask: {num_zeros}")
                        print(f"Proportion of foreground: {proportion_ones:.4f}")

                        is_foreground_mask = (mask_inputs.pixel_values == 1).any(dim=1)
                        generation_kwargs['is_foreground_mask'] = is_foreground_mask
                else:
                    inputs = self.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
            else:
                inputs = self.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
                print("Image segmentation enabled but no images found. Using standard processing.")
            
        else:
            raise ValueError(f"Unknown method_type: {self.method_type}")

        inputs = inputs.to('cuda')
        # self.model.to('cuda')

        if self.method_type == METHOD_VLMCACHE:
            self._maybe_apply_low_margin_route(question_text, inputs, generation_kwargs)

        try:
            generated_ids = self.model.generate(
                **inputs,
                do_sample=False,
                **generation_kwargs,
            )
        finally:
            if self.vlmcache_low_margin_route:
                self._set_runtime_vlmcache_ablation_mode(VLMCACHE_ABLATION_CURRENT)
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        out = self.processor.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        response = out[0]
        
        if self.post_process:
            resp = response.split('\\boxed{')[-1]
            lt = len(resp)
            counter, end = 1, None
            for i in range(lt):
                if resp[i] == '{':
                    counter += 1
                elif resp[i] == '}':
                    counter -= 1
                if counter == 0:
                    end = i
                    break
                elif i == lt - 1:
                    end = lt
                    break
            if end is not None:
                response = resp[:end]

        if self.verbose:
            print(f'\033[32m{response}\033[0m')
        return response
