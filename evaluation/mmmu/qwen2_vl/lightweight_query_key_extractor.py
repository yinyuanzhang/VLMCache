"""
轻量级 Query Key 提取器 - 通用模块

用于从原始图像和前景/背景mask中提取query_key，用于缓存查询。
支持 Qwen2-VL 和 Qwen2.5-VL 两个版本。
支持ResNet、VGG和MobileNetV3预训练模型。

使用方法:
    from qwen2_vl.lightweight_query_key_extractor import create_query_key_extractor

    extractor = create_query_key_extractor(
        extractor_type="resnet18",  # 或 "mobilenet_v3_large"
        output_dim=1280,
        patch_size=14,
        spatial_merge_size=2  # Qwen2-VL和Qwen2.5-VL默认值均为2
    )

    query_key = extractor(raw_image_tensor, final_is_foreground_mask, grid_thw)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.transforms import Normalize
from typing import Optional, Tuple, Literal

from vlmcache.config import get_dataset_spec, normalize_dataset_name, resolve_yolo_model_path

# 定义允许的池化类型
PoolingType = Literal["max", "avg", "avg_max"]

class LightweightQueryKeyExtractor(nn.Module):
    """
    轻量级 Query Key 提取器基类

    核心功能：
    1. 接收原始图像 [B, C, H, W] 和 logical patch级别的mask
    2. 将mask映射回pixel级别
    3. 提取背景区域并padding
    4. 使用轻量级backbone提取特征
    5. 输出归一化的query_key
    """

    def __init__(
        self,
        output_dim: Optional[int] = None,
        target_size: int = 224,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        pooling_type: PoolingType = "max",        
    ):
        """
        Args:
            output_dim: query_key的输出维度。如果为None，则直接使用backbone的原生特征维度（推荐）
            target_size: padding后的目标图像尺寸
            patch_size: VIT的patch size (Qwen2-VL和Qwen2.5-VL默认为14)
            spatial_merge_size: VIT的spatial merge size (Qwen2-VL和Qwen2.5-VL默认为2，表示2×2个physical patches合并成1个logical patch)
        """
        super().__init__()
        self.output_dim = output_dim
        self.target_size = target_size
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.pooling_type = pooling_type

        # ImageNet normalization (for ResNet/VGG)
        self.normalize = Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def logical_mask_to_pixel_mask(
        self,
        final_is_foreground_mask: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """
        将logical patch级别的mask转换为pixel级别的mask

        Args:
            final_is_foreground_mask: [num_logical_patches] bool tensor
            grid_thw: [1, 3] 图像的(t, h_physical, w_physical)网格信息 - 注意是physical patch维度

        Returns:
            pixel_mask: [H, W] bool tensor (True=前景, False=背景)
        """
        # 确保mask在正确的设备上（与grid_thw相同）
        device = grid_thw.device
        final_is_foreground_mask = final_is_foreground_mask.to(device)

        # 提取物理网格尺寸
        t, h_physical, w_physical = grid_thw[0].tolist()

        # 转换为逻辑网格尺寸 (physical patches → logical patches)
        # spatial_merge_size 是每个维度上合并的physical patches数量
        # 例如: spatial_merge_size=2 表示 2×2=4个physical patches合并成1个logical patch
        # Qwen2-VL 和 Qwen2.5-VL 默认都是 spatial_merge_size=2
        h_logical = h_physical // self.spatial_merge_size
        w_logical = w_physical // self.spatial_merge_size

        # Reshape to 2D grid (logical patch level)
        mask_2d = final_is_foreground_mask.reshape(h_logical, w_logical)

        # 每个logical patch对应的pixel数
        logical_patch_pixel_size = self.spatial_merge_size * self.patch_size

        # Upsample to pixel level
        pixel_mask = mask_2d.repeat_interleave(logical_patch_pixel_size, dim=0)\
                            .repeat_interleave(logical_patch_pixel_size, dim=1)

        return pixel_mask

    def extract_and_pad_background(
        self,
        image_tensor: torch.Tensor,
        pixel_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        提取背景区域并padding成规则形状

        策略：
        1. 找到背景的bounding box
        2. 提取背景区域，前景部分置0
        3. Resize并padding到target_size

        Args:
            image_tensor: [C, H, W] 原始图像 (已归一化到[0,1])
            pixel_mask: [H, W] bool tensor (True=前景, False=背景)

        Returns:
            padded_bg: [C, target_size, target_size] padding后的背景图像
        """
        bg_mask = ~pixel_mask  # 背景为True

        # 找到背景的bounding box
        rows = torch.any(bg_mask, dim=1)
        cols = torch.any(bg_mask, dim=0)

        if not rows.any() or not cols.any():
            # 没有背景区域时返回安全尺寸的全零图，避免 backbone 输入尺寸非法。
            out_size = self.target_size if self.target_size is not None else 32
            return torch.zeros(
                image_tensor.shape[0],
                out_size,
                out_size,
                device=image_tensor.device,
                dtype=image_tensor.dtype
            )

        row_indices = torch.where(rows)[0]
        col_indices = torch.where(cols)[0]
        rmin, rmax = row_indices[0].item(), row_indices[-1].item()
        cmin, cmax = col_indices[0].item(), col_indices[-1].item()

        # 提取bounding box区域
        bg_region = image_tensor[:, rmin:rmax+1, cmin:cmax+1].clone()

        # 将前景区域设为0（masked掉）
        bg_region_mask = bg_mask[rmin:rmax+1, cmin:cmax+1]

        bg_region = bg_region * bg_region_mask.unsqueeze(0).float()

        # --- 情况B: 动态尺寸 (Target Size is None) ---
        if self.target_size is None:
            # 【安全检查】ResNet 下采样倍数为 32。
            # 如果高或宽小于 32，会导致最后特征图变为 0，引发 RuntimeError。
            # 因此，如果尺寸太小，我们进行最小限度的放大。
            _, h, w = bg_region.shape
            if h < 32 or w < 32:
                scale_factor = max(32 / h, 32 / w)
                # 稍微多放一点余量，向上取整
                new_h = max(32, int(h * scale_factor))
                new_w = max(32, int(w * scale_factor))
                
                bg_region = F.interpolate(
                    bg_region.unsqueeze(0), 
                    size=(new_h, new_w), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
            
            return bg_region
        

        # Resize到target_size，保持aspect ratio
        _, h, w = bg_region.shape
        if h > w:
            new_h = self.target_size
            new_w = max(1, int(w * self.target_size / h))
        else:
            new_w = self.target_size
            new_h = max(1, int(h * self.target_size / w))

        # Resize
        bg_resized = F.interpolate(
            bg_region.unsqueeze(0),
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)

        # Padding到target_size (center padding)
        pad_h = self.target_size - new_h
        pad_w = self.target_size - new_w
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        padded_bg = F.pad(
            bg_resized,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode='constant',
            value=0
        )

        # padded_bg = F.pad(
        #     bg_resized,
        #     (pad_left, pad_right, pad_top, pad_bottom),
        #     mode='replicate',  # 复制边缘像素
        #     # value=0  # 移除
        # )

        return padded_bg

    def forward(
        self,
        raw_image_tensor: torch.Tensor,
        final_is_foreground_mask: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        """
        提取query_key

        Args:
            raw_image_tensor: [B, C, H, W] 原始图像 (归一化前，范围[0,1])
            final_is_foreground_mask: [num_logical_patches] VIT输出的mask
            grid_thw: [1, 3] 网格信息 (t, h_physical, w_physical) - 注意是physical patch维度

        Returns:
            query_key: [1, output_dim] 归一化的查询向量
        """
        # 1. 将logical mask转换为pixel mask
        pixel_mask = self.logical_mask_to_pixel_mask(
            final_is_foreground_mask,
            grid_thw
        )

        # 2. 提取并padding背景区域
        # 假设batch_size=1
        image = raw_image_tensor[0]  # [C, H, W]
        padded_bg = self.extract_and_pad_background(image, pixel_mask)

        # 3. Normalize（用于ResNet/VGG）
        normalized_bg = self.normalize(padded_bg)

        # 4. 添加batch维度
        normalized_bg = normalized_bg.unsqueeze(0)  # [1, C, H, W]

        # 5. 转换数据类型以匹配backbone权重
        # 获取backbone的第一个参数的dtype（通常是第一个卷积层的权重）
        backbone_dtype = next(self.backbone.parameters()).dtype
        normalized_bg = normalized_bg.to(dtype=backbone_dtype)

        # 6. 提取特征（由子类实现）
        features = self.extract_features(normalized_bg)

        # 7. 投影到output_dim（如果需要）
        if self.output_dim is not None:
            query_key = self.project_to_output_dim(features)
        else:
            # 直接使用backbone原生特征（推荐）
            query_key = features

        # 8. L2归一化
        query_key = F.normalize(query_key, p=2, dim=-1)   # 既要考虑抽取模型的精度；又要考虑缓存库faiss支持的精度(faiss也可以支持bf16)；到底该如何决定？标准的实现应该是什么样的？

        # 9. 转换为float32以兼容FAISS（FAISS不支持bfloat16）
        query_key = query_key.float()

        return query_key

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """子类需要实现此方法"""
        raise NotImplementedError

    def project_to_output_dim(self, features: torch.Tensor) -> torch.Tensor:
        """子类需要实现此方法"""
        raise NotImplementedError


class ResNetQueryKeyExtractor(LightweightQueryKeyExtractor):
    """基于ResNet的query_key提取器"""

    def __init__(
        self,
        output_dim: Optional[int] = None,
        target_size: int = 224,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        resnet_version: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        pooling_type: PoolingType = "avg",        
    ):
        super().__init__(output_dim, target_size, patch_size, spatial_merge_size, pooling_type)

        # 加载预训练ResNet
        if resnet_version == "resnet18":
            backbone = models.resnet18(pretrained=pretrained)
            self.backbone_dim = 512
        elif resnet_version == "resnet34":
            backbone = models.resnet34(pretrained=pretrained)
            self.backbone_dim = 512
        elif resnet_version == "resnet50":
            backbone = models.resnet50(pretrained=pretrained)
            self.backbone_dim = 2048
        elif resnet_version == "resnet101":
            backbone = models.resnet101(pretrained=pretrained)
            self.backbone_dim = 2048
        else:
            raise ValueError(f"Unsupported ResNet version: {resnet_version}")

        # 2. 截取 Backbone (只保留卷积层)
        # torchvision ResNet 结构: conv1 -> bn1 -> relu -> maxpool -> layer1-4 -> avgpool -> fc
        # list(children())[:-2] 会去掉最后的 avgpool 和 fc
        layers = list(backbone.children())[:-2]
        self.backbone = nn.Sequential(*layers)

        # 3. 初始化池化层
        # 我们始终初始化这两个层，因为开销很小，且方便 extract_features 调用
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))


        # 4. 确定最终特征维度
        if self.pooling_type == "avg_max":
            self.backbone_dim = self.backbone_dim * 2
        else:
            self.backbone_dim = self.backbone_dim        


        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 投影层（仅当指定output_dim时使用）
        if output_dim is not None:
            self.projection = nn.Linear(self.backbone_dim, output_dim)
        else:
            self.projection = None

        # 打印池化类型信息
        print(f"Initialized {resnet_version} with pooling_type='{self.pooling_type}' (output_dim={self.backbone_dim})")

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """
        使用ResNet提取特征

        Args:
            image: [B, C, H, W] 归一化后的图像

        Returns:
            features: [B, backbone_dim]
        """
        with torch.set_grad_enabled(self.training):
            # 1. 提取空间特征图 [B, C, H, W]
            feature_map = self.backbone(image)

            # 2. 根据策略执行池化
            if self.pooling_type == "max":
                # 全局最大池化 (推荐用于遮挡场景)
                features = self.max_pool(feature_map)
                features = features.flatten(1) # [B, C]
            
            elif self.pooling_type == "avg":
                # 全局平均池化 (标准用法)
                features = self.avg_pool(feature_map)
                features = features.flatten(1) # [B, C]
            
            elif self.pooling_type == "avg_max":
                # 拼接 (信息量最大)
                avg_out = self.avg_pool(feature_map).flatten(1)
                max_out = self.max_pool(feature_map).flatten(1)
                features = torch.cat([avg_out, max_out], dim=1) # [B, 2*C]
            
            else:
                raise ValueError(f"Unknown pooling type: {self.pooling_type}")

        return features
    
    def project_to_output_dim(self, features: torch.Tensor) -> torch.Tensor:
        """投影到输出维度"""
        if self.projection is not None:
            return self.projection(features)
        else:
            return features


class VGGQueryKeyExtractor(LightweightQueryKeyExtractor):
    """基于VGG的query_key提取器"""

    def __init__(
        self,
        output_dim: Optional[int] = None,
        target_size: int = 224,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        vgg_version: str = "vgg16",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        pooling_type: PoolingType = "avg",  # 新增pooling_type支持
    ):
        super().__init__(output_dim, target_size, patch_size, spatial_merge_size, pooling_type)

        # 加载预训练VGG
        if vgg_version == "vgg11":
            backbone = models.vgg11(pretrained=pretrained)
        elif vgg_version == "vgg13":
            backbone = models.vgg13(pretrained=pretrained)
        elif vgg_version == "vgg16":
            backbone = models.vgg16(pretrained=pretrained)
        elif vgg_version == "vgg19":
            backbone = models.vgg19(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported VGG version: {vgg_version}")

        # 只使用特征提取部分
        self.backbone = backbone.features
        self.backbone_dim = 512

        # 初始化池化层（与ResNet保持一致）
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # 确定最终特征维度
        if self.pooling_type == "avg_max":
            self.backbone_dim = self.backbone_dim * 2
        else:
            self.backbone_dim = self.backbone_dim

        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 投影层（仅当指定output_dim时使用）
        if output_dim is not None:
            self.projection = nn.Linear(self.backbone_dim, output_dim)
        else:
            self.projection = None

        # 打印池化类型信息
        print(f"Initialized {vgg_version} with pooling_type='{self.pooling_type}' (output_dim={self.backbone_dim})")

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """
        使用VGG提取特征

        Args:
            image: [B, C, H, W] 归一化后的图像

        Returns:
            features: [B, backbone_dim]
        """
        with torch.set_grad_enabled(self.training):
            feature_map = self.backbone(image)  # [B, 512, H', W']

            # 根据策略执行池化（与ResNet保持一致）
            if self.pooling_type == "max":
                features = self.max_pool(feature_map)
                features = features.flatten(1)  # [B, 512]
            elif self.pooling_type == "avg":
                features = self.avg_pool(feature_map)
                features = features.flatten(1)  # [B, 512]
            elif self.pooling_type == "avg_max":
                avg_out = self.avg_pool(feature_map).flatten(1)
                max_out = self.max_pool(feature_map).flatten(1)
                features = torch.cat([avg_out, max_out], dim=1)  # [B, 1024]
            else:
                raise ValueError(f"Unknown pooling type: {self.pooling_type}")

        return features

    def project_to_output_dim(self, features: torch.Tensor) -> torch.Tensor:
        """投影到输出维度"""
        if self.projection is not None:
            return self.projection(features)
        else:
            return features


class MobileNetV3QueryKeyExtractor(LightweightQueryKeyExtractor):
    """基于MobileNetV3的query_key提取器"""

    def __init__(
        self,
        output_dim: Optional[int] = None,
        target_size: int = 224,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        mobilenet_version: str = "mobilenet_v3_large",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        pooling_type: PoolingType = "avg",
    ):
        super().__init__(output_dim, target_size, patch_size, spatial_merge_size, pooling_type)

        # 支持简写形式 "mobilenet" -> "mobilenet_v3_large" (默认使用large版本)
        if mobilenet_version == "mobilenet":
            mobilenet_version = "mobilenet_v3_large"
            print(f"Note: 'mobilenet' simplified to 'mobilenet_v3_large' (default)")

        # 加载预训练MobileNetV3
        if mobilenet_version == "mobilenet_v3_large":
            backbone = models.mobilenet_v3_large(pretrained=pretrained)
            self.backbone_dim = 960  # MobileNetV3-Large最后卷积层输出通道数
        elif mobilenet_version == "mobilenet_v3_small":
            backbone = models.mobilenet_v3_small(pretrained=pretrained)
            self.backbone_dim = 576  # MobileNetV3-Small最后卷积层输出通道数
        else:
            raise ValueError(f"Unsupported MobileNetV3 version: {mobilenet_version}. Use 'mobilenet', 'mobilenet_v3_large', or 'mobilenet_v3_small'.")

        # 只使用特征提取部分 (去掉分类头)
        # MobileNetV3结构: features -> avgpool -> classifier
        # features包含所有卷积层，输出shape为 [B, C, H, W]
        self.backbone = backbone.features

        # 初始化池化层
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # 确定最终特征维度
        if self.pooling_type == "avg_max":
            self.backbone_dim = self.backbone_dim * 2
        else:
            self.backbone_dim = self.backbone_dim

        # 冻结backbone
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 投影层（仅当指定output_dim时使用）
        if output_dim is not None:
            self.projection = nn.Linear(self.backbone_dim, output_dim)
        else:
            self.projection = None

        # 打印池化类型信息
        print(f"Initialized {mobilenet_version} with pooling_type='{self.pooling_type}' (output_dim={self.backbone_dim})")

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """
        使用MobileNetV3提取特征

        Args:
            image: [B, C, H, W] 归一化后的图像

        Returns:
            features: [B, backbone_dim]
        """
        with torch.set_grad_enabled(self.training):
            feature_map = self.backbone(image)  # [B, C, H', W']

            # 根据策略执行池化
            if self.pooling_type == "max":
                features = self.max_pool(feature_map)
                features = features.flatten(1)
            elif self.pooling_type == "avg":
                features = self.avg_pool(feature_map)
                features = features.flatten(1)
            elif self.pooling_type == "avg_max":
                avg_out = self.avg_pool(feature_map).flatten(1)
                max_out = self.max_pool(feature_map).flatten(1)
                features = torch.cat([avg_out, max_out], dim=1)
            else:
                raise ValueError(f"Unknown pooling type: {self.pooling_type}")

        return features

    def project_to_output_dim(self, features: torch.Tensor) -> torch.Tensor:
        """投影到输出维度"""
        if self.projection is not None:
            return self.projection(features)
        else:
            return features


class YOLOv8QueryKeyExtractor(LightweightQueryKeyExtractor):
    """基于YOLOv8n backbone的query_key提取器，复用分割模型的特征空间"""

    def __init__(
        self,
        output_dim: Optional[int] = None,
        target_size: int = 224,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        dataset_type: str = "general",  # 对应 yolo_segmentor.py 的数据集类型
        yolo_model_path: Optional[str] = None,  # 可选的自定义路径
        freeze_backbone: bool = True,
        pooling_type: PoolingType = "avg",
    ):
        super().__init__(output_dim, target_size, patch_size, spatial_merge_size, pooling_type)

        dataset_name = normalize_dataset_name(dataset_type)
        spec = get_dataset_spec(dataset_name)
        model_path = resolve_yolo_model_path(dataset_name, yolo_model_path)
        print(f"Loading {spec.detector_kind} YOLO backbone for {spec.display_name} from {model_path}...")

        # 加载 YOLOv8 模型并提取 backbone
        try:
            from ultralytics import YOLO
            full_model = YOLO(model_path)

            # 提取 backbone (前10层: Conv, Conv, C2f, Conv, C2f, Conv, C2f, Conv, C2f, SPPF)
            self.backbone = nn.Sequential(*list(full_model.model.model[:10]))

            # YOLOv8n 的特征维度固定为 256 (在 SPPF 层之后)
            self.backbone_dim = 256
            print(f"Extracted YOLOv8n backbone with output dimension: {self.backbone_dim}")

        except Exception as e:
            raise RuntimeError(f"Failed to load YOLOv8 model from {model_path}: {e}")

        # 初始化池化层
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # 根据 pooling_type 调整最终特征维度
        if self.pooling_type == "avg_max":
            self.backbone_dim = self.backbone_dim * 2
        else:
            self.backbone_dim = self.backbone_dim

        # 冻结 backbone 参数
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("YOLOv8n backbone frozen for feature extraction only")

        # 投影层（仅当指定output_dim时使用）
        if output_dim is not None:
            self.projection = nn.Linear(self.backbone_dim, output_dim)
        else:
            self.projection = None

        # 打印配置信息
        print(f"Initialized YOLOv8n extractor for '{dataset_type}' with pooling_type='{self.pooling_type}' (output_dim={self.backbone_dim})")

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """
        使用YOLOv8n backbone提取特征

        Args:
            image: [B, C, H, W] 归一化后的图像

        Returns:
            features: [B, backbone_dim]
        """
        with torch.set_grad_enabled(self.training):
            # 通过 YOLOv8n backbone 提取特征
            feature_map = self.backbone(image)  # [B, 256, H', W']

            # 根据策略执行池化
            if self.pooling_type == "max":
                features = self.max_pool(feature_map)
                features = features.flatten(1)
            elif self.pooling_type == "avg":
                features = self.avg_pool(feature_map)
                features = features.flatten(1)
            elif self.pooling_type == "avg_max":
                avg_out = self.avg_pool(feature_map).flatten(1)
                max_out = self.max_pool(feature_map).flatten(1)
                features = torch.cat([avg_out, max_out], dim=1)
            else:
                raise ValueError(f"Unknown pooling type: {self.pooling_type}")

        return features

    def project_to_output_dim(self, features: torch.Tensor) -> torch.Tensor:
        """投影到输出维度"""
        if self.projection is not None:
            return self.projection(features)
        else:
            return features


def create_query_key_extractor(
    extractor_type: str = "resnet18",
    output_dim: Optional[int] = None,
    target_size: int = 224,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    pooling_type: PoolingType = "avg",
    dataset_type: str = "general",  # 新增：用于 YOLOv8 模型路径选择
) -> LightweightQueryKeyExtractor:
    """
    工厂函数：创建query_key提取器

    Args:
        extractor_type: 提取器类型
            - "resnet18", "resnet34", "resnet50", "resnet101"
            - "vgg11", "vgg13", "vgg16", "vgg19"
            - "mobilenet", "mobilenet_v3_large", "mobilenet_v3_small"
            - "yolov8n" (复用YOLOv8分割模型的backbone)
        output_dim: 输出维度。如果为None，则使用backbone原生特征维度（推荐）
            - ResNet18/34: 512维
            - ResNet50/101: 2048维
            - VGG: 512维
            - MobileNetV3-Large: 960维
            - MobileNetV3-Small: 576维
            - YOLOv8n: 256维
        target_size: padding后的目标尺寸
        patch_size: VIT patch size (Qwen2-VL和Qwen2.5-VL默认为14)
        spatial_merge_size: VIT spatial merge size (Qwen2-VL和Qwen2.5-VL默认为2，表示2×2个physical patches合并成1个logical patch)
        pretrained: 是否使用预训练权重
        freeze_backbone: 是否冻结backbone
        dataset_type: 数据集类型，用于YOLOv8选择合适的模型路径 ("general"或"android_control")

    Returns:
        extractor: QueryKeyExtractor实例
    """
    if extractor_type.startswith("resnet"):
        return ResNetQueryKeyExtractor(
            output_dim=output_dim,
            target_size=target_size,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            resnet_version=extractor_type,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            pooling_type=pooling_type,
        )
    elif extractor_type.startswith("vgg"):
        return VGGQueryKeyExtractor(
            output_dim=output_dim,
            target_size=target_size,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            vgg_version=extractor_type,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            pooling_type=pooling_type,
        )
    elif extractor_type.startswith("mobilenet"):
        return MobileNetV3QueryKeyExtractor(
            output_dim=output_dim,
            target_size=target_size,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            mobilenet_version=extractor_type,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            pooling_type=pooling_type,
        )
    elif extractor_type == "yolov8n" or extractor_type == "yolov8":
        return YOLOv8QueryKeyExtractor(
            output_dim=output_dim,
            target_size=target_size,
            patch_size=patch_size,
            spatial_merge_size=spatial_merge_size,
            dataset_type=dataset_type,  # 传递数据集类型
            yolo_model_path=None,  # 使用默认路径
            freeze_backbone=freeze_backbone,
            pooling_type=pooling_type,
        )
    else:
        raise ValueError(f"Unknown extractor type: {extractor_type}")
