from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple

from vlmcache.config import get_dataset_spec, normalize_dataset_name, resolve_yolo_model_path

class YOLOSegmentor:
    """
    封装 YOLOv8 模型加载和不同类型（自然图片/GUI）掩码生成的类。
    """
    def __init__(self, dataset_type: str, yolo_model_path: Optional[str] = None):
        self.dataset_type = normalize_dataset_name(dataset_type)
        spec = get_dataset_spec(self.dataset_type)
        model_path = resolve_yolo_model_path(self.dataset_type, yolo_model_path)
        print(f"Loading {spec.detector_kind} YOLO model for {spec.display_name} from {model_path}...")

        self.yolo_model_instance = YOLO(model_path).eval()
        self.last_detected_classes: set[str] = set()
        print("YOLO model loaded successfully.")

    def generate_mask(self, pil_image: Image.Image, save_path: Optional[str] = None) -> Optional[List[Image.Image]]:
        """
        根据初始化时指定的数据集类型，调用相应的掩码生成方法。
        可选地，保存可视化结果到 save_path。
        """
        if self.dataset_type == 'android_control':
            masks, combined_mask_np = self._generate_gui_mask(pil_image)
        else:
            masks, combined_mask_np = self._generate_natural_mask(pil_image)
        
        # 可视化逻辑现在放在这里
        # if save_path and combined_mask_np is not None:
        #     self._plot_segmentation_results(pil_image, combined_mask_np, save_path)
            
        return masks

    def _generate_gui_mask(self, pil_image: Image.Image) -> Tuple[Optional[List[Image.Image]], Optional[np.ndarray]]:
        """
        使用 YOLOv8 **目标检测模型**生成 GUI 元素的掩码。
        返回 PIL Image列表 和 原始NumPy掩码。
        """
        original_width, original_height = pil_image.size
        yolo_results = self.yolo_model_instance(pil_image, verbose=False)
        self.last_detected_classes = set()
        combined_mask_np = np.zeros((original_height, original_width), dtype=np.uint8)
        if yolo_results and len(yolo_results[0].boxes) > 0:
            names = yolo_results[0].names
            for box in yolo_results[0].boxes:
                cls_idx = int(box.cls[0].item())
                self.last_detected_classes.add(str(names[cls_idx]).lower())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                cv2.rectangle(combined_mask_np, (x1, y1), (x2, y2), 1, -1)

        # Debug: foreground/background pixel statistics.
        # num_foreground_pixels = np.sum(combined_mask_np == 1)
        # total_pixels = combined_mask_np.size
        # print(f"Combined Mask Stats (GUI):")
        # print(f"  Foreground Pixels: {num_foreground_pixels}")
        # print(f"  Proportion of Foreground: {num_foreground_pixels / total_pixels:.4f}")
                
        combined_mask_rgb_np = np.stack([combined_mask_np, combined_mask_np, combined_mask_np], axis=-1)
        combined_mask_pil = Image.fromarray(combined_mask_rgb_np, mode='RGB')
        return [combined_mask_pil], combined_mask_np

    def _generate_natural_mask(self, pil_image: Image.Image) -> Tuple[Optional[List[Image.Image]], Optional[np.ndarray]]:
        """
        使用 YOLOv8 **分割模型**生成掩码，用于自然图片。
        返回 PIL Image列表 和 原始NumPy掩码。
        """
        original_width, original_height = pil_image.size
        yolo_results = self.yolo_model_instance(pil_image, verbose=False)
        self.last_detected_classes = set()
        combined_mask_np = np.zeros((original_height, original_width), dtype=np.uint8)

        if yolo_results and yolo_results[0].masks is not None and len(yolo_results[0].masks.data) > 0:
            # top_n_masks = 3
            # areas = yolo_results[0].boxes.xywh[:, 2] * yolo_results[0].boxes.xywh[:, 3]
            # zipped_results = list(zip(areas.cpu().numpy(), yolo_results[0].masks.data))
            # sorted_results = sorted(zipped_results, key=lambda x: x[0], reverse=True)
            # masks_tensor = [mask_tensor for _, mask_tensor in sorted_results[:top_n_masks]]
            masks_tensor = yolo_results[0].masks.data
            names = yolo_results[0].names
            if yolo_results[0].boxes is not None:
                for cls_idx in yolo_results[0].boxes.cls.tolist():
                    self.last_detected_classes.add(str(names[int(cls_idx)]).lower())

            for mask_tensor in masks_tensor:
                mask_np = mask_tensor.cpu().numpy().astype(np.uint8)
                resized_mask = cv2.resize(mask_np, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
                combined_mask_np = np.bitwise_or(combined_mask_np, resized_mask)

        # Debug: foreground/background pixel statistics.
        # num_foreground_pixels = np.sum(combined_mask_np == 1)
        # total_pixels = combined_mask_np.size
        # print(f"  Foreground Pixels: {num_foreground_pixels}")
        # print(f"  Proportion of Foreground: {num_foreground_pixels / total_pixels:.4f}")

        # combined_mask_pil = Image.fromarray(combined_mask_np, mode='L')
        combined_mask_rgb_np = np.stack([combined_mask_np, combined_mask_np, combined_mask_np], axis=-1)
        combined_mask_pil = Image.fromarray(combined_mask_rgb_np, mode='RGB')

        return [combined_mask_pil], combined_mask_np
        
    def _plot_segmentation_results(self, original_image_pil, combined_mask_np, save_path):
        """
        封装绘图逻辑，用于可视化分割结果。
        """
        original_image_np = np.array(original_image_pil)
        
        plt.figure(figsize=(18, 6))

        plt.subplot(1, 3, 1)
        plt.imshow(original_image_pil)
        plt.title("Original Image")
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(combined_mask_np, cmap='gray')
        plt.title("Generated Foreground Mask")
        plt.axis('off')

        plt.subplot(1, 3, 3)
        blacked_out_image = original_image_np.copy()
        blacked_out_image[combined_mask_np == 1] = [0, 0, 0]
        plt.imshow(blacked_out_image)
        plt.title("Foreground Blacked Out")
        plt.axis('off')

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        print(f"Segmentation visualization saved to {save_path}")
