# VLMCache 轻量级 Query Key 提取器

## 概述

本文档记录 VLMCache 中轻量级 query_key 提取器的作用。当前推理方法只保留 `native` 与 `vlmcache`；历史名 `segmentation-cache` 仅作为旧脚本兼容别名。

## 位置

- 实现文件：`evaluation/mmmu/qwen2_vl/lightweight_query_key_extractor.py`
- 公共参数：`evaluation/mmmu/vlmcache/cli.py`
- 方法/数据集/检测器配置：`evaluation/mmmu/vlmcache/config.py`

## 支持的提取器

- ResNet：`resnet18`, `resnet34`, `resnet50`, `resnet101`
- VGG：`vgg11`, `vgg13`, `vgg16`, `vgg19`
- MobileNet：`mobilenet`, `mobilenet_v3_large`, `mobilenet_v3_small`
- YOLOv8 特征：`yolov8n`, `yolov8`

`--pooling-type` 支持 `avg`, `max`, `avg_max`。`avg_max` 会拼接两种池化特征，因此 key 维度翻倍。

## 使用方式

```bash
python pope_inference.py \
    --model-path Qwen/Qwen2.5-VL-3B-Instruct \
    --image-folder /path/to/pope/val2014 \
    --question-file /path/to/llava_pope_test.jsonl \
    --answers-file output.jsonl \
    --method-type vlmcache \
    --cache-mode read_load \
    --dataset pope \
    --query-key-extractor-type resnet18 \
    --pooling-type avg \
    --similarity-threshold 0.5
```

默认启用轻量 query_key；如需回到 ViT-based query_key，可传 `--no-use-lightweight-query-key`。

## 与三种 cache mode 的关系

- `read_only`：不读写缓存，只测背景/前景分离 ViT 的 worst-case 开销。
- `write_only`：完整处理当前图片，写入背景 tokens、背景 `position_ids` 和 query_key。
- `read_load`：轻量 query_key 可在 ViT 前判断是否命中；命中时只重算前景 ViT，未命中时走当前图片完整分离 ViT。
- `--is-flexible-route`：命中与 `read_load` 一样只重算前景；未命中直接回退 native。

## 工作原理

数据流程：

```text
PIL image
  -> Processor 同时生成标准 pixel_values、mask pixel_values、raw_image_tensor
  -> YOLO mask 得到 foreground/background logical patch mask
  -> 轻量提取器从 raw_image_tensor + mask 得到 query_key
  -> FaissBackgroundCache 查找背景缓存
  -> 命中：cached background tokens/position_ids + current foreground tokens/position_ids
  -> 未命中：current background tokens/position_ids + current foreground tokens/position_ids
```

## 关键不变量

- 背景和前景 tokens 可以分流计算，但 `position_ids` 必须保留它们在原图 logical patch 中的位置。
- 缓存命中时允许缓存背景 token 数与当前背景 token 数不同，因为最终拼接依赖各自的 `position_ids`，不是依赖当前 mask 的背景数量。
- `read_only`、`read_load` 都必须逐样本生成 mask 和图像输入；只有 `write_only` 离线阶段可按图片去重。
- Qwen2-VL/Qwen2.5-VL 默认 `patch_size=14`、`spatial_merge_size=2`，因此一个 logical patch 对应 `28x28` 像素区域。
- `grid_thw` 在轻量提取器中按 physical patch 网格解释；logical 网格尺寸为 `h_physical // 2`、`w_physical // 2`。
- `final_is_foreground_mask` 必须能 reshape 到 logical 网格；映射回像素级 mask 时使用 `repeat_interleave(28)`，保证 mask 与 processor resize 后的图像尺寸对齐。

## 调试信息

运行时常见日志：

```text
Initialized lightweight query_key extractor: resnet18
Using lightweight query_key extractor (write-only)
VLMCache HIT! Index: ...
[VLMCache] Cache hit detected - running foreground-only ViT
```

如果关闭轻量 query_key：

```text
Using VIT-based query_key (write-only)
```

## 问题排查

- 找不到 `lightweight_query_key_extractor`：确认从 `evaluation/mmmu` 或项目根目录启动，并且 `PYTHONPATH` 包含当前评测目录。
- `RuntimeError: Expected 4D input`：检查 processor 是否返回 `raw_image_tensor`。
- 缓存命中率异常：更换 query_key 提取器、pooling 或 threshold 后需要重建缓存。

训练阶段当前不在本轮重构范围内。
