# VLMCache

Code for **VLMCache**, a research prototype for reducing redundant visual computation in vision-language models by separating and caching background visual tokens.

This repository is built on top of Qwen2-VL and Qwen2.5-VL. The original Qwen2.5-VL README is preserved in [README_qwen.md](README_qwen.md). This README focuses on the VLMCache research code and artifact layout.

## Overview

Vision-language models repeatedly encode full images even when a large portion of visual content is reusable background context. VLMCache studies whether we can split an image into background and foreground streams, cache the background ViT representations, and reuse them in later inference.

The core design keeps a fixed visual-token layout:

```text
[background visual tokens] [foreground visual tokens]
```

This layout is intentional. It makes the background stream cacheable while preserving a clear route for foreground-only recomputation when a cache hit is found.

VLMCache currently targets:
- backbone models: Qwen2-VL-2B-Instruct and Qwen2.5-VL-3B-Instruct
- inference methods: native and VLMCache
- VLMCache modes: read-only, write-only, read-load, and flexible-route

## Project Structure

```text
VLMCache
|-- evaluation/mmmu/
|   |-- run_inference.py                  # unified inference entry
|   |-- pope_inference.py                 # POPE inference
|   |-- finegym_inference.py              # FineGym inference
|   |-- android_control_inference.py      # AndroidControl inference
|   |-- qwen2_vl/
|   |   |-- model.py                      # Qwen2/Qwen2.5 model wrapper
|   |   |-- vlmcache_helpers.py           # token layout and position-id helpers
|   |   |-- yolo_segmentor.py             # dataset-aware detector wrapper
|   |   |-- qwen25vl/
|   |   |   |-- custom_qwen_generation.py  # Qwen2.5-VL VLMCache forward path
|   |   |   |-- custom_qwen_vision_transformer.py
|   |   |   |-- vlmcache_exchange.py       # exchange / visual-exchange modules
|   |   |-- qwen2vl/
|   |       |-- ...
|   |-- vlmcache/
|   |   |-- config.py                    # method, cache mode, dataset config
|   |   |-- cli.py                       # shared VLMCache CLI arguments
|   |   |-- runtime.py                   # shared runtime setup and teardown
|   |   |-- cache.py                     # Faiss background-token cache
|   |   |-- scripts/                     # validation and analysis utilities
|   |   |-- VALIDATION.md                # validation notes
|   |-- scripts/
|       |-- run_inference.sh             # shell wrapper for inference
|-- qwen-vl-finetune/
|   |-- qwenvl/train/                   # training argument and delta logic
|   |-- scripts/                        # Stage 1 / Stage 2 training scripts
|   |-- tools/                          # data and evaluation helpers
|-- README_qwen.md                      # original Qwen2.5-VL README backup
```

## Environment

The experiments were developed in a Linux CUDA environment with multiple NVIDIA GPUs. The main software stack is:

```text
Python 3.10
PyTorch + CUDA
Transformers
FlashAttention
DeepSpeed
qwen-vl-utils
Ultralytics YOLO
Faiss
Weights & Biases
```

The local development environment used a conda environment named `qwen2`. Exact environment export and cleaned setup commands will be provided with the final artifact release.


## Method

VLMCache contains three main inference modes.

### Read-only

Read-only is the worst-case baseline. It performs segmentation and runs the full split-ViT path for every sample, without reading from or writing to the cache.

This mode is useful for isolating the cost and accuracy impact of the background/foreground split itself.

### Write-only

Write-only is the offline cache-construction stage. It processes images, extracts background visual tokens and position ids, and writes them to a Faiss-backed cache.

This stage is allowed to deduplicate images because it is an offline preparation step, not an online inference path.

### Read-load

Read-load is the online cache-reuse stage. On a cache hit, VLMCache reuses cached background ViT outputs and combines them with the current foreground ViT outputs before passing visual tokens to the language model. On a miss, it falls back to the full split-ViT path.

### Flexible-route

Flexible-route is the final route used for practical cache reuse. On a cache hit, it computes only the foreground ViT stream and reuses cached background tokens. On a miss, it falls back to native inference rather than paying the split-ViT overhead.



## Data and Models

VLMCache currently uses:

- Qwen2-VL-2B-Instruct
- Qwen2.5-VL-3B-Instruct



## Training Pipeline

VLMCache training is organized as two stages.

### Stage 1: visual-token distillation

Stage 1 trains the visual exchange module using LLaVA image samples. The goal is to reduce the visual distribution shift introduced by split ViT and bg-first token ordering.

Only the VLMCache visual exchange parameters are trained in this stage.

### Stage 2: partial LLM SFT

Stage 2 loads the Stage 1 delta and performs supervised fine-tuning with LLaVA answer labels. The current configuration freezes the visual encoder and visual exchange module, and fine-tunes selected LLM layers and normalization parameters.

The output is saved as trainable delta checkpoints. These delta files must be loaded together with the base Qwen model during inference.

## Inference and Evaluation

The unified inference entry is:

```text
evaluation/mmmu/run_inference.py
```

The shell wrapper is:

```text
evaluation/mmmu/scripts/run_inference.sh
```

The POPE parallel validation utility is:

```text
evaluation/mmmu/vlmcache/scripts/parallel_pope_validate.py
```


## Notes

- The historical name `segmentation-cache` refers to the same method family and has been renamed to VLMCache in the cleaned code path.
- Online read-only and read-load inference should process every sample independently. Do not skip image processing merely because a benchmark contains repeated images.
- The bg-first layout is a method invariant. Any optimization should preserve the background-before-foreground token order unless it is explicitly marked as an ablation.
- Trainable delta checkpoints are not standalone model directories. They must be loaded together with the base Qwen model.

## Citation

A paper citation will be added when the manuscript is ready.

```bibtex
@misc{vlmcache,
  title  = {VLMCache: Background Token Caching for Vision-Language Model Inference},
  author = {Anonymous},
  year   = {2026},
  note   = {Research prototype}
}
```

## Coming soon
Organize a better project portfolio.
Docker image
NPU support


## Acknowledgement

This codebase builds on Qwen2-VL, Qwen2.5-VL, qwen-vl-utils, Ultralytics YOLO, Faiss, and the LLaVA data pipeline. We thank the authors and maintainers of these projects.
