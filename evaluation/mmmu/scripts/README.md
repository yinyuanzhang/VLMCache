# 统一启动脚本

本目录放当前推荐的推理启动入口。旧的 `pope_sh/`、`finegym_sh/`、`android_sh/` 已由这里的统一脚本替代。

## 单次推理

Native：

```bash
DATASET=pope MODEL=qwen25 METHOD=native CACHE_MODE=read_only LIMIT=100 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

VLMCache worst-case baseline：

```bash
DATASET=pope MODEL=qwen25 METHOD=vlmcache CACHE_MODE=read_only LIMIT=100 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

## 先写缓存再读缓存

```bash
DATASET=pope MODEL=qwen25 METHOD=vlmcache PIPELINE=write_then_read \
THRESHOLDS="0.1 0.2 0.3" FLEXIBLE_ROUTE=1 \
  ./evaluation/mmmu/scripts/run_inference.sh
```

## 常用环境变量

- `DATASET`：`pope`、`finegym`、`android_control`
- `MODEL`：`qwen25` 或 `qwen2`
- `METHOD`：`native` 或 `vlmcache`
- `CACHE_MODE`：`read_only`、`write_only`、`read_load`
- `PIPELINE`：`single` 或 `write_then_read`
- `RUN_NAME`：输出目录名称，默认 `manual`
- `OUTPUT_ROOT`：输出根目录，默认 `/data/yinyuan/output_finetune/inference_validation`
- `LIMIT`：只跑前 N 条实际样本
- `CUDA_VISIBLE_DEVICES`：选择 GPU
- `DRY_RUN=1`：只打印命令，不启动模型
- `FLEXIBLE_ROUTE=1`：开启 VLMCache 最终路由
- `CACHE_ROOT`：覆盖缓存根目录，默认仓库下 `faiss/`
- `THRESHOLDS`：`write_then_read` 的 read_load 阈值列表
- `EXTRA_ARGS`：追加传给 `run_inference.py` 的参数

需要更细的路径覆盖时，直接使用 Python 入口：

```bash
python evaluation/mmmu/run_inference.py --help
```
