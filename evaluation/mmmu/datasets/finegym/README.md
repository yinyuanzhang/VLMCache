# FineGym 数据准备

本目录统一放 FineGym 数据集的下载和抽帧入口。`evaluation/mmmu/fineGym/` 只保留评测需要的标注、类别文件和抽帧结果。

## 常用命令

下载验证集前 10 个视频，用于快速确认环境：

```bash
python evaluation/mmmu/datasets/finegym/prepare_finegym.py download \
  --val-element-txt evaluation/mmmu/fineGym/gym99_val_element.txt \
  --video-root /data/share/finegym \
  --download-limit 10
```

抽取已下载视频的帧：

```bash
python evaluation/mmmu/datasets/finegym/prepare_finegym.py extract \
  --val-element-txt evaluation/mmmu/fineGym/gym99_val_element.txt \
  --annotation-json evaluation/mmmu/fineGym/finegym_annotation_info_v1.1.json \
  --video-root /data/share/finegym \
  --frame-root evaluation/mmmu/fineGym/extracted_frames \
  --n-frames 5
```

下载并抽帧：

```bash
python evaluation/mmmu/datasets/finegym/prepare_finegym.py all \
  --val-element-txt evaluation/mmmu/fineGym/gym99_val_element.txt \
  --annotation-json evaluation/mmmu/fineGym/finegym_annotation_info_v1.1.json \
  --video-root /data/share/finegym \
  --frame-root evaluation/mmmu/fineGym/extracted_frames \
  --download-limit 10
```

把 `--download-limit` 设为 `-1` 时会尝试下载验证文件中的全部唯一视频。FineGym 视频来自 YouTube，实际可下载数量会受视频可用性影响。
