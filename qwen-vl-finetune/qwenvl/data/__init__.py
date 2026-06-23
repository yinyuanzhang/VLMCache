import re
import os
from pathlib import Path

_TRAIN_ROOT = Path(__file__).resolve().parents[2]


def _default_llava_root():
    """优先使用 H800 持久盘数据；本机没有 /data 数据时回退旧路径。"""
    remote_root = Path("/data/datasets/llava")
    if (remote_root / "llava_v1_5_mix665k.json").exists():
        return str(remote_root)
    return "/home/zyy/autodl-tmp/playground/data"

# Define placeholders for dataset paths
CAMBRIAN_737K = {
    "annotation_path": "PATH_TO_CAMBRIAN_737K_ANNOTATION",
    "data_path": "",
}

CAMBRIAN_737K_PACK = {
    "annotation_path": f"PATH_TO_CAMBRIAN_737K_ANNOTATION_PACKED",
    "data_path": f"",
}

MP_DOC = {
    "annotation_path": "PATH_TO_MP_DOC_ANNOTATION",
    "data_path": "PATH_TO_MP_DOC_DATA",
}

CLEVR_MC = {
    "annotation_path": "PATH_TO_CLEVR_MC_ANNOTATION",
    "data_path": "PATH_TO_CLEVR_MC_DATA",
}

VIDEOCHATGPT = {
    "annotation_path": "PATH_TO_VIDEOCHATGPT_ANNOTATION",
    "data_path": "PATH_TO_VIDEOCHATGPT_DATA",
}

# 这是你的自定义数据集配置
_LLAVA_ROOT = os.environ.get("LLAVA_DATA_ROOT", _default_llava_root())
LLAVA_MIX665K_DATASET = {
    "annotation_path": os.environ.get(
        "LLAVA_ANNOTATION_PATH",
        str(Path(_LLAVA_ROOT) / "llava_v1_5_mix665k.json"),
    ),
    "data_path": os.environ.get("LLAVA_IMAGE_ROOT", _LLAVA_ROOT),
}

SMOKE_IMAGE_DATASET = {
    "annotation_path": str(_TRAIN_ROOT / "demo" / "single_images.json"),
    "data_path": str(_TRAIN_ROOT),
}

POPE_TEACHER_DATASET = {
    # 用于 vlmcache/read_only 的 native teacher 蒸馏实验。
    # 通过环境变量覆盖，避免把一次实验生成的数据路径写死到训练脚本里。
    "annotation_path": os.environ.get(
        "POPE_TEACHER_ANNOTATION",
        "/data/yinyuan/output_finetune/teacher_data/pope_native_teacher_sft.json",
    ),
    "data_path": os.environ.get(
        "POPE_TEACHER_IMAGE_ROOT",
        "/home/zyy/autodl-tmp/playground/data/eval/pope/val2014",
    ),
}

data_dict = {
    "cambrian_737k": CAMBRIAN_737K,
    "cambrian_737k_pack": CAMBRIAN_737K_PACK,
    "mp_doc": MP_DOC,
    "clevr_mc": CLEVR_MC,
    "videochatgpt": VIDEOCHATGPT,
    "llava": LLAVA_MIX665K_DATASET,
    "smoke_images": SMOKE_IMAGE_DATASET,
    "pope_teacher": POPE_TEACHER_DATASET,
}


def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list


if __name__ == "__main__":
    dataset_names = ["cambrian_737k"]
    configs = data_list(dataset_names)
    for config in configs:
        print(config)
