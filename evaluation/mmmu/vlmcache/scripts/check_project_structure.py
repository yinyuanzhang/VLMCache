from __future__ import annotations
from pathlib import Path


EVAL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = EVAL_ROOT.parents[1]


REQUIRED_PATHS = [
    "run_inference.py",
    "pope_inference.py",
    "finegym_inference.py",
    "android_control_inference.py",
    "scripts/run_inference.sh",
    "datasets/finegym/prepare_finegym.py",
    "qwen2_vl/model.py",
    "qwen2_vl/vlmcache_helpers.py",
    "qwen2_vl/qwen25vl/custom_qwen_generation.py",
    "qwen2_vl/qwen2vl/custom_qwen_generation.py",
    "vlmcache/config.py",
    "vlmcache/cli.py",
    "vlmcache/runtime.py",
    "vlmcache/cache.py",
    "vlmcache/scripts/check_layout_invariants.py",
    "vlmcache/scripts/run_smoke_100.sh",
    "vlmcache/scripts/validate_smoke_matrix.py",
]


FORBIDDEN_PATHS = [
    "qwen25_vl_pope_inference.py",
    "qwen25_vl_finegym.py",
    "qwen25_android_control.py",
    "qwen25_vl_inference.py",
    "run_mmmu.py",
    "run_seed_bench_eval.sh",
    "run_seed_bench_eval_qwen2.sh",
    "run_qwen_driving.sh",
    "pope_sh",
    "finegym_sh",
    "android_sh",
    "fineAction",
    "mmmu",
    "results",
    "runs",
    "logs",
    "segment",
    "qwen2_vl/qwen25vl/cacheblend_qwen_generation.py",
    "qwen2_vl/qwen25vl/fuzzy_cache_qwen_generation.py",
    "qwen2_vl/qwen2vl/cacheblend_qwen_generation.py",
    "qwen2_vl/qwen2vl/fuzzy_cache_qwen_generation.py",
    "qwen2_vl/cache/kv_faiss_cache.py",
]


FORBIDDEN_REPO_PATHS = [
    "figure",
    "MMMU",
    "images",
    "evaluation/android_control/logs_back",
    "faiss/cacheblend",
    "qwen25_vl_lz4.txt",
    "cacheblend实现.md",
    "代码合并汇总.md",
    "代码执行.md",
    "代码指南.md",
    "代码适配过程.md",
    "代码问题汇总.md",
    "命中率中间结果记录.md",
    "检索机制优化.md",
    "环境指令.md",
    "7月严格计划.md",
    "9月写作计划.md",
]


FORBIDDEN_NAME_PARTS = [
    " cacheblend",
    "cacheblend",
    "fuzzy_cache",
    "fuzzy-cache",
    "object_only",
    "object-only",
]


SCRIPT_CONTENT_GUARDS = {
    "scripts/run_inference.sh": [
        "qwen25_vl_pope_inference.py",
        "qwen25_vl_finegym.py",
        "qwen25_android_control.py",
        "CODE_MODE",
        "segmentation-cache",
        "--cache_mode",
    ],
    "vlmcache/scripts/run_smoke_100.sh": [
        "qwen25_vl_pope_inference.py",
        "qwen25_vl_finegym.py",
        "qwen25_android_control.py",
        "CODE_MODE",
        "segmentation-cache",
        "--cache_mode",
    ],
}


def _format_paths(paths: list[Path]) -> str:
    return "\n".join(f"  - {path.relative_to(EVAL_ROOT)}" for path in paths)


def _format_repo_paths(paths: list[Path]) -> str:
    return "\n".join(f"  - {path.relative_to(REPO_ROOT)}" for path in paths)


def main() -> None:
    """检查当前推理项目是否保持在目标结构内。

    这个检查关注文件布局，不加载模型：
    - 三个数据集入口必须使用统一命名；
    - 旧数据集/旧方法/旧脚本目录不能重新出现；
    - VLMCache 公共配置、runtime、cache 和 token 布局检查脚本必须存在。
    """
    missing = [EVAL_ROOT / rel_path for rel_path in REQUIRED_PATHS if not (EVAL_ROOT / rel_path).exists()]
    if missing:
        raise SystemExit("Missing required VLMCache inference files:\n" + _format_paths(missing))

    forbidden = [EVAL_ROOT / rel_path for rel_path in FORBIDDEN_PATHS if (EVAL_ROOT / rel_path).exists()]
    if forbidden:
        raise SystemExit("Forbidden legacy files or directories still exist:\n" + _format_paths(forbidden))

    forbidden_repo_paths = [
        REPO_ROOT / rel_path for rel_path in FORBIDDEN_REPO_PATHS if (REPO_ROOT / rel_path).exists()
    ]
    if forbidden_repo_paths:
        raise SystemExit(
            "Forbidden top-level historical artifacts still exist:\n" + _format_repo_paths(forbidden_repo_paths)
        )

    suspicious = []
    for path in EVAL_ROOT.rglob("*"):
        if "vlmcache_runs" in path.parts:
            continue
        lower_name = path.name.lower()
        if any(part in lower_name for part in FORBIDDEN_NAME_PARTS):
            suspicious.append(path)

    if suspicious:
        raise SystemExit("Suspicious legacy method filenames found:\n" + _format_paths(suspicious))

    content_violations = []
    for rel_path, forbidden_terms in SCRIPT_CONTENT_GUARDS.items():
        path = EVAL_ROOT / rel_path
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for term in forbidden_terms:
            if term in text:
                content_violations.append((path, term))

    if content_violations:
        formatted = "\n".join(
            f"  - {path.relative_to(EVAL_ROOT)} contains {term!r}" for path, term in content_violations
        )
        raise SystemExit("Forbidden legacy references found in recommended scripts:\n" + formatted)

    print("VLMCache project structure check passed.")
    print(f"checked repo: {REPO_ROOT}")
    print(f"checked root: {EVAL_ROOT}")
    print("datasets: pope, finegym, android_control")
    print("methods: native, vlmcache")


if __name__ == "__main__":
    main()
