from __future__ import annotations


class Qwen2VLPromptMixin:
    """当前三数据集共用的 prompt 构造器。

    POPE、FineGym、AndroidControl 的在线推理都按单样本图片路径构造：
    先交给各数据集入口的 dump_image 解析图片路径，再把图片和问题交给 Qwen2VLChat。
    历史 MMMU/MCQ/YORN/VQA prompt 分支已经不属于当前 native/VLMCache 主线。
    """

    def __init__(self, *args, use_custom_prompt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._use_custom_prompt = use_custom_prompt

    def set_dump_image(self, dump_image_func):
        self.dump_image_func = dump_image_func

    def dump_image(self, line, dataset):
        return self.dump_image_func(line)

    def use_custom_prompt(self, dataset: str) -> bool:
        return self._use_custom_prompt

    def build_prompt(self, line, dataset: str) -> list[dict[str, str]]:
        tgt_path = self.dump_image(line, dataset)
        question = line["question"]

        if isinstance(tgt_path, list):
            msgs = [dict(type="image", value=p) for p in tgt_path]
        else:
            msgs = [dict(type="image", value=tgt_path)]

        msgs.append(dict(type="text", value=question))
        return msgs
