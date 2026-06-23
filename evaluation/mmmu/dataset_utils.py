import os

from common_utils import decode_base64_to_image_file, toliststr


def dump_image(line, img_root):
    """将样本中的图片字段落到本地路径，并返回 Qwen2VLChat 可读取的图片路径列表。

    当前三数据集里，POPE 会通过这个函数适配历史 LLaVA/TSV 风格字段；
    FineGym 和 AndroidControl 通常直接传图片路径。
    """
    os.makedirs(img_root, exist_ok=True)

    if "image" in line:
        if isinstance(line["image"], list):
            tgt_path = []
            assert "image_path" in line
            for img, im_name in zip(line["image"], line["image_path"]):
                path = os.path.join(img_root, im_name)
                if not os.path.exists(path):
                    decode_base64_to_image_file(img, path)
                tgt_path.append(path)
            return tgt_path

        tgt_path = os.path.join(img_root, f"{line['index']}.jpg")
        if not os.path.exists(tgt_path):
            decode_base64_to_image_file(line["image"], tgt_path)
        return [tgt_path]

    assert "image_path" in line
    return toliststr(line["image_path"])
