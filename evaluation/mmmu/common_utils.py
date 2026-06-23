import ast
import base64
import io

from PIL import Image


def decode_base64_to_image_file(base64_string, output_path):
    """将 base64 图片字段解码成本地图片文件。"""
    image_data = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_data))
    image.save(output_path)


def toliststr(value):
    """把历史 TSV/JSON 字段统一规范成图片路径列表。"""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        return [str(item) for item in ast.literal_eval(value)]
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    raise TypeError(f"Unsupported image path field: {type(value)!r}")
