from __future__ import annotations

import os

import faiss
import torch


class FaissBackgroundCache:
    """VLMCache 的背景 ViT token 缓存。

    缓存条目必须同时保存背景 token 和对应的 position_ids。背景 token 可以来自
    另一张图的缓存命中，但 position_ids 必须仍然描述这些 token 在原图中的空间位置。
    """

    def __init__(self, key_dim: int, cache_file_path: str = "background_cache.faiss"):
        self.key_dim = key_dim
        self.cache_file_path = cache_file_path
        self.index_file = os.path.join(self.cache_file_path, "cache.index")
        self.data_file = os.path.join(self.cache_file_path, "cache_data.pt")

        if os.path.exists(self.index_file):
            print(f"Loading existing VLMCache index from {self.index_file}")
            self.index = faiss.read_index(self.index_file)
            self.cached_data = torch.load(self.data_file)
        else:
            print("Initializing new VLMCache index.")
            self.index = faiss.IndexFlatL2(self.key_dim)
            self.cached_data = []
            os.makedirs(self.cache_file_path, exist_ok=True)

    def add_feature(self, key: torch.Tensor, bg_tokens: torch.Tensor, bg_position_ids: torch.Tensor) -> None:
        """写入一个背景缓存条目。

        Args:
            key: [1, key_dim] 的查询键。
            bg_tokens: [N, D] 的背景 ViT tokens。
            bg_position_ids: [3, 1, N] 的背景 token 原始位置编码切片。
        """
        if bg_tokens.shape[0] == 0:
            print("Warning: attempted to add empty background tokens to VLMCache. Skipping.")
            return

        key_np = key.detach().cpu().numpy().astype("float32")
        self.index.add(key_np)

        self.cached_data.append(
            {
                "tokens": bg_tokens.detach().cpu(),
                "position_ids": bg_position_ids.detach().cpu(),
            }
        )
        print(f"Added background tokens to VLMCache. Total items: {self.index.ntotal}")

    def search_feature(self, query_key: torch.Tensor, distance_threshold: float) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """查询相似背景，返回 `(bg_tokens, bg_position_ids)`。

        命中阈值沿用历史实现的 L2 distance 语义：距离越小越相似。
        """
        if self.index.ntotal == 0:
            return None, None

        query_key_np = query_key.detach().cpu().numpy().astype("float32")
        distances, indices = self.index.search(query_key_np, k=1)

        best_distance = distances[0][0]
        best_index = indices[0][0]

        if best_distance < distance_threshold:
            print(
                f"VLMCache HIT! Index: {best_index}/{self.index.ntotal}, "
                f"Distance: {best_distance:.4f} (Threshold: {distance_threshold})"
            )
            cached_item = self.cached_data[best_index]
            return cached_item["tokens"], cached_item["position_ids"]

        print(f"VLMCache MISS! Min Distance: {best_distance:.4f} (Threshold: {distance_threshold})")
        return None, None

    def save(self) -> None:
        if self.index.ntotal > 0:
            print(f"Saving VLMCache to {self.cache_file_path}...")
            faiss.write_index(self.index, self.index_file)
            torch.save(self.cached_data, self.data_file)


# 兼容历史类名，避免旧脚本或 notebook 直接 import FaissCache 时立刻失效。
FaissCache = FaissBackgroundCache
