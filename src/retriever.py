"""Tìm kiếm ngữ nghĩa (semantic search) trên tập vector đã được embedding."""

import numpy as np

from .embeddings import Embedder


class Retriever:
    """Lưu trữ embedding của các đoạn văn bản (chunk) trong bộ nhớ và cho phép
    truy vấn top-k đoạn liên quan nhất tới một câu hỏi, dựa trên độ tương đồng cosine.
    """

    def __init__(self, embedder: Embedder, chunks: list[dict]):
        self.embedder = embedder
        self.chunks = chunks
        self.chunk_embeddings = embedder.embed([c["text"] for c in chunks])

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_embedding = self.embedder.embed([query])[0]
        # Các vector đã được chuẩn hóa (unit norm) nên tích vô hướng = cosine similarity
        scores = self.chunk_embeddings @ query_embedding
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            result = dict(self.chunks[idx])
            result["score"] = float(scores[idx])
            results.append(result)
        return results
