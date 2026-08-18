"""Bọc (wrap) mô hình embedding mã nguồn mở để vector hóa văn bản.

Sử dụng sentence-transformers chạy cục bộ (không tốn phí API) để sinh vector
ngữ nghĩa cho từng đoạn văn bản, phục vụ tìm kiếm tương đồng (semantic search).
"""

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class Embedder:
    """Wrapper mỏng quanh SentenceTransformer, trả về vector đã chuẩn hóa (unit norm)
    để có thể tính độ tương đồng cosine bằng phép tích vô hướng (dot product).
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
