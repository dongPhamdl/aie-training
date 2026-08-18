"""Tải tài liệu văn bản và chia nhỏ (chunk) thành các đoạn phù hợp để embedding."""

from pathlib import Path


def load_documents(data_dir: str) -> list[dict]:
    """Đọc toàn bộ file .txt trong thư mục và trả về danh sách tài liệu thô."""
    documents = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append({"source": path.stem, "text": text})
    return documents


def chunk_documents(
    documents: list[dict], chunk_size: int = 500, overlap: int = 100
) -> list[dict]:
    """Chia mỗi tài liệu thành các đoạn (chunk) có độ dài chunk_size ký tự,
    với phần chồng lấn (overlap) để tránh cắt đứt ngữ cảnh giữa các đoạn.
    """
    chunks = []
    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({"source": doc["source"], "text": chunk_text})
            start += chunk_size - overlap
    return chunks
