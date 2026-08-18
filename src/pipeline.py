"""Ghép các thành phần (document store, embedder, retriever, llm) thành một
pipeline RAG (Retrieval-Augmented Generation) hoàn chỉnh, dễ tái sử dụng.
"""

from .document_store import chunk_documents, load_documents
from .embeddings import Embedder
from .llm import LLMClient
from .retriever import Retriever


class RAGPipeline:
    """Trợ lý hỏi-đáp chính sách ngân hàng dựa trên kỹ thuật RAG.

    Luồng xử lý: câu hỏi -> tìm top-k đoạn tài liệu liên quan nhất (retrieval)
    -> đưa các đoạn đó làm ngữ cảnh cho Claude sinh câu trả lời có trích dẫn nguồn.
    """

    def __init__(self, data_dir: str = "data/policies", top_k: int = 3):
        documents = load_documents(data_dir)
        if not documents:
            raise FileNotFoundError(f"Không tìm thấy tài liệu .txt nào trong '{data_dir}'")

        self.chunks = chunk_documents(documents)
        self.embedder = Embedder()
        self.retriever = Retriever(self.embedder, self.chunks)
        self.llm = LLMClient()
        self.top_k = top_k

    def ask(self, question: str) -> dict:
        relevant_chunks = self.retriever.search(question, top_k=self.top_k)
        answer = self.llm.generate_answer(question, relevant_chunks)
        return {
            "question": question,
            "answer": answer,
            "sources": relevant_chunks,
        }
