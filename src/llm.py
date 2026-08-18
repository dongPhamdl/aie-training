"""Gọi Claude (Anthropic API) để sinh câu trả lời dựa trên ngữ cảnh đã truy xuất (RAG)."""

import os

from anthropic import Anthropic

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5")

SYSTEM_PROMPT = (
    "Bạn là trợ lý AI nội bộ hỗ trợ nhân viên ngân hàng tra cứu nhanh các quy định, "
    "chính sách nghiệp vụ. Chỉ trả lời dựa trên nội dung được cung cấp trong phần "
    "NGỮ CẢNH bên dưới, không suy diễn hay bổ sung thông tin ngoài tài liệu. "
    "Nếu ngữ cảnh không đủ để trả lời câu hỏi, hãy nói rõ là chưa tìm thấy thông tin "
    "phù hợp trong tài liệu và đề nghị người dùng liên hệ bộ phận nghiệp vụ liên quan. "
    "Luôn trích dẫn nguồn tài liệu (ví dụ: [Nguồn 1]) ngay sau mỗi thông tin bạn nêu ra. "
    "Trả lời ngắn gọn, rõ ràng, đúng trọng tâm câu hỏi."
)


class LLMClient:
    """Wrapper mỏng quanh Anthropic Messages API để sinh câu trả lời có trích dẫn nguồn."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.client = Anthropic()
        self.model = model

    def generate_answer(self, question: str, context_chunks: list[dict]) -> str:
        context_text = "\n\n".join(
            f"[Nguồn {i + 1}: {chunk['source']}]\n{chunk['text']}"
            for i, chunk in enumerate(context_chunks)
        )

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            # Tác vụ hỏi-đáp trích xuất, không cần suy luận sâu -> effort thấp giúp
            # giảm độ trễ và chi phí. Có thể tăng lên "medium"/"high" cho câu hỏi phức tạp.
            output_config={"effort": "low"},
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"NGỮ CẢNH:\n{context_text}\n\nCÂU HỎI: {question}",
                }
            ],
        )

        return next(block.text for block in response.content if block.type == "text")
