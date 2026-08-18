# AIE Training — Trợ lý AI Tra cứu Chính sách Ngân hàng (RAG Demo)

Dự án demo kỹ thuật minh họa cách xây dựng một ứng dụng LLM thực tế bằng kỹ thuật **RAG (Retrieval-Augmented Generation)**, sử dụng [Claude API](https://platform.claude.com/docs) của Anthropic. Dự án được xây dựng để chuẩn bị kiến thức nền tảng trước khi tham gia khóa đào tạo **AI Engineer**.

## Use case

**Bài toán:** Nhân viên ngân hàng thường phải tra cứu thủ công qua nhiều văn bản chính sách nội bộ (chính sách thẻ, quy định vay vốn, quy trình khiếu nại...) để trả lời khách hàng hoặc phục vụ công việc hàng ngày — tốn thời gian và dễ tra sai/thiếu thông tin.

**Giải pháp:** Một trợ lý AI cho phép đặt câu hỏi bằng ngôn ngữ tự nhiên (tiếng Việt), tự động tìm đoạn văn bản liên quan nhất trong kho tài liệu, và sinh câu trả lời **có trích dẫn nguồn** — giúp giảm thời gian tra cứu và tăng độ tin cậy của câu trả lời (người dùng luôn biết thông tin lấy từ tài liệu nào).

> ⚠️ Toàn bộ dữ liệu trong `data/policies/` là **dữ liệu giả định, tự tạo cho mục đích demo** — không phải chính sách thật của Techcombank hay bất kỳ ngân hàng nào. Không sử dụng dự án này với dữ liệu nội bộ thật mà chưa qua rà soát bảo mật/tuân thủ phù hợp.

## Kiến trúc

```
Câu hỏi người dùng
      │
      ▼
1. Embedding câu hỏi + tài liệu (đã chia nhỏ) thành vector ngữ nghĩa
      │
      ▼
2. Tìm kiếm ngữ nghĩa (semantic search) — lấy top-k đoạn liên quan nhất
      │
      ▼
3. Đưa ngữ cảnh + câu hỏi vào prompt, gọi Claude API
      │
      ▼
4. Trả lời kèm trích dẫn nguồn [Nguồn 1], [Nguồn 2]...
```

**Kỹ năng AI Engineer được minh họa:**

- Xử lý & chia nhỏ tài liệu (document chunking)
- Vector hóa văn bản bằng embedding model mã nguồn mở (semantic embeddings)
- Tìm kiếm tương đồng ngữ nghĩa (vector similarity search)
- Thiết kế prompt cho LLM: system prompt, grounding, giảm ảo giác (hallucination)
- Gọi Claude API qua Anthropic Python SDK (xử lý response, cấu hình `effort`)
- Tổ chức code thành module Python tái sử dụng thay vì chỉ viết trong notebook

## Công nghệ sử dụng

| Thành phần | Công cụ |
|---|---|
| LLM (sinh câu trả lời) | [Claude API](https://platform.claude.com/docs) (Anthropic), mặc định `claude-opus-5` |
| Embedding (vector hóa) | [`sentence-transformers`](https://www.sbert.net/) — mô hình `paraphrase-multilingual-MiniLM-L12-v2` (đa ngôn ngữ, chạy cục bộ, hỗ trợ tiếng Việt) |
| Tìm kiếm vector | `numpy` (cosine similarity trong bộ nhớ — đủ cho quy mô demo) |
| Ngôn ngữ | Python 3.11+ |
| Môi trường chạy | Jupyter Notebook |

## Cấu trúc thư mục

```
.
├── README.md
├── requirements.txt
├── .env.example              # Mẫu file cấu hình API key
├── data/
│   └── policies/              # Tài liệu chính sách mẫu (dữ liệu giả định)
│       ├── chinh_sach_the_tin_dung.txt
│       ├── quy_dinh_vay_von_ca_nhan.txt
│       ├── quy_trinh_khieu_nai.txt
│       ├── chinh_sach_bao_mat_thong_tin.txt
│       └── huong_dan_mo_tai_khoan.txt
├── src/
│   ├── document_store.py     # Tải & chia nhỏ (chunk) tài liệu
│   ├── embeddings.py         # Vector hóa văn bản (embedding)
│   ├── retriever.py          # Tìm kiếm ngữ nghĩa (semantic search)
│   ├── llm.py                # Gọi Claude API sinh câu trả lời
│   └── pipeline.py           # Ghép toàn bộ thành RAGPipeline
└── notebooks/
    └── demo_rag_assistant.ipynb   # Notebook demo từng bước, có giải thích
```

## Cài đặt

**Yêu cầu:** Python 3.11 trở lên, một API key của Anthropic ([đăng ký tại đây](https://console.anthropic.com/)).

```bash
# 1. Tạo và kích hoạt môi trường ảo
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Cấu hình API key
cp .env.example .env
# Mở file .env và điền ANTHROPIC_API_KEY của bạn
```

## Cách chạy

```bash
jupyter notebook notebooks/demo_rag_assistant.ipynb
```

Chạy lần lượt từng cell trong notebook — mỗi bước đều có giải thích kèm theo (tải tài liệu → chia nhỏ → embedding → tìm kiếm → sinh câu trả lời → ghép pipeline hoàn chỉnh → đánh giá nhanh).

**Chạy nhanh bằng code (không qua notebook):**

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline(data_dir="data/policies", top_k=3)
result = pipeline.ask("Lãi suất thẻ tín dụng là bao nhiêu?")

print(result["answer"])
print(result["sources"])
```

## Giải thích các module

| File | Vai trò |
|---|---|
| `document_store.py` | Đọc file `.txt` và chia thành các đoạn (chunk) có độ dài cố định, chồng lấn nhau để không cắt đứt ngữ cảnh |
| `embeddings.py` | Bọc mô hình `sentence-transformers` để chuyển văn bản thành vector số |
| `retriever.py` | Lưu embedding các đoạn trong bộ nhớ, tìm top-k đoạn gần nhất với câu hỏi bằng cosine similarity |
| `llm.py` | Gọi Claude API với system prompt yêu cầu chỉ trả lời dựa trên ngữ cảnh và luôn trích dẫn nguồn |
| `pipeline.py` | Class `RAGPipeline` ghép 4 module trên thành một luồng xử lý end-to-end |

## Hạn chế của phiên bản demo

Đây là bản demo phục vụ mục đích học tập, có một số đơn giản hóa có chủ đích so với hệ thống production:

- **Lưu trữ vector trong bộ nhớ** (numpy array) — phù hợp với vài chục tài liệu, không phù hợp với kho tri thức lớn (cần vector database như Pinecone, Weaviate, Qdrant, pgvector...)
- **Chia nhỏ tài liệu theo số ký tự cố định** — chưa xét đến cấu trúc ngữ nghĩa (câu, đoạn, tiêu đề)
- **Chỉ hỗ trợ file `.txt`** — thực tế cần xử lý PDF, Word, dữ liệu từ hệ thống nội bộ
- **Chưa có bộ đánh giá tự động** (evaluation set với đáp án chuẩn, đo độ chính xác retrieval và chất lượng câu trả lời)
- **Mỗi câu hỏi độc lập** — chưa hỗ trợ hội thoại nhiều lượt (multi-turn) với ngữ cảnh trước đó
- **Chưa có guardrails** — chặn câu hỏi ngoài phạm vi, nội dung nhạy cảm, giới hạn tần suất gọi API

Xem thêm bảng "Hướng mở rộng" ở cuối notebook để biết cách nâng cấp từng hạng mục lên chuẩn production.

## Ghi chú bảo mật

- **Không commit file `.env`** chứa API key thật lên Git (đã được thêm vào `.gitignore`).
- API key nên được coi là bí mật — không chia sẻ, không hardcode trong code.
- Dữ liệu trong `data/policies/` là dữ liệu giả định; khi áp dụng vào dữ liệu nội bộ thật, cần tuân thủ chính sách bảo mật thông tin và phân quyền truy cập phù hợp trước khi đưa vào hệ thống LLM (kể cả khi chạy cục bộ).

## Tài liệu tham khảo

- [Anthropic API Documentation](https://platform.claude.com/docs)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [Sentence-Transformers Documentation](https://www.sbert.net/)
- Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"* (2020) — bài báo gốc giới thiệu kỹ thuật RAG
