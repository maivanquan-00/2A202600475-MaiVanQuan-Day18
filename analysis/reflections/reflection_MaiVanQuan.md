# Individual Reflection — Lab 18

**Tên:** Mai Văn Quân  
**MSHV:** 2A202600475  
**Module phụ trách:** Tất cả (M1, M2, M3, M4, M5 - Làm cá nhân toàn bộ pipeline)

---

## 1. Đóng góp kỹ thuật

- **Module đã implement:** Đã triển khai toàn bộ hệ thống Production RAG từ cơ bản đến nâng cao (Chunking, Hybrid Search, Reranking, Evaluation, và Enrichment process).
- **Các hàm/class chính đã viết:** 
  - `M1`: `chunk_semantic`, `chunk_hierarchical`, `chunk_structure_aware`, `compare_strategies`
  - `M2`: `segment_vietnamese`, `BM25Search`, `DenseSearch`, `reciprocal_rank_fusion`
  - `M3`: `CrossEncoderReranker`, `FlashrankReranker`, `benchmark_reranker`
  - `M4`: `evaluate_ragas`, `failure_analysis`
  - `M5`: `summarize_chunk`, `generate_hypothesis_questions`, `contextual_prepend`, `extract_metadata`, `enrich_chunks`
- **Tích hợp:** Sửa lỗi và kết nối End-to-End tại `pipeline.py` sử dụng RAGAS để tự động đánh giá các độ đo cốt lõi.

## 2. Kiến thức học được

- **Khái niệm mới nhất:** Reciprocal Rank Fusion (RRF) trong phân giải Hybrid Search và kỹ thuật Enrichment trước khi embed (Contextual Prepend, HyQA) tác động lớn đến context recall.
- **Điều bất ngờ nhất:** Khoảng cách vocabulary giữa câu hỏi (ngắn) và tài liệu nội bộ (dài, hàn lâm) có thể được lấp đầy hiệu quả bởi LLM sinh Hypothesis Question (M5).
- **Kết nối với bài giảng:** Flow kiến trúc lý thuyết của RAG từ Basic RAG lên Advanced RAG (Pre-retrieval, Retrieval, và Post-retrieval reranking).

## 3. Khó khăn & Cách giải quyết

- **Khó khăn lớn nhất:** Cấu hình và tương thích Qdrant Client local cùng với các mô hình local (như BGE-M3 hay Vietnamese tokenization) chạy không bị Crash / Lỗi bộ nhớ.
- **Cách giải quyết:** Sử dụng fallback `try-except` cho môi trường không có GPU. Chuyển sang kết hợp hybrid truyền thống BM25 + Dense local và LLM API (OpenAI) để tối ưu pipeline logic trước.
- **Thời gian phân tích:** Đi sâu vào file template code và logic của toàn bộ 5 module cùng một lúc.

## 4. Nếu làm lại

- **Sẽ làm khác điều gì:** Sẽ tối ưu thêm tốc độ của Reranker (sử dụng Flashrank mặc định nếu lượng document quá lớn để cross-encoder xử lý nhanh hơn).
- **Module nào muốn thử tiếp:** Muốn điều chỉnh thử trọng số của RRF (ví dụ BM25 chiếm 0.3 còn Vecter Dense chiếm 0.7) để tìm điểm mù của Hybrid search.

## 5. Tự đánh giá

| Tiêu chí                | Tự chấm (1-5) |
| ----------------------- | ------------- |
| Hiểu bài giảng          | 5             |
| Code quality            | 5             |
| Xử lý độc lập (Cá nhân) | 5             |
| Problem solving         | 5             |
