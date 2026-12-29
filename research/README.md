# Research Gap Discovery Workflow (`research/gap-discovery`)

Quy trình tìm kiếm, đọc toàn văn, trích xuất cơ chế, thử nghiệm và kiểm tra tính mới nhằm xác định *Research Gap* cho đề tài **CKA-MedVQA** (giai đoạn văn liệu 2024–2026).

## Cấu trúc thư mục
- `research/queries.yaml`: Tập truy vấn Boolean 2 tầng và danh sách bài hạt giống (*forward snowballing*).
- `research/corpus/candidates.csv`: Danh sách toàn bộ bài báo ứng viên sau khi tìm kiếm, khử trùng lặp và xác minh venue.
- `research/notes/<paper_id>.md`: Ghi chép chuẩn hóa 16 trường (khớp `Table 1` của Google Sheet `Thesis-notes`) kèm bằng chứng trích đoạn và số trang.
- `research/mechanism_matrix.csv`: Ma trận `Bài báo × Cơ chế` phục vụ phát hiện ô trống.
- `scripts/lit/verify_corpus.py`: Kiểm tra tự động năm xuất bản (`>= 2024`), venue, DOI, trùng lặp và phân loại bình duyệt/preprint.

## Quy tắc cốt lõi
1. **Phân tầng nguồn:** Chỉ bài đã bình duyệt (hội nghị A/A\* hoặc tạp chí Q1–Q2, 2024–2026) được đưa vào `Table 1` và dùng làm baseline/trích dẫn chính; bài `arXiv`-only được tách sang tab `Preprint`.
2. **Chống bịa đặt:** Bài open-access đọc toàn văn PDF; bài không mở toàn văn đánh dấu `access=abstract_only` và để trống các hàng đòi hỏi toàn văn.
3. **Append-only trên `Thesis-notes`:** Đã sao lưu `Thesis-notes_backup_2026-12-29` (`1oeJQzfx5WHA6thLEGYmaH4aKykEXGE2wR6iypTqSFpc`). Chỉ chỉnh 1 ô venue `CRAG` (IJCNLP-AACL 2026) và thêm `TUNE` theo phê duyệt; mọi mục mới chỉ append.
4. **Chống overfit benchmark:** Giữ nguyên giao thức khóa `dev`/`test` (`SLAKE`, `VinDr-CXR`, `MedXpertQA-MM`), chỉ sweep ngưỡng trên `dev`, đánh giá `test` 1 lần kèm Paired Image-Cluster Bootstrap `2.000×`.
