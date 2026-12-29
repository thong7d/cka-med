# [32] MR-RAG — MR-RAG: Multimodal Relevance-Aware Retrieval-Augmented Generation for Medical Visual Question Answering

- **Tác giả:** Xuze Li, Haozhao Wang, Zhenyu Huang, Zhongxu Wang, Jinghua Zhang, Ruixuan Li
- **Hội nghị / Tạp chí:** CVPR 2026 (2026)
- **DOI / URL:** N/A · https://openaccess.thecvf.com/content/CVPR2026/html/Li_MR-RAG_Multimodal_Relevance-Aware_Retrieval-Augmented_Generation_for_Medical_Visual_Li_CVPR_2026_paper.html
- **Tầng:** Tier 1 · **Trạng thái đọc:** `abstract_only` · **Training-free:** `False`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- [Chỉ đọc abstract/metadata — chưa tải được PDF từ CVF OA (HTTP 403)]
- Đề xuất khung MR-RAG (Multimodal Relevance-Aware Retrieval-Augmented Generation) cho Medical VQA gồm 2 mô-đun: (1) Multimodal Cooperative Retrieval (MCR) kết hợp tín hiệu nội phương thức và chéo phương thức để truy xuất tài liệu chính xác hơn; (2) Importance-Aware Information Flow Augmentation (IFA) điều chỉnh luồng chú ý (attention pathways) dựa trên điểm liên quan đa phương thức hợp nhất nhằm chống loãng ngữ cảnh và lan truyền nhiễu.
- **Input:**
- Ảnh y tế, câu hỏi lâm sàng và tập tài liệu truy hồi (chỉ đọc abstract/metadata).
- **Output:**
- Đáp án MedVQA sau khi lọc/điều tiết luồng thông tin theo độ liên quan đa phương thức (chỉ đọc abstract/metadata).
- **Mô hình được sử dụng:**
Chỉ đọc abstract/metadata (không suy đoán danh sách backbone cụ thể).
- **Kết quả đạt được:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn để trích số liệu bảng).
- **Insights:**
- Nhấn mạnh nhược điểm của việc nhồi đều tài liệu truy hồi vào LVLM y tế (gây loãng sự kiện quan trọng và lan truyền nhiễu); hướng kết hợp điểm liên quan đa phương thức vào điều tiết luồng thông tin sát trực tiếp bài toán lọc Knear của CKA-MedVQA.
- **Scope của bài toán:**
RAG đa phương thức nhận biết độ liên quan cho bài toán Hỏi–Đáp Ảnh Y tế (Medical VQA).
- **Data source:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn).
- **Dữ liệu được xử lý ra sao:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn).
- **Đóng góp thực tế:**
- Đề xuất cặp mô-đun MCR + IFA giúp chống nhiễu và loãng bằng chứng trong Medical VQA RAG (CVPR 2026, pp. 15010–15019).
- **Chi phí thực hiện (Inferred):**
Chỉ đọc abstract/metadata (không đủ dữ liệu ước lượng).
- **Hạn chế của paper:**
- Chưa truy cập được toàn văn PDF (CVF OA trả 403 khi tải tự động), cần tải thủ công nếu chọn cài đặt lại.
- **Lý do chưa tối ưu:**
Chỉ đọc abstract/metadata.
- **Hội nghị kiểm duyệt:** CVPR 2026

## Bằng chứng trích dẫn nguyên văn
- (CVPR 2026 metadata) MR-RAG: Multimodal Relevance-Aware Retrieval-Augmented Generation for Medical Visual Question Answering, CVPR 2026, pp. 15010-15019.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `True`
- `contrastive_decoding`: `False`
- `attention_head_intervention`: `True`
- `adaptive_retrieval_boundary`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `hallucination_detector_critic`: `False`
- `tests_knowledge_conflict`: `True`

## Khả năng chuyển giao sang CKA-MedVQA
Ý tưởng MCR + IFA sát CKA-MedVQA nhưng cần bản PDF đầy đủ trước khi cài đặt.
