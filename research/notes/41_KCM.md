# [41] KCM — Enhancing Retrieval-Augmented Large Vision Language Models via Knowledge Conflict Mitigation

- **Tác giả:** Wenbin An, Jiahao Nie, Feng Tian, Mingxiang Cai, Yaqiang Wu, Xiaoqin Zhang, Shijian Lu
- **Hội nghị / Tạp chí:** AAAI 2026 (2026)
- **DOI / URL:** 10.1609/aaai.v40i4.37216 · https://ojs.aaai.org/index.php/AAAI/article/view/37216
- **Tầng:** Tier 2 · **Trạng thái đọc:** `abstract_only` · **Training-free:** `True`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- [Chỉ đọc abstract/metadata — chưa tải được PDF từ AAAI OJS]
- Đề xuất KCM (Knowledge Conflict Mitigation), khung plug-and-play không cần huấn luyện (training-free) giải quyết xung đột giữa tri thức tham số nội tại và ngữ cảnh RAG đa phương thức qua 3 cơ chế: (1) Adaptive Attention Reallocation (tái phân bổ attention theo head về ngữ cảnh truy hồi); (2) Knowledge-Centric Neuron Pruning (cắt tỉa neuron lưu tri thức tham số thô gây xung đột); (3) Context Logit Amplification (khuếch đại logit ngữ cảnh ở đầu ra).
- **Input:**
- Ảnh, câu hỏi và ngữ cảnh truy hồi MRAG (yêu cầu mô hình white-box để can thiệp attention, neuron và logit; chỉ đọc abstract/metadata).
- **Output:**
- Đáp án LVLM sau khi giảm xung đột giữa tri thức tham số và ngữ cảnh ngoài (chỉ đọc abstract/metadata).
- **Mô hình được sử dụng:**
Chỉ đọc abstract/metadata (không suy đoán danh sách LVLM cụ thể).
- **Kết quả đạt được:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn để trích số liệu bảng).
- **Insights:**
- KCM giả định ngữ cảnh RAG cần được ưu tiên trước tri thức tham số nội tại (ngược chiều với kịch bản Knear nhiễu trên nhánh V của CKA-MedVQA, nhưng phù hợp để tham khảo cho nhánh J + Khelp khi có RAG bệnh học đúng).
- **Scope của bài toán:**
Giảm xung đột tri thức tham số–ngữ cảnh không cần huấn luyện cho Multimodal RAG trên LVLM.
- **Data source:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn).
- **Dữ liệu được xử lý ra sao:**
Chỉ đọc abstract/metadata (chưa truy cập toàn văn).
- **Đóng góp thực tế:**
- Đề xuất khung KCM training-free kết hợp 3 mức can thiệp (attention, neuron, logit) tại AAAI 2026 (Vol. 40, No. 4, DOI 10.1609/aaai.v40i4.37216).
- **Chi phí thực hiện (Inferred):**
Chỉ đọc abstract/metadata (training-free, suy luận cần truy cập white-box).
- **Hạn chế của paper:**
- Chưa truy cập được toàn văn PDF từ cổng AAAI; cơ chế ưu tiên ngữ cảnh có rủi ro làm tăng CFR nếu gặp ngữ cảnh nhiễu Knear mà thiếu cổng lọc trước.
- **Lý do chưa tối ưu:**
Chỉ đọc abstract/metadata.
- **Hội nghị kiểm duyệt:** AAAI 2026

## Bằng chứng trích dẫn nguyên văn
- (AAAI 2026 metadata, DOI:10.1609/aaai.v40i4.37216) Enhancing Retrieval-Augmented Large Vision Language Models via Knowledge Conflict Mitigation.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`
- `contrastive_decoding`: `True`
- `attention_head_intervention`: `True`
- `adaptive_retrieval_boundary`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `hallucination_detector_critic`: `False`
- `tests_knowledge_conflict`: `True`

## Khả năng chuyển giao sang CKA-MedVQA
Hữu ích cho nhánh J (khuếch đại ngữ cảnh Khelp khi đã qua lọc), nhưng cần toàn văn PDF để tái hiện chính xác bước neuron pruning.
