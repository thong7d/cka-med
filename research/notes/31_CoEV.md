# [31] CoEV — Hallucination Detection and Correction in Medical VLMs via Counter-Evidence Verification

- **Tác giả:** Nan Zhou, Ke Zou, Meng Liu, Linchao He, Jiaqi Zhu, Yi Zhang, Hu Chen, and Huazhu Fu
- **Hội nghị / Tạp chí:** MICCAI 2026 (2026)
- **DOI / URL:** 10.48550/arXiv.2606.18609 · https://papers.miccai.org/miccai-2026/paper/0281_paper.pdf
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Framework hậu kiểm (post-hoc), plug-and-play và không cần huấn luyện (training-free) nhằm phát hiện và hiệu chỉnh ảo giác trong VLM y khoa thông qua xác minh phản chứng cứ (Counter-Evidence Verification — CoEV) (p. 1–2).
- Gồm 3 mô-đun chính trong pipeline chẩn đoán:
  1. Diagnosis-Grounded Module (DGM) (p. 3): Trích xuất các khẳng định lâm sàng dương tính C_pos từ văn bản sinh T_gen qua bộ phân tích ngữ nghĩa P(·), sau đó dùng mô-đun định vị X-quang G(I, c_i) xác định vùng bằng chứng thị giác B_i kèm độ tin cậy s_i (đặt δ_i = 1 nếu s_i > 0).
  2. Counter-Evidence Consistency Evaluation (CECE) (p. 4): Gồm Evidence Intervention Module (EIM) che vùng B_i bằng pixel đen (I'_i = M(I, B_i)) để tạo ảnh phản chứng cứ, và Grounding Estimator (GE) chạy lại VLM (T'_i = g_θ(I'_i)) để kiểm tra khẳng định c_i có còn tồn tại (ϕ(c_i, T'_i)); nếu biến mất (z_i = 1) là phụ thuộc bằng chứng thị giác, nếu vẫn tồn tại (z_i = 0) là ảo giác do tiên nghiệm ngôn ngữ (linguistic priors).
  3. Diagnosis Mapper (DM) (p. 4): Kết hợp tính đúng đắn văn bản f_i ∈ {0, 1} và tính gắn kết thị giác z_i ∈ {0, 1} vào bản đồ chẩn đoán 4 góc phần tư (Q1–Q4, Eq. 6), trong đó Q1 (f_i = 1, z_i = 1) là hợp lệ (y_i = 0) và Q2, Q3, Q4 bị gắn nhãn ảo giác (y_i = 1).
- Hiệu chỉnh hậu kiểm (CoEV-Guided Correction) (p. 4–5): Với Med-VQA dạng đóng, đảo/hiệu chỉnh câu trả lời khi rơi vào Q2, Q3 (Â = A ⊕ I[Ω ∈ {Q2, Q3}], Eq. 7); với sinh báo cáo y khoa (MRG), dùng LLM viết lại từng câu bị gắn cờ ảo giác (s'_i = R(s_i, p), Eq. 8) theo chỉ dẫn bằng chứng thị giác.
- **Input:**
- Ảnh y khoa I (ảnh X-quang ngực hoặc ảnh y khoa trong Med-VQA) và đầu ra văn bản sinh T_gen của VLM: báo cáo X-quang R_gen = {s_1, ..., s_n} cho MRG, hoặc câu hỏi Q kèm câu trả lời dự đoán A = g_θ(I, Q) cho Med-VQA (p. 3–5).
- Khi đánh giá thực nghiệm, sử dụng thêm đáp án/báo cáo chuẩn (gold-standard) qua mô hình GREEN [18] để tạo nhãn ground-truth ảo giác (Section 3.1, p. 5).
- **Output:**
- Nhãn phát hiện ảo giác nhị phân y ∈ {0, 1} cho từng khẳng định và bản đồ chẩn đoán 4 góc phần tư Ω ∈ {Q1, Q2, Q3, Q4} kèm vùng bằng chứng B_i hỗ trợ giải thích lâm sàng (p. 3–4, Fig. 1).
- Đầu ra đã hiệu chỉnh hậu kiểm: câu trả lời Med-VQA đã xác minh/hiệu chỉnh Â (Eq. 7, p. 5) hoặc báo cáo y khoa đã viết lại các câu ảo giác R̂ (Eq. 8, p. 5).
- **Mô hình được sử dụng:**
- VLM đa dụng được đánh giá: InternVL3-2B (Table 1, p. 6), InternVL-8B (Tables 2–3, p. 7), Qwen2-3B (Tables 1–3, p. 6–7).
- VLM tinh chỉnh y khoa được đánh giá: Lingshu-7B và LLaVA-Med (Tables 1–3, p. 6–7).
- Baselines phát hiện ảo giác (Table 1, p. 6): RadFlag [25], Semantic Entropy (SE) [7], Vision-Amplified Semantic Entropy (VASE) [13].
- Mô hình gán nhãn ground-truth khi đánh giá: GREEN [18] (p. 5); bài báo không nêu rõ tên mô hình cụ thể dùng cho semantic parser P(·), radiology expert grounder G, và LLM viết lại R(s_i, p).
- **Kết quả đạt được:**
- Phát hiện ảo giác (Table 1, p. 6): Trung bình vượt phương pháp tốt thứ hai +3.0% PR-AUC và +3.1% ROC-AUC (Section 3.2, p. 6; Abstract p. 1 ghi ROC-AUC +3.9%). Trên MIMIC-VQA, InternVL3-2B đạt PR-AUC 81.31% (+10.77%) và ROC-AUC 76.95% (+8.89%); Qwen2-3B đạt PR-AUC 90.89% và ROC-AUC 72.65%. Trên VQA-RAD, Qwen2-3B đạt PR-AUC 92.16% và LLaVA-Med đạt PR-AUC 86.57% (+14.71% so với RadFlag 71.86%).
- Hiệu chỉnh MRG (Table 2, p. 7; p. 6): Trung bình F1-5 tăng +7.01% trên MIMIC-CXR và +8.16% trên IU-Xray (p. 6). InternVL-8B trên MIMIC-CXR tăng F1-5 từ 49.80% lên 64.96% (+15.16%) và giảm C-I từ 49.10% xuống 38.67%; trên IU-Xray giảm C-I từ 61.33% xuống 49.47% (-11.86%). Lingshu-7B trên MIMIC-CXR tăng F1-5 từ 30.35% lên 34.15% và giảm C-I từ 47.35% xuống 37.08%. LLaVA-Med trên IU-Xray tăng F1-14 (43.41% → 57.50%) nhưng giảm F1-5 (22.83% → 12.50%).
- Hiệu chỉnh Med-VQA (Table 3, p. 7; p. 6–7): Độ chính xác tăng trung bình 13.04% trên các bộ dữ liệu. Qwen2-3B tăng từ 51.83% lên 78.99% (+27.16%) trên MIMIC-VQA và từ 71.31% lên 78.09% (+6.78%) trên VQA-RAD; Lingshu-7B tăng từ 64.42% lên 78.22% (+13.80%) trên MIMIC-VQA và từ 78.09% lên 91.24% (+13.15%) trên VQA-RAD.
- Ablation trên MIMIC-CXR (Table 4, p. 7): Không dùng trục nào đạt F1 = 0.5064; chỉ trục thị giác đạt F1 = 0.5460; chỉ trục văn bản đạt F1 = 0.5986; kết hợp cả hai trục đạt F1 = 0.6112 (Precision 0.7750, Recall 0.5046).
- **Insights:**
- Các phương pháp dựa trên bản đồ chú ý (attention) hoặc độ bất định thuần văn bản không phân biệt được câu trả lời đúng nhờ suy luận thị giác với câu trả lời đoán theo tiên nghiệm ngôn ngữ; che phản chứng cứ vùng ảnh B_i kiểm chứng trực tiếp tính phụ thuộc nhân quả vào bằng chứng thị giác (p. 2, 4, 8).
- Hai trục đánh giá tính đúng đắn văn bản (f_i) và phụ thuộc thị giác (z_i) bổ trợ trực tiếp cho nhau: chỉ dùng trục văn bản bỏ sót phát biểu hợp lý về ngôn ngữ nhưng thiếu căn cứ ảnh, còn kết hợp cả hai nâng F1-Score trên MIMIC-CXR lên 0.6112 (so với 0.5460 khi chỉ dùng trục thị giác và 0.5986 khi chỉ dùng trục văn bản) (Table 4, p. 7–8).
- Trong ca đa bệnh lý, che riêng vùng tổn thương A chỉ làm biến đổi khẳng định A mà không gây nhiễu OOD toàn cục sang khẳng định B, cho phép hiệu chỉnh cục bộ từng câu chính xác (p. 8, Fig. 2).
- **Scope của bài toán:**
- Hai tác vụ: Trả lời câu hỏi thị giác y khoa dạng đóng (Med-VQA) và Sinh báo cáo X-quang (MRG) (p. 4–5).
- Áp dụng ở giai đoạn hậu kiểm suy luận (post-hoc) cho cả VLM đa dụng cỡ nhỏ–trung bình (2B–8B) lẫn VLM y khoa chuyên biệt, không cần chỉnh sửa trọng số (p. 2, 6–7).
- **Data source:**
- Med-VQA (p. 5): VQA-RAD [11] và MIMIC-VQA (MIMIC-Ext-MIMIC-CXR-VQA [2]).
- MRG — Sinh báo cáo X-quang (p. 5): MIMIC-CXR [10] và IU-Xray [6] (sử dụng tập kiểm thử chính thức — official test splits).
- Số lượng mẫu chi tiết của từng tập kiểm thử không được nêu trong bài.
- **Dữ liệu được xử lý ra sao:**
- Với văn bản sinh T_gen, bộ phân tích ngữ nghĩa P(·) trích xuất danh sách các khẳng định lâm sàng dương tính C_pos = {c_i | P(T_gen)[i] = 1} (Eq. 2, p. 3).
- Chuyên gia định vị X-quang G(I, c_i) dự đoán hộp giới hạn vùng ảnh B_i ⊂ I và điểm tin cậy s_i ∈ [0, 1] (δ_i = 1 nếu s_i > 0) (Eq. 3, p. 3).
- Toán tử can thiệp M(I, B_i) thay vùng B_i bằng các pixel đen để tạo ảnh phản chứng cứ I'_i mà vẫn giữ nguyên phần ngữ cảnh ảnh còn lại (Eq. 4, p. 4).
- Dùng mô hình GREEN [18] đối chiếu với đáp án/báo cáo chuẩn để tạo nhãn ground-truth ảo giác cho việc đánh giá thực nghiệm (Section 3.1, p. 5).
- **Đóng góp thực tế:**
- Đề xuất CoEV — framework plug-and-play, training-free kết hợp can thiệp phản chứng cứ ở mức vùng ảnh với phân tích văn bản để vừa phát hiện vừa hiệu chỉnh ảo giác cho VLM y khoa (p. 1–2).
- Giới thiệu mô-đun CECE (EIM + GE) kiểm tra sự phụ thuộc nhân quả của khẳng định vào vùng bằng chứng ảnh, tách bạch ảo giác do tiên nghiệm ngôn ngữ khỏi suy luận dựa trên ảnh (p. 4).
- Đề xuất Bản đồ Chẩn đoán 4 góc phần tư (Q1–Q4) phân loại chi tiết sai sót văn bản và thiếu gắn kết thị giác, cung cấp vùng bằng chứng B_i giúp bác sĩ truy vết nguồn gốc lỗi (p. 4, 8).
- Đạt hiệu quả vượt trội nhất quán trên 4 bộ dữ liệu y khoa (MIMIC-CXR, IU-Xray, VQA-RAD, MIMIC-VQA) cho cả phát hiện ảo giác lẫn hiệu chỉnh hậu kiểm báo cáo và Med-VQA (Tables 1–4, p. 6–7).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài: Bài báo không nêu cấu hình GPU, VRAM, độ trễ suy luận (latency), hay chi phí tính toán/API cụ thể.
- (Inferred) Chi phí suy luận tăng tuyến tính theo số khẳng định dương tính |C_pos| trên mỗi ảnh: mỗi khẳng định đòi hỏi chạy bộ định vị G(I, c_i), thêm 1 lượt forward VLM trên ảnh bị che đen I'_i, bước kiểm tra tồn tại ϕ(c_i, T'_i) và (khi hiệu chỉnh MRG) gọi LLM viết lại từng câu ảo giác; do đó tác vụ sinh báo cáo dài (nhiều phát hiện) tốn chi phí gấp nhiều lần so với 1 câu hỏi Med-VQA đơn.
- **Hạn chế của paper:**
- Thiếu chi tiết triển khai các mô-đun phụ trợ: Bài báo không nêu rõ mô hình cụ thể dùng cho semantic parser P(·), radiology grounder G, hàm kiểm tra tồn tại ϕ, LLM viết lại R, cũng như cách ước lượng tính đúng đắn văn bản f_i ở pha suy luận khi không có đáp án chuẩn (Eq. 1–8, p. 3–5).
- Chỉ xử lý khẳng định dương tính và phụ thuộc độ chính xác của G: DGM chỉ lọc các phát hiện dương tính C_pos (Eq. 2, p. 3) và chỉ kiểm chứng khi s_i > 0, bỏ sót ảo giác âm tính giả (phủ định sai) hoặc trường hợp G định vị nhầm vùng B_i.
- Giới hạn của việc che pixel đen và cơ chế hiệu chỉnh: Toán tử đảo đáp án A ⊕ I[Ω ∈ {Q2, Q3}] (Eq. 7, p. 5) chỉ áp dụng cho câu hỏi đóng/nhị phân; trên MRG vẫn có trường hợp chỉ số cục bộ giảm sau hiệu chỉnh (F1-5 của LLaVA-Med trên IU-Xray giảm từ 22.83% xuống 12.50%, C-S của Lingshu-7B trên IU-Xray tăng từ 1.90% lên 10.79%, Table 2, p. 7).
- Chưa xử lý bất nhất đa phương thức phức tạp và chưa tối ưu cho hệ thống hỗ trợ lâm sàng thời gian thực (Section 4, p. 9).
- **Lý do chưa tối ưu:**
- Chỉ can thiệp hậu kiểm ở mức ảnh đầu vào và văn bản đầu ra (black-box/post-hoc), không tối ưu hóa trực tiếp quá trình giải mã xác suất (như contrastive decoding) hay can thiệp biểu diễn nội tại/attention của VLM ngay trong lúc sinh (p. 2–5).
- Chất lượng phát hiện và hiệu chỉnh phụ thuộc vào năng lực của các mô-đun ngoại vi (bộ tách khẳng định P, bộ định vị y khoa G, LLM viết lại R) và đòi hỏi chạy lại VLM cho từng khẳng định dương tính thay vì một lượt forward duy nhất (p. 3–5).
- Thiết kế hiện tại tập trung vào khẳng định dương tính trên X-quang ngực và Med-VQA đóng, chưa tối ưu cho câu hỏi mở/trắc nghiệm đa lựa chọn phức tạp hoặc các phương thức ảnh ngoài phạm vi bộ định vị G (p. 5, 9).
- **Hội nghị kiểm duyệt:** MICCAI 2026

## Bằng chứng trích dẫn nguyên văn
- (p. 1) CoEV performs bidirectional verification between textual assertions and visual evidence, testing whether each statement is supported by its corresponding evidence region, and assigns each statement into a four-quadrant diagnostic map capturing combinations of text factuality and visual grounding.
- (p. 2) Unlike methods requiring external models or fine-tuning [9,23], CoEV performs diagnosis-informed interventions by selectively masking visual regions as counterfactual probes. This tests whether assertions depend on visual evidence or linguistic priors.
- (p. 3) Specifically, y = 1 indicates a hallucination, which defined as a claim that is either factually incorrect (f = 0) or insensitive to the masking of referenced visual regions (z = 0).
- (p. 4) Specifically, zi = 1 confirms visual grounding via evidence reliance, while zi = 0 reveals a prior-driven hallucination where the claim persists despite intervention.
- (p. 6) Compared to the second-best method, CoEV achieves an average absolute improvement of 3.0% in PR-AUC and 3.1% in ROC-AUC.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `True`

## Khả năng chuyển giao sang CKA-MedVQA
- Khả thi trực tiếp trên Qwen2.5-VL-3B: Bài báo đã chứng minh mức tăng mạnh trên Qwen2-3B (+27.16% ở MIMIC-VQA, +6.78% ở VQA-RAD); Qwen2.5-VL-3B còn có năng lực grounding tọa độ bounding box tích hợp sẵn, có thể tự đảm nhiệm bước định vị G(I, c_i) (hoặc kết hợp detector X-quang) theo cách training-free.
- Với VinDr-CXR (X-quang ngực — sát nhất với bối cảnh bài báo): Dùng tọa độ vùng bệnh lý dự đoán để che phản chứng cứ M(I, B_i) bằng pixel đen và chạy lại Qwen2.5-VL-3B; nếu khẳng định bệnh lý không biến mất (z_i = 0), phát hiện mô hình đang đoán theo tiên nghiệm nhãn phổ biến và kích hoạt lọc/hiệu chỉnh.
- Với SLAKE (Med-VQA đa cơ quan/đa mô thức X-quang, CT, MRI): Do SLAKE không chỉ là X-quang ngực, cần dùng khả năng grounding zero-shot của Qwen2.5-VL-3B (hoặc ROI/mask giải phẫu) để xác định vùng B_i cho câu hỏi Yes/No theo Eq. (7); với câu hỏi mở, thay toán tử đảo nhị phân bằng sinh lại có đối chiếu vùng ảnh.
- Với MedXpertQA-MM (trắc nghiệm y khoa đa lựa chọn phức tạp): Eq. (7) không áp dụng trực tiếp cho đa lựa chọn A/B/C/D/E; có thể tích hợp cơ chế CECE làm bộ kiểm chứng phụ thuộc thị giác (visual grounding critic) cho lựa chọn ứng viên—che vùng bằng chứng liên quan và kiểm tra độ sụt giảm log-prob/tự tin của đáp án để phát hiện đáp án dựa trên tiên nghiệm ngôn ngữ trước khi ra quyết định cuối.
