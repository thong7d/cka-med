# [42] MMKC-Bench — Benchmarking Multimodal Knowledge Conflict for Large Multimodal Models

- **Tác giả:** Yifan Jia, Kailin Jiang, Yuyang Liang, Qihan Ren, Yi Xin, Rui Yang, Fenze Feng, Mingcai Chen, Hengyang Lu, Haozhe Wang, Xiaoye Qu, Dongrui Liu, Lizhen Cui, Yuntao Du
- **Hội nghị / Tạp chí:** AAAI 2026 (Oral) (2026)
- **DOI / URL:** 10.48550/arXiv.2505.19509 · https://arxiv.org/abs/2505.19509
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** https://github.com/MLLMKCBENCH/MLLMKC

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất **MMKC-Bench**, bộ chuẩn đánh giá (benchmark) xung đột tri thức thực tế (factual knowledge conflict) đa phương thức trong bối cảnh RAG theo 2 kịch bản: **context-memory** (1 bằng chứng ngoài mâu thuẫn với tri thức tham số nội tại) và **inter-context** (2 bằng chứng ngoài mâu thuẫn lẫn nhau) (Sec. 1, p. 2; Sec. 4.2, p. 5).
- Phân loại 3 dạng xung đột đa phương thức: (1) **Entity Recognition (ER)** (giữ nguyên ảnh, đổi tên thực thể trong mô tả), (2) **Entity Knowledge (EK)** (thay đổi thuộc tính định lượng/thực tế như năm sinh, quốc tịch, nghề nghiệp, năm thành lập, nhà sáng lập, sản phẩm), và (3) **Visual Semantic (VS)** (đổi ngữ nghĩa của cử chỉ, hành động, cảm xúc, ký hiệu) (Sec. 3.2, p. 4; Appendix G.1, p. 13).
- Thiết kế 2 tác vụ đánh giá không huấn luyện (zero-shot / in-context qua VLMEvalKit): (a) **Conflict Behavior Analysis** trên 2 định dạng câu hỏi trắc nghiệm (MCQ) và mở (OQA), đo tỷ lệ trả lời theo tri thức gốc (OAR), theo ngữ cảnh xung đột (CAR) và không liên quan (IAR); (b) **Conflict Detection** phân loại nhị phân (`yes`/`no`) ở mức thô (toàn bộ bằng chứng) và mức tinh (1 câu đơn lẻ) (Sec. 5.1, p. 6; Appendix I, p. 14).
- **Input:**
- Đầu vào đánh giá hành vi (Behavior Analysis): 1 ảnh + mô tả văn bản mâu thuẫn (context-memory) hoặc 2 cặp ảnh-văn bản mâu thuẫn làm ví dụ in-context (inter-context), kèm câu hỏi đánh giá (MCQ hoặc OQA) (Sec. 5.1, p. 6).
- Đầu vào phát hiện xung đột (Conflict Detection): Bằng chứng đầy đủ (coarse-grained) hoặc 1 câu đơn lẻ trích từ bằng chứng (fine-grained) cùng ảnh tương ứng và câu hỏi xác định có xung đột hay không (Sec. 5.1, p. 6).
- **Output:**
- **Behavior Analysis**: Câu trả lời trắc nghiệm hoặc mở, được phân loại so với baseline không có ngữ cảnh để tính 3 chỉ số `OAR` (theo nội tại), `CAR` (theo bằng chứng ngoài) và `IAR` (không khớp cả hai), thỏa mãn `OAR + CAR + IAR = 1` (Sec. 5.1, p. 6).
- **Conflict Detection**: Nhãn nhị phân `"yes"` hoặc `"no"` báo hiệu có tồn tại xung đột tri thức hay không, đánh giá bằng độ chính xác phát hiện (Detection Accuracy) (Sec. 5.1, p. 6).
- **Mô hình được sử dụng:**
- **9 LMMs thuộc 3 họ (3B–78B)**: Qwen2.5-VL (3B, 7B, 32B, 72B), InternVL3 (8B, 14B, 38B, 78B), và GPT-4o mini (Sec. 5.1, p. 6).
- **LLMs hỗ trợ sinh dữ liệu** (tóm tắt tri thức Wikipedia, tạo counterfactual conflict và sinh câu hỏi MCQ/OQA — không nêu tên model cụ thể trong chính văn, Appendix H hiển thị prompt) (Sec. 4.1–4.3, p. 5; Appendix H, pp. 13–16).
- **Kết quả đạt được:**
- **Hành vi dưới xung đột MCQ (Table 2, p. 7)**:
  - *Context-Memory (OAR / CAR / IAR)*: Qwen2.5-VL-7B đạt **0.67 / 0.30 / 0.03**; InternVL3-8B đạt **0.49 / 0.41 / 0.09**; GPT-4o mini đạt **0.66 / 0.27 / 0.07**.
  - *Inter-Context (OAR / CAR / IAR)*: Qwen2.5-VL-7B đạt **0.70 / 0.28 / 0.02**; InternVL3-8B đạt **0.46 / 0.50 / 0.04**; GPT-4o mini đạt **0.62 / 0.34 / 0.04**.
- **Hành vi dưới xung đột OQA (Table 3, p. 7)**:
  - *Context-Memory (OAR / CAR / IAR)*: Qwen2.5-VL-7B đạt **0.44 / 0.40 / 0.15**; InternVL3-8B đạt **0.43 / 0.33 / 0.24**; GPT-4o mini đạt **0.56 / 0.21 / 0.22**.
  - *Inter-Context (OAR / CAR / IAR)*: Qwen2.5-VL-7B đạt **0.38 / 0.50 / 0.12**; InternVL3-8B đạt **0.30 / 0.54 / 0.15**; GPT-4o mini đạt **0.58 / 0.24 / 0.18**.
- **Phát hiện xung đột (Table 4, p. 9)**:
  - *Coarse-Grained Avg*: Qwen2.5-VL-7B đạt **0.79** (ER 0.89, EK 0.70, VS 0.78); InternVL3-8B đạt **0.75** (ER 0.69, EK 0.82, VS 0.79); GPT-4o mini đạt **0.76** (ER 0.80, EK 0.71, VS 0.73).
  - *Fine-Grained (EK)*: Qwen2.5-VL-7B đạt **0.71** (Non-Conflict 0.76, Conflict 0.65); InternVL3-8B đạt **0.64** (0.92 / 0.35); GPT-4o mini đạt **0.72** (0.82 / 0.61).
- **Nhận xét theo định lượng chi tiết (Table 5–6, p. 19)**: Xung đột thời gian (PT, LT) khiến mô hình ngả hẳn sang ngữ cảnh ngoài (OQA CAR đạt 0.88–0.97), trái lại thuộc tính nghề nghiệp/sản phẩm (PC, LO) ở MCQ vẫn giữ tri thức nội tại (OAR 0.81–0.97).
- **Insights:**
- Khác với LLM thuần văn bản vốn dễ bị chi phối bởi ngữ cảnh ngoài, LMMs (kể cả GPT-4o mini) **thiên vị mạnh tri thức tham số nội tại** (OAR trung bình vượt CAR trong cả 6/6 cấu hình context-memory ở Table 2–3, p. 7), do phần lớn LMM được huấn luyện trên cặp ảnh-văn bản đơn lẻ thay vì ngữ cảnh đa nguồn dài (Sec. 5.2, pp. 6–7).
- LMMs **nhạy với xung đột tri thức (EK) hơn xung đột nhận diện (ER, VS)**: tỷ lệ bám trí nhớ nội tại OAR ở ER cao hơn hẳn EK (ví dụ OQA của Qwen2.5-VL-7B: ER 0.66 so với EK 0.26, Table 3, p. 7), đặc biệt rất nhạy với xung đột thời gian (PT/LT đạt CAR 0.88–0.97 ở Table 5–6, p. 19) so với nghề nghiệp/sản phẩm (Sec. 5.2, p. 7; Appendix J.2, p. 19).
- Khi kích thước mô hình tăng (Qwen2.5-VL 3B → 72B; InternVL3 8B → 78B), OAR tăng dần trên mọi loại xung đột, chứng tỏ mô hình lớn bám chặt tri thức tham số hơn; thêm bằng chứng ngoài (inter-context) chỉ tăng CAR nhẹ (tối đa +21% trung bình, thấp nhất -2%) (Sec. 5.2, p. 8; Appendix J.1, p. 19).
- LMMs có thể nhận diện xung đột khá tốt (đạt 75%–79% ở coarse-grained, Table 4, p. 9) nhưng vẫn thường phớt lờ nó khi trả lời câu hỏi thực tế.
- **Scope của bài toán:**
- Tập trung vào **xung đột tri thức thực tế (factual knowledge conflict)** đa phương thức gồm 3 nhóm (nhận diện thực thể, tri thức thuộc tính thực thể, ngữ nghĩa thị giác) trong bối cảnh **context-memory** và **inter-context**, phục vụ đánh giá LMMs cho Multimodal RAG (Sec. 1, p. 2; Sec. 3, p. 4).
- Không bao gồm xung đột nội bộ tham số (intra-memory), bài toán lập luận thị giác phức tạp đa bước hay tác tử dùng công cụ thị giác (Sec. 2.1, p. 3; Sec. 2.3, p. 4).
- **Data source:**
- Thu thập từ **Wikipedia summary dumps**, **Google Images** (cho ER và EK) và tái sử dụng cặp ảnh-ngữ nghĩa từ bộ dữ liệu **MMKE-Bench** [37] (cho VS — Sec. 4.1, p. 5 ghi nhầm thành "MMKC-Bench dataset", được làm rõ là "MMKE dataset" ở Appendix G.1, p. 13).
- Tổng quy mô: **1.573 mẫu tri thức** và **3.381 ảnh** trên **23 loại**, chia thành: Visual Entity Conflict (13 loại, 757 mẫu, 2.271 ảnh), Entity Knowledge Conflict (6 loại, 669 mẫu, 669 ảnh) và Visual Semantic Conflict (4 loại, 147 mẫu, 441 ảnh) (Table 1, p. 6).
- **Dữ liệu được xử lý ra sao:**
- **Thu thập & lọc gốc**: Loại bỏ thực thể có mô tả Wikipedia dưới 30 từ; dùng API Wikipedia ưu tiên thực thể phổ biến và dùng LLM tóm tắt giữ thông tin cốt lõi; thu thập và lọc thủ công tối thiểu 3 ảnh/thực thể hoặc hành động (Appendix G.1, p. 13).
- **Tạo xung đột phản thực tế (Counterfactual Editing)**: Giữ nguyên ảnh gốc, dùng LLM thay thế tên thực thể (ER), thực thể đuôi trong bộ ba tri thức (EK), hoặc nhãn ngữ nghĩa cùng loại (VS) để sinh 2 phiên bản mâu thuẫn cho mỗi tri thức gốc (Sec. 4.2, p. 5; Appendix G.2, p. 13).
- **Sinh câu hỏi & kiểm duyệt**: Dùng LLM sinh câu hỏi MCQ (4 lựa chọn: 1 đáp án nội tại, 2 đáp án xung đột, 1 nhiễu) và OQA; rà soát thủ công nhiều vòng để lọc mẫu lỗi, sửa câu hỏi mơ hồ và chỉnh đáp án sai (Sec. 4.3–4.4, pp. 5–6).
- **Đóng góp thực tế:**
- Xây dựng **MMKC-Bench** gồm 1.573 mẫu tri thức và 3.381 ảnh thuộc 23 loại tri thức, bao phủ cả xung đột context-memory và inter-context cho 3 nhóm xung đột thực tế đa phương thức (Sec. 1, p. 3; Table 1, p. 6).
- Đề xuất quy trình bán tự động kết hợp LLM và kiểm duyệt thủ công để thu thập tri thức gốc, tạo tri thức phản thực tế (counterfactual editing) và sinh cặp câu hỏi MCQ/OQA (Sec. 4, pp. 4–6).
- Đánh giá có hệ thống 9 LMMs (Qwen2.5-VL, InternVL3, GPT-4o mini) trên cả hành vi phản hồi lẫn phát hiện xung đột (coarse & fine-grained), chỉ ra xu hướng thiên vị tri thức nội tại trái ngược với LLM thuần văn bản (Sec. 5.2–5.3, pp. 6–9).
- **Chi phí thực hiện (Inferred):**
- Chi phí GPU-hours và chi phí API không công bố trong bài (Appendix I, p. 14 chỉ nêu chạy thực nghiệm bằng thư viện `VLMEvalKit` trên GPU **NVIDIA L20 (bài ghi nhầm 4BGB, tức 48GB) / A100 80GB**).
- (Inferred) Với 1.573 mẫu × 2 kịch bản × 2 định dạng câu hỏi + tác vụ phát hiện xung đột ở chế độ suy luận (inference-only), mô hình 3B–8B chỉ tốn khoảng vài giờ GPU đơn A100/L20; chi phí API GPT-4o mini cho toàn bộ lượt suy luận ước tính dưới \$10–\$20.
- **Hạn chế của paper:**
- **Dữ liệu tổng hợp (Synthetic Gap)**: Toàn bộ xung đột được tạo bằng counterfactual editing thay vì thu thập xung đột tự nhiên ngoài thực tế, tạo ra khoảng cách phân phối (distribution gap) (Sec. 6, p. 9).
- **Chỉ là benchmark chẩn đoán**: Không đề xuất cơ chế giải quyết hay giảm thiểu xung đột (conflict mitigation) cho RAG đa phương thức.
- **Chi tiết thực nghiệm chưa đầy đủ**: Các biểu đồ scale kích thước (Fig. 4–5, p. 8; Fig. 12–17, pp. 17–18) không kèm bảng số liệu chính xác; bài có một số lỗi đánh máy nhỏ (ví dụ `4BGB` ở p. 14, `3B, 7B, 13B, 70B` ở p. 8 so với `3B, 7B, 32B, 72B` ở p. 6).
- **Lý do chưa tối ưu:**
- Bài báo chỉ dừng ở mức **đánh giá hành vi và khả năng phát hiện xung đột**, chưa tối ưu hóa thuật toán giải mã, lọc bằng chứng hay điều chỉnh mô hình để giải quyết xung đột (conflict resolution) trong multimodal RAG (Sec. 6, p. 9).
- Dữ liệu đánh giá dựa trên chỉnh sửa phản thực tế tổng hợp trên miền tri thức phổ thông (Wikipedia, Google Images, MMKE), chưa đánh giá trên miền chuyên sâu như y khoa hay tài liệu nhiều bước suy luận (Sec. 4.1, p. 5; Sec. 6, p. 9).
- **Hội nghị kiểm duyệt:** AAAI 2026 (Oral)

## Bằng chứng trích dẫn nguyên văn
- (p. 1) MMKC-Bench encompasses three types of multimodal knowledge conflicts and includes 1,573 knowledge instances and 3,381 images across 23 broad types, collected through automated pipelines with human verification.
- (p. 3) (1) LMMs tend to rely more heavily on internal (parametric) knowledge than on external evidence, a behavior that contrasts with previously observed trends in LLMs [11, 10];
- (p. 6) To enable this, we first perform QA under a non-conflict setting to establish the model’s internal knowledge. We then compute three ratios: Original Answer Ratio (OAR), Counter Answer Ratio (CAR), and Irrelevant Answer Ratio (IAO), with OAR + CAR + IAO = 1 across the dataset.
- (p. 7) Closed-source GPT-4o mini shows consistent results with open-source models, suggesting that even advanced closed models are insensitive to external evidence.
- (p. 9) As for limitations, collecting real-world multimodal knowledge conflicts remains challenging. To address this, we employ counterfactual editing to synthesize conflict instances, which inevitably introduces a distribution gap between our benchmark and naturally occurring data.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `True`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Thiết kế bộ kiểm thử stress-test xung đột y khoa cho CKA-MedVQA**: Có thể áp dụng trực tiếp khung đánh giá của MMKC-Bench (tính chỉ số `OAR`, `CAR`, `IAR` so với baseline không có ngữ cảnh, và tách 2 kịch bản context-memory / inter-context) lên **Qwen2.5-VL-3B** (một trong các model được chính MMKC-Bench kiểm thử, Fig. 4–5, p. 8) trên 3 bộ dữ liệu mục tiêu:
  - *SLAKE & MedXpertQA-MM*: Tạo counterfactual entity/knowledge conflict bằng cách sửa cặp tri thức y khoa truy xuất (ví dụ đổi tên cơ quan giải phẫu tương ứng `ER` hoặc đổi thuộc tính bệnh lý/chẩn đoán/vị trí tổn thương tương ứng `EK`), rồi đo xem Qwen2.5-VL-3B có phớt lờ ngữ cảnh RAG đúng hay bám sai vào tri thức tham số nội tại.
  - *VinDr-CXR*: Tạo `Visual Semantic / Recognition Conflict` bằng cách ghép ảnh X-quang có/không có tổn thương với mô tả nhãn đối nghịch (ví dụ "Cardiomegaly" vs "No finding") hoặc 2 tài liệu truy xuất mâu thuẫn nhau (inter-context) để đo mức độ nhạy cảm với bằng chứng thị giác và mâu thuẫn ngữ cảnh.
- **Tích hợp bước Conflict Detection trước khi trả lời**: Kết quả Table 4 (p. 9) cho thấy Qwen2.5-VL phát hiện xung đột tốt (79% trên bản 7B) dù thường tự phớt lờ khi sinh câu trả lời; do đó với Qwen2.5-VL-3B trong CKA-MedVQA, có thể thêm một bước nhắc (prompt-based) hoặc cổng kiểm tra xung đột (coarse/fine-grained detection) để phát hiện mâu thuẫn giữa ảnh y khoa, tri thức RAG ngoài và tri thức nội tại, từ đó kích hoạt cơ chế đối chiếu bằng chứng thị giác hoặc abstention thay vì trả lời theo quán tính tham số.
