# [34] VERA-M — Agentic Visual Evidence Construction and Review Architecture for Medical VQA

- **Tác giả:** Qixian Chen, Mingjin Chen, and Xin Zhang
- **Hội nghị / Tạp chí:** MICCAI 2026 MedAgent Workshop (2026)
- **DOI / URL:** N/A · https://papers.miccai.org/miccai-2026-sat/paper/MedAgent_036.pdf
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** Không công bố / không thấy trong bản đã đọc

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Khung suy luận agentic không cần huấn luyện (training-free) gồm 3 giai đoạn nhằm xây dựng và rà soát bằng chứng thị giác theo điều kiện câu hỏi (question-conditioned) cho Med-VQA (pp. 2–5).
- **Stage 1 (Triage & Question Interpretation Agent)**: Ánh xạ cặp ảnh–câu hỏi `(I, q)` sang `(f, z, r) = T(I, q)` gồm dạng câu trả lời `f ∈ {yes-no, description}`, ý định ngữ nghĩa `z` (vị trí, chẩn đoán, đếm, bên trái/phải...), và tuyến suy luận `r ∈ {direct, multi-step}` (Eq. 1, p. 3).
- **RAG ngữ cảnh y khoa**: Dùng hàm truy xuất `K = R_med(I, q)` (5 láng giềng image-to-text + 5 question-to-text qua BiomedCLIP + FAISS) cung cấp ngữ cảnh cho tạo bằng chứng, rà soát và tổng hợp; `K` bị loại khỏi bước chọn tuyến và lập kế hoạch hành động thị giác (pp. 3, 6).
- **Stage 2 (Visual Evidence Construction)**: Với nhánh `multi-step`, Visual Action Planner chọn tập con có thứ tự `π_vis = (p_1, ..., p_T)` từ 3 hành động `{global observation, ROI grounding, regional analysis}` (pp. 4–5). Phân tích vùng (`regional analysis`) bắt buộc đi sau `ROI grounding` (bằng MedPLIB) và bị bỏ qua nếu không có ROI hợp lệ; mọi quan sát `o_t` và metadata `m_t` (phạm vi không gian, tọa độ ROI, trạng thái lỗi/bỏ qua) tạo thành chuỗi bằng chứng có nguồn gốc rõ ràng `E_vis` (pp. 4–6).
- **Stage 3 (Evidence Review & Fusion Agent)**: Đánh giá tính đầy đủ và nhất quán liên thang đo (cross-scale consistency) `c_ev = (b_ev, s_ev) = Rev(I, q, K, f, z, E_vis)` (Eq. 5, p. 5). Luôn yêu cầu kiểm tra chéo toàn ảnh (`b_ev = 1`) với câu hỏi mô tả hoặc khi ROI grounding lỗi; với câu hỏi yes/no còn lại dựa trên độ đầy đủ/nhất quán bằng chứng. Nếu `b_ev = 1`, sinh thêm bản ghi `e_cross` trên ảnh gốc rồi hợp nhất qua `F_fusion` để ra đáp án `ŷ` (p. 5).
- **Input:**
- Ảnh y khoa đầu vào `I` (X-quang, CT, MRI thuộc các bộ SLAKE, VQA-RAD, VQA-Med 2019) và câu hỏi ngôn ngữ tự nhiên `q` (pp. 3, 5).
- Ngữ cảnh y khoa truy xuất `K = R_med(I, q)` gồm tối đa 5 mục `image-to-text` và 5 mục `question-to-text` (chỉ đưa vào ở khâu xây dựng bằng chứng, rà soát và tổng hợp, không dùng khi định tuyến hay lập kế hoạch hành động) (pp. 3, 6).
- **Output:**
- Câu trả lời cuối cùng `ŷ` tuân theo ràng buộc dạng câu trả lời `f ∈ {yes-no, description}` (p. 5).
- Với nhánh `multi-step`, hệ thống xuất kèm chuỗi bằng chứng đã qua rà soát `Ẽ_vis` và quyết định rà soát `c_ev = (b_ev, s_ev)` làm dấu vết kiểm chứng minh bạch cho quá trình suy luận (p. 5).
- **Mô hình được sử dụng:**
- **Backbone MLLM chính (Table 1 & Ablations)**: `Qwen3-VL-8B-Instruct` (p. 6).
- **Backbone MLLM kiểm chứng đa mô hình (Table 2, SLAKE)**: `Hulu-Med-7B` và `Lingshu-7B` (pp. 6–7).
- **ROI Grounding**: `MedPLIB` (p. 6).
- **Retrieval (RAG)**: `BiomedCLIP` embeddings kết hợp `FAISS` (p. 6).
- **Đánh giá Open-ended (Judge)**: `Qwen2.5-7B` với prompt cố định (p. 6).
- **Baseline so sánh**: Direct Baseline, `MC-CoT`, `MDAgents`, `UCAgents` (Table 1, p. 6).
- **Kết quả đạt được:**
- **So sánh chính với Qwen3-VL-8B-Instruct (Table 1, p. 6)**: VERA-M đứng đầu ở 7/9 cặp dữ liệu–chỉ số:
  - **SLAKE**: OA **68.60%** (Baseline 52.55%, +16.05; vượt MDAgents 54.96% +13.64), CA **83.66%** (Baseline 66.76%; vượt MDAgents 76.34% +7.32), CF **83.04%** (Baseline 68.45%; vượt UCAgents 76.04% +7.00).
  - **VQA-RAD**: OA 46.00% (hạng 2, sau MC-CoT 48.65%), CA **77.29%** (hạng 1, Baseline 71.71%), CF **72.99%** (hạng 1, Baseline 67.87%).
  - **VQA-Med 2019**: OA 50.00% (hạng 2, sau MC-CoT 50.41%), CA **78.13%** (hạng 1, Baseline 73.44%), CF **80.00%** (hạng 1, Baseline 74.63%).
- **Đa backbone trên SLAKE (Table 2, pp. 6–7)**: Cải thiện đồng loạt cả 3 chỉ số trên cả 3 mô hình:
  - `Hulu-Med-7B`: OA 58.78% → **70.40%** (+11.62), CA 86.48% → **88.73%** (+2.25), CF 87.10% → **88.44%** (+1.34).
  - `Lingshu-7B`: OA 62.75% → **76.77%** (+14.02), CA 83.10% → **84.79%** (+1.69), CF 83.96% → **84.12%** (+0.16).
- **Thống kê định tuyến (p. 7)**: Tỷ lệ `direct` / `multi-step` đạt 65.03% / 34.97% (SLAKE), 74.40% / 25.60% (VQA-Med 2019), 39.25% / 60.75% (VQA-RAD); tổng thể 61.58% `direct` và 38.42% `multi-step`.
- **Ablation trên SLAKE với Qwen3-VL-8B-Instruct (Table 3, pp. 7–8)**:
  - Full VERA-M (**68.60** OA / **83.66** CA / **83.04** CF) so với `w/o MS` (62.13 / 72.96 / 75.00), `w/o RAG` (58.22 / 77.18 / 76.52), `w/o Rev` (61.90 / 82.82 / 82.01), và Baseline (52.55 / 66.76 / 68.45).
- **Insights:**
- Phân tách tuyến suy luận theo yêu cầu bằng chứng thực tế giúp tránh áp dụng quy trình đa bước cứng nhắc cho mọi câu hỏi: tỷ lệ chọn `multi-step` biến thiên mạnh theo đặc thù bộ dữ liệu—thấp trên VQA-Med 2019 (25.60%), trung bình trên SLAKE (34.97%) và cao trên VQA-RAD (60.75%) vốn nhiều câu hỏi tổn thương/vị trí tinh vi (p. 7).
- Chuỗi bằng chứng lưu nguồn gốc và lỗi thực thi (`E_vis`) kết hợp kiểm tra chéo toàn ảnh (`e_cross`) giúp xử lý an toàn trường hợp ROI grounding thất bại (vd. phù não trên SLAKE vẫn trả lời đúng nhờ quan sát toàn cục và cross-check, Fig. 3, p. 8).
- Kết quả ablation trên SLAKE (Table 3, p. 7–8) cho thấy cả 3 thành phần đều đóng góp bổ trợ nhau: bỏ RAG làm giảm mạnh nhất trên OA (-10.38 điểm), bỏ Multi-step làm giảm mạnh trên CA (-10.70 điểm) và CF (-8.04 điểm), còn bỏ Review làm giảm mạnh OA (-6.70 điểm so với chỉ -0.84 CA).
- **Scope của bài toán:**
- Tác vụ Medical VQA (câu hỏi đóng yes/no và câu hỏi mở mô tả/định danh) trên ảnh y khoa đa phương thức (SLAKE, VQA-RAD, ImageCLEF VQA-Med 2019) (p. 5).
- Phạm vi phương pháp: suy luận agentic không huấn luyện lại mô hình (training-free inference-time orchestration), kết hợp RAG văn bản–ảnh y khoa và công cụ định vị ROI ngoài (`MedPLIB`) (pp. 2–6).
- **Data source:**
- **SLAKE**: Dùng tập kiểm thử tiếng Anh (English test split) gồm câu hỏi đa phương thức chẩn đoán hình ảnh với chú giải song ngữ (p. 5).
- **VQA-RAD**: Bộ câu hỏi lâm sàng về giải phẫu, thuộc tính hình ảnh và bất thường X-quang/CT/MRI (p. 5).
- **ImageCLEF VQA-Med 2019**: Bộ dữ liệu bao phủ 4 nhóm: phương thức chụp (modality), mặt phẳng cắt (plane), hệ cơ quan (organ system) và bất thường (abnormality) (p. 5).
- **Kho tri thức truy xuất (`R_med`)**: Tập huấn luyện của VQA-RAD, SLAKE, PathVQA cùng dữ liệu ảnh–văn bản PMC-OA và IU X-Ray (p. 6). *(Số lượng mẫu cụ thể từng split không được liệt kê trong bài).*
- **Dữ liệu được xử lý ra sao:**
- Chuẩn hóa câu trả lời đóng (`closed-ended`) về nhãn `yes/no` để tính accuracy (CA) và positive-class F1 (CF) (p. 6).
- Đánh giá câu hỏi mở (`open-ended`, OA) bằng cách dùng `Qwen2.5-7B` với prompt cố định để phán đoán tương đương ngữ nghĩa giữa dự đoán và đáp án tham chiếu (p. 6).
- Xây dựng kho truy xuất RAG bằng cách đánh chỉ mục (index) tập train của VQA-RAD, SLAKE, PathVQA cùng các cặp ảnh–văn bản từ PMC-OA và IU X-Ray qua embedding `BiomedCLIP` và `FAISS`; loại bỏ toàn bộ mẫu validation và test dùng để đánh giá để tránh rò rỉ dữ liệu (p. 6).
- Truy xuất top-5 láng giềng `image-to-text` và top-5 láng giềng `question-to-text`, lấy hợp (union) làm ngữ cảnh y khoa `K` (p. 6).
- **Đóng góp thực tế:**
- Đề xuất **VERA-M**, khung suy luận agentic ba giai đoạn có khả năng truy vết (traceable) để xây dựng và rà soát bằng chứng thị giác theo từng câu hỏi trong Med-VQA (pp. 2–3).
- Thiết kế quy trình xây dựng bằng chứng thị giác theo điều kiện câu hỏi, chọn lọc và sắp xếp tập con hành động thị giác phụ thuộc ngữ cảnh, lưu trữ thành chuỗi bằng chứng có nguồn gốc (`provenance-aware evidence chain`) kèm trạng thái thực thi và lỗi grounding (pp. 3–5).
- Xây dựng cơ chế **Evidence Review and Fusion** kiểm tra tính đầy đủ và nhất quán đa thang đo, kích hoạt có điều kiện bước kiểm tra chéo toàn ảnh (`whole-image cross-check`) trước khi tổng hợp câu trả lời (p. 5).
- Đánh giá thực nghiệm trên 3 bộ dữ liệu Med-VQA (SLAKE, VQA-RAD, VQA-Med 2019), kiểm chứng tính tổng quát trên 3 backbone MLLM (Qwen3-VL-8B-Instruct, Hulu-Med-7B, Lingshu-7B) và thực hiện ablation study định lượng lẫn định tính (pp. 5–8).
- **Chi phí thực hiện (Inferred):**
- **Không công bố trong bài**: Bài báo không báo cáo cấu hình GPU, lượng VRAM, thời gian suy luận (latency), số token tiêu thụ hay chi phí API (pp. 1–11).
- *(Inferred)* Chi phí suy luận thực tế ở mức trung bình–cao: với 61.58% câu hỏi đi nhánh `direct` (p. 7), chi phí gồm 1 lần truy xuất BiomedCLIP/FAISS + 1 lần gọi triage + 1 lần trả lời MLLM (7B–8B); với 38.42% câu hỏi đi nhánh `multi-step` (p. 7), cần thêm lập kế hoạch hành động, gọi MedPLIB grounding (khi được chọn), 1–3 bước phân tích thị giác tuần tự, 1 bước review, và tùy chọn 1 bước whole-image cross-check + fusion. Ngoài ra quá trình đánh giá OA dùng thêm `Qwen2.5-7B` làm LLM judge (p. 6).
- **Hạn chế của paper:**
- Kế hoạch hành động thị giác `π_vis` được cố định trước khi thực thi và không thể điều chỉnh lại (replanning) dựa trên quan sát trung gian hoặc lỗi grounding phát sinh (pp. 4–5, 9).
- Cơ chế truy xuất ngữ cảnh `K` mang tính cố định (luôn lấy top-5 + top-5), chưa có tác nhân lọc độ liên quan hay quyết định có nên truy xuất hay không (`agent-guided relevance-aware retrieval` được đặt làm hướng tương lai, p. 9).
- Cơ chế đánh giá độ đầy đủ bằng chứng ở Stage 3 (`Rev`) chưa được hiệu chỉnh xác suất/độ bất định (`calibrated evidence review`, p. 9), và kiểm tra chéo toàn ảnh không kích hoạt vòng lặp review thứ hai (p. 5).
- Hiệu quả Open-ended Accuracy (OA) trên VQA-RAD (46.00%) và VQA-Med 2019 (50.00%) vẫn thấp hơn nhẹ so với MC-CoT (48.65% và 50.41%, Table 1, p. 6).
- Phụ thuộc mô hình grounding bên ngoài (`MedPLIB`, p. 6) và chỉ đánh giá trên MLLM cỡ 7B–8B, chưa báo cáo độ trễ/chi phí tính toán và chưa có mã nguồn công khai.
- **Lý do chưa tối ưu:**
- Bản thân VERA-M là khung điều phối suy luận hoàn toàn **training-free** trên các MLLM có sẵn (`Qwen3-VL-8B-Instruct`, `Hulu-Med-7B`, `Lingshu-7B`) và mô hình grounding `MedPLIB` đóng băng trọng số, không thực hiện fine-tuning, DPO hay RL để tối ưu hóa planner, reviewer hay bộ truy xuất (pp. 2, 6, 9).
- Tác giả chỉ rõ việc chưa tối ưu hóa khâu truy xuất có nhận thức độ liên quan (`agent-guided relevance-aware retrieval`), hiệu chỉnh độ tin cậy cho khâu rà soát (`calibrated evidence review`), và lập kế hoạch lại theo phản hồi trung gian (`feedback-driven visual replanning`) là các giới hạn cần nghiên cứu tiếp (p. 9).
- **Hội nghị kiểm duyệt:** MICCAI 2026 MedAgent Workshop

## Bằng chứng trích dẫn nguyên văn
- (p. 3) A retrieval function provides retrieved medical context K = Rmed(I, q) for evidence construction, review, and fusion. This context is excluded from route and visual-plan selection, which depend only on the image and question.
- (p. 4) Regional analysis, if selected, must follow grounding and is executed only when a valid ROI is available; otherwise, it is skipped and the grounding failure is retained in the evidence chain.
- (p. 5) A whole-image cross-check is always requested for descriptive questions or when ROI grounding fails. For the remaining yes/no questions, the decision depends on evidence sufficiency and consistency.
- (p. 7) Overall, 61.58% of questions use direct inference and 38.42% multi-step inference. These differences show that VERA-M adapts the inference route to the evidence requirements of each question rather than using a uniform procedure.
- (p. 9) Future work will investigate agent-guided relevance-aware retrieval, calibrated evidence review, and feedback-driven visual replanning.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `True`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `True`

## Khả năng chuyển giao sang CKA-MedVQA
Khả năng chuyển giao cao sang `Qwen2.5-VL-3B` trên SLAKE, VinDr-CXR và MedXpertQA-MM theo hướng bổ trợ cho CKA-MedVQA: (1) **Triage & định tuyến thích nghi (Stage 1)** giúp `Qwen2.5-VL-3B` phân tách câu hỏi đơn giản (`direct` trên SLAKE/modality) khỏi câu hỏi cần định vị vùng tổn thương (`multi-step` trên VinDr-CXR hoặc suy luận phức tạp trên MedXpertQA-MM), tránh tốn token cho quy trình đa bước đồng loạt. (2) **Grounding & Chuỗi bằng chứng (Stage 2)** có thể tận dụng trực tiếp khả năng bounding-box grounding gốc của `Qwen2.5-VL-3B` (hoặc detector chuyên biệt cho VinDr-CXR) thay vì phải nạp thêm `MedPLIB` vốn nặng VRAM, đồng thời giữ lại cơ chế ghi nhận lỗi grounding vào `m_t` và skip an toàn. (3) **Review & Cross-Check (Stage 3)** ghép tự nhiên với cơ chế phát hiện/xử lý xung đột tri thức của CKA: mở rộng `Rev` từ kiểm tra nhất quán *toàn ảnh vs. vùng cục bộ* sang kiểm tra xung đột *bằng chứng thị giác vs. tri thức truy xuất `K`* (điểm VERA-M còn thiếu vì luôn bơm `K` cố định). Lưu ý khi triển khai trên mô hình 3B cần giữ prompt Stage 1–3 ngắn gọn, ép schema đầu ra chặt và có thể dùng tín hiệu bất định/entropy của CKA để hỗ trợ cổng định tuyến/review thay cho phán đoán thuần LLM vốn dễ nhiễu ở quy mô 3B.
