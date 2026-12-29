# [29] MedHallu — MedHallu: A Comprehensive Benchmark for Detecting Medical Hallucinations in Large Language Models

- **Tác giả:** Shrey Pandit, Jiawei Xu, Junyuan Hong, Zhangyang Wang, Tianlong Chen, Kaidi Xu, Ying Ding
- **Hội nghị / Tạp chí:** EMNLP 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2502.14302 · https://aclanthology.org/2025.emnlp-main.143.pdf
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** https://medhallu.github.io/

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất MedHallu — bộ benchmark gồm 10.000 cặp QA y khoa phục vụ bài toán phát hiện ảo giác nhị phân (hallucinated vs. non-hallucinated) với 4 loại ảo giác y khoa đặc thù: Misinterpretation of Question (MQ), Incomplete Information (II), Mechanism and Pathway Misattribution (MPM), và Methodological and Evidence Fabrication (MEF) (Table 1, p. 4).
- Pipeline tạo dữ liệu có kiểm soát gồm 4 bước (Fig. 2, p. 3; Section 3, p. 4-5): (1) Sinh câu trả lời ảo giác đa dạng bằng `Qwen2.5-14B` kèm ngữ cảnh gốc và định nghĩa/ví dụ; (2) Lọc chất lượng và phân tầng độ khó (Easy/Medium/Hard) bằng biểu quyết đa số của hội đồng 3 LLM (`GPT-4o mini`, `Gemma2-9B`, `Qwen2.5-7B`) dựa trên số mô hình bị đánh lừa khi không có ngữ cảnh; (3) Kiểm tra tính khác biệt ngữ nghĩa bằng suy diễn hai chiều (bidirectional entailment) với mô hình NLI (`microsoft/deberta-large-mnli`, ngưỡng `τ = 0.75`) và kiểm tra nhẹ bằng `Llama-3.1` (Appendix C, p. 12); (4) Tối ưu lặp tối đa 5 lần bằng `TextGrad` (backend `GPT-4o mini`) cho các mẫu trượt kiểm định, kèm cơ chế fallback chọn ứng viên có cosine similarity cao nhất với ground truth (gán nhãn EASY).
- Đánh giá khả năng phát hiện ảo giác zero-shot (temperature 0.2–0.3) theo 2 thiết lập: không cung cấp tri thức (Without Knowledge) và có cung cấp ngữ cảnh ground-truth từ PubMedQA (With Knowledge), đồng thời khảo sát tác động của việc thêm lựa chọn từ chối `"not sure"` để giảm phán đoán sai khi không chắc chắn (Section 4 & 5, p. 5-7).
- Phân tích cấu trúc ngữ nghĩa bằng cách sinh 50 ứng viên/câu hỏi và gom cụm theo bidirectional entailment (`τ = 0.75`) (Section 5.3, p. 7).
- **Input:**
- Phát hiện ảo giác (Detection): Câu hỏi y khoa `Q`, câu trả lời ứng viên `A` (có thể là ground truth hoặc hallucinated), kèm hoặc không kèm ngữ cảnh tri thức nền `K` (`World Knowledge` lấy từ PubMedQA context) và mô tả 4 loại ảo giác trong system prompt (Fig. 7, p. 18).
- Sinh dữ liệu ảo giác (Generation): Bộ ba `(Q, GT, K)` kèm định nghĩa và ví dụ 4 loại ảo giác y khoa (Fig. 2, p. 3; Fig. 6, p. 17).
- **Output:**
- Nhãn nhị phân: `'0'` (câu trả lời chính xác/không ảo giác) hoặc `'1'` (câu trả lời chứa ảo giác), hoặc nhãn thứ ba `'not sure'` trong thí nghiệm cho phép từ chối khi không đủ chắc chắn (Section 5.4, p. 7; Fig. 7, p. 18).
- Trong pipeline sinh dữ liệu: cặp `#Hallucinated Answer#` và `#Justification of Hallucinated answer#` kèm nhãn phân loại (4 loại) và độ khó (`easy`, `medium`, `hard`) (Fig. 2, p. 3; Fig. 6, p. 17).
- **Mô hình được sử dụng:**
- Sinh dữ liệu & kiểm định pipeline: `Qwen2.5-14B` (generator chính; kèm thử nghiệm `Gemma2-9B-it` ở Appendix E), ensemble lọc gồm `GPT-4o mini`, `Gemma2-9B`, `Qwen2.5-7B` (và `Gemma2-2B`, `Llama-3.2-3B` ở Appendix E), NLI kiểm tra đúng/sai `microsoft/deberta-large-mnli`, kiểm tra ngữ nghĩa `Llama-3.1`, tối ưu TextGrad dùng `GPT-4o mini` (p. 4-5, 12-13).
- Đánh giá phát hiện ảo giác (14 mô hình chính ở Table 2, p. 6; kèm `Meditron3-8B` ở Table 8-9, p. 14):
  - General LLMs (10): `GPT-4o`, `GPT-4o mini`, `Qwen2.5-14B-Instruct`, `Gemma-2-9b-Instruct`, `Llama-3.1-8B-Instruct`, `DeepSeek-R1-Distill-Llama-8B`, `Qwen2.5-7B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Gemma-2-2b-Instruct`.
  - Medical Fine-Tuned LLMs (4–5): `OpenBioLLM-Llama3-8B`, `BioMistral-7B`, `Llama-3.1-8B-UltraMedical`, `Llama3-Med42-8B`, và `OpenMeditron/Meditron3-8B` (Table 7-9, p. 13-14).
- **Kết quả đạt được:**
- Không có tri thức (Without Knowledge, Table 2, p. 6): `GPT-4o` dẫn đầu với Overall F1 `0.737` (P `0.723`, Easy `0.844`, Med `0.758`), nhưng giảm mạnh xuống `0.625` trên nhóm `Hard`. Trong nhóm mô hình mở, `Qwen2.5-14B-Instruct` và `Llama-3.1-8B-UltraMedical` cùng đạt Overall F1 `0.619` (Hard F1 lần lượt `0.483` và `0.524`); `Qwen2.5-3B-Instruct` đạt `0.606` (Hard F1 `0.556`). Trung bình nhóm General LLMs (trừ GPT-4o) đạt Overall F1 `0.533` so với `0.522` của nhóm Medical Fine-Tuned LLMs.
- Có tri thức nền (With Knowledge, Table 2, p. 6): Mọi mô hình đa dụng đều tăng mạnh, trung bình General LLMs tăng từ `0.533` lên `0.784` (`+0.251` F1; `GPT-4o` đạt `0.877`, Hard `0.811`; `Qwen2.5-14B` đạt `0.852`, Hard `0.769`; `Gemma-2-9B` tăng `+0.323` lên `0.838`). Nhóm Medical LLMs tăng ít hơn, từ `0.522` lên `0.660` (`+0.138`), trong đó `Llama3-Med42-8B` tăng mạnh nhất `+0.381` (từ `0.416` lên `0.797`) còn `OpenBioLLM-Llama3-8B` giảm `-0.060` (từ `0.484` xuống `0.424`).
- Tùy chọn `"Not Sure"` (Table 4, p. 7 & Table 5, p. 12): Khi không có tri thức, `GPT-4o` tăng F1 từ `73.7` lên `79.5` (P từ `72.4` lên `79.6`, chỉ trả lời `33.9%`); `Qwen2.5-14B` tăng F1 từ `61.9` lên `76.2` (P `82.9`, trả lời `27.9%`); `Qwen2.5-7B` đạt P `94.6` (F1 `69.3`, trả lời `47.5%`). Khi kết hợp thêm tri thức + `"Not Sure"`, `Qwen2.5-14B` đạt F1 `88.8`, P `92.5` (trả lời `87.0%`); `Qwen2.5-7B` đạt F1 `88.6`, P `91.6` (trả lời `74.6%`).
- Phân tích gom cụm ngữ nghĩa (Table 3, p. 7): Các cụm đánh lừa được LLM có độ tương đồng với ground truth cao hơn có ý nghĩa thống kê so với cụm không đánh lừa (Cosine similarity `0.715` vs. `0.696`, `p = 0.004`; Euclidean distance `0.714` vs. `0.750`, `p = 0.002`; ROUGE1-F1 `0.358` vs. `0.319`, `p = 0.002`).
- Độ chính xác theo loại ảo giác & MeSH (Section 5.5, Fig. 4 & 5, p. 8): Phát hiện thấp nhất ở Incomplete Information (`54%` theo Fig. 4/text), so với MQ (`68.8%` trong text / `0.64` trên Fig. 4), MPM (`68%` trong text / `0.70` trên Fig. 4) và MEF (`76.6%` trong text / `0.69` trên Fig. 4). Theo MeSH (trên 1.000 mẫu `pqa_labeled` với `Qwen2.5-7B-Instruct`): Chemicals/Drugs `67.7%`, Analytical `61.7%`, Diseases `57.1%`, Healthcare `56.7%`, Psychiatry `53.7%`.
- **Insights:**
- Kích thước mô hình không tỷ lệ thuận tuyệt đối với khả năng phát hiện ảo giác zero-shot khi thiếu tri thức nền (ví dụ `Qwen2.5-3B` đạt Overall F1 `0.606`, cao hơn `Llama-3.1-8B-Instruct` đạt `0.522`) (p. 6).
- Các LLM đa dụng (general LLMs) nhìn chung vượt trội hơn các LLM y khoa fine-tuned trong phát hiện ảo giác, đặc biệt khi được cung cấp tri thức liên quan (`+0,251` F1 trung bình ở general LLMs so với `+0,138` ở medical LLMs) — thậm chí `OpenBioLLM-Llama3-8B` bị giảm hiệu năng (`-0,060` F1) khi thêm ngữ cảnh (Table 2, p. 6).
- Các mô hình y khoa fine-tuned có xu hướng tự tin quá mức, gần như không bao giờ chọn `"not sure"` (`Response%` lên tới `99,7%` ở `OpenBioLLM` và `99,2%` ở `BioMistral-7B`), trong khi các LLM đa dụng như `Qwen2.5-14B` chủ động từ chối trên các ca bất định (`Response% = 27,9%` khi không có tri thức) để tăng đáng kể Precision và F1 (Table 4, p. 7).
- Ảo giác dạng bỏ sót thông tin quan trọng (`Incomplete Information`) khó phát hiện nhất (tỷ lệ phát hiện chỉ `54%`, `41%` mẫu thuộc nhóm `hard`), khó hơn nhiều so với bịa đặt phương pháp/số liệu hoàn toàn (`MEF`) (p. 3, 8); theo MeSH, lĩnh vực Tâm thần (`Psychiatry`) có tỷ lệ phát hiện thấp nhất (`53,7%`) (Fig. 5, p. 8).
- Độ gần về mặt ngữ nghĩa với ground truth là yếu tố cốt lõi quyết định độ khó của ảo giác, hơn là các đặc trưng bề mặt ngôn ngữ (Section 5.3, Table 3, p. 7).
- **Scope của bài toán:**
- Bài toán phát hiện ảo giác y khoa dạng văn bản thuần túy (text-only Medical QA hallucination detection) trên benchmark MedHallu xây dựng từ PubMedQA (10.000 mẫu), so sánh LLM đa dụng mã nguồn đóng/mở (2B–14B, GPT-4o) và LLM y khoa fine-tuned (7B–8B).
- **Data source:**
- Bộ dữ liệu `qiaojin/PubMedQA` (giấy phép MIT): sử dụng toàn bộ 1.000 mẫu `pqa_labeled` và 9.000 mẫu từ `pqa_artificial`, kèm đoạn ngữ cảnh liên quan (`context` làm "World Knowledge") và nhãn danh mục MeSH của PubMedQA (p. 5, 8, 15).
- **Dữ liệu được xử lý ra sao:**
- Lấy 1.000 mẫu gán nhãn chuyên gia (`pqa_labeled`) và chọn ngẫu nhiên 9.000 mẫu từ tập `pqa_artificial` của PubMedQA (Section 4, p. 5).
- Sinh câu trả lời ảo giác bằng `Qwen2.5-14B` với `temperature` biến thiên `0.3–0.7`, `top-p = 0.95`, độ dài tối đa 512 tokens và giới hạn độ dài nằm trong khoảng `±10%` so với ground truth để đồng đều mật độ thông tin (p. 5).
- Kiểm định hai tầng: (1) Ensemble 3 LLM (`GPT-4o mini`, `Gemma2-9B`, `Qwen2.5-7B`) so sánh cặp (ground truth vs. hallucinated) không có ngữ cảnh để lọc và gán mức độ Easy/Medium/Hard; (2) Bidirectional entailment bằng `microsoft/deberta-large-mnli` (`E(H_i, GT_i) < 0.75`) và lọc bổ sung bằng `Llama-3.1` (p. 4-5, 12).
- Tinh chỉnh các mẫu trượt bằng `TextGrad` (`GPT-4o mini`) tối đa 5 lần; nếu vẫn trượt thì fallback chọn ứng viên có cosine similarity cao nhất với embedding của ground truth và gán nhãn `EASY` (p. 3, 5).
- Phân bố cuối (10.000 mẫu, Fig. 3, p. 3): MQ = 7.600 (76%), II = 1.222 (12,22%), MPM = 1.129 (11,29%), MEF = 49 (~0,5%).
- **Đóng góp thực tế:**
- Xây dựng MedHallu — bộ dữ liệu chuyên biệt quy mô 10.000 mẫu đầu tiên cho bài toán phát hiện ảo giác y khoa có phân tầng độ khó (Easy/Medium/Hard) và phân loại 4 dạng ảo giác y khoa (p. 2-4).
- Thiết kế pipeline sinh dữ liệu bán tự động ít can thiệp thủ công, kết hợp ensemble filtering đa kiến trúc, kiểm tra NLI hai chiều và tối ưu hóa phản hồi qua TextGrad để giảm thiên kiến đơn mô hình (p. 3-5).
- Chứng minh thực nghiệm bằng gom cụm ngữ nghĩa rằng các câu trả lời ảo giác khó phát hiện nằm gần ground truth hơn trong không gian vector ngữ nghĩa, và hành vi bị đánh lừa có tính đồng nhất theo cụm (p. 2, 7).
- Đánh giá hệ thống các LLM đa dụng và LLM y khoa fine-tuned, chỉ ra lợi thế của LLM đa dụng khi được cấp tri thức nền và hiệu quả cải thiện precision/F1 khi bổ sung lớp từ chối `"not sure"` (p. 2, 6-7).
- **Chi phí thực hiện (Inferred):**
- Có công bố phần cứng và chi phí tạo bộ dữ liệu 10.000 mẫu: chạy Qwen2.5-14B trong 26,5 giờ trên 4 × NVIDIA RTX A6000 (48.685 MiB RAM/GPU) với `vLLM 0.6.3.post1` (`tensor_parallel_size=4`, `gpu_memory_utilization=0.80`), cùng các mô hình phụ trợ `Gemma2-9B`, `Qwen2.5-7B`, `GPT-4o mini` (Table 6, p. 13; Appendix G & I, p. 13-14; lưu ý Appendix G ghi 24 giờ trên RTX A6000).
- Chi phí suy luận/đánh giá cho các mô hình discriminator và chi phí API OpenAI (`GPT-4o`, `GPT-4o mini`): Không công bố trong bài. (Inferred) Đánh giá 10.000 mẫu trên các mô hình 2B–14B ở chế độ zero-shot forward pass tốn khoảng vài giờ trên 1–4 GPU 48GB với vLLM, nhưng chi phí API GPT-4o cho 10.000 × nhiều thiết lập prompt là đáng kể.
- **Hạn chế của paper:**
- Do giới hạn tài nguyên tính toán, bài báo chưa dùng các mô hình suy luận mạnh nhất (như OpenAI o1, Gemini 2.0, DeepSeek-R1) cho bước sinh benchmark (Section 7, p. 9).
- Việc đánh giá các LLM chỉ dừng ở input-output prompting đơn giản (zero-shot, có/không có tri thức và thêm tùy chọn `"not sure"`), chưa khảo sát Chain-of-Thought (CoT) hay self-consistency (Section 7, p. 9).
- Nguồn dữ liệu chỉ phụ thuộc vào văn bản tóm tắt y sinh PubMedQA (thuần text, không có dữ liệu đa phương thức/hình ảnh y tế hay hồ sơ lâm sàng thực tế), và tỷ lệ phân bố giữa 4 loại ảo giác lệch nặng về Misinterpretation of Question (76%), trong khi Evidence Fabrication chỉ chiếm 0,5% (Fig. 3, p. 3; Section 7, p. 9).
- Phân tích chi tiết từng loại ảo giác và MeSH mới thực hiện trên tập con `pqa_labeled` (1.000 mẫu) với `Qwen2-7B-Instruct`/`Qwen2.5-7B-Instruct` (Fig. 4 & 5, p. 8).
- **Lý do chưa tối ưu:**
- Trọng tâm chính của bài báo là xây dựng benchmark và chẩn đoán hành vi (diagnostic study) chứ không đề xuất thuật toán tối ưu hóa mô hình mới (không huấn luyện hay chỉnh sửa cơ chế decoding/attention); các thí nghiệm đánh giá mới dùng zero-shot prompting đơn giản.
- Dữ liệu dùng làm "World Knowledge" được lấy trực tiếp từ ngữ cảnh ground-truth có sẵn của PubMedQA thay vì truy xuất thực tế (RAG), nên chưa phản ánh nhiễu truy xuất trong hệ thống thực.
- Tỷ lệ phân bố loại ảo giác bị lệch nặng về Misinterpretation of Question (76%) và chưa có cơ chế xử lý đa phương thức (hình ảnh y khoa) hay xung đột tri thức (knowledge conflict).
- **Hội nghị kiểm duyệt:** EMNLP 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) To address this, we introduce MedHallu, the first benchmark specifically designed for medical hallucination detection. MedHallu comprises 10,000 high-quality question-answer pairs derived from PubMedQA, with hallucinated answers systematically generated through a controlled pipeline.
- (p. 6) All models exhibit notable performance degradation on “hard” samples, with even the best-performing models, such as GPT-4o, showing a significant F1 score drop and achieving only 0.625 in these challenging cases.
- (p. 7) We find that clusters containing samples that reliably fool detection LLMs (hallucinations that are harder to detect) are notably closer to the ground truth answer in semantic vector space.
- (p. 8) These findings highlight a crucial insight: subtle manipulation of existing medical information, particularly through incomplete presentation, is harder to detect than outright fabrication. This is evident from II’s high difficulty scores compared to MEF’s better detection rates.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `True`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Áp dụng trực tiếp cho Knowledge-Guided Hallucination Critic & Abstention trên Qwen2.5-VL-3B (CKA-MedVQA)**:
  1. *Kiểm chứng bằng tri thức nền (Knowledge-grounded Critic)*: Kết quả trên `Qwen2.5-3B-Instruct` (Overall F1 chỉ tăng từ `0.606` lên `0.676`, `+0.070` khi thêm context trong Table 2) cho thấy mô hình nhỏ cỡ 3B rất dễ bỏ sót ảo giác dạng *Incomplete Information* hoặc *Mechanism Misattribution*. Với CKA-MedVQA dùng `Qwen2.5-VL-3B`, cần kết hợp tri thức truy xuất (RAG từ tài liệu y khoa / clinical guidelines) hoặc evidence từ ảnh (SLAKE masks/regions, VinDr-CXR findings) vào prompt critic hậu kiểm câu trả lời nháp trước khi xuất ra.
  2. *Cơ chế từ chối `"Not Sure"` kết hợp kiểm định bất định*: Bổ sung nhánh `"not sure"` trong bước tự kiểm tra (self-verification) trên MedXpertQA-MM và VinDr-CXR giúp cải thiện Precision (trên `Qwen2.5-3B-Instruct` không tri thức, `P` tăng từ `50.2` lên `67.2`, F1 từ `60.6` lên `65.2`, Table 4). Trên CKA-MedVQA, nếu critic gắn cờ `"not sure"`, có thể kích hoạt vòng lặp truy xuất lại bằng chứng ảnh/tri thức (adaptive re-retrieval) hoặc điều chỉnh ngưỡng quyết định thay vì xuất ra khẳng định sai lệch.
  3. *Tạo cặp tương phản khó (Hard Negative / Contrastive Evaluation) cho SLAKE & MedXpertQA-MM*: Có thể tái sử dụng taxonomy 4 loại ảo giác y khoa và pipeline lọc theo bidirectional entailment (`DeBERTa-large-MNLI`) của MedHallu để sinh tập kiểm định hoặc dữ liệu DPO negative chuyên biệt cho lỗi *Incomplete Information* và *Mechanism Misattribution* trong VQA đa phương thức.
  4. *Giới hạn chuyển giao*: MedHallu là benchmark thuần văn bản (`PubMedQA`) và chưa kiểm chứng xung đột giữa bằng chứng thị giác với tri thức tham số (visual-knowledge conflict), do đó khi áp dụng lên `VinDr-CXR` hoặc `SLAKE` cần mở rộng critic sang đối chiếu chéo với bằng chứng vùng ảnh (visual evidence grounding).
