# [26] MedXpertQA — MedXpertQA: Benchmarking Expert-Level Medical Reasoning and Understanding

- **Tác giả:** Yuxin Zuo, Shang Qu, Yifei Li, Zhangren Chen, Xuekai Zhu, Ermo Hua, Kaiyan Zhang, Ning Ding, Bowen Zhou
- **Hội nghị / Tạp chí:** ICML 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2501.18362 · https://arxiv.org/abs/2501.18362
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** https://github.com/TsinghuaC3I/MedXpertQA

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Xây dựng benchmark trắc nghiệm y khoa chuyên sâu MedXpertQA gồm 2 tập con: MedXpertQA Text (văn bản) và MedXpertQA MM (đa phương thức), bao phủ 17 chuyên khoa y khoa, 11 hệ cơ quan và 3 nhóm tác vụ lâm sàng (Diagnosis, Treatment, Basic Medicine) (p. 1, p. 3-4).
- Áp dụng quy trình xây dựng 4 giai đoạn từ 37,543 câu hỏi thô (p. 4-6, Table 1): (1) Lọc độ khó bằng chuyên gia con người (tính Brier score trên phân phối trả lời kết hợp ngưỡng phân vị 3%–25% theo 3 mức độ khó) và lọc bằng chuyên gia AI (8 mô hình bỏ phiếu/lấy mẫu 4 lần); (2) Lọc trùng lặp theo khoảng cách chỉnh sửa và tương đồng ngữ nghĩa (`MedCPT-Query-Encoder` + IQR outlier); (3) Tổng hợp chống rò rỉ dữ liệu bằng `gpt-4o-2024-11-20` và `claude-3-5-sonnet-20241022` để viết lại câu hỏi và mở rộng đáp án gây nhiễu lên 10 lựa chọn (Text) / 5 lựa chọn (MM); (4) Rà soát và sửa lỗi nhiều vòng bởi bác sĩ có chứng chỉ hành nghề (p. 2, p. 5-6).
- Phân tách bộ câu hỏi thành 2 tập kỹ năng `Reasoning` (suy luận phức tạp nhiều bước) và `Understanding` (hiểu kiến thức y khoa/nhận thức ảnh) bằng `gpt-4o` dựa trên câu hỏi và giải thích chuẩn (p. 6-7).
- Đánh giá chuẩn hóa 18 mô hình LLM/LMM (bao gồm các mô hình inference-time scaling) bằng zero-shot CoT và greedy decoding (p. 7).
- **Input:**
- Câu hỏi trắc nghiệm lâm sàng chuyên sâu bằng tiếng Anh (văn bản hoặc văn bản kèm hình ảnh y khoa), chứa bệnh sử, khám lâm sàng, kết quả xét nghiệm dạng bảng/văn bản và dữ liệu bán cấu trúc (p. 3-4).
- MedXpertQA Text: câu hỏi kèm 10 lựa chọn (A–J), độ dài trung bình 257.37 (Table 3, p. 6).
- MedXpertQA MM: câu hỏi kèm 5 lựa chọn (A–E) và trung bình 1.43 ảnh/câu hỏi thuộc 10 nhóm ảnh (Radiology, Pathology, Medical Optical Imaging, Photos, Vital Signs, Diagrams, Documents, Charts, Tables, Others), độ dài trung bình 149.35 (p. 4, Table 2 p. 6).
- Prompt đánh giá chuẩn: zero-shot CoT ("Let's think step by step.") kèm trích xuất đáp án theo Kojima et al. (2022) hoặc định dạng `\boxed{}` với các mô hình suy luận riêng (p. 7, Appendix C.2 p. 13-14, Appendix G.3 p. 22).
- **Output:**
- Lập luận từng bước (step-by-step rationale) và nhãn đáp án trắc nghiệm được chọn (A–J cho Text; A–E cho MM) (p. 5, Appendix G.3 p. 22).
- Chỉ số đánh giá: Accuracy (%) tách riêng theo `Reasoning`, `Understanding` và trung bình `Avg` trên Text, MM và toàn bộ benchmark (Table 4-5, p. 8).
- Phân loại 5 nhóm nguyên nhân lỗi trên tập mẫu 200 câu sai: `Reasoning Process Error`, `Perceptual Error` (riêng MM), `Question Understanding Error`, `Lack of Medical Knowledge`, `Formatting Error` (Appendix D, p. 14).
- **Mô hình được sử dụng:**
- 9 LMMs đánh giá trên toàn MedXpertQA (p. 7, Table 4 p. 8): `o1-2024-12-17` (mẫu 10%), `QVQ-72B-Preview`, `GPT-4o-2024-11-20`, `GPT-4o-mini-2024-07-18`, `Claude-3.5-Sonnet-20241022`, `Gemini-1.5-Pro-002`, `Gemini-2.0-Flash-Exp`, `Qwen2.5-VL-72B`, `Qwen2-VL-72B`.
- 9 LLMs đánh giá trên MedXpertQA Text (p. 7, Table 5 p. 8): `o3-mini` (mẫu 10%), `DeepSeek-R1`, `QwQ-32B-Preview`, `DeepSeek-V3`, `Claude-3.5-Haiku-20241022`, `LLaMA-3.3-70B-Instruct`, `LLaMA-3-70B-UltraMedical`, `Qwen2.5-72B-Instruct`, `Qwen2.5-32B-Instruct`.
- Mô hình phụ trợ xây dựng & phân tích: 6 basic AI experts (`Qwen2.5-7B`, `InternLM2.5-7B`, `LLaMA-3.1-8B` cho Text; `Qwen2-VL-7B`, `InternVL2-8B`, `LLaMA-3.2-11B-Vision` cho MM) + 2 advanced AI experts (`gpt-4o-2024-08-06`, `claude-3-5-sonnet-20241022`) (Appendix C.1, p. 13); `MedCPT-Query-Encoder` (p. 5); `gpt-4o-2024-11-20` & `claude-3-5-sonnet-20241022` để viết lại/tổng hợp lựa chọn, gán nhãn và phân loại lỗi (p. 4-6, Appendix D p. 14).
- **Kết quả đạt được:**
- Toàn MedXpertQA (Avg Text & MM, Table 4 p. 8): `Expert (Pre-Licensed)` đạt 43.92% (Text 42.60%, MM 45.53%); `o1` (10% sample) đạt 49.89% (Text 44.67%, MM 56.28%); `GPT-4o` đạt 35.96% (Text 30.37%, MM 42.80%); `Gemini-2.0-Flash` đạt 28.04% (MM 37.20%); `Claude-3.5-Sonnet` đạt 26.65% (MM 33.20%).
- LMM mã nguồn mở (Table 4, p. 8): `QVQ-72B-Preview` đạt 27.06% (Text 21.76%, MM 33.55%), `Qwen2.5-VL-72B` đạt 23.35% (Text 17.96%, MM 29.95%), `Qwen2-VL-72B` đạt 22.07% (Text 16.94%, MM 28.35%).
- MedXpertQA Text LLMs (Table 5, p. 8): `DeepSeek-R1` đạt 37.76% (Reasoning 37.88%, Understanding 37.35%), `o3-mini` (10% sample) 37.30%, `LLaMA-3.3-70B` 24.49%, `DeepSeek-V3` 24.16%, `LLaMA-3-70B-UltraMedical` 21.80%, `Qwen2.5-72B` 18.90%, `Qwen2.5-32B` 15.06%.
- So với benchmark cũ trên Text (Table 8, p. 15): `GPT-4o` giảm từ 91.90% (MMLU Med) / 84.40% (MedQA) xuống 30.37% (MedXpertQA Text); `DeepSeek-R1` giảm từ 92.38% (MedQA) xuống 37.76%.
- Kiểm định data leakage trên `GPT-4o` (Table 6, p. 8): Perplexity tăng từ 1.03E+218 lên 1.35E+247, ROUGE-L giảm từ 0.1893 xuống 0.1664, Edit Distance Similarity giảm từ 0.2691 xuống 0.2416 sau bước tổng hợp dữ liệu.
- Tác động inference-time scaling (Section 5.2, Fig. 4 p. 9): cải thiện rõ rệt trên `Reasoning` (`DeepSeek-R1` vs `DeepSeek-V3`, `QwQ-32B-Preview` vs `Qwen2.5-32B-Instruct`, `QVQ-72B-Preview` vs `Qwen2-VL-72B`), trong khi `Understanding` biến động nhẹ hoặc giảm.
- **Insights:**
- Các benchmark y khoa truyền thống (MedQA, VQA-Rad, SLAKE, PathVQA) đã bão hòa hoặc phụ thuộc câu hỏi sinh tự động từ caption ảnh, không phản ánh được chẩn đoán/điều trị đa bước; MedXpertQA kéo độ chính xác của hầu hết SOTA LLM/LMM xuống dưới 40%–50% (p. 1-2, Table 4-5 p. 8).
- Các mô hình vanilla thường đạt điểm thấp hơn ở tập `Reasoning` so với `Understanding`, nhưng inference-time scaling (o1, DeepSeek-R1, QVQ) thu hẹp đáng kể khoảng cách này và nâng cao rõ rệt năng lực suy luận phức tạp ngay cả khi không huấn luyện thêm dữ liệu y khoa (p. 8-9).
- Trên MedXpertQA MM, hiệu năng văn bản của các vanilla LMM khá sát nhau nhưng hiệu năng thị giác chênh lệch lớn; phân tích lỗi trên 200 câu sai/mô hình cho thấy `Reasoning Process Error` và `Perceptual Error` (đọc sai ECG, X-quang) chiếm tỉ trọng chủ đạo (p. 8, Appendix D Fig. 6 p. 14).
- Hiệu năng theo hệ cơ quan không đồng đều: GPT-4o đạt độ chính xác cao hơn rõ rệt ở hệ Integumentary nhưng yếu ở hệ Cardiovascular (Section 5.3, Fig. 5 p. 9).
- **Scope của bài toán:**
- Đánh giá năng lực hiểu biết y khoa chuyên sâu và suy luận lâm sàng đa bước ở cấp độ bác sĩ chuyên khoa cho cả LLM (Text) và LMM (Multimodal) (p. 1, p. 3).
- Bao phủ 17/25 hội đồng chuyên khoa ABMS, 11 hệ cơ quan (Skeletal 19.8%, Cardiovascular 13.7%, Nervous 13.7%, Digestive 9.6%, Respiratory 8.4%, v.v.), và 3 nhóm tác vụ: Diagnosis (50.54%), Treatment (26.83%), Basic Medicine (22.63%) (p. 3-4, Fig. 3).
- Chuẩn thực hành theo y khoa Hoa Kỳ (p. 2), ngôn ngữ tiếng Anh, định dạng MCQ và chỉ cho phép dùng cho mục đích đánh giá (cấm dùng huấn luyện để tránh rò rỉ dữ liệu, Appendix A p. 13).
- **Data source:**
- Nguồn thu thập ban đầu (37,543 câu): các kỳ thi cấp phép hành nghề y khoa Hoa Kỳ (USMLE, COMLEX-USA), 17 kỳ thi hội đồng chuyên khoa Hoa Kỳ (ABMS), kỳ thi chẩn đoán/xạ trị ACR DXIT & TXIT, kỳ thi European Board of Radiology (EDiR), NEJM Image Challenges và sách giáo khoa y khoa chuyên ngành kèm phân phối trả lời của người học và giải thích chuyên gia (p. 4-5).
- Bộ dữ liệu hoàn chỉnh gồm 4,460 câu hỏi (p. 3-4, Table 1): MedXpertQA MM có 2,005 câu (5 dev + 2,000 test; 2,839 ảnh nêu ở p. 3 và 2,852 ảnh ở Table 2 p. 6) và MedXpertQA Text có 2,455 câu (5 dev + 2,450 test) (p. 3, Table 1-3 p. 4, 6).
- **Dữ liệu được xử lý ra sao:**
- Thu thập thô 37,543 câu hỏi (10,868 MM + 26,675 Text) kèm phân phối trả lời và đánh giá độ khó gốc (Table 1 p. 4, p. 5).
- Human Expert Filtering: tính Brier score từ phân phối đáp án, lọc phân tầng theo ngưỡng phần trăm thứ 3 đến thứ 25 tùy 3 mức độ khó (16.78% câu thiếu dữ liệu bỏ qua bước này), còn 10,146 câu (5,133 MM + 5,013 Text) (Table 1 p. 4, p. 5).
- AI Expert Filtering: 6 mô hình cơ bản lấy mẫu 4 lần (loại nếu mô hình nào đúng cả 4 lần) và giữ lại câu cả 8 AI experts trả lời sai, giảm còn 4,737 câu (2,125 MM + 2,612 Text) (Table 1 p. 4, p. 5, Appendix C.1 p. 13).
- Quality-Based Filtering: lọc Edit Distance còn 4,713 câu và lọc tương đồng ngữ nghĩa (`MedCPT-Query-Encoder` + phát hiện ngoại lai IQR, loại câu dễ hơn trong cặp tương đồng) còn 4,683 câu (2,105 MM + 2,578 Text) (Table 1 p. 4, p. 5).
- Question & Option Augmentation: dùng `gpt-4o-2024-11-20` và `claude-3-5-sonnet-20241022` viết lại câu hỏi bảo toàn thông tin lâm sàng, xóa distractor yếu và sinh thêm distractor để đủ 10 lựa chọn (Text) và 5 lựa chọn (MM) (p. 5-6).
- Multi-Rounds Expert Review: bác sĩ có chứng chỉ hành nghề rà soát, sửa lỗi (Table 7 p. 15: ví dụ 399 Inapplicable Options ở Text, 217 Information Inconsistency ở MM) và loại 223 câu, chốt 4,460 câu (2,005 MM + 2,455 Text) (Table 1 p. 4, p. 6).
- Gán nhãn thuộc tính (Task, Subtask, Body System) và nhãn `Reasoning`/`Understanding` bằng `gpt-4o`; kiểm tra thủ công 10% mẫu (490 Text + 400 MM) ghi nhận 28 + 11 lỗi nhãn (~4.3%) (p. 4, p. 6-7).
- **Đóng góp thực tế:**
- Giới thiệu MedXpertQA (4,460 câu hỏi: 2,005 MM và 2,455 Text), benchmark trắc nghiệm y khoa đa phương thức và văn bản cấp chuyên gia đầu tiên tích hợp sâu 17 chuyên khoa, 11 hệ cơ quan và tình huống lâm sàng thực tế phức tạp (p. 2-4).
- Thiết kế pipeline lọc đa tầng (Brier score + 8 AI experts + MedCPT IQR similarity), tổng hợp viết lại câu hỏi/mở rộng distractor để chống rò rỉ dữ liệu (chứng minh qua kiểm định PPL và ROUGE-L, Table 6, p. 8) và rà soát nhiều vòng bởi bác sĩ hành nghề (p. 4-6).
- Xây dựng tập phân tách `Reasoning` vs. `Understanding` (tỉ lệ lỗi gán nhãn chỉ ~4.3% khi kiểm tra trên 10% mẫu, p. 7) giúp đánh giá riêng năng lực suy luận của các mô hình o1-like (p. 6-7).
- Đánh giá toàn diện 18 mô hình LLM/LMM hàng đầu so với baseline `Expert (Pre-Licensed)` (43.92%) và phân tích lỗi chi tiết theo 5 dạng lỗi và theo hệ cơ quan (p. 7-9, Appendix D p. 14).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài về cấu hình GPU, thời gian chạy hoặc tổng chi phí API/nhân lực bác sĩ; bài chỉ nêu quy trình xây dựng tốn nhiều tài nguyên ("resource-intensive procedure", p. 4) và không thể đánh giá `o1` cùng `o3-mini` trên toàn bộ benchmark do chi phí API cao nên chỉ lấy mẫu 10% (p. 7).
- (Inferred) Chi phí chính gồm chi phí API cho `gpt-4o`, `claude-3-5-sonnet`, `o1` (10% tập), `o3-mini` (10% tập), chi phí hạ tầng GPU VRAM lớn (ví dụ 4–8× A100/H100 80GB) để suy diễn các mô hình 32B–72B và DeepSeek-R1/V3, cùng chi phí thuê bác sĩ hành nghề rà soát thủ công 4,683 câu hỏi.
- **Hạn chế của paper:**
- Phân tích lỗi (Appendix D, p. 14) và Ethical Considerations (Appendix B.1, p. 13) chỉ ra ngay cả các LMM đầu bảng vẫn mắc nhiều lỗi suy luận và nhận thức ảnh, và điểm cao trên benchmark tổng hợp chưa đồng nghĩa với tính sẵn sàng lâm sàng nếu thiếu ước lượng độ bất định và giám sát bác sĩ.
- Dữ liệu chủ yếu phản ánh chuẩn thực hành và hệ thống thi cử y khoa Hoa Kỳ (USMLE, COMLEX, 17 ABMS boards, ACR), hạn chế tính đại diện cho hệ thống y tế khác (p. 2).
- `o1` và `o3-mini` chỉ được đánh giá trên mẫu 10% (seed 42) do giới hạn chi phí API (p. 7), và ~16.78% câu hỏi thô thiếu phân phối trả lời nên không qua bước lọc Human Expert (p. 5).
- Chỉ dùng định dạng trắc nghiệm đóng (5–10 lựa chọn) với thông tin bệnh án đầy đủ, chưa kiểm tra khả năng trả lời mở hoặc độ bền khi thông tin lâm sàng đầu vào bị thiếu hụt (Appendix B.1, p. 13).
- **Lý do chưa tối ưu:**
- Đây là bài báo công bố benchmark và đánh giá thực nghiệm thuần túy (evaluation-only, thậm chí quy định nghiêm cấm dùng dữ liệu để huấn luyện tại Appendix A, p. 13), không đề xuất thuật toán suy luận mới, cơ chế giảm ảo giác hay tối ưu hóa grounding thị giác-tri thức.
- Chỉ chạy đánh giá bằng zero-shot CoT tiêu chuẩn với greedy decoding (p. 7) mà không thử nghiệm các kỹ thuật kiểm chứng bằng chứng ảnh, lọc nhiễu tri thức hay phát hiện bất định cho các mô hình kích thước nhỏ (các mô hình dưới 32B cho kết quả gần như ngẫu nhiên trên Text và bị loại khỏi bảng chính, p. 7).
- **Hội nghị kiểm duyệt:** ICML 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 2) Traditional multimodal medical benchmarks, such as VQA-Rad (Lau et al., 2018), Path-VQA (He et al., 2020), Slake (Liu et al., 2021), PMC-VQA (Zhang et al., 2023), and OmniMedVQA (Hu et al., 2024), are critically inconsistent with real-world clinical scenarios...
- (p. 3) It includes a total of 4, 460 questions sourced from examinations at the medical licensing level or higher, of which 2, 005 are multimodal questions with a total of 2, 839 images.
- (p. 7) We could not evaluate o1 and o3-mini on the full MedXpertQA due to costs. Instead, for both MedXpertQA Text and MedXpertQA MM, we sample 10% of questions from the Reasoning and Understanding subsets respectively.
- (p. 8) Moreover, vanilla LLMs and LMMs consistently perform worse on the Reasoning subset than on the Understanding subset. However, this gap noticeably narrows for o1-like inference-time scaled models.
- (p. 9) This suggests that, even without additional medical training data, inference-time scaling can improve complex medical reasoning skills.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- Sử dụng **MedXpertQA-MM** (2,000 câu test đa phương thức với 10 loại ảnh lâm sàng và 11 hệ cơ quan) làm benchmark đánh giá nâng cao cho `Qwen2.5-VL-3B` bên cạnh các tập truyền thống như `SLAKE` (nhận thức y khoa cơ bản, theo bài báo dễ bị lệ thuộc mẫu/template) và `VinDr-CXR` (phát hiện tổn thương X-quang ngực). Phải tuân thủ điều khoản không đưa dữ liệu MedXpertQA vào tập huấn luyện của CKA-MedVQA để tránh data leakage (Appendix A, p. 13).
- Tận dụng 2 tập phân tách sẵn của MedXpertQA-MM (`Reasoning` vs. `Understanding`) cùng khung phân loại lỗi của bài báo (`Perceptual Error` vs. `Reasoning Process Error`, Appendix D p. 14) để đo lường riêng hiệu quả từng mô-đun của CKA-MedVQA: (1) kiểm tra khả năng giảm `Perceptual Error` của cơ chế lọc bằng chứng thị giác / hiệu chỉnh attention trên `VinDr-CXR`, `SLAKE` và `MedXpertQA-MM (Understanding)`; (2) kiểm tra khả năng giảm `Reasoning Process Error` của Structured CoT / Uncertainty Gate / Adaptive Knowledge Retrieval trên `MedXpertQA-MM (Reasoning)`.
- Do `Qwen2.5-VL-72B` chỉ đạt 29.95% trên MedXpertQA-MM (29.53% Reasoning, 31.05% Understanding, Table 4 p. 8) và các mô hình ≤32B đạt hiệu năng rất thấp trên Text (p. 7), `Qwen2.5-VL-3B` sẽ đối mặt tỷ lệ ảo giác và bất định cao trên MedXpertQA-MM; điều này khiến MedXpertQA-MM trở thành phép thử nhạy để chứng minh giá trị của kiểm soát ảo giác (CKA) và mở rộng suy luận lúc kiểm thử (inference-time scaling) cho VLM cỡ nhỏ 3B.
