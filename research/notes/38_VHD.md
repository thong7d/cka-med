# [38] VHD — Cracking the Code of Hallucination in LVLMs with Vision-aware Head Divergence

- **Tác giả:** Jinghan He, Kuan Zhu, Haiyun Guo, Junfeng Fang, Zhenglin Hua, Yuheng Jia, Ming Tang, Tat-Seng Chua, Jinqiao Wang
- **Hội nghị / Tạp chí:** ACL 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2412.13949 · https://aclanthology.org/2025.acl-long.175/
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `True`
- **Mã nguồn:** https://github.com/jinghan1he/VHR

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất metric Vision-aware Head Divergence (VHD) để đo độ nhạy của output từng attention head ở bước sinh t khi loại bỏ ngữ cảnh ảnh x_V: VHD_{l,i} = d(A_{l,i}(y_t | y_{<t}, x_V, x_T), A_{l,i}(y_t | y_{<t}, x_T)) bằng khoảng cách Euclidean (Eq. 4, p. 3), cùng Token-VHD (T-VHD) tổng hợp top-k VHD mỗi layer để đo mức độ bám ảnh so với language prior ở từng token (Eq. 5, p. 3).
- Đề xuất Vision-aware Head Reinforcement (VHR), phương pháp training-free khuếch đại đóng góp của các vision-aware attention heads để giảm ảo giác chủ động bên trong mô hình (p. 2, p. 4).
- Loại bỏ outlier có VHD cao do kích hoạt tăng đột biến khi bỏ ảnh (negative vision sensitivity): gán VHD_{l,i} = 0 nếu đồng thời VHD_{l,i} > μ(VHD_{l,*}) + σ(VHD_{l,*}) và TA_{l,i} > μ(TA_{l,*}) + σ(TA_{l,*}), với TA_{l,i} = ||A_{l,i}(y_t | y_{<t}, x_T)||_2 (Eq. 6, p. 4).
- Tại bước sinh đầu tiên (t = 0), chọn nửa trên các head có VHD_{l,i} > median(VHD_{l,*}) và nhân output của chúng với hệ số α = 2, thực hiện tuần tự từng layer trong một forward pass để bảo đảm tương thích KV cache và tính nhất quán của Q, K, V qua các bước sinh tiếp theo (Eq. 7, Algorithm 1, p. 4–5; Section 4.4, p. 6).
- Chứng minh lý thuyết (Proposition 1, p. 5; Appendix B, p. 11–12) rằng nhân α > 1 làm xoay hướng vector đầu vào FFN sau RMSNorm (Z̃_l) lại gần hơn hướng của head được khuếch đại: cos(Z̃_l, Z_{l,h}) > cos(Z_l, Z_{l,h}).
- **Input:**
- Ảnh đầu vào mã hóa thành vision tokens x_V, câu lệnh/văn bản tokenize thành x_T, và lịch sử token đã sinh y_{<t} (Section 2, Eq. 1, p. 2).
- Tại t = 0, truyền thêm phiên bản chỉ có x_T (bỏ x_V) để tính VHD_{l,*} riêng cho từng mẫu (Section 3.2, p. 4; Section 4.7, p. 8).
- Siêu tham số cấu hình: hệ số scale α = 2, tập layer can thiệp L_r (layer thứ 2 và 14 layer cuối cho dòng LLaVA; 18 layer cuối cho InstructBLIP), max_new_token = 512 (Section 4.4, p. 6).
- **Output:**
- Chuỗi token văn bản y_t sinh tự hồi quy từ LVLM sau khi các vision-aware attention heads đã được khuếch đại, giúp mô tả và câu trả lời bám sát nội dung ảnh hơn và giảm ảo giác đối tượng (Section 2, p. 2; Section 4.5, p. 6–7).
- Giá trị phân tích trung gian (khi thăm dò): điểm VHD_{l,i} theo head/layer và T-VHD ở mức token/từ/câu (Section 3.1, p. 3; Appendix A, p. 11).
- **Mô hình được sử dụng:**
- 3 LVLM cỡ 7B: InstructBLIP-7b, LLaVA-1.5-7b, và LLaVA-NeXT-7b (Section 4.1, p. 5).
- 7 baseline/chiến lược decoding training-free: Greedy decoding, Beam search (5 beams), DoLa, VCD, OPERA, CODE, và EAH (Section 4.3–4.4, p. 6).
- Mô hình chấm điểm trên LLaVA-Bench (In-the-Wild): GPT-4o (Table 3, p. 7; Appendix G, p. 12; phần text Section 4.2 ghi GPT-4V nhưng Table 3 và Appendix G ghi rõ dùng GPT-4o).
- **Kết quả đạt được:**
- CHAIR (trung bình 5 seed x 500 ảnh MSCOCO, Table 1, p. 6):
  - InstructBLIP: VHR đạt CHAIR_S = 37.76±2.76, CHAIR_I = 9.75±0.98 (Len 106.49), vượt trội Greedy (45.32±2.24 / 12.98±0.76), OPERA (45.76 / 13.06), và EAH (46.40 / 13.13).
  - LLaVA-1.5: VHR đạt CHAIR_S = 33.32±1.31, CHAIR_I = 9.71±0.45 (Len 81.33), giảm 16.36 điểm CHAIR_S và 4.61 điểm CHAIR_I so với Greedy (49.68±1.47 / 14.32±0.78), vượt EAH (38.76 / 11.05) và OPERA (44.28 / 13.36).
  - LLaVA-NeXT: VHR đạt CHAIR_S = 24.96±2.09 (tốt nhất, so với Greedy 29.08±2.09, Beam 25.72±2.17) và CHAIR_I = 6.80±0.59 (nhì bảng sau EAH 6.62±0.49, tốt hơn Greedy 8.08±0.74).
- POPE (F1 trung bình trên random, popular, adversarial; Table 2, p. 7): VHR dẫn đầu trên cả 3 mô hình — InstructBLIP 85.52 (Greedy 85.36), LLaVA-1.5 85.47 (Greedy 84.98, OPERA 85.45), LLaVA-NeXT 88.87 (Greedy 88.51).
- LLaVA-Bench (In-the-Wild) chấm bởi GPT-4o (Table 3, p. 7): VHR cải thiện Accuracy trên cả 3 mô hình — InstructBLIP 4.917 -> 5.250, LLaVA-1.5 6.017 -> 6.333, LLaVA-NeXT 5.383 -> 5.783; giữ ổn định Detailedness (ví dụ LLaVA-1.5: 6.100 -> 6.217) và Naturalness (7.400 -> 7.333).
- Ablation (Table 4, p. 7; Table 5–6, p. 12): cố định head (fixed VHR) làm CHAIR_S tăng lên 45.40 (InstructBLIP), 44.72 (LLaVA-1.5), 36.96 (LLaVA-NeXT); không lọc outlier trên LLaVA-1.5 làm CHAIR_S tăng từ 33.32 lên 36.88; dùng α = 4 làm lệch hành vi sinh (CHAIR_S = 3.64, Len vọt lên 144.54), còn α < 1 (0.2, 0.5) làm ảo giác tăng mạnh (63.28, 55.80).
- **Insights:**
- Ảo giác ở LVLM liên hệ chặt chẽ với language bias: khi bỏ ảnh đầu vào và yêu cầu sinh tiếp phần mô tả dở, mô hình vẫn sinh ra nội dung rất giống phần ảo giác trước đó dựa vào prior ngôn ngữ (Figure 1a, p. 1; Appendix A, Figure 8, p. 11).
- Trong mỗi layer chỉ có một số ít attention head nhạy cảm rõ rệt với ảnh (VHD cao), đa số các head còn lại gần như bất biến khi bỏ ảnh (Figure 2, p. 3).
- Các từ và câu bị ảo giác nhìn chung có phân phối T-VHD thấp hơn các từ/câu đúng (Figure 3, p. 3), tương tự các cụm từ cố định theo mẫu ngôn ngữ cũng có T-VHD thấp (Appendix A, p. 11).
- Tập vision-aware heads thay đổi theo từng mẫu và từng bước sinh (Appendix E, Figure 10, p. 13); dùng tập head cố định thay cho chọn thích ứng theo mẫu làm hiệu năng sụt giảm mạnh (Table 4, p. 7).
- Một số head có VHD cao lại bắt nguồn từ activation tăng đột biến khi loại bỏ ảnh (negative vision sensitivity), cần lọc bỏ bằng ngưỡng μ + σ của VHD và TA để tránh khuếch đại nhầm (Section 3.2, p. 4; Table 4, p. 7).
- **Scope của bài toán:**
- Tập trung vào bài toán giảm ảo giác đối tượng và nâng cao độ trung thực thị giác trên tác vụ mô tả ảnh (captioning), hỏi đáp nhị phân về sự tồn tại đối tượng (POPE), và hỏi đáp mở đa miền (LLaVA-Bench) (Section 4.2, p. 5–6).
- Phạm vi can thiệp giới hạn ở các lớp Multi-Head Attention (MHA) trong phần LLM của LVLM tại bước suy luận (Section 3.2, p. 4–5; Limitations, p. 9).
- **Data source:**
- CHAIR: lấy mẫu ngẫu nhiên 500 ảnh từ tập validation MSCOCO 2014, lặp lại 5 lần với 5 random seed khác nhau, dùng prompt "Please describe this image in detail." (Section 4.2, p. 6); thí nghiệm phân tích T-VHD cũng lấy ngẫu nhiên 500 ảnh từ CHAIR (Section 3.1, p. 4).
- POPE: 500 ảnh từ MSCOCO kèm câu hỏi nhị phân "Is there a <object> in the image?" trên 3 split random, popular, và adversarial (Section 4.2, p. 6).
- LLaVA-Bench (In-the-Wild): 24 ảnh đa miền (trong nhà, ngoài trời, meme, ...) với 60 câu hỏi về QA đơn giản, mô tả chi tiết, và suy luận phức tạp (Section 4.2, p. 6).
- **Dữ liệu được xử lý ra sao:**
- Không xử lý dữ liệu huấn luyện do phương pháp hoàn toàn training-free và không sử dụng thông tin hay mô hình bổ sung ngoài (Section 3.2, p. 4; Section 5.1, p. 8).
- Khi suy luận, ảnh được mã hóa thành x_V và ghép với text x_T; tại t = 0, hệ thống chạy thêm nhánh loại bỏ x_V (chỉ giữ x_T) để tính Euclidean distance VHD_{l,i} và L2 norm TA_{l,i} phục vụ lọc outlier và chọn head (Section 3.1–3.2, p. 3–4).
- Trong thí nghiệm phân tích T-VHD trên 500 ảnh CHAIR, các từ chỉ đối tượng trong mô tả được gán nhãn đúng hoặc ảo giác dựa trên tập đối tượng ground-truth của ảnh, còn câu được gán nhãn ảo giác nếu chứa bất kỳ từ ảo giác nào (Section 3.1, p. 4).
- **Đóng góp thực tế:**
- Đề xuất metric VHD để thăm dò xu hướng language bias của từng attention head và metric T-VHD để phân tích định lượng mối liên hệ giữa language bias và ảo giác ở mức từ và câu (Section 1, p. 2; Section 3.1, p. 3–4).
- Đề xuất VHR, phương pháp training-free không cần dữ liệu gán nhãn hay mô hình ngoài, xác định thích ứng vision-aware heads theo từng mẫu tại t = 0, lọc negative-sensitivity outliers, và khuếch đại tuần tự từng layer trong một forward pass tương thích KV cache (Section 3.2, p. 4–5).
- Cung cấp chứng minh toán học (Proposition 1) giải thích cơ chế attention output reorientation qua RMSNorm trước FFN (Section 3.3, p. 5; Appendix B, p. 11–12).
- Chứng minh thực nghiệm trên CHAIR, POPE, và LLaVA-Bench rằng VHR vượt trội các phương pháp decoding phổ biến với chi phí thời gian phát sinh không đáng kể (Table 1–3, p. 6–7; Figure 6, p. 8).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài về cấu hình GPU, VRAM, hay thời gian suy luận tuyệt đối (giây/mẫu).
- Bài báo trình bày so sánh thời gian suy luận tương đối trong Figure 6 (p. 8) và cho biết VHR chỉ cần thêm 1 forward pass không có ảnh ở bước sinh đầu tiên (t = 0) để tính VHD, còn các bước sau chỉ thực hiện phép nhân scale nên thời gian phát sinh thêm không đáng kể (Section 4.7, p. 8).
- (Inferred) Chi phí suy luận xấp xỉ 1x mô hình gốc cộng thêm 1 lượt prefill chỉ chứa prompt văn bản (rất ngắn so với chuỗi vision tokens + 512 token sinh), nhẹ hơn nhiều so với VCD (phải giữ song song nhánh ảnh nhiễu qua mọi bước sinh) và OPERA (tốn bộ nhớ beam search lớn, tới mức không chạy được trên LLaVA-NeXT theo Section 4.5, p. 6).
- **Hạn chế của paper:**
- Chỉ phân tích và can thiệp vào Multi-Head Attention (MHA) của LLM; chưa xử lý trực tiếp các nguyên nhân gây ảo giác ở vision encoder hoặc FFN module (Limitations, p. 9).
- Hiệu quả can thiệp ở layer thứ 2 không ổn định trên mọi tác vụ: Appendix C (p. 12) ghi nhận áp dụng VHR lên layer thứ 2 không cải thiện đồng đều và trên một số benchmark khó có thể giảm lợi ích hoặc gây bất ổn.
- Nhạy cảm với hệ số scale α: đặt α = 4 làm phá vỡ hành vi sinh bình thường của mô hình (Table 6, p. 12).
- Xác định tập head một lần tại bước t = 0 để tương thích KV cache, nên không cập nhật lại nhóm head chuyên trách ở các đoạn sinh dài về sau (Section 3.2, p. 4–5).
- **Lý do chưa tối ưu:**
- Chưa được kiểm chứng ngoài các benchmark ảnh tự nhiên/ảo giác đối tượng (MSCOCO CHAIR, POPE, 24 ảnh LLaVA-Bench); chưa có đánh giá trên suy luận đa bước, ảnh y khoa chuyên sâu, hay cặp mẫu xung đột tri thức tường minh.
- Lựa chọn siêu tham số (α = 2, tập layer L_r thay đổi thủ công giữa LLaVA và InstructBLIP, ngưỡng median và μ + σ) mang tính heuristic tĩnh, chưa tự động thích nghi theo độ khó câu hỏi hay tỷ lệ giữa thông tin thị giác và tri thức tham số cần dùng.
- Không xử lý được các nguồn ảo giác đến từ sai sót biểu diễn của vision encoder hoặc tri thức sai lệch lưu trong FFN (Limitations, p. 9).
- **Hội nghị kiểm duyệt:** ACL 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) "Specifically, we introduce Vision-aware Head Divergence (VHD), a metric that quantifies the sensitivity of attention head outputs to visual context."
- (p. 2) "By examining the T-VHD scores, we observe that words and sentences associated with hallucinations generally correspond to lower values, further supporting the role of language bias in hallucination in LVLMs."
- (p. 4) "Next, for the multi-head attention module in a given layer of the model, we select the first half of the attention heads based on their VHD scores and directly scale up their outputs by a factor of α"
- (p. 6) "VHR demonstrates robust performance across all three LVLMs, achieving reductions of up to 16.36 in CHAIRS and 4.61 in CHAIRI on LLaVA-1.5."
- (p. 9) "Our analysis and mitigation strategy primarily focus on the multi-head attention mechanism of LVLMs. While this is a critical component influencing hallucinations, there may be other architectural factors—such as those in the vision encoder and the FFN module in the LLMs—that contribute to hallucinations but were not directly addressed in this study."

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `True`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- Khả năng triển khai trực tiếp (training-free) trên Qwen2.5-VL-3B: Rất khả thi vì chỉ cần đăng ký forward hook vào output của attention heads trước phép chiếu W_O trong khối MHA/GQA của LLM (Qwen2.5 sử dụng RMSNorm nên giả thiết của Proposition 1 được bảo toàn). Tại t = 0, chạy thêm 1 prefill chỉ gồm text prompt (không đưa vision tokens từ ViT của Qwen2.5-VL vào) để tính VHD và TA cho từng head, lọc outlier > μ + σ rồi nhân hệ số α cho nửa trên các head có VHD > median.
- Điều chỉnh kiến trúc cho Qwen2.5-VL-3B: Vì Qwen2.5-VL-3B dùng Grouped-Query Attention (GQA) và có tổng số layer khác LLaVA-7B (32 layer), không nên bê nguyên cấu hình "layer 2 + 14 layer cuối"; cần dò tập layer sâu L_r theo tỷ lệ tương ứng (ví dụ nửa sau các layer) và kiểm tra riêng layer 2 vì Appendix C cảnh báo layer 2 có thể gây bất ổn trên benchmark khó.
- Ý nghĩa đối với 3 bộ dữ liệu trong CKA-MedVQA:
  - SLAKE & VinDr-CXR: Mô hình rất dễ mắc language bias theo mẫu câu chẩn đoán X-quang/CT quen thuộc (ví dụ tự bịa bệnh lý thường gặp đi kèm); VHR tăng độ nhạy với vùng tổn thương thực tế trên ảnh mà không tốn bước decode tương phản thứ hai ở mọi token, đồng thời có thể phối hợp sạch sẽ với cơ chế lọc bằng chứng thị giác hoặc gating độ bất định.
  - MedXpertQA-MM: Tác vụ suy luận y khoa nhiều bước và trắc nghiệm đòi hỏi cân bằng giữa đọc dấu hiệu ảnh và truy xuất tri thức lâm sàng trong FFN/LLM. Nếu α quá lớn có thể lấn át luồng suy luận ngôn ngữ/tri thức, nên cần giữ α bảo thủ (ví dụ 1.5–2.0) hoặc dùng T-VHD làm tín hiệu giám sát mức bám ảnh theo token để phát hiện câu trả lời bị trôi theo prior văn bản.
