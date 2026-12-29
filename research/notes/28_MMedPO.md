# [28] MMedPO — MMedPO: Aligning Medical Vision-Language Models with Clinical-Aware Multimodal Preference Optimization

- **Tác giả:** Kangyu Zhu, Peng Xia, Yun Li, Hongtu Zhu, Sheng Wang, Huaxiu Yao
- **Hội nghị / Tạp chí:** ICML 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2412.06141 · https://proceedings.mlr.press/v267/zhu25b/zhu25b.pdf
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/aiming-lab/MMedPO

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất MMedPO (Multimodal Medical Preference Optimization): tối ưu hóa sở thích đa phương thức nhận thức lâm sàng thông qua Weighted DPO (Eq. 3, p. 4) nhằm khắc phục hiện tượng lệch pha phương thức (modality misalignment) khiến Med-LVLM ưu tiên tri thức văn bản hơn bằng chứng ảnh y khoa (p. 1–2).
- Quy trình 3 bước (Fig. 2, p. 3; Algorithm 1, p. 5):
  1. **Tạo dữ liệu sở thích $D_o = D_t \cup D_v$** (Section 3.1, p. 3): (a) $D_t$ (ảo giác văn bản): lấy mẫu nhiều lần từ Med-LVLM mục tiêu và dùng GPT-4o chọn phản hồi ảo giác nặng nhất (hoặc sinh mới từ ground truth nếu ứng viên chưa rõ ảo giác); (b) $D_v$ (bỏ sót vùng tổn thương): dùng công cụ thị giác MedKLIP (prompt `"disease"`, Appendix B, p. 13) tạo heatmap tổn thương $h = T(x_v)$ và chèn nhiễu cục bộ theo Eq. 2 (p. 3) tạo ảnh nhiễu $x^*_v$ ghép với ground truth $y$ làm mẫu dispreferred.
  2. **Định lượng điểm liên quan lâm sàng (Clinical Relevance Score - CRS)** (Section 3.2, p. 4): với $D_t$, dùng hệ thống tranh luận đa tác nhân (multi-agent collaboration) gồm 3 Med-LLMs (LLaMA3-Med42-7B, LLaMA3-Med42-70B, BioMistral-7B) qua tối đa 5 vòng (p. 5, p. 13) để đạt đồng thuận (hoặc lấy trung bình lịch sử điểm $\hat{s}$) chỉ dựa trên văn bản; với $D_v$, lấy trực tiếp điểm tin cậy $s_v = P(h|x_v)$ từ MedKLIP.
  3. **Tinh chỉnh Weighted DPO** (Section 3.3, p. 4): chuẩn hóa $s' = (s - \mu)/\sigma$ ($\mu=1, \sigma^2=0.1$) rồi cắt ngưỡng về $[\alpha, \beta] = [0.75, 1.25]$ (Appendix B, p. 13) và dùng $s'$ làm trọng số cho từng mẫu trong hàm mất mát $L_{\text{mmedpo}}$ (Eq. 3, p. 4) qua LoRA fine-tuning.
- **Input:**
- Huấn luyện/tạo dữ liệu sở thích (Algorithm 1, p. 5): ảnh y khoa $x_v$, truy vấn/câu hỏi lâm sàng $x_t$, và nhãn/báo cáo chuẩn (ground truth) $y$.
- Suy luận (p. 2): cặp đa phương thức $(x_v, x_t)$.
- **Output:**
- Trọng số mô hình Med-LVLM đã căn chỉnh $\pi_\theta$ (Algorithm 1, p. 5), sinh câu trả lời Med-VQA hoặc báo cáo chẩn đoán $y$ bám sát bằng chứng ảnh và chính xác hơn về mặt lâm sàng (Fig. 5–7, p. 7–8).
- **Mô hình được sử dụng:**
- Mô hình nền chính: LLaVA-Med-1.5 7B (p. 5).
- Kiểm tra tương thích backbone: LLaVA-Med++ (dùng backbone ngôn ngữ LLaMA-3, huấn luyện trên MedTrinity-25M) (p. 7, Fig. 4).
- Mô hình phụ trợ tạo & chấm dữ liệu: GPT-4o, MedKLIP, LLaMA3-Med42-7B, LLaMA3-Med42-70B, BioMistral-7B (p. 3, 5).
- Baselines so sánh: LLaVA-Med v1.5, Self-Rewarding, DPO, POVID, SIMA, FiSAO, STLLaVA-Med (và các biến thể `+ SFT`) (Table 1, p. 6).
- **Kết quả đạt được:**
- Tổng quan: vượt các baseline tốt nhất trung bình 14.2% trên Med-VQA (so với SFT baseline, p. 5) và 51.7% trên sinh báo cáo (Abstract, p. 1); cụ thể vượt baseline DPO tốt nhất trung bình 15.8% (Open) và 10.3% (Closed) trên Med-VQA, và vượt baseline tốt nhất 61.9% trên IU-Xray và 26.0% trên MIMIC-CXR (p. 5).
- Không qua SFT (Table 1, p. 6; Table 7, p. 14):
  - **SLAKE**: Open 53.99 (LLaVA-Med v1.5: 44.26; FiSAO: 52.69), Closed 73.08 (LLaVA-Med v1.5: 61.30; FiSAO: 70.46).
  - **VQA-RAD**: Open 36.36 (LLaVA-Med v1.5: 29.24; FiSAO: 32.70), Closed 66.54 (LLaVA-Med v1.5: 63.97; POVID: 65.07).
  - **IU-Xray**: BLEU avg 23.49 (BL-1/2/3/4: 55.58 / 23.93 / 10.36 / 4.40), ROUGE-L 29.52, METEOR 34.16 (so với LLaVA-Med v1.5: 14.56 / 10.31 / 10.95).
  - **MIMIC-CXR**: BLEU avg 12.85 (BL-1/2/3/4: 33.67 / 11.91 / 4.28 / 1.54), ROUGE-L 11.13, METEOR 10.03 (so với LLaVA-Med v1.5: 10.25 / 9.38 / 7.71).
- Kết hợp `+ SFT` (Table 1, p. 6): vượt SFT trung bình 14.2% và vượt các baseline `+ SFT` khác trung bình 10.5%:
  - **SLAKE**: Open 55.23, Closed 75.24 (SFT: 50.45 / 65.62).
  - **VQA-RAD**: Open 34.03, Closed 67.64 (SFT: 31.38 / 64.26).
  - **IU-Xray**: BLEU 24.00, ROUGE-L 30.13, METEOR 35.17.
  - **MIMIC-CXR**: BLEU 13.28, ROUGE-L 13.22, METEOR 10.20.
- Ablations: dùng CRS tăng +2.3% trên VQA và +18.5% trên report generation (Table 2, p. 6); Multi-LLMs vượt Single-LLM +3.6% trung bình (Table 3, p. 7); Local noise vượt Global noise trên cả 4 tập (SLAKE 59.88 vs 58.88; VQA-RAD 46.98 vs 46.91; IU-Xray 25.00 vs 24.88; MIMIC-CXR 7.24 vs 6.80, Table 4, p. 7).
- **Insights:**
- Các phương pháp tạo dữ liệu sở thích theo ảnh tự nhiên thường sinh phản hồi dispreferred phi lý về mặt lâm sàng (ví dụ: "sỏi mật ở thùy phải phổi", p. 2), khiến Med-LVLM phân biệt quá dễ dàng và làm suy giảm hiệu quả căn chỉnh.
- Dùng hội đồng đa Med-LLM tranh luận giúp giảm thiên kiến so với một Med-LLM đơn lẻ (+3.6% trung bình trên 4 tập, Table 3, p. 7), đặc biệt hữu ích trên Med-VQA nơi các mô hình dễ bất đồng về độ hợp lý của đáp án bị từ chối.
- Gây nhiễu cục bộ đúng vùng tổn thương thay vì toàn ảnh giúp mô hình học cách tập trung attention vào vùng bệnh lý quan trọng (Fig. 5, p. 7) và đạt hiệu quả cao hơn nhiễu toàn cục trên cả 4 tập (Table 4, p. 7), nhất là với tác vụ sinh báo cáo dài (Fig. 3, p. 6).
- **Scope của bài toán:**
- Căn chỉnh hậu huấn luyện (preference fine-tuning) cho Med-LVLMs (LLaVA-Med-1.5 7B, LLaVA-Med++) trên hai tác vụ: Med-VQA (câu hỏi đóng & mở) và sinh báo cáo X-quang ngực (p. 4–5, 7).
- **Data source:**
- 4 bộ dữ liệu y khoa mã nguồn mở (Appendix A.2, Table 5–6, p. 13):
  - **SLAKE** (Med-VQA song ngữ Anh-Trung): tạo 4,919 mẫu visual + 4,919 mẫu text = 9,838 mẫu train; đánh giá trên 641 ảnh / 1,061 cặp QA test.
  - **VQA-RAD** (Med-VQA X-quang/radiology): tạo 1,797 visual + 1,797 text = 3,594 mẫu train; đánh giá trên 315 ảnh / 451 cặp QA test.
  - **IU-Xray** (báo cáo X-quang ngực): tạo 2,069 visual + 2,069 text = 4,138 mẫu train; đánh giá trên 590 ảnh / 590 báo cáo test.
  - **MIMIC-CXR** (báo cáo X-quang ngực): tạo 800 visual + 800 text = 1,600 mẫu train; đánh giá trên 200 ảnh / 200 báo cáo test.
- **Dữ liệu được xử lý ra sao:**
- Tạo nhánh $D_t$ (p. 3, 15): lấy mẫu nhiều vòng từ Med-LVLM mục tiêu, dùng GPT-4o (prompt Fig. 8, p. 15) chọn phản hồi ảo giác nhất hoặc tự sinh phản hồi sai sự thật lâm sàng từ ground truth $y$.
- Tạo nhánh $D_v$ (p. 3, 13): dùng MedKLIP với chuỗi mô tả `"disease"` tạo heatmap $h$ và độ tin cậy $s_v$; áp nhiễu theo bước $k$ (Eq. 2, p. 3) chỉ lên vùng $h$ tạo $x^*_v$ và gán $(x_v, y) \succ (x^*_v, y)$.
- Chấm điểm & chuẩn hóa (p. 4, 13, 15): 3 Med-LLMs chấm và tranh luận 5 vòng theo prompt Fig. 9 (p. 15) để xuất $s_t$; hợp nhất $D_o = D_t \cup D_v$, chuẩn hóa $s' = (s-\mu)/\sigma$ ($\mu=1, \sigma^2=0.1$) và cắt về $[0.75, 1.25]$.
- **Đóng góp thực tế:**
- Đề xuất khung MMedPO đưa yếu tố nhận thức liên quan lâm sàng (clinical relevance) vào tối ưu hóa sở thích đa phương thức cho Med-LVLMs (p. 2).
- Thiết kế quy trình tạo cặp sở thích hai nhánh kết hợp ảo giác văn bản hợp lý ($D_t$) và sao nhãng vùng tổn thương cục bộ qua nhiễu có dẫn hướng ($D_v$) (p. 3).
- Đề xuất cơ chế chấm điểm CRS bằng đồng thuận tranh luận đa Med-LLM kết hợp điểm tin cậy phát hiện tổn thương từ công cụ thị giác để làm trọng số cho Weighted DPO (p. 4).
- Chứng minh hiệu quả vượt trội trên 4 bộ dữ liệu (SLAKE, VQA-RAD, IU-Xray, MIMIC-CXR), tương thích tốt khi ghép sau SFT và khi chuyển sang backbone mạnh hơn (LLaVA-Med++) (p. 5–7).
- **Chi phí thực hiện (Inferred):**
- Công bố trong bài (Appendix B, p. 13): chạy trên PyTorch 2.1.2 với 4 GPU NVIDIA RTX A6000; tinh chỉnh LoRA (batch size 4, learning rate 1e-7, 3 epochs) mất khoảng 2–3 giờ huấn luyện.
- Chi phí API và tiền xử lý dữ liệu không công bố con số cụ thể trong bài (chỉ ghi nhận sự hỗ trợ của OpenAI API ở Acknowledgement, p. 9). (Inferred): chi phí tiền xử lý ngoại tuyến khá cao do phải gọi GPT-4o cho nhánh $D_t$, chạy MedKLIP cho nhánh $D_v$, và chạy tranh luận tối đa 5 vòng trên 3 Med-LLMs (gồm mô hình 70B LLaMA3-Med42-70B) cho toàn bộ 19,170 mẫu sở thích huấn luyện (Table 5, p. 13); tuy nhiên tại thời điểm suy luận (inference) không phát sinh thêm chi phí gọi công cụ hay mô hình phụ.
- **Hạn chế của paper:**
- Bài báo không trình bày một mục Limitations riêng biệt; các hạn chế ghi nhận trực tiếp từ thiết lập:
- Pipeline tạo và chấm điểm dữ liệu phụ thuộc vào mô hình độc quyền (GPT-4o) và hội đồng 3 Med-LLMs (có mô hình 70B), gây tốn kém tài nguyên khi mở rộng tập huấn luyện (p. 3, 5).
- Nhánh $D_v$ dựa vào MedKLIP vốn thiết kế cho ảnh X-quang ngực (với prompt `"disease"`, Appendix B, p. 13), nên độ tin cậy định vị tổn thương có thể giảm trên các phương thức ảnh y khoa khác (như CT, MRI trong SLAKE/VQA-RAD).
- Đánh giá trên tập test kích thước vừa và nhỏ (ví dụ 200 ảnh MIMIC-CXR, 315 ảnh VQA-RAD, Table 6, p. 13) và chỉ dùng metric tự động (Accuracy, Recall, BLEU, ROUGE-L, METEOR, p. 5) mà chưa có đánh giá lâm sàng trực tiếp từ bác sĩ trên toàn bộ test set.
- **Lý do chưa tối ưu:**
- Đòi hỏi huấn luyện LoRA DPO (không phải training-free) và yêu cầu pipeline tạo/chấm điểm dữ liệu nặng (GPT-4o + MedKLIP + hội đồng 3 Med-LLMs gồm mô hình 70B tranh luận 5 vòng), không phù hợp với ràng buộc suy luận thuần túy hoặc ngân sách tiền xử lý hạn chế.
- Trọng tâm chỉ xử lý căn chỉnh chung trên câu hỏi ngắn/báo cáo X-quang, chưa tích hợp cơ chế kiểm chứng xung đột tri thức tường minh hay lọc bằng chứng thị giác động tại lúc suy luận.
- **Hội nghị kiểm duyệt:** ICML 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) MMedPO curates multimodal preference data by introducing two types of dispreference: (1) plausible hallucinations injected through target Med-LVLMs or GPT-4o to produce medically inaccurate responses, and (2) lesion region neglect achieved through local lesion-noising, disrupting visual understanding of critical areas.
- (p. 4) To address this, we implement a multi-agent collaboration system comprising multiple Med-LLMs, each with varying levels of medical expertise. These Med-LLMs collaborate through a structured debating process to reach a consensus on clinical relevance scores, thereby improving the reliability of clinical relevance evaluations.
- (p. 5) Specifically, for Med-VQA task, MMedPO significantly outperforms the best baseline (i.e., original DPO) by an average of 15.8% and 10.3% across the open-ended and closed-ended questions, respectively.
- (p. 13) All experiments are implemented using PyTorch 2.1.2 on four NVIDIA RTX A6000 GPUs, with training requiring approximately 2 to 3 hours.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Triển khai trực tiếp trên Qwen2.5-VL-3B**: Có thể áp dụng nguyên tắc Weighted DPO ($L_{\text{mmedpo}}$, Eq. 3) bằng LoRA fine-tuning trên Qwen2.5-VL-3B thông qua `trl` / codebase MMedPO, giữ nguyên cơ chế không tăng chi phí suy luận.
- **Thích ứng cho từng bộ dữ liệu mục tiêu**:
  - *VinDr-CXR*: Rất phù hợp với nhánh $D_v$ (local lesion-noising) vì đây là ảnh X-quang ngực tương thích hoàn toàn với MedKLIP, đồng thời có thể tận dụng trực tiếp bounding-box tổn thương có nhãn bác sĩ trong VinDr-CXR để tạo vùng nhiễu $h$ chính xác hơn cả heatmap dự đoán.
  - *SLAKE*: Đã được chứng minh hiệu quả trực tiếp trong bài (Table 1, p. 6); có thể kết hợp mask phân đoạn cơ quan/tổn thương sẵn có trong SLAKE cho ảnh CT/MRI bên cạnh MedKLIP để nâng cao độ chính xác định vị của nhánh $D_v$.
  - *MedXpertQA-MM*: Với câu hỏi trắc nghiệm chuyên sâu đa chuyên khoa, nhánh $D_t$ (tạo phương án/lập luận sai hợp lý làm dispreferred) kết hợp CRS giúp giảm ảo giác theo tiền lệ văn bản, nhưng cần thay MedKLIP (chỉ mạnh trên CXR) bằng bộ định vị đa chuyên khoa (như BiomedCLIP / gradient-attention map của chính Qwen2.5-VL-3B) hoặc chỉ dùng $D_t$ cho các modality ngoài X-quang.
- **Tích hợp vào kiến trúc CKA-MedVQA**: Có thể thay hội đồng Med-LLM 70B nặng nề bằng mô hình nhẹ hơn (hoặc rubric tự động kiểm tra thực thể y khoa), dùng CRS làm trọng số ưu tiên cho các cặp mẫu có xung đột giữa thị giác và tri thức tham số trong Weighted DPO, rồi kết hợp thêm lớp kiểm soát tại thời điểm suy luận (inference-time) vì MMedPO chỉ tối ưu trong giai đoạn huấn luyện.
