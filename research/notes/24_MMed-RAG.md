# [24] MMed-RAG — MMed-RAG: Versatile Multimodal RAG System for Medical Vision Language Models

- **Tác giả:** Peng Xia, Kangyu Zhu, Haoran Li, Tianze Wang, Weijia Shi, Sheng Wang, Linjun Zhang, James Zou, Huaxiu Yao
- **Hội nghị / Tạp chí:** ICLR 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2410.13085 · https://openreview.net/forum?id=vN1h8Z9v1z
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/richard-peng-xia/MMed-RAG

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất hệ thống RAG đa phương thức tổng quát MMed-RAG cho Med-LVLM gồm 3 mô-đun bổ trợ nhằm giảm ảo giác thực tế và khắc phục lệch căn chỉnh (misalignment) khi chèn ngữ cảnh truy xuất (Sec 3, p. 2-3).
- (1) Domain-Aware Retrieval (DR): Fine-tune BiomedCLIP làm bộ nhận diện miền d = F(x_v) để định tuyến ảnh đầu vào tới bộ truy xuất đa phương thức chuyên biệt theo miền R_d(·) (ResNet-50 + BioClinicalBERT huấn luyện bằng contrastive loss kiểu CLIP) (Sec 3.1, p. 2-3; Sec 5.1, p. 7).
- (2) Adaptive Retrieved Context Selection (RCS): Lấy cảm hứng từ Gap statistic, tính tỷ số log độ tương đồng liên tiếp u_i = log(S_i / S_{i+1}) (0 < i ≤ k) và cắt ngưỡng k ngay khi u_i > γ để loại bỏ báo cáo truy xuất nhiễu/kém liên quan (Sec 3.2, p. 3-4).
- (3) RAG-Based Preference Fine-Tuning (RAG-PT): Huấn luyện ưu tiên DPO (bằng LoRA) trên 3 tập cặp ưu tiên (Algorithm 1, p. 5; Sec 3.3, p. 4-6): D_cm (cải thiện căn chỉnh đa phương thức bằng ảnh nhiễu khuếch tán từ ảnh ít tương đồng nhất x*_v nhằm phạt hành vi chép ngữ cảnh truy xuất mà bỏ qua ảnh), D^1_oa (tăng khả năng hiểu ngữ cảnh truy xuất khi mô hình tự trả lời sai), và D^2_oa (giảm phụ thuộc quá mức khi mô hình tự trả lời đúng nhưng bị ngữ cảnh truy xuất làm sai).
- Cung cấp phân tích lý thuyết (Theorem 4.1 & 4.2, p. 6-7) chứng minh mất mát L_cm tăng trọng số phụ thuộc vào ảnh x_v và L_oa tăng trọng số ngữ cảnh đúng x_r đồng thời giảm trọng số ngữ cảnh nhiễu.
- **Input:**
- Ảnh y khoa x_v thuộc các miền X-quang ngực (radiology), ảnh đáy mắt (ophthalmology), mô bệnh học (pathology) và câu hỏi lâm sàng hoặc yêu cầu sinh báo cáo x_t (Sec 2-3, p. 2; Sec 5.1, p. 8).
- Kho báo cáo/chú thích y khoa lấy từ tập huấn luyện của từng bộ dữ liệu theo miền để phục vụ truy xuất (Appendix A.1.2, p. 17).
- **Output:**
- Câu trả lời Medical VQA dạng đóng (yes/no) hoặc báo cáo chẩn đoán y khoa dạng mở (report generation) y có độ chính xác thực tế cao hơn (Sec 5.1, p. 8; Table 1-2, p. 8).
- **Mô hình được sử dụng:**
- Backbone chính: LLaVA-Med-1.5 7B (fine-tune bằng LoRA cho RAG-PT) (Sec 5.1, p. 7).
- Kiểm chứng tính tương thích: LLaVA-Med-1.0 (Table 10, p. 19) và các mô hình chuyên miền RadFM, Quilt-LLaVA, RetinaVLM (Table 12, p. 20).
- Bộ nhận diện miền (Domain Identification): BiomedCLIP được fine-tune (Sec 3.1, p. 3).
- Bộ truy xuất đa phương thức theo miền R_d: ResNet-50 (vision encoder) + BioClinicalBERT (text encoder) theo cấu trúc CLIP (Sec 5.1, p. 7; Appendix A.1.2, p. 17).
- Các mô hình đối chứng (baselines): Greedy, Beam Search, DoLa, OPERA, VCD; RAG baselines gồm MedDr, FactMM-RAG, RULE; Med-LVLMs khác (Med-Flamingo, MedVInT, RadFM, miniGPT-Med) và LVLMs tổng quát (GPT-4o, Gemini-1.5, LLaVA-v1.6, Qwen-VL-Chat, InternVL-2) (Sec 5.1, p. 7; Table 11, p. 20).
- **Kết quả đạt được:**
- Cải thiện trung bình 43.8% độ chính xác thực tế trên 5 bộ dữ liệu (Abstract, p. 1): tăng trung bình 18.5% trên Medical VQA và 69.1% trên Report Generation so với LLaVA-Med-1.5 gốc; vượt decoding baselines lần lượt 11.5% và 44.2%, và vượt RAG baselines 2.8% và 16.1% (Sec 5.2, p. 8).
- Medical VQA (Table 1, p. 8 — Acc / F1 / AUROC %): IU-Xray 89.54 / 80.72 / 87.13 (gốc 75.47 / 64.04 / 67.46; RULE 87.84 / 78.00 / 85.78); MIMIC-CXR 83.57 / 88.49 / 85.08 (gốc 75.79 / 80.49 / 68.84; RULE 83.92 / 87.49 / 83.44); Harvard-FairVLMed 87.94 / 92.78 / 80.81 (gốc 63.03 / 74.11 / 63.05; RULE 87.12 / 92.89 / 77.08); Quilt-1M 72.95 / 76.35 / 72.25 (gốc 62.80 / 72.90 / 60.03); PMC-OA Pathology 64.54 / 73.09 / 61.42 (gốc 59.28 / 71.98 / 54.19).
- Report Generation (Table 2, p. 8 — BLEU / ROUGE-L / METEOR %): IU-Xray 31.38 / 25.59 / 32.43 (gốc 9.64 / 12.26 / 8.21; RULE 27.53 / 23.16 / 27.99); MIMIC-CXR 23.25 / 12.34 / 20.47 (gốc 12.11 / 13.05 / 11.16); Harvard-FairVLMed 24.82 / 16.59 / 19.85 (gốc 18.11 / 11.36 / 10.75).
- Ablation (Table 4, p. 9 — VQA / RG trung bình): IU-Xray từ 68.99 / 10.04 → +DR 77.12 / 13.23 → +RCS 79.56 / 17.92 → +RAG-PT 85.80 / 29.80; Harvard-FairVLMed từ 66.63 / 13.41 → +DR 72.69 / 15.89 → +RCS 75.74 / 17.22 → +RAG-PT 87.18 / 20.42.
- Giảm lệch căn chỉnh trên Harvard-FairVLMed (Sec 3.3, p. 4; Sec 5.3, p. 9; Fig. 3, p. 10): Copy-Reference (CR) rate giảm từ 55.08% xuống 28.19%; Over-Reliance (OR) rate giảm từ 43.31% xuống 8.38%.
- Nhận diện miền đạt độ chính xác 99.83% (Appendix A.7, p. 24); retriever đạt R@1 45.6%, R@5 71.8% trên X-quang so với BiomedCLIP 15.7% / 23.8% (Table 20, p. 23).
- **Insights:**
- Chèn RAG vào Med-LVLM có sẵn gây ra hai dạng lệch căn chỉnh nghiêm trọng trên Harvard-FairVLMed (Sec 3.3, p. 4): (1) Cross-modality misalignment — mô hình phớt lờ ảnh và chép ngữ cảnh truy xuất (55.08% vẫn trả lời đúng dù ảnh đầu vào là nhiễu hoàn toàn trên LLaVA-Med-1.5), và (2) Overall misalignment — ngữ cảnh truy xuất nhiễu làm sai 43.31% câu mô hình vốn tự trả lời đúng.
- Một retriever tổng quát đơn lẻ (dù fine-tune BiomedCLIP, MedCLIP hay CLIP-MoE trên dữ liệu trộn nhiều miền) đạt kết quả kém hơn bộ nhận diện miền kết hợp retriever chuyên biệt cho từng miền (Appendix A.6.9, Table 18, p. 22).
- Độ tương đồng của top-k ngữ cảnh thường giảm đột ngột sau một điểm uốn (ví dụ quanh top-9 ở Fig. 2, p. 3-4), nên chọn k cố định dễ đưa thông tin nhiễu vào prompt.
- Phối hợp cả hai loại cặp ưu tiên chống chép mù (D_cm) và chống nhiễu RAG (D^2_oa) mang lại mức tăng hiệu năng lớn nhất trong RAG-PT (Appendix A.6.6, Table 15, p. 21).
- **Scope của bài toán:**
- Đa miền hình ảnh y khoa: X-quang ngực (Radiology), ảnh đáy mắt (Ophthalmology), và mô bệnh học (Pathology) (Sec 5.1, p. 8; Appendix A.2, p. 17).
- Tác vụ: Medical VQA dạng đóng (yes/no) và Report Generation (riêng pathology loại khỏi report generation do chú thích quá ngắn) (Sec 5.1, p. 8).
- Đánh giá mở rộng trên kiểm định ngoài phân phối (PubMedVision, Appendix A.6.7, p. 21) và một miền phi y khoa (dự báo hệ sinh thái CRW-Temp, CRW-Flow, Appendix A.6.4, Table 13, p. 20-21).
- Toàn bộ thực nghiệm chính chạy ở thiết lập zero-shot (Appendix A.6.10, p. 23).
- **Data source:**
- 5 bộ dữ liệu y khoa công khai (Sec 5.1, p. 8; Appendix A.2, p. 17; Table 8, p. 17): MIMIC-CXR (700 ảnh, 3,470 QA), IU-Xray (589 ảnh, 2,573 QA), Harvard-FairVLMed (713 ảnh, 4,285 QA), PMC-OA phần pathology (530 ảnh, 3,124 QA), Quilt-1M (559 ảnh, 1,994 QA).
- Dữ liệu huấn luyện (Table 6-7, p. 16): Train (DR) gồm 7,000 cặp ảnh-văn bản Ophthalmology, 4,034 Radiology, 5,000 Pathology; dữ liệu tạo tập ưu tiên RAG-PT cho VQA gồm 3,247 (Ophthalmology), 4,836 (Radiology), 1,990 (Pathology).
- Tập kiểm định ngoài (External validation): hai tập con ảnh đáy mắt và kính hiển vi trích từ PubMedVision (Appendix A.6.7, p. 21).
- **Dữ liệu được xử lý ra sao:**
- Dùng GPT-4 hai vòng (sinh câu hỏi và tự kiểm tra theo prompt Table 9, p. 19) chuyển báo cáo y khoa thành các cặp QA đóng dạng yes/no, sau đó lọc thủ công để loại câu hỏi lỗi hoặc phụ thuộc nhiều ảnh/tiền sử bệnh nhân (Sec 5.1, p. 8; Appendix A.5, p. 19).
- Với PMC-OA, dùng GPT-4 lọc riêng tập con mô bệnh học (pathology) dựa trên chú thích ảnh (Appendix A.2, p. 17).
- Tạo ảnh nhiễu x*_v cho tập D_cm bằng 2 bước: dùng retriever chọn ảnh x'_v có độ tương đồng thấp nhất với ảnh gốc, sau đó cộng nhiễu khuếch tán x*_v = sqrt(ξ̄_s) x'_v + sqrt(1 - ξ̄_s) ε với ξ = Sigmoid(lt) × (0.5×10^-2 - 10^-5) + 10^-5 (Eq. 3, p. 5; Appendix A.1.2, p. 17).
- Phân tách dữ liệu RAG-PT thành 3 tập con (a/b/c) bằng cách đối chiếu câu trả lời của mô hình gốc với ảnh sạch/nhiễu và có/không có RAG (Algorithm 1, p. 5; Appendix A.1.1, p. 16).
- **Đóng góp thực tế:**
- Đề xuất hệ thống MMed-RAG đa miền cho Med-LVLM tích hợp định tuyến truy xuất nhận biết miền (DR), cắt ngưỡng ngữ cảnh thích ứng dựa trên tỷ số log độ tương đồng (RCS), và tinh chỉnh ưu tiên RAG-PT (Sec 1, p. 2; Sec 3, p. 2-6).
- Phân tích định lượng hai cơ chế lỗi mới khi dùng RAG trong y khoa: lệch căn chỉnh đa phương thức (Copy-Reference) và lệch căn chỉnh tổng thể (Over-Reliance) (Sec 3.3, p. 4; Sec 5.3, p. 9).
- Cung cấp chứng minh lý thuyết (Theorem 4.1 & 4.2, p. 6-7) cho thấy DPO trên D_cm và D_oa giúp tăng trọng số vào ảnh y khoa và ngữ cảnh hữu ích, đồng thời giảm ảnh hưởng của ngữ cảnh nhiễu.
- Công bố mã nguồn, dữ liệu và thực nghiệm đối chứng toàn diện trên 5 benchmark đa miền (radiology, ophthalmology, pathology) và 2 tác vụ (VQA, report generation) (Abstract, p. 1; Sec 5.2, p. 8).
- **Chi phí thực hiện (Inferred):**
- Phần cứng và thời gian huấn luyện được công bố trong phụ lục (Appendix A.1.2, p. 17): dùng 1 GPU A100 80G huấn luyện retriever trong 20 giờ (360 epochs, batch size 512) và 4 GPU NVIDIA RTX A6000 (PyTorch 2.1.2) mất khoảng 3 giờ để fine-tune CLIP và 4 giờ để fine-tune LoRA RAG-PT cho LLaVA-Med-1.5 7B.
- Chi phí API GPT-4 và độ trễ/FLOPs suy luận: Không công bố trong bài. (Inferred) Cần thêm chi phí tạo cặp preference bằng forward inference qua Med-LVLM trên tập train (1,990–4,836 mẫu mỗi miền), chi phí gọi API GPT-4 hai vòng khi tạo VQA, và độ trễ suy luận tăng thêm do chạy BiomedCLIP domain classifier, truy xuất vector và xử lý token ngữ cảnh adaptive-k.
- **Hạn chế của paper:**
- Khi gặp một miền/modality hình ảnh hoàn toàn mới chưa được huấn luyện trước, vẫn cần huấn luyện lại hoặc bổ sung retriever chuyên biệt cho miền đó, gây tốn chi phí mở rộng (Appendix A.6.9, p. 22).
- Đánh giá VQA chỉ giới hạn ở câu hỏi đóng yes/no sinh tự động từ báo cáo bằng GPT-4 (Sec 5.1, p. 8; Appendix A.5, p. 19), chưa kiểm chứng trên VQA mở (open-ended) hay trắc nghiệm suy luận lâm sàng phức tạp.
- Kém hiệu quả trong thiết lập few-shot trên LLaVA-Med (IU-Xray Acc giảm từ 89.54% zero-shot xuống 84.10% few-shot do backbone không pretrain trên dữ liệu xen kẽ nhiều ảnh; Appendix A.6.10, Table 19, p. 23).
- Điểm ROUGE-L trên MIMIC-CXR Report Generation (12.34%) thấp hơn RULE (15.96%) và MedDr (15.72%) (Table 2, p. 8); trên External Validation Ophthalmology, ROUGE-L (14.98%) cũng thấp hơn LLaVA-Med-1.5 (20.05%) (Table 16, p. 22).
- Bài báo không có mục Limitations riêng ở thân bài, chỉ thảo luận hạn chế về khả năng mở rộng retriever đa miền và few-shot trong phụ lục.
- **Lý do chưa tối ưu:**
- Không hoạt động ở chế độ training-free: để giải quyết xung đột giữa kiến thức nội tại và ngữ cảnh truy xuất, bắt buộc phải sinh tập dữ liệu ưu tiên và fine-tune LoRA DPO cho từng mô hình/miền (Sec 3.3, p. 4-6; Appendix A.1.2, p. 17).
- Thiếu cổng đánh giá độ bất định/entropy trên mô hình ngôn ngữ để quyết định khi nào nên bỏ qua truy xuất; mọi truy vấn đều luôn qua retriever rồi cắt bằng ngưỡng cố định γ trên tỷ số độ tương đồng (Sec 3.2, p. 4).
- Chưa có cơ chế lọc bằng chứng trực quan cục bộ (ROI/patch visual grounding); căn chỉnh thị giác chỉ được rèn gián tiếp ở mức toàn ảnh bằng ảnh nhiễu khuếch tán (Sec 3.3, p. 5).
- Ngưỡng γ trong RCS và các siêu tham số phải dò bằng grid search/cross-validation theo tập dữ liệu thay vì tự điều chỉnh động theo độ khó câu hỏi (Appendix A.1.2, p. 17).
- **Hội nghị kiểm duyệt:** ICLR 2025

## Bằng chứng trích dẫn nguyên văn


## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `True`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `True`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- Phù hợp cao với kiến trúc đa bộ dữ liệu của CKA-Med trên Qwen2.5-VL-3B: có thể dùng bộ phân loại miền nhẹ (fine-tuned BiomedCLIP) định tuyến ảnh sang kho tri thức chuyên biệt (kho báo cáo X-quang cho VinDr-CXR; kho kiến thức giải phẫu/lâm sàng đa cơ quan cho SLAKE và MedXpertQA-MM), kết hợp cắt ngưỡng thích ứng RCS (u_i = log(S_i/S_{i+1}) > γ) để lọc ngữ cảnh truy xuất nhiễu trước khi chèn vào prompt.
- RAG-PT (LoRA DPO với 3 nhóm cặp D_cm, D^1_oa, D^2_oa) rất khả thi về chi phí GPU trên mô hình nhỏ Qwen2.5-VL-3B (nhỏ hơn LLaVA-Med-1.5 7B trong bài): có thể sinh cặp ưu tiên từ tập train của SLAKE và VinDr-CXR (chuyển nhãn tổn thương/bounding box thành câu hỏi QA) để ép mô hình không chép mù văn bản truy xuất khi ảnh không khớp và giữ vững kiến thức đúng nội tại.
- Điểm cần bổ sung khi tích hợp vào CKA-Med: thay vì luôn truy xuất rồi mới lọc ngưỡng γ cố định và chỉ kiểm tra căn chỉnh ảnh toàn cục qua ảnh nhiễu khuếch tán, nên kết hợp RCS + RAG-PT của MMed-RAG với cổng bất định/entropy (uncertainty gate) của Qwen2.5-VL-3B để quyết định khi nào cần kích hoạt RAG, đồng thời bổ sung lọc bằng chứng vùng ảnh cục bộ (ROI/patch grounding) cho các tổn thương nhỏ trên VinDr-CXR và suy luận đa bước trên MedXpertQA-MM.
