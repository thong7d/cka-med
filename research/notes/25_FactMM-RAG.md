# [25] FactMM-RAG — Fact-Aware Multimodal Retrieval Augmentation for Accurate Medical Radiology Report Generation

- **Tác giả:** Liwen Sun, James Zhao, Megan Han, Chenyan Xiong
- **Hội nghị / Tạp chí:** NAACL 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2407.15268 · https://aclanthology.org/2025.naacl-long.28/
- **Tầng:** Tier 1 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/cxcscmu/FactMM-RAG

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Giai đoạn 1 — Trích xuất đồ thị thực thể và khai phá cặp báo cáo thực chứng (Factual Report Pairs Mining): Dùng RadGraph trích xuất thực thể X-quang và quan hệ lâm sàng từ báo cáo tự do thành biểu diễn cấu trúc; tính độ tương đồng thực chứng F1RadGraph s(q_txt, d_txt) (Eq. 1, p. 4) và lọc bằng ngưỡng δ (Eq. 2, p. 4) kết hợp lọc theo triệu chứng để giảm âm tính giả, chọn top-2 cặp báo cáo tương đồng cao nhất cho mỗi truy vấn (p. 3-5).
- Giai đoạn 2 — Huấn luyện bộ truy xuất đa phương thức nhận biết sự thật (Fact-aware Multimodal Dense Retrieval): Dùng bộ mã hóa thống nhất MARVEL mã hóa ảnh truy vấn q = MARVEL(q_img) và cặp văn bản-ảnh ứng viên d = MARVEL(d_txt, d_img) (Eq. 3-4, p. 4), tối ưu hàm mất mát tương phản InfoNCE với τ = 0.01 trên các cặp dương tính thực chứng, báo cáo gốc, in-batch negatives và modality-balanced hard negatives (Eq. 6, p. 4; Appendix A.1, p. 12).
- Giai đoạn 3 — Sinh báo cáo tăng cường truy xuất (RAG Finetuning & Inference): Dùng bộ truy xuất đã huấn luyện tìm báo cáo láng giềng gần nhất d*_txt (loại bỏ báo cáo cùng bệnh nhân và báo cáo < 5 ký tự khi tạo dữ liệu huấn luyện), ghép vào prompt mẫu cùng ảnh X-quang q_img và tinh chỉnh LLaVA-1.5 bằng mất mát tự hồi quy chuẩn trong 1 epoch (Eq. 7, p. 4; Figure 5 & Appendix A.2, p. 12).
- **Input:**
- Ảnh X-quang lồng ngực góc chụp thẳng (frontal view) của bệnh nhân cần chẩn đoán q_img và câu lệnh hướng dẫn x_instr (p. 4, 5, 12).
- Trong giai đoạn RAG, đầu vào bổ sung là 1 báo cáo tham chiếu liên quan nhất d*_txt được truy xuất từ kho báo cáo huấn luyện theo định dạng prompt: 'Here is a report of a related patient: "<document>" Generate a radiology report from this image: <image>' (Figure 5, p. 12).
- **Output:**
- Báo cáo X-quang lồng ngực dạng văn bản (ghép Findings và Impression) phản ánh đầy đủ các phát hiện lâm sàng, thực thể giải phẫu và quan hệ y khoa nhất quán với ảnh đầu vào (p. 4-5, Table 3 p. 8).
- **Mô hình được sử dụng:**
- Bộ truy xuất (Retriever): MARVEL (dựa trên bộ mã hóa văn bản T5-ANCE và bộ mã hóa ảnh Vision Transformer - ViT), khởi tạo từ checkpoint ClueWeb, WebQA hoặc Med-MARVEL (p. 5, 6, 12).
- Mô hình nền tảng đa phương thức (Generator): LLaVA-1.5 (khởi tạo từ vicuna-7b-v1.5) làm mô hình chính, và thử nghiệm thêm LLaVA-1.6 trong ablation (Table 2, p. 7; Appendix A.2, p. 12).
- Công cụ trích xuất và đánh giá: RadGraph (trích xuất thực thể-quan hệ và tính F1RadGraph mức partial), CheXbert (gán 5 nhãn bệnh lý: Cardiomegaly, Edema, Consolidation, Atelectasis, Pleural Effusion) (p. 5, 12).
- Các mô hình đối chứng (Baselines): No Retriever (LLaVA fine-tuned không RAG), ORGan, CLIP, GLoRIA, MedCLIP, CXR-CLIP, BiomedCLIP, Med-MARVEL, và Oracle (p. 5-6).
- **Kết quả đạt được:**
- MIMIC-CXR (RAG, Table 1, p. 6): FactMM-RAG đạt F1CheXbert = 0.602, F1RadGraph = 0.257, ROUGE-L = 0.307, BERTScore = 0.561; vượt baseline RAG tốt nhất Med-MARVEL (0.537 / 0.237 / 0.306 / 0.549) lần lượt +6.5% tuyệt đối ở F1CheXbert và +2.0% ở F1RadGraph (p < 0.05), vượt No Retriever (0.496 / 0.234) +10.6% F1CheXbert và vượt ORGan (0.541 / 0.240).
- CheXpert Zero-shot (RAG, Table 1, p. 6): FactMM-RAG đạt F1CheXbert = 0.475, F1RadGraph = 0.185, ROUGE-L = 0.236, BERTScore = 0.475; vượt Med-MARVEL về F1CheXbert (0.475 vs 0.454, +2.1%) và ngang bằng F1RadGraph (0.185 vs 0.185), vượt No Retriever (0.371 / 0.173) +10.4% F1CheXbert và +1.2% F1RadGraph (p. 5 ghi nhận vượt retriever SOTA tới 2% và 1.2%).
- Đánh giá thuần truy xuất (Multimodal Retrieval, Table 2, p. 7): FactMM-RAG đạt 0.605 F1CheXbert / 0.249 F1RadGraph trên MIMIC-CXR (vs Med-MARVEL 0.550 / 0.212) và 0.491 / 0.174 trên CheXpert (vs Med-MARVEL 0.479 / 0.160).
- Biến thể backbone (Table 2, p. 7): ClueWeb-LLaVA1.5 đạt 0.602 / 0.257 (MIMIC-CXR) và 0.495 / 0.180 (CheXpert); WebQA-LLaVA1.5 đạt 0.572 / 0.262 (MIMIC-CXR); Med-MARVEL-LLaVA1.5 đạt 0.581 / 0.260 (MIMIC-CXR); ClueWeb-LLaVA1.6 đạt 0.601 / 0.252 (MIMIC-CXR). Oracle đạt 0.972 / 0.523 trên MIMIC-CXR và 0.951 / 0.384 trên CheXpert (Table 1, p. 6).
- **Insights:**
- Dùng các bộ truy xuất thông thường (CLIP, BiomedCLIP, Med-MARVEL) làm RAG chỉ cải thiện rất ít (thậm chí làm giảm điểm so với No Retriever ở GLoRIA) vì tài liệu truy xuất thiếu chính xác thực chứng, vô tình đưa thông tin sai lệch cho mô hình sinh (p. 5-6).
- Chỉ sử dụng ngưỡng F1RadGraph trên đồ thị thực thể-quan hệ cũng đủ tạo tín hiệu giám sát mạnh mẽ cho retriever, đạt hiệu năng tương đương khi kết hợp ngưỡng nhãn chẩn đoán F1CheXbert cao (Figure 2a vs 2d, p. 6-7).
- Đặt ngưỡng lọc cặp quá khắt khe làm giảm số lượng cặp huấn luyện hữu ích trên mỗi truy vấn và khiến hiệu năng bão hòa/suy giảm (Section 5.3, Figure 3, p. 7).
- Sự cải thiện năng lực truy xuất thực chứng (đo bằng MRR@100) tương quan đồng biến và lan truyền trực tiếp sang độ chính xác lâm sàng của báo cáo do mô hình nền tảng sinh ra (Figure 4, p. 7-8).
- Ngay cả khi khởi tạo MARVEL từ miền tổng quát (ClueWeb, WebQA), chiến lược huấn luyện theo thực chứng vẫn giúp mô hình thích nghi nhanh sang miền X-quang lồng ngực ngang hoặc nhỉnh hơn khởi tạo từ Med-MARVEL (Table 2, p. 6-7).
- **Scope của bài toán:**
- Bài toán: Sinh báo cáo X-quang lồng ngực (Radiology Report Generation) có độ chính xác thực chứng cao dựa trên truy xuất đa phương thức (Multimodal RAG) chỉ từ ảnh đầu vào.
- Đánh giá trong phân phối trên MIMIC-CXR và tổng quát hóa zero-shot ngoài phân phối trên CheXpert (p. 4-5).
- **Data source:**
- MIMIC-CXR (đã xử lý theo Delbrouck et al., 2023, nguồn Beth Israel Deaconess Medical Center): 125.417 cặp ảnh-báo cáo huấn luyện, 991 cặp kiểm định (validation), 1.624 cặp kiểm tra (test) (p. 4).
- CheXpert (nguồn Stanford Health Care / Stanford AIMI Shared Datasets): 1.000 cặp ảnh-báo cáo kiểm tra ẩn (từ MIMIC-CXR-RRS) dùng để đánh giá zero-shot ngoài phân phối (p. 4, 13).
- **Dữ liệu được xử lý ra sao:**
- Lựa chọn góc chụp thẳng (frontal view) khi một ca chụp có nhiều góc; ghép nối hai phần Findings và Impression thành báo cáo X-quang đầy đủ (p. 5).
- Dùng RadGraph phân tách và trích xuất danh sách bộ ba [(entity, entity label, relation)] cho từng báo cáo (p. 3-4).
- Xếp hạng lại các báo cáo truy xuất được theo độ tương đồng F1RadGraph và giữ top-2 cặp báo cáo thực chứng cho mỗi truy vấn để giảm chi phí huấn luyện và xử lý mất cân bằng số lượng cặp (p. 5).
- Khi tạo dữ liệu RAG để fine-tune LLaVA, lọc bỏ các kết quả truy xuất là chính báo cáo của bệnh nhân đó, các ca chụp khác của cùng bệnh nhân, hoặc báo cáo lỗi có độ dài dưới 5 ký tự (Appendix A.2, p. 12).
- **Đóng góp thực tế:**
- Đề xuất bộ truy xuất đa phương thức y tế nhận biết sự thật (FactMM-RAG) giúp tăng cường mô hình nền tảng đa phương thức khi sinh báo cáo X-quang phổi chính xác hơn (p. 2).
- Thiết kế quy trình khai phá cặp báo cáo định hướng thực chứng dựa trên đồ thị tri thức RadGraph (không cần phụ thuộc hoàn toàn vào nhãn chẩn đoán tường minh) để tạo tín hiệu giám sát chất lượng cao cho bộ mã hóa đa phương thức (p. 2, 7).
- Chứng minh thực nghiệm trên MIMIC-CXR và đánh giá zero-shot trên CheXpert rằng FactMM-RAG vượt qua các bộ truy xuất đa phương thức SOTA (CLIP, GLoRIA, MedCLIP, CXR-CLIP, BiomedCLIP, Med-MARVEL) và phương pháp không RAG (No Retriever, ORGan) cả về chỉ số ngôn ngữ lẫn độ chính xác lâm sàng, đồng thời chứng minh khả năng lan truyền tính nhận biết sự thật từ retriever sang generator qua tương quan MRR@100 (p. 2, 6-8).
- **Chi phí thực hiện (Inferred):**
- Chi phí huấn luyện công bố trong bài: Huấn luyện retriever (MARVEL, 15 epochs) trên 1x NVIDIA RTX A6000 mất 10 giờ (Appendix A.1, p. 12); tinh chỉnh LLaVA-1.5-7B (1 epoch) trên 8x NVIDIA RTX A6000 mất 4 giờ (Appendix A.2, p. 12).
- Chi phí tiền xử lý (chạy RadGraph/CheXbert trên 125.417 mẫu huấn luyện, lập chỉ mục vector) và chi phí suy luận (độ trễ truy xuất + sinh văn bản): Không công bố trong bài.
- (Inferred) Tổng chi phí tính toán mức trung bình-cao (~42 GPU-giờ A6000 cho 1 lần huấn luyện đầy đủ chưa tính tiền xử lý RadGraph và các lần tinh chỉnh siêu tham số); khi suy luận trên tập test chỉ cần thêm 1 bước mã hóa ảnh và tìm kiếm cosine top-1 trên chỉ mục 125k embedding trước khi chạy LLaVA-7B.
- **Hạn chế của paper:**
- Phạm vi chỉ giới hạn trong lĩnh vực X-quang lồng ngực (chest radiology), chưa kiểm chứng trên các phương thức ảnh y khoa khác như chụp não hay mô bệnh học (Section 7, p. 9).
- Thước đo đánh giá tự động F1CheXbert (chỉ xét 5 bệnh lý) và F1RadGraph chưa bao quát các tiêu chí lâm sàng khác như tính súc tích, rõ ràng hay bệnh lý đuôi dài (long-tail); bài báo chưa thực hiện đánh giá bởi bác sĩ chuyên khoa cho quy trình khai phá cặp và kết quả cuối cùng (Section 7, p. 9).
- Phụ thuộc vào bộ trích xuất RadGraph có sẵn cho báo cáo X-quang phổi và yêu cầu huấn luyện lại cả retriever lẫn generator (không phải phương pháp training-free) (p. 4, 12).
- **Lý do chưa tối ưu:**
- Không phải phương pháp training-free: Yêu cầu huấn luyện tương phản bộ truy xuất (15 epochs) trên 125k cặp và fine-tune toàn phần LLaVA-7B (8x A6000), không phù hợp trực tiếp cho kịch bản thích ứng chi phí thấp hoặc không huấn luyện lại mô hình 3B.
- Thiếu cơ chế suy luận kiểm chứng và ranh giới truy xuất: Luôn ép buộc đưa top-1 báo cáo truy xuất vào prompt mọi truy vấn (không có uncertainty gate, adaptive retrieval boundary hay xử lý xung đột tri thức), nên nếu bộ truy xuất lấy nhầm bệnh nhân ngoài miền sẽ làm mô hình sinh bị dẫn hướng sai.
- Quá chuyên biệt cho sinh báo cáo X-quang lồng ngực: Phụ thuộc hoàn toàn vào lược đồ thực thể-quan hệ của RadGraph và 5 nhãn CheXbert, chưa giải quyết bài toán hỏi đáp lâm sàng đa dạng (MedVQA mở hoặc trắc nghiệm đa chuyên khoa như SLAKE và MedXpertQA-MM).
- **Hội nghị kiểm duyệt:** NAACL 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) We first leverage RadGraph to mine factual report pairs, then integrate factual knowledge to train a universal multimodal retriever.
- (p. 4) Rather than solely relying on the diagnostic labels, we further capture the factually-oriented pathology semantics between different reports.
- (p. 6) This shows that reports retrieved by baseline retrievers are factually-inferior to those from our retriever, potentially passing misleading information that prevents the foundation model from generating factual reports.
- (p. 7) This signifies that employing our training strategy with curated factual query-report pairs still imposes useful supervision signals without relying on explicit diagnostic label guidance.
- (p. 9) In particular, our work only emphasizes chest radiology domains. It also worth exploring our retrieval-augmented factual report generation pipeline in broader medical domains, such as brain scan or histology datasets.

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
- VinDr-CXR (cùng miền X-quang phổi): Có tính chuyển giao trực tiếp cao nhất. Có thể dùng bộ truy xuất MARVEL đã huấn luyện theo RadGraph của FactMM-RAG (hoặc trích xuất lại trên kho MIMIC-CXR/VinDr-CXR) để truy xuất top-1/top-k báo cáo ca bệnh tương đồng làm ngữ cảnh cho Qwen2.5-VL-3B. Tuy nhiên, thay vì fine-tune toàn bộ như LLaVA-1.5, cần kết hợp với cơ chế kiểm soát xung đột tri thức hoặc ngưỡng bất định (uncertainty gate) để Qwen2.5-VL-3B không bị báo cáo tham chiếu sai dẫn hướng khi ảnh VinDr-CXR có phân bố nhãn bệnh lý khác MIMIC-CXR.
- SLAKE (MedVQA đa cơ quan có đồ thị tri thức): Không thể dùng trực tiếp RadGraph (vốn chỉ cho X-quang phổi), nhưng ý tưởng cốt lõi "khai phá cặp tương đồng theo đồ thị thực thể-quan hệ" có thể áp dụng trên tập bộ ba KG sẵn có của SLAKE hoặc thực thể UMLS để huấn luyện/rerank bộ truy xuất exemplar VQA đa phương thức cho Qwen2.5-VL-3B.
- MedXpertQA-MM (suy luận lâm sàng đa phương thức phức tạp): Việc luôn chèn cố định top-1 báo cáo như FactMM-RAG dễ gây nhiễu hoặc xung đột tri thức trên câu hỏi trắc nghiệm đa chuyên khoa. Nếu tích hợp vào pipeline CKA-MedVQA trên Qwen2.5-VL-3B, nên giữ nguyên lý "fact-aware multimodal retrieval" làm nguồn bằng chứng ngoài có chọn lọc, kết hợp thêm adaptive retrieval boundary (chỉ truy xuất khi entropy/uncertainty cao) và visual evidence verification để kiểm chứng báo cáo truy xuất với bằng chứng trực quan trên ảnh.
