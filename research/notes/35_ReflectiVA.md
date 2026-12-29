# [35] ReflectiVA — Augmenting Multimodal LLMs with Self-Reflective Tokens for Knowledge-based Visual Question Answering

- **Tác giả:** Federico Cocchi, Nicholas Moratelli, Marcella Cornia, Lorenzo Baraldi, Rita Cucchiara
- **Hội nghị / Tạp chí:** CVPR 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2411.16863 · https://arxiv.org/abs/2411.16863
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://aimagelab.github.io/ReflectiVA

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Mở rộng từ vựng của MLLM (`LLaVA-v1.5` với `LLaMA-3.1-8B`) bằng 4 reflective tokens (`<RET>`, `<NORET>`, `<REL>`, `<NOREL>`) cùng 2 token đánh dấu đoạn văn (`<paragraph>`, `</paragraph>`) thay thế vào 4 reserved special tokens cuối cùng của từ vựng (Sec. 3.1, p. 3; Sec. 4.1, p. 5; Sec. B.2, p. 14).
- Gồm 2 bước suy luận: (1) Dự đoán `<RET>` hoặc `<NORET>` để quyết định có cần truy xuất tri thức ngoài hay trả lời trực tiếp; (2) Nếu `<RET>`, dùng ảnh truy vấn làm anchor truy xuất thô (coarse-grained retrieval) top-$k$ tài liệu qua cosine similarity của embedding CLIP (`CLIP ViT-L/14@336` hoặc `EVA-CLIP-8B`), sau đó cho MLLM phân loại độ liên quan từng đoạn văn qua `<REL>`/`<NOREL>` và sinh câu trả lời từ tập các đoạn được gán nhãn `<REL>` (Sec. 3.1, p. 3–4).
- Huấn luyện theo quy trình 2 giai đoạn, 2 mô hình (two-stage two-model) với time-wise cross-entropy loss (cập nhật cả MLP và LLM, lr = $2 \times 10^{-5}$, global batch size = 128): Giai đoạn 1 huấn luyện *in-article reflective model* phân biệt đoạn positive và negative trong cùng bài viết; Giai đoạn 2 dùng mô hình giai đoạn 1 gán nhãn tạo bộ positive, hard negative (cùng bài) và soft negative (bài khác) kết hợp dữ liệu `LLaVA-Instruct` gán nhãn `<NORET>` để huấn luyện mô hình tổng thể (Sec. 3.2–3.3, p. 4–5; Sec. 4.1, p. 5).
- Hỗ trợ tùy chọn kết hợp bộ re-ranking rời của EchoSight hoặc built-in re-ranking trực tiếp bằng hiệu log-probability giữa `<REL>` và `<NOREL>` (Sec. 4.2, p. 7; Sec. C.2, p. 16).
- **Input:**
- Ảnh truy vấn $I$ và câu hỏi văn bản $q$ theo mẫu hội thoại `LLaMA-3.1` / `LLaVA-v1.5` (Sec. 3, p. 3; Sec. B.2, p. 13–14).
- Cơ sở tri thức ngoài (KB) gồm các tài liệu Wikipedia đa phương thức (metadata tiêu đề/tóm tắt, các đoạn văn bản và ảnh liên kết): 2M trang cho Encyclopedic-VQA và 100k trang cho InfoSeek (Sec. 3, p. 3; Sec. 4.1, p. 5; Table 7, p. 12).
- Khi kích hoạt `<RET>`: các đoạn văn bản ứng viên $s_i \in S_0$ bọc trong `<paragraph>...</paragraph>` từ top-$k$ tài liệu truy xuất (mặc định $k=5$, hoặc top-$k_p$ sau re-ranking) (Sec. 3.1, p. 4; Sec. 4.1, p. 6; Sec. B.2, p. 14).
- **Output:**
- Token quyết định truy xuất `<RET>` hoặc `<NORET>` (Sec. 3.1, p. 3–4).
- Nếu `<RET>`: nhãn liên quan $r_i \in \{\text{<REL>}, \text{<NOREL>}\}$ cho từng đoạn văn ứng viên, hoặc điểm re-ranking nội tại từ hiệu log-prob giữa `<REL>` và `<NOREL>` (Sec. 3.1, p. 4; Sec. C.2, p. 16).
- Câu trả lời ngắn cuối cùng $y$ (thuộc từ vựng gốc $V_0$) kết thúc bằng `<|eot_id|>` (Sec. 3.1, p. 3–4; Sec. B.2, p. 13–14).
- **Mô hình được sử dụng:**
- MLLM chính: `LLaVA-v1.5` với LLM `LLaMA-3.1-8B`, visual encoder `CLIP ViT-L/14@336`, và MLP connector (Sec. 4.1, p. 5).
- Bộ truy xuất thô: `CLIP ViT-L/14@336` và `EVA-CLIP-8B` (Sec. 4.1, p. 5; Table 1–2, p. 5–6).
- Mô hình tạo dữ liệu huấn luyện Giai đoạn 1: `GPT-4` (gán nhãn đoạn văn), 3 mô hình captioning (`LLaVA-v1.5`, `BLIP-2`, `InstructBLIP`), và `Contriever` (Sec. 3.2, p. 4; Sec. 4.1, p. 5).
- Mô hình đối chứng & đánh giá phụ: `Vicuna-7B`, `LLaMA-3-8B`, `GPT-4V`, `Flan-T5XL` (`BLIP-2`, `InstructBLIP`), `Wiki-LLaVA`, `EchoSight`, `RoRA-VLM`, `DPRV+T`, `Self-RAG`; `GPT-4` và `BLIP-2` (`blip2-flan-t5-xl`) dùng để đánh giá S3VQA và caption cho LLM text-only (Table 2, p. 6; Sec. B.1, p. 13; Sec. C.1, p. 15).
- **Kết quả đạt được:**
- Truy xuất thô tốt nhất (`EVA-CLIP-8B`, Table 1, p. 5): E-VQA Visual R@1/R@5/R@20 = 15.6 / 36.1 / 49.8; InfoSeek Textual (T+S) R@1/R@5/R@20 = 56.1 / 77.6 / 86.4.
- Không re-ranking ($k=5$, Table 2, p. 6): E-VQA (BEM) đạt 35.5 (Single-Hop) / 35.5 (All) với `EVA-CLIP-8B` Visual (vượt `EchoSight LLaMA-3.1-8B` 26.4 / 24.9 và `Wiki-LLaVA LLaMA-3.1-8B` 18.3 / 19.6); InfoSeek (VQA/Relaxed Acc) đạt 40.4 (Unseen-Q) / 39.8 (Unseen-E) / 40.1 (All) với `EVA-CLIP-8B` Textual (vượt `EchoSight` 30.0 / 30.7 / 30.4 và `Wiki-LLaVA` 28.6 / 25.7 / 27.1).
- Có re-ranking ngoài ($k=50, k_p=5$, Table 3, p. 6 & chú thích 12, p. 15): E-VQA Visual đạt 40.6 (Single-Hop) / 39.7 (All), vượt `EchoSight` cùng LLM/KB (36.3 / 34.2); Textual đạt 33.6 / 33.9. Built-in re-ranking ($k=50, k_p=2$, Table 12, p. 16) đạt 37.8 / 37.2.
- Oracle KB (Table 4, p. 7): E-VQA Single-Hop = 75.2; InfoSeek Un-Q/Un-E/All = 57.8 / 57.4 / 57.6 (vượt `Wiki-LLaVA` 46.8 và 50.9).
- Ablation (Table 5, p. 7): bỏ `<REL>`/`<NOREL>` tụt từ 35.5 → 23.6 (E-VQA) và 40.1 → 31.4 (InfoSeek); thay bằng Contriever đạt 29.3 / 29.9; chỉ In-Article model đạt 21.1 / 24.6; bỏ KB (`<NORET>`) đạt 21.3 / 16.4.
- Độ chính xác reflective tokens (Table 11, p. 15): `<RET>` đạt 88.4% (E-VQA) và 100.0% (InfoSeek); `<NORET>` đạt 100.0% (GQA); `<REL>` đạt 94.6%, `<NOREL>` đạt 95.9% (Soft) và 96.2% (Hard).
- Zero-shot KB-VQA (Table 9, p. 14): ViQuAE đạt 23.2 F1 / 38.1 EM (52.0% mẫu dùng KB); S3VQA đạt 29.3 GPT-4 score (16.8% mẫu dùng KB).
- Bảo toàn benchmark chuẩn (Table 6, p. 8): giữ sát `LLaVA-v1.5 (LLaMA-3.1-8B)` trên MMMU (38.9 vs 39.4), POPE (85.1 vs 85.1), MME-P (1564.5 vs 1531.5), MME-C (355.7 vs 353.3), GQA (62.1 vs 63.6), AI2D (60.6 vs 61.8).
- **Insights:**
- Việc tách biệt quyết định cần truy xuất (`<RET>`/`<NORET>`) và sàng lọc đoạn văn liên quan (`<REL>`/`<NOREL>`) giúp MLLM vừa khai thác tri thức ngoài chính xác, vừa bảo toàn hiệu năng trên các benchmark thị giác-ngôn ngữ chuẩn (Table 5–6, p. 7–8).
- Đánh giá độ liên quan ngay bên trong MLLM qua `<REL>`/`<NOREL>` vượt trội rõ rệt so với chọn top đoạn từ dense retriever `Contriever` (35.5 vs 29.3 trên E-VQA; 40.1 vs 29.9 trên InfoSeek) (Table 5, p. 7).
- Quy trình 2 giai đoạn kết hợp hard negative (cùng bài) và soft negative (bài khác) là bắt buộc: chỉ dùng in-article model hoặc huấn luyện 1 mô hình đơn lẻ với nhãn `LLaMA-3.1` đều làm giảm mạnh độ chính xác (Table 5, p. 7).
- Chèn bước huấn luyện reflective tokens sau giai đoạn 2 của `LLaVA-v1.5` (sau instruction tuning) cho độ chính xác dự đoán token cao hơn sau giai đoạn 1 (Table 11, p. 15).
- Chênh lệch log-probability giữa `<REL>` và `<NOREL>` hoạt động hiệu quả như một bộ built-in re-ranker mà không cần module re-ranking tách rời (tăng E-VQA từ 35.5 lên 37.8 ở $k=50, k_p=2$) (Table 12, p. 16).
- **Scope của bài toán:**
- Knowledge-based VQA quy mô Wikipedia đòi hỏi tri thức thực thể chi tiết và đuôi dài (Encyclopedic-VQA, InfoSeek) (Sec. 1–2, p. 1–2; Sec. 4.1, p. 5).
- Khái quát hóa zero-shot sang các tập KB-VQA khác (ViQuAE, S3VQA) và bảo toàn năng lực trên các benchmark MLLM/VQA tổng quát không cần tri thức ngoài (MMMU, MMBench, POPE, SEED-Bench, MME, GQA, TextVQA, ScienceQA, AI2D) (Table 6, p. 8; Sec. B.1, p. 13; Table 9, p. 14).
- **Data source:**
- Huấn luyện: Tập train Encyclopedic-VQA (gồm 1M mẫu từ 221k cặp gắn với 16.7k thực thể Wikipedia), tập train InfoSeek (934k mẫu, ~11k trang Wikipedia), và `LLaVA-Instruct` (665.3k mẫu) (Sec. 4.1, p. 5; Table 8, p. 13).
- Kiểm thử chính & KB: E-VQA test set (5.8k mẫu, trong đó 4.8k single-hop; KB gốc 2M trang Wikipedia từ WIT) và InfoSeek validation set (73k mẫu gồm Unseen-Q và Unseen-E; KB con 100k trang trích từ 6M thực thể) (Sec. 4.1, p. 5; Sec. A, p. 12).
- Kiểm thử mở rộng: ViQuAE test set (3,317 mẫu) và S3VQA validation set (750 mẫu) dùng KB 2M của E-VQA; tập con 11k mẫu (E-VQA, InfoSeek, GQA) và 500 mẫu E-VQA đánh giá độ chính xác reflective tokens; cùng 9 benchmark chuẩn MLLM/VQA (MMMU, MMBench-EN, POPE, SEED-Img, MME, GQA, TextVQA, ScienceQA, AI2D) (Table 6, p. 8; Sec. B.1, p. 13; Sec. C.1, p. 15).
- **Dữ liệu được xử lý ra sao:**
- Giai đoạn 1 (In-article data): Tạo mô tả cho ảnh truy vấn $I$ bằng 3 mô hình captioning (`LLaVA-v1.5`, `BLIP-2`, `InstructBLIP`), dùng `Contriever` lấy 2 đoạn văn có độ tương đồng cao nhất với câu hỏi $q$, rồi prompt `GPT-4` (kèm few-shot) đánh giá từng đoạn trong bài viết gốc để gán nhãn positive/negative, đảm bảo mỗi cặp $(I, q)$ có ít nhất 1 positive và 1 negative (thu được 43.6k mẫu E-VQA và 41.0k mẫu InfoSeek) (Sec. 3.2, p. 4; Sec. 4.1, p. 5; Table 8, p. 13).
- Giai đoạn 2 (Overall data): Dùng mô hình giai đoạn 1 chấm điểm các đoạn trong bài gốc — chọn đoạn có xác suất `<REL>` cao nhất làm positive, chọn ngẫu nhiên 1 đoạn `<NOREL>` cùng bài làm hard negative, và dùng ảnh $I$ truy xuất top-1 bài khác (loại trừ bài gốc) lấy ngẫu nhiên 1 đoạn làm soft negative; mở rộng thành 2.9M mẫu E-VQA và 2.5M mẫu InfoSeek, trộn cân bằng với 665.3k mẫu `LLaVA-Instruct` gán nhãn `<NORET>` (Sec. 3.3, p. 4–5; Table 8, p. 13).
- Chỉ mục KB: Mã hóa metadata (title hoặc title + summary) hoặc ảnh của từng tài liệu Wikipedia bằng `CLIP ViT-L/14@336` hoặc `EVA-CLIP-8B` để truy xuất bằng cosine similarity (Sec. 3.1, p. 4; Sec. 4.1, p. 5–6).
- **Đóng góp thực tế:**
- Đề xuất ReflectiVA, phương pháp đầu tiên đưa reflective tokens (`<RET>`, `<NORET>`, `<REL>`, `<NOREL>`) vào quy trình RAG đa phương thức cho MLLM để tự động quyết định nhu cầu truy xuất và đánh giá độ liên quan của đoạn văn được truy xuất (Sec. 2–3, p. 2–4).
- Thiết kế chiến lược huấn luyện 2 giai đoạn, 2 mô hình kết hợp gán nhãn tự động bằng GPT-4 và phối hợp positive, hard negative, soft negative cùng `LLaVA-Instruct`, giải quyết bài toán thiếu nhãn đoạn văn chuẩn ở quy mô lớn (Sec. 3.2–3.3, p. 4–5).
- Đạt hiệu năng state-of-the-art trên Encyclopedic-VQA (35.5 không re-ranking; 40.6 có re-ranking) và InfoSeek (40.1), chứng minh khả năng built-in re-ranking (37.8) và bảo toàn năng lực trên 9 benchmark MLLM/VQA chuẩn (Table 2–3, p. 6; Table 6, p. 8; Table 12, p. 16).
- Công bố công khai mã nguồn, trọng số mô hình đã huấn luyện và dữ liệu chú thích đoạn văn liên quan/không liên quan (Sec. 1, p. 1; Sec. B.1, p. 13).
- **Chi phí thực hiện (Inferred):**
- Không công bố trong bài (bài báo chỉ cảm ơn hạ tầng HPC CINECA theo chương trình ISCRA tại Acknowledgments, p. 9; không nêu loại GPU, số GPU hay thời gian huấn luyện/suy luận).
- (Inferred) Chi phí huấn luyện và chuẩn bị dữ liệu lớn: (1) cần gọi API `GPT-4` để gán nhãn 84.6k mẫu giai đoạn 1 (43.6k E-VQA + 41.0k InfoSeek) cùng 3 mô hình captioning; (2) cần suy luận in-article model để tạo 5.4M mẫu giai đoạn 2 (2.9M + 2.5M); (3) full fine-tuning đồng thời MLP và `LLaMA-3.1-8B` (batch size 128) trên ~6.07M mẫu giai đoạn 2 đòi hỏi cụm đa GPU VRAM lớn (như 8x A100/H100 80GB), kèm chi phí lập chỉ mục dense vector `EVA-CLIP-8B` cho 2M trang Wikipedia; khi suy luận tốn thêm $1 + |S_0|$ bước forward qua MLLM cho mỗi truy vấn kích hoạt `<RET>`.
- **Hạn chế của paper:**
- Phụ thuộc đáng kể vào recall của bước truy xuất thô: `EVA-CLIP-8B` Visual trên E-VQA chỉ đạt R@5 = 36.1% (Table 1, p. 5), tạo khoảng cách lớn giữa kết quả thực tế (35.5) và thiết lập Oracle KB (75.2) (Table 2 & 4, p. 6–7).
- Nhạy với phong cách diễn đạt và yêu cầu khớp chính xác của chỉ số đánh giá (ví dụ trên InfoSeek: `"Free"` thay vì `"No admission fee"` hoặc ước lượng số `"150"` thay vì `"120"` bị tính sai) (Sec. E, p. 16; Fig. 7, p. 18).
- Tỷ lệ kích hoạt `<RET>` chưa ổn định khi chuyển miền zero-shot (trên S3VQA chỉ gọi `<RET>` ở 16.8% mẫu dù là tập cần tri thức ngoài) (Table 9, p. 14).
- Cần pipeline tạo dữ liệu tổng hợp quy mô lớn có dùng `GPT-4` và phải chạy đánh giá tuần tự `<REL>`/`<NOREL>` cho từng đoạn ứng viên $s_i \in S_0$, làm tăng chi phí tính toán và độ trễ suy luận khi $k$ lớn (Sec. 3.1–3.2, p. 4).
- **Lý do chưa tối ưu:**
- Đánh đổi giữa recall truy xuất và nhiễu ngữ cảnh: khi tăng $k$ từ 1 lên 20 trên InfoSeek, độ chính xác giảm từ 40.8 xuống 30.9 do nhiều đoạn gây nhiễu hơn, nên tác giả chỉ chọn $k=5$ làm mức thỏa hiệp cho cả hai tập (Table 5, p. 7).
- Pipeline chỉ thực hiện một lượt truy xuất và ghép chuỗi các đoạn `<REL>`, chưa tối ưu truy xuất lặp đa bước (iterative multi-hop retrieval) cho câu hỏi 2-hop, và chưa áp dụng re-ranker rời trên InfoSeek do bộ re-ranker của EchoSight chỉ được train trên E-VQA với KB khác (Sec. 4.2, p. 7; chú thích 6, p. 7 & chú thích 11, p. 15).
- Bước truy xuất thô mới chỉ dùng embedding của ảnh $I$ làm query chứ chưa kết hợp thông tin câu hỏi $q$ khi tìm kiếm tài liệu ở tầng coarse-grained (Sec. 3.1, p. 4).
- **Hội nghị kiểm duyệt:** CVPR 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 2) In particular, the vocabulary of the model is extended to generate additional tokens with which the model can decide whether retrieval is needed or not (Fig. 1, top), and if a retrieved sample is relevant or not for the input query (Fig. 1, middle).
- (p. 3) Given a pre-trained MLLM, we augment its vocabulary V0 with a set of four additional tokens, i.e. {<RET>, <NORET>, <REL>, <NOREL>}, which will enable the model to distinguish whether retrieval is needed (<RET>, <NORET>) and whether a retrieved sample is relevant to the input query (<REL>, <NOREL>).
- (p. 4) Initially, we train an in-article reflective MLLM capable of distinguishing between relevant passages and negative passages from the same article. Subsequently, we employ predictions from that model to train the final MLLM with the ability to cope with negative passages taken from the same articles and from different articles.
- (p. 8) In contrast, omitting the proposed relevance tokens leads to a substantial accuracy drop (e.g. from 35.5 to 23.6 on Encyclopedic-VQA and from 40.1 to 31.4 on InfoSeek), underscoring the critical role of identifying relevant passages before answer generation.
- (p. 16) Notably, ReflectiVA with the built-in re-ranking strategy achieves 37.8 accuracy points on single-hop questions using k equal to 50 and kp equal to 2, outperforming the best result without re-ranking by 2.3 points.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `True`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `False`
- `structured_cot_vkr`: `False`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `False`

## Khả năng chuyển giao sang CKA-MedVQA
- **Cổng truy xuất thích ứng (`<RET>`/`<NORET>`) cho `Qwen2.5-VL-3B`**: Rất phù hợp để phân tách câu hỏi thuần thị giác (như vị trí giải phẫu/mô thức trên SLAKE hoặc nhận diện tổn thương trực tiếp trên VinDr-CXR → `<NORET>` để tránh nhiễu KB) với câu hỏi đòi hỏi tri thức bệnh học/lâm sàng chuyên sâu (MedXpertQA-MM và câu hỏi tri thức của SLAKE → `<RET>`).
- **Mở rộng token & LoRA/SFT nhẹ trên `Qwen2.5-VL-3B`**: Có thể bổ sung 4 reflective tokens (`<RET>`, `<NORET>`, `<REL>`, `<NOREL>`) và `<paragraph>`/`</paragraph>` vào từ vựng của `Qwen2.5-VL-3B`, huấn luyện bằng LoRA hoặc QLoRA thay cho full fine-tuning 8B để phù hợp tài nguyên nhỏ.
- **Thay thế bộ truy xuất thô cho miền y khoa**: Vì `CLIP`/`EVA-CLIP` kém trên ảnh X-quang, CT, MRI (VinDr-CXR, SLAKE), cần thay coarse retriever bằng encoder y sinh học (như BiomedCLIP/PubMedCLIP) hoặc truy xuất đa phương thức (ảnh + câu hỏi) trên KB y khoa (UMLS/PubMed/StatPearls).
- **Sàng lọc tri thức & built-in re-ranking**: Tận dụng trực tiếp hiệu $\log P(\text{<REL>}) - \log P(\text{<NOREL>})$ của `Qwen2.5-VL-3B` để lọc bỏ đoạn bệnh lý gây nhiễu (hard negatives cùng cơ quan/bệnh án) trên MedXpertQA-MM và SLAKE, giúp giảm ảo giác ngữ cảnh mà không cần triển khai thêm mô hình re-ranker rời.
