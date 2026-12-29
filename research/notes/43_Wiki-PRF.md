# [43] Wiki-PRF — Knowledge-based Visual Question Answer with Multimodal Processing, Retrieval and Filtering

- **Tác giả:** Yuyang Hong, Jiaqi Gu, Qi Yang, Lubin Fan, Yue Wu, Ying Wang, Kun Ding, Shiming Xiang, Jieping Ye
- **Hội nghị / Tạp chí:** NeurIPS 2025 (2025)
- **DOI / URL:** 10.48550/arXiv.2510.14605 · https://arxiv.org/abs/2510.14605
- **Tầng:** Tier 2 · **Trạng thái đọc:** `full` · **Training-free:** `False`
- **Mã nguồn:** https://github.com/cqu-student/Wiki-PRF

## 16 trường chuẩn hóa (`Thesis-notes` Table 1)
- **Cách tiếp cận vấn đề:**
- Đề xuất khung RAG đa phương thức 3 giai đoạn **Wiki-PRF** (*Processing – Retrieval – Filtering*) cho bài toán Knowledge-based VQA (p. 1, p. 3–4).
- **Processing Stage**: `VLM-PRF` phân tích ảnh `I` và câu hỏi `Q` trong thẻ `<think>`, lập kế hoạch gọi tuần tự 1 hoặc nhiều công cụ trong `<tool>` (*Captioning*, *Grounding* trích bbox JSON để cắt ảnh `Igrounding = Crop(I, bbox)`, *Flipping* lật trái-phải) thông qua mô hình nền `VLM-base` để tạo truy vấn tinh chỉnh (p. 4–5, Sec. 3.2; p. 22, Sec. B.1).
- **Retrieval Stage**: Dùng **EVA-CLIP 8B** + **Faiss-GPU** (cosine similarity) truy xuất Top-1 bài viết từ ảnh gốc (`D`) và Top-5 bài viết từ truy vấn công cụ; tách bài viết thành từng section (bỏ tiêu đề) và chọn Top-3 section mỗi bài (`Ssearch`), trong đó Captioning so khớp bằng `Cquery` còn Grounding so khớp bằng câu hỏi `Q` (p. 5–7, Sec. 3.3 & 4.1; p. 10, Sec. 4.3).
- **Filtering Stage**: `VLM-PRF` kết hợp `D` và `Ssearch`, suy luận trong `<think>` để lọc bỏ thông tin nhiễu và cô đọng thành tri thức hướng tác vụ `F` trong `<answer>`, rồi VLM sinh câu trả lời `A = VLM(F, Q)` (p. 6, Sec. 3.4).
- **Huấn luyện RL (GRPO)**: Tinh chỉnh `VLM-PRF` bằng GRPO (bỏ ràng buộc KL divergence) kết hợp LoRA (`r=64`, `alpha=128`, `dropout=0.05`) trên 4K mẫu với phần thưởng kết hợp độ chính xác câu trả lời (EM) và tuân thủ định dạng thẻ công cụ/lọc (`α=1, β=0.3, γ=0.7` ở Sec. 3.5, p. 7; hoặc tỉ lệ 1:1 `α=2.0, β=1.0, γ=1.0` ở Sec. C.3, p. 23).
- **Input:**
- Ảnh tham chiếu `I` và câu hỏi dựa trên tri thức `Q` (p. 3, Sec. 3.1).
- Cơ sở tri thức đa phương thức ngoài `KB = {(a_i, I_i)}` gồm các bài viết Wikipedia và ảnh đi kèm (100K mục cho InfoSeek; Wikipedia + ảnh cho E-VQA) (p. 3, Sec. 3.1; p. 7, Sec. 4.1).
- **Output:**
- Trung gian Processing: suy luận `<think>` và lệnh gọi công cụ `<tool>` tạo caption truy vấn `Cquery`, ảnh crop `Igrounding`, ảnh lật `Iflip` (p. 4–5, Sec. 3.2; p. 22, Sec. B.1).
- Trung gian Filtering: suy luận `<think>` và tri thức cô đọng hướng tác vụ `F` trong `<answer>` (p. 6, Sec. 3.4).
- Đầu ra cuối: câu trả lời ngắn `A` cho câu hỏi KB-VQA (p. 6, Sec. 3.4; p. 22, Sec. B.3).
- **Mô hình được sử dụng:**
- **VLM được huấn luyện thành `VLM-PRF`**: `Qwen2.5-VL-3B`, `Qwen2.5-VL-7B` (chính), và mở rộng thử nghiệm trên `LLaMA-3.1-8B`, `InternVL3-8B` (p. 7, Sec. 4.1; Table 1, p. 8).
- **Mô hình thực thi công cụ (`VLM-base`)**: `Qwen2.5-VL-7B` (đóng băng, không huấn luyện thêm tham số) (p. 4, Sec. 3.2).
- **Retriever**: `EVA-CLIP 8B` đóng băng + `Faiss-GPU` (p. 5, Sec. 3.3; p. 7, Sec. 4.1).
- **Baselines**: `BLIP-2` (`Flan-T5XL`), `InstructBLIP`, `LLaVA-v1.5` (`Vicuna-7B`), `GPT-4V`, `Qwen2.5-VL-3B/7B (Base)`, `DPRV+T`, `RORA-VLM`, `EchoSight`, `Wiki-LLaVA`, `ReflectiVA`, `MMKB-RAG`, `KU-RAG`, `VLM-PRF (w/o RL)`, `Wiki-PRF (SFT)` (Table 1, p. 8; Table 4–6, p. 9).
- **Kết quả đạt được:**
- **InfoSeek (Table 1, p. 8)**: `VLM-PRF-7B` (`Qwen2.5-VL-7B`) đạt **42.8** All (43.3 Unseen-Q, 42.7 Unseen-E), vượt `ReflectiVA` (40.1), `MMKB-RAG` (36.4), `Qwen2.5-VL-7B (Base)` (23.7) và `w/o RL` (39.5). `VLM-PRF-3B` đạt **39.0** All (39.7 Unseen-Q, 38.8 Unseen-E), vượt `Base` (21.4) và `w/o RL` (34.0).
- **E-VQA (Table 1, p. 8)**: `VLM-PRF-7B` (`Qwen2.5-VL-7B`) đạt **36.0** All (37.1 Single-Hop), vượt `ReflectiVA` (29.2) và `MMKB-RAG` (35.9); với `InternVL3-8B` đạt **39.2** All (40.1 Single-Hop). `VLM-PRF-3B` đạt **32.4** All (31.1 Single-Hop), vượt `Base` (17.9) và `w/o RL` (25.6).
- **OK-VQA (Table 4, p. 9)**: `Wiki-PRF-7B` đạt **77.8** (vs. `Qwen2.5-VL-7B` 72.4, `KU-RAG` 73.1); `Wiki-PRF-3B` đạt **68.6** (vs. `Qwen2.5-VL-3B` 62.1).
- **Retrieval Recall trên InfoSeek (Table 2, p. 8)**: **45.56%** (chỉ ảnh) → **48.32%** (3B+tools) / **53.44%** (7B+tools) → **50.16%** (3B+RL) / **54.89%** (7B+RL).
- **Oracle Filtering (Table 5, p. 9)**: `Wiki-PRF-3B` đạt **64.4%**, `Wiki-PRF-7B` đạt **65.8%**, vượt `ReflectiVA` (57.6%) và `Wiki-LLaVA` (51.5%).
- **RL vs. SFT trên 2K mẫu InfoSeek (Table 6, p. 9)**: `Wiki-PRF-7B (RL)` đạt **46.3%** vs. `SFT` **41.8%** vs. `Base` **40.2%**.
- **Ablation trên 10K mẫu InfoSeek (Table 8, p. 10)**: Processing (+2.02% từ 34.22 → 36.24, +Multi-Tools 36.76) và Filtering (+2.72% → **39.48%**); riêng Grounding 37.22%, Captioning 38.18%.
- **Khả năng chịu tải KB (Table 7, p. 9)**: trên InfoSeek (10k → 50k → 100k), `Wiki-PRF-7B` giảm từ 60.3 → 51.2 → 42.8 (so với `Vanilla-MRAG` 56.3 → 39.6 → 23.7).
- **Insights:**
- Truy xuất bằng toàn ảnh dễ bị vật thể lớn hoặc nền chi phối (vd: tháp chuông át bức tượng nhỏ); tiền xử lý bằng công cụ (*Grounding*, *Captioning*, *Flipping*) cô lập đúng đối tượng, nâng Retrieval Recall từ 45.56% lên 54.89% (p. 2, p. 8, Table 2).
- Reranking cấp đoạn văn không đủ loại bỏ nhiễu; bộ lọc sinh học tăng cường bằng RL học cách rút ngắn dần độ dài token tri thức `F` theo bước huấn luyện (Figure 5, p. 22) và đạt 65.8% trong thiết lập Oracle (Table 5, p. 9).
- GRPO không cần dữ liệu bước suy luận trung gian và chỉ cần 4K mẫu nhưng khái quát hóa tốt hơn SFT (+4.5 điểm trên 2K mẫu InfoSeek, Table 6, p. 9), đồng thời tăng số tổ hợp gọi công cụ (34 → 53 ở 3B, Table 3, p. 8).
- **Scope của bài toán:**
- Bài toán Knowledge-based VQA (KB-VQA) miền mở dựa trên Wikipedia, tập trung câu hỏi thực thể tinh tế (động vật, thực vật, địa danh/kiến trúc) và tri thức tổng quát (p. 3, p. 7, Sec. 4.1; p. 25–26).
- Kiểm thử trên 3 bộ benchmark tiếng Anh: **InfoSeek**, **E-VQA** và **OK-VQA** (p. 7–9).
- **Data source:**
- **InfoSeek**: 1.3M cặp VQA gắn với 11K ảnh từ OVEN (train 934K, val 73K chia theo Unseen Entity và Unseen Question); cơ sở tri thức gồm 100K mục Wikipedia theo thiết lập của EchoSight (p. 7, Sec. 4.1).
- **E-VQA (Encyclopedic VQA)**: >221K cặp Q-A duy nhất gắn tối đa 5 ảnh từ iNaturalist và Google Landmarks Dataset v2, gồm câu hỏi Single-hop và Two-hop (train 1M, val 13.6K, test 5.8K; đánh giá trên 5.8K test) (p. 7, Sec. 4.1).
- **OK-VQA**: 14K câu hỏi đa lĩnh vực tri thức (p. 7, Sec. 4.1; Table 4, p. 9).
- **Dữ liệu được xử lý ra sao:**
- Chia bài viết Wikipedia truy xuất được (`A`) thành từng phần/section `S`, loại bỏ tiêu đề trước khi tính cosine similarity với `Query` (Captioning) hoặc câu hỏi `Q` (Grounding) (p. 5–6, Sec. 3.3).
- Mặc định giữ Top-1 bài viết từ truy xuất ảnh trực tiếp (lấy toàn bộ section làm `D`) và Top-5 bài viết từ truy xuất công cụ (giữ Top-3 section liên quan nhất mỗi bài làm `Ssearch`) (p. 7, Sec. 4.1; p. 10, Sec. 4.3).
- Với Grounding, trích tọa độ bbox định dạng JSON để cắt ảnh gốc (`Igrounding`); với Flipping, lật ảnh trái-phải (`Iflip`) (p. 4–5, Sec. 3.2; p. 22, Sec. B.1).
- Lấy mẫu tập con nhỏ **4K mẫu** làm mặc định cho huấn luyện RL (khảo sát 2K, 4K, 6K, 8K ở Table 9, p. 10) thay vì dùng toàn bộ 934K/1M mẫu huấn luyện.
- **Đóng góp thực tế:**
- Đề xuất khung **Wiki-PRF** (*Processing – Retrieval – Filtering*) kết hợp công cụ thị giác tiền truy xuất và bộ lọc tri thức hậu truy xuất cho KB-VQA (p. 2, Sec. 1).
- Giới thiệu `VLM-PRF` — theo tác giả là công trình đầu tiên áp dụng học tăng cường (GRPO) cho RAG đa phương thức trên VLM, giúp tự học chiến lược gọi công cụ và lọc tri thức chỉ với ít dữ liệu huấn luyện (4K mẫu) mà không cần nhãn suy luận trung gian (p. 2–3, Sec. 1; p. 10).
- Đạt SOTA mới trên **E-VQA** (36.0 với Qwen2.5-VL-7B; 39.2 với InternVL3-8B), **InfoSeek** (42.8) và **OK-VQA** (77.8), đồng thời giảm suy giảm hiệu năng khi quy mô KB tăng lên 100K mục (p. 8–9, Table 1, 4, 7).
- **Chi phí thực hiện (Inferred):**
- **Huấn luyện công bố trong bài**: Tổng thời gian huấn luyện khoảng **15 giờ trên 8 GPU A800** (GRPO, 2 epochs, 8 generations, nhiệt độ 0.7, lr 1e-5, LoRA `r=64`, mặc định 4K mẫu) (p. 7, Sec. 4.1; p. 10). Dung lượng VRAM GPU A800 (40GB hay 80GB) không công bố trong bài.
- **Suy luận công bố trong bài (Table 11, p. 10 & Table 12, p. 23)**: Trung bình trên 1,000 mẫu InfoSeek, `VLM-PRF-3B` mất **6.23s/mẫu** (Processing & Retrieval: 2.2s, Filtering: 3.4s, Answering: 0.59s); `VLM-PRF-7B` mất **8.77s/mẫu** (3.3s + 4.6s + 0.74s). Riêng thời gian gọi công cụ ở 3B (K=5) là 1.07s (Captioning) và 1.69s (Grounding).
- *(Inferred)* Chi phí triển khai thực tế cao hơn RAG một bước do phải chạy tuần tự 3 giai đoạn cùng `VLM-base` (Qwen2.5-VL-7B), `EVA-CLIP 8B` và chỉ mục `Faiss-GPU`, ước tính cần ít nhất ~2–3 GPU 24–80GB hoặc tải xoay vòng nếu chạy đơn GPU.
- **Hạn chế của paper:**
- Bộ công cụ tiền xử lý mới giới hạn ở 3 công cụ (*Captioning*, *Grounding*, *Flipping*) (p. 10, Sec. 5).
- Độ trễ suy luận lớn: trung bình **6.23s/mẫu** (3B) và **8.77s/mẫu** (7B), chủ yếu ở khâu gọi công cụ & lọc văn bản dài (p. 10, Sec. 4.3, Table 11).
- Hiệu năng vẫn suy giảm khi KB tăng từ 10K lên 100K mục (từ 60.3 xuống 42.8 ở 7B) do nhiễu truy xuất gia tăng (p. 9, Sec. 4.3, Table 7).
- Không hoàn toàn training-free (cần RL 15 giờ trên 8×A800) và vẫn phụ thuộc mô hình nền `VLM-base` (`Qwen2.5-VL-7B`) để chạy công cụ ngay cả với bản 3B (p. 4, Sec. 3.2; p. 7, Sec. 4.1).
- **Lý do chưa tối ưu:**
- Không phù hợp làm cơ chế thuần *training-free* trong CKA-Med vì hiệu năng tối ưu của `VLM-PRF` phụ thuộc vào huấn luyện RL (GRPO + LoRA, tốn 15 giờ trên 8×A800) và yêu cầu thêm `VLM-base` 7B cùng `EVA-CLIP 8B` khi suy luận, làm độ trễ lên tới 6.23s–8.77s/mẫu (p. 4, p. 7, p. 10, Table 11).
- Thiết kế công cụ tiền xử lý (*Flipping* lật trái-phải) và bộ truy xuất `EVA-CLIP 8B` trên Wikipedia không tương thích trực tiếp với ảnh y khoa giải phẫu có tính định hướng trái-phải như VinDr-CXR và thiếu biểu diễn chuyên ngành y sinh.
- **Hội nghị kiểm duyệt:** NeurIPS 2025

## Bằng chứng trích dẫn nguyên văn
- (p. 1) To overcome these challenges, we propose a novel three-stage method, termed Wiki-PRF, including Processing, Retrieval and Filtering stages.
- (p. 4) After VLM-PRF plans the sequence of tool calls, the tasks are executed by VLM-base, a foundational model (Qwen2.5-VL-7B).
- (p. 7) The total training process takes approximately 15 hours using 8 A800 GPUs.
- (p. 8) The Top-1 retrieval performance using direct image retrieval is 45.56%. Combined with Top-5 article retrievals from our tools, this rate increases to 48.32% and 53.44%. Further improvement with reinforcement learning supervision raises it to 50.16% and 54.89%.
- (p. 10) While limited to three retrieval tools in this study, future work may explore expanded tool integration to further advance capabilities.

## Thẻ cơ chế (`Ma trận cơ chế`)
- `adaptive_retrieval_boundary`: `False`
- `attention_head_intervention`: `False`
- `contrastive_decoding`: `False`
- `hallucination_detector_critic`: `False`
- `preference_dpo_rl`: `True`
- `structured_cot_vkr`: `True`
- `tests_knowledge_conflict`: `False`
- `uncertainty_entropy_gate`: `False`
- `visual_evidence_filter`: `True`

## Khả năng chuyển giao sang CKA-MedVQA
- **Tương thích trực tiếp kiến trúc Qwen2.5-VL-3B**: Bài báo đã chứng minh nhánh `Wiki-PRF-3B` dùng `Qwen2.5-VL-3B` hoạt động hiệu quả (39.0 trên InfoSeek, 32.4 trên E-VQA, Table 1, p. 8). Trong CKA-Med, có thể dùng trực tiếp quy trình 3 bước *Processing → Retrieval → Filtering* ở chế độ zero-shot (`w/o RL` cũng đã đạt 34.0 InfoSeek / 25.6 E-VQA ở 3B) hoặc tinh chỉnh nhẹ GRPO + LoRA trên ~4K mẫu y khoa, để chính `Qwen2.5-VL-3B` đảm nhận cả vai trò gọi công cụ lẫn thực thi nhằm tránh phụ thuộc thêm mô hình 7B.
- **SLAKE (VQA giải phẫu & bệnh lý song ngữ/tri thức ngoài)**: Giữ nguyên *Grounding* (cắt vùng cơ quan/tổn thương đích) + *Captioning* + *Filtering Stage* để lọc tri thức y khoa liên quan câu hỏi từ KB y sinh (thay `EVA-CLIP 8B` + Wikipedia bằng BiomedCLIP + đồ thị tri thức/văn bản y khoa SLAKE), giúp giảm nhiễu mô tả nền CT/MRI/X-ray.
- **VinDr-CXR (X-quang ngực, phát hiện tổn thương khu trú)**: Công cụ *Grounding* (crop vùng nốt phổi, đông đặc, tràn dịch) phù hợp để khắc phục hiện tượng toàn ảnh lồng ngực lấn át tổn thương nhỏ. Tuy nhiên **phải loại bỏ công cụ Flipping** (lật trái-phải) vì giải phẫu tim/phổi bất đối xứng trái-phải và lật ảnh sẽ làm sai vị trí giải phẫu/bệnh lý.
- **MedXpertQA-MM (suy luận lâm sàng đa bước, trắc nghiệm đa chuyên khoa)**: Giai đoạn *Filtering* (nén đoạn truy xuất dài thành tri thức cô đọng `F` trong `<answer>`) kết hợp suy luận `<think>` rất phù hợp để tổng hợp các đoạn hướng dẫn lâm sàng/tài liệu tham khảo dài trước khi suy luận chọn đáp án, hạn chế nhiễu ngữ cảnh và suy giảm khi KB y khoa mở rộng.
