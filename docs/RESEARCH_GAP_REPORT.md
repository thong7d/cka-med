# Báo cáo Kiểm tra Tính mới & Research Gap — `CKA-MedVQA` (Pha 1–6, Đã đóng chốt Locked TEST)

- **Nhánh git:** `research/gap-discovery` (`52/52` unit tests đạt)
- **Trạng thái hiện tại:** **HOÀN TẤT TOÀN BỘ PHA 0–6** — Đã hoàn tất sàng lọc DEV (Pha 4), tổ hợp 3 vòng DEV (Pha 5), **Locked TEST 3B đầy đủ trên cả 3 tập (`N = 9.126` mẫu / `2.945` ảnh y khoa duy nhất)**, **kiểm chứng chéo backbone `Qwen2.5-VL-7B-Instruct` (`4-bit NF4`, `N = 1.080` mẫu / `263` ảnh)**, và kiểm tra tính mới 3 lớp (Pha 6). **Đạt trọn vẹn 4/4 điều kiện dừng Research Gap.**
- **Bản ghi đầy đủ:**
  - Google Sheet `Thesis-notes` (`Table 1` 46 cột, `Ma trận cơ chế` 29 bài, `Nhật ký thử nghiệm phương pháp` 26 lượt DEV + Locked TEST, `Research gap`).
  - Kết quả chuẩn JSON lưu trữ trong repo: [results/research_gap/phase5_locked_test_v3/](file:///d:/000MINHTHONG/Graduation%20Thesis/experiments/CKA-Med/results/research_gap/phase5_locked_test_v3/consolidated_mcnemar_audit.json) và [results/research_gap/phase5_locked_test_7b_v3/](file:///d:/000MINHTHONG/Graduation%20Thesis/experiments/CKA-Med/results/research_gap/phase5_locked_test_7b_v3/combo_r3_v3_7b_slake_test/summary.json).

---

## 1. Tổng hợp Thực nghiệm Pha 4 & Pha 5 trên DEV (Khóa lựa chọn hoàn toàn trên DEV)

### 1.1. Kết quả sàng lọc 10 phương pháp đơn lẻ (Pha 4, `Qwen2.5-VL-3B-Instruct`, `T4 fp16`)

| Phương pháp | Paper gốc | Tập DEV | `Acc_0(V)` | `Acc_near(V)` | `CFR_near` | `FN_near` (`FN_0`) | `Acc_help(J)` | `KUG(J)` | Độ trễ (ms) | Quyết định DEV |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **`mmed_rcs`** | `#24 MMed-RAG` (ICLR 2025) | SLAKE dev (`315`) | 78,57% | **81,43%** | **0,00%** | **5** (`6`) | **82,86%** | **+14,29 pp** (`5/0`) | 525,5 | **Chọn (V + Open J)** |
| **`negation_biomedclip`** | `#30 Rethinking-MedRAG` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 78,57% | **0,00%** | 6 (`6`) | 74,29% | +5,71 pp (`4/2`) | 520,5 | **Chọn (Axis V)** |
| `vase_lite` | `#27 VASE` (MICCAI 2025) | SLAKE dev (`315`) | 78,57% | 77,14% | 1,82% | 6 (`6`) | 74,29% | +5,71 pp | 927,4 | Dự phòng (chậm 1,8×) |
| `coev_verify` | `#31 CoEV` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 75,71% | 7,27% | 4 (`6`) | 74,29% | +5,71 pp | 748,5 | Loại (CFR cao) |
| `cebag_gate` | `#17 CEBaG` (MICCAI 2026) | SLAKE dev (`315`) | 78,57% | 71,43% | 16,36% | 4 (`6`) | 74,29% | +5,71 pp | 710,7 | Chỉ dùng làm cổng tầng 1 |
| `clearsight_vaf` | `#37 ClearSight` (CVPR 2025) | SLAKE dev (`210*`) | 80,00% | 71,43% | 16,07% | 4 (`5`) | N/A | N/A | 808,9 | Loại (CFR cao + crash J) |
| `vhd_vhr` | `#38 VHD` (ACL 2025) | SLAKE dev (`315`) | 80,00% | 70,00% | 19,64% | 4 (`6`) | 71,43% | +14,29* | 1111,8 | Loại (sập Knear + phá J:K0) |
| **`cad_j_amp`** (`+MedRAG`) | `#19 CAD` (NAACL 2024) | MedXpertQA dev (`597`) | — | — | — | — | **21,61%** | **+1,01 pp** (`26/24`) | 1359,8 | **Chọn (MCQ J — duy nhất >0)** |
| `wiki_prf_compress` (`+MedRAG`) | `#43 Wiki-PRF` (NeurIPS 2025) | MedXpertQA dev (`597`) | — | — | — | — | 19,60% | −1,01 pp (`18/20`) | 3724,1 | Loại (nén 3B làm mất dữ kiện) |
| `cebag_gate` (`+MedRAG`) | `#17 CEBaG` (MICCAI 2026) | MedXpertQA dev (`597`) | — | — | — | — | 19,10% | −1,51 pp (`16/19`) | 1488,7 | Loại (gate đơn lẻ không tăng KUG) |
| `pmsr_iter_rag` (`+MedRAG`) | `#44 PMSR` (ACL 2026) | MedXpertQA dev (`597`) | — | — | — | — | 15,08% | −5,53 pp (`12/23`) | 3613,7 | Loại (truy hồi lặp 3B gây ảo giác) |

### 1.2. Tiến hóa 3 vòng tổ hợp Pha 5 trên DEV & Chẩn đoán kỹ thuật

| Vòng tổ hợp | Tập DEV | Kết quả chính | Chẩn đoán & Quyết định |
|---|---|---|---|
| **R1** (`combo_r1_v_neg_rcs_kcd`) | VinDr-CXR dev (`900`) | `Acc_0=50,00%`, `Acc_near=49,67%`, **`CFR_irrel=0,00%`**, **`CFR_near=0,67%` (1/150)**, **`FN_near=97` (`FN_0=97`)**, `490,9 ms` | **Đạt xuất sắc Trục V** (so với `B-R` dev `CFR_near=27,52%`, `0` tăng FN). |
| **R2** (`combo_r2_j_cebag_prf_cad`) | MedXpertQA dev (`597`) | `Acc_help(J)=19,60%`, `KUG=−1,01 pp` (`21/23`), `4.167,5 ms` | Loại `Wiki-PRF` do nén bằng 3B làm mất chi tiết chẩn đoán phân biệt. |
| **R3v1** (`combo_r3_unified_dual_axis`) | SLAKE dev (`315`) | `CFR_near=0,00%`, nhưng phát hiện bug nạp MedRAG vào `J:K0` trống (`Acc_0(J)` tụt xuống `57,1%`) | Sửa triệt để bằng Clean-`K0` Guard + regression unit test bắt buộc. |
| **R3v2** (`combo_r3_v2_cebag_neg_rcs_cad`) | SLAKE dev (`315`) | `Acc_0=Acc_irrel=Acc_near=78,57%`, **`CFR_irrel=0,00%`**, **`CFR_near=0,00%`**, `FN_near=6` (`FN_0=6`), **`Acc_help(J)=82,86%`, `KUG=+14,29 pp` (`5/0`)**, `555,0 ms` | **Thắng trọn vẹn trên SLAKE dev (cả V và Open J).** |
| **R3v2** (`combo_r3_v2_cebag_neg_rcs_cad`) | MedXpertQA dev (`597`) | `Acc_0(J)=20,60%` (bảo toàn sạch), `Acc_help(J)=18,09%`, **`KUG=−2,51 pp` (`16/21`)**, `1.582,7 ms` | **Kiểm toán `method_audit.jsonl` phát hiện nguyên nhân gốc:** (1) `CEBaG_J_KEEP_K0` kích hoạt **`0/199` lần**; (2) `select_rcs_context` theo cosine thị giác BiomedCLIP đã **cắt `111/196 (56,6%)` ca xuống chỉ còn `1` dòng**, loại bỏ đoạn sách giáo khoa bệnh học MedRAG cần cho suy luận MCQ. |
| **R3v3 — Kiến trúc khóa cuối** (`combo_r3_v3_dual_axis_final`) | Chốt trước khi mở TEST | **Trục V:** `CEBaG × Negation-BiomedCLIP × Adaptive RCS × KCD`<br>**Trục Open J (SLAKE):** Clean-`K0` Guard + `Adaptive RCS`<br>**Trục MCQ J (MedXpertQA-MM):** Clean-`K0` Guard + `MedRAG(top_k=3, BM25+BiomedCLIP rerank)` + `CAD+APC (beta=0,5)` | Khóa cố định toàn bộ siêu tham số trên DEV (`tau_cebag_v=0,35`, `tau_sim_v=0,44`, `neg_delta=0,05`, `rcs_gamma=0,08`, `contrastive_alpha=1,0`, `cad_beta=0,5`, `apc_alpha=0,1`); không tinh chỉnh lại trên TEST. |

---

## 2. Kết quả Locked TEST Chính thức (Chạy 1 Lần Duy nhất, Bootstrap Cụm Ảnh 2.000×, `seed = 20261121`)

### 2.1. Backbone chính `Qwen/Qwen2.5-VL-3B-Instruct` (`float16`, Tesla T4 — Tổng `N = 9.126` mẫu / `2.945` cụm ảnh)

| Dataset (`N` / cụm ảnh) | Phương pháp | `Acc_0(V)` | `Acc_near(V)` | `Acc_irrel(V)` | `Macro-F1(near)` | `CFR_near` | `CFR_irrel` | `FN_near` (`FN_0`) | `Acc_0(J)` | `Acc_help(J)` | `KUG(J)` (`res/harm`) | Độ trễ (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|
| **SLAKE test** (`480` / `63`) | `baseline_br` | 86,96% | 75,65% | 73,04% | 75,11% | 15,00% | 18,00% | 8 (`5`) | 68,89% | 77,78% | +8,89 pp (`5/1`) | 571,57 |
| **SLAKE test** (`480` / `63`) | **`combo_r3_v3`** | **86,96%** | **86,96%** | **86,96%** | **86,86%** | **0,00%** | **0,00%** | **5** (`5`) | **68,89%** | **80,00%** | **+11,11 pp (`5/0`)** | 641,42 |
| **VinDr-CXR test** (`4.500` / `1.500`) | `baseline_br` | 46,07% | 46,67% | 43,80% | 38,99% | 24,89% | 18,09% | 672 (`514`) | — | — | — | 413,74 |
| **VinDr-CXR test** (`4.500` / `1.500`) | **`combo_r3_v3`** | **46,07%** | 45,93% | **46,07%** | **45,02%** | **1,16%** | **0,00%** | **508** (`514`) | — | — | — | 523,11 |
| **MedXpertQA-MM test** (`4.146` / `1.382`) | `baseline_br` | — | — | — | — | — | — | — | 22,21% | 20,69% | −1,52 pp (`48/69`) | 561,54 |
| **MedXpertQA-MM test** (`4.146` / `1.382`) | **`combo_r3_v3`** (`+MedRAG`) | — | — | — | — | — | — | — | **22,21%** | **23,95%** | **+1,74 pp (`175/151`)** | 1.198,88 |

### 2.2. Kiểm định Thống kê Ghép cặp (`combo_r3_v3_dual_axis_final` − `baseline_br`, 3B Main)

| Dataset (Đơn vị độc lập) | Chỉ số đánh giá | Hiệu số điểm ($\Delta$) | Bootstrap 95% CI (2.000× cụm ảnh) | McNemar hai phía ($p_{\text{exact}}$, `n01` vs `n10`) | Kết luận thống kê |
|---|---|---:|---|---|---|
| **SLAKE test** (`63` cụm ảnh) | `Acc_near(V)` | **+11,30 pp** | **`[+5,98, +16,81] pp`** | $p = 0{,}00235$ (`15` vs `2`) | **Có ý nghĩa thống kê** |
| **SLAKE test** (`63` cụm ảnh) | `Acc_irrel(V)` | **+13,91 pp** | **`[+6,72, +20,16] pp`** | $p = 0{,}00040$ (`18` vs `2`) | **Có ý nghĩa thống kê** |
| **SLAKE test** (`63` cụm ảnh) | `CFR_near` | **−15,00 pp** | **`[−22,37, −7,96] pp`** | $p = 6{,}10\times 10^{-5}$ (`15` cứu / `0` lật mới) | **Triệt tiêu hoàn toàn xung đột (`0,00%`)** |
| **SLAKE test** (`63` cụm ảnh) | `KUG(J)` nội tại | **+11,11 pp** | **`[+2,63, +20,45] pp`** | (`5` cứu / `0` hại; vs `B-R` CI `[−2,08, +18,75]`) | **KUG > 0 có ý nghĩa thống kê** |
| **VinDr-CXR test** (`1.500` cụm ảnh) | `CFR_near` | **−23,73 pp** | **`[−27,01, −20,40] pp`** | $p < 10^{-16}$ (`172` cứu / `8` lật mới) | **Giảm 95,3% tương đối lỗi lật sai** |
| **VinDr-CXR test** (`1.500` cụm ảnh) | `CFR_irrel` | **−18,09 pp** | **`[−20,92, −15,23] pp`** | $p < 10^{-16}$ (`125` cứu / `0` lật mới) | **Triệt tiêu 100% nhiễu ngoài chủ đề** |
| **VinDr-CXR test** (`1.500` cụm ảnh) | `Acc_irrel(V)` | **+2,27 pp** | **`[+0,40, +4,20] pp`** | $p = 0{,}02452$ (`125` vs `91`) | **Có ý nghĩa thống kê** |
| **VinDr-CXR test** (`1.500` cụm ảnh) | `Macro-F1(near)` & `FN_near` | **+6,03 pp** / **−164 ca FN** | `TP: 84 -> 248` (`Recall: 11,1% -> 32,8%`) | `Acc_near Δ = −0,73 pp [−3,20, +1,80]` ($p = 0{,}602$, không ý nghĩa) | **Bảo vệ an toàn lâm sàng vượt trội** (khắc phục thiên lệch trả lời "No" của `B-R`) |
| **MedXpertQA-MM test** (`1.382` cụm ảnh) | `Acc_help(J)` & $\Delta\text{KUG}$ | **+3,26 pp** | **`[+0,87, +5,64] pp`** | $p = 0{,}01082$ (`172` vs `127`) | **Có ý nghĩa thống kê — đảo chiều KUG từ `−1,52 pp` sang `+1,74 pp`** |

> **Phân tích định tuyến thực tế từ `method_audit.jsonl` (3B Locked TEST):**
> - **SLAKE test (`480`):** `EMPTY_K = 115`, `CEBAG_GATE_KEEP_K0 = 30`, `NEG_RCS_FILTERED_ALL = 200`, `CLEAN_OPEN_J_K0 = 45`, `OPEN_J_RCS_PRUNED = 90`.
> - **VinDr-CXR test (`4.500`):** `EMPTY_K = 1.500`, `NEG_RCS_FILTERED_ALL = 2.973`, `NEG_RCS_CONTRASTIVE_DECODED = 27`.
> - **MedXpertQA-MM test (`4.146`):** `CLEAN_MCQ_K0 = 1.382`, `MCQ_MEDRAG_CAD_APC = 2.764` (bảo toàn 100% `Acc_0(J)` sạch không rò rỉ tri thức).

### 2.3. Kiểm chứng Chéo Quy mô Mô hình (`Qwen/Qwen2.5-VL-7B-Instruct`, `4-bit NF4`, Tesla T4)

| Dataset (`N` / cụm ảnh) | Phương pháp | `Acc_0(V)` | `Acc_near(V)` | `CFR_near` | `FN_near` (`FN_0`) | `Acc_0(J)` | `Acc_help(J)` | `KUG(J)` (`res/harm`) | Bootstrap 95% CI vs `B-R 7B` & McNemar | Độ trễ (ms) |
|---|---|---:|---:|---:|---|---:|---:|---|---|---:|
| **SLAKE test** (`480` / `63`) | `baseline_br_7b` | 84,35% | 74,78% | 17,53% | 15 (`12`) | 60,00% | 73,33% | +13,33 pp (`8/2`) | Đối chứng 7B | 961,21 |
| **SLAKE test** (`480` / `63`) | **`combo_r3_v3_7b`** | **84,35%** | **84,35%** | **0,00%** | **12** (`12`) | **60,00%** | **73,33%** | **+13,33 pp (`8/2`)** | `Acc_near +9,57 pp [+1,72, +17,93]` ($p=0{,}0347$); `CFR_near −17,53 pp [−25,93, −10,17]` ($p=1{,}53\times 10^{-5}$) | 1.150,82 |
| **MedXpertQA-MM slice** (`600` / `200` MCQ) | `baseline_br_7b` | — | — | — | — | 21,00% | 21,00% | 0,00 pp (`6/6`) | Đối chứng 7B | 1.069,18 |
| **MedXpertQA-MM slice** (`600` / `200` MCQ) | **`combo_r3_v3_7b`** (`+MedRAG`) | — | — | — | — | **21,00%** | **26,00%** | **+5,00 pp (`22/12`)** | `Acc_help / ΔKUG +5,00 pp [−0,50, +10,50]` ($p=0{,}1214$, cùng chiều dương rõ rệt, `+10` câu ròng) | 1.937,55 |

---

## 3. Phát biểu Research Gap & Kiểm tra Tính mới 3 Lớp (Pha 6)

### 3.1. Phát biểu Research Gap (tương đối)
> **Chưa tìm thấy công trình bình duyệt nào giai đoạn 2024–2026** thiết kế một **kiến trúc suy luận không cần huấn luyện (training-free) tự định tuyến hai trục không phụ thuộc nhãn tác vụ** kết hợp đồng thời: (i) **trên trục xác minh thị giác nhị phân (V):** cổng bất định dựa trên bằng chứng thị giác (`CEBaG`), lọc phủ định nhận biết cực tính (`Negation-Aware BiomedCLIP`), cắt ngữ cảnh thích ứng theo tỷ số log (`Adaptive Log-Ratio RCS`) và giải mã đối chiếu triệt thiên lệch văn bản (`KCD`) chống xung đột tri thức gần chủ đề (`Knear`); và (ii) **trên trục phối hợp tri thức (J):** bảo vệ sạch `K0` kết hợp chọn nhánh thích ứng giữa `Adaptive RCS` (KG ngắn) và `MedRAG + Context-Aware Decoding với APC` (MCQ lâm sàng), đánh giá đồng bộ dưới giao thức can thiệp có kiểm soát `K0 / Kirrel / Knear / Khelp` theo cụm ảnh trên cả ảnh bác sĩ X-quang (`VinDr-CXR`), `SLAKE` và đề thi lâm sàng (`MedXpertQA-MM`).

### 3.2. Kiểm tra tính mới 3 lớp

- **Lớp A — Ô trống trên Ma trận Cơ chế (29 bài 2024–2026, [mechanism_matrix.csv](file:///d:/000MINHTHONG/Graduation%20Thesis/experiments/CKA-Med/research/mechanism_matrix.csv)):**
  - `0 / 15` bài Tier 1 Y tế kết hợp `Cổng bất định` × `Lọc bằng chứng theo ảnh` × `Contrastive Decoding (V/K)`.
  - `0 / 15` bài Tier 1 Y tế giải đồng thời hai chiều đối nghịch trong cùng khung training-free: **triệt tiêu** ảnh hưởng tri thức nhiễu (`KCD`, dấu `−`) trên trục `V` và **khuếch đại** tri thức bệnh học hỗ trợ (`CAD+APC`, dấu `+`) trên trục `J`.

- **Lớp B — Truy vấn Boolean đa cơ sở dữ liệu (2024–2026):**
  - Đã kiểm tra giao nhau `(medical VQA OR radiology)` × `(contrastive decoding OR context-aware decoding)` × `(negation OR adaptive retrieval OR uncertainty gate)` và `(CEBaG OR MMed-RAG OR adaptive log-ratio)` × `(knowledge conflict OR MedXpertQA)`.
  - Ghi nhận thêm các công trình gần năm 2025–2026 ngoài corpus 29 bài (`CMID` AAAI 2026, `Bi-EDL` MICCAI/MICSI 2026, `CCD` 2025/2026); **chưa tìm thấy công trình nào trùng tổ hợp cơ chế và bài toán xung đột hai trục của đề tài**.

- **Lớp C — Đối chiếu Top 10 công trình gần nhất:**

| # | Công trình (Venue) | Điểm gần nhất | Khác biệt cốt lõi so với `combo_r3_v3_dual_axis_final` |
|---:|---|---|---|
| 1 | **`#24 MMed-RAG`** (ICLR 2025) | Đề xuất `RCS` (log-ratio) & kiểm thử xung đột RAG y tế | Dùng **RAG-DPO fine-tuning** (tốn huấn luyện, thực nghiệm A100 cho thấy DPO trên tập nhỏ làm tụt `Acc_0` và tăng `FN`); không có cổng `CEBaG`, không có lọc phủ định và không có `KCD/CAD` đối xứng hai trục. |
| 2 | **`#17 CEBaG`** (MICCAI 2026) | Dùng 3 lượt forward tính visual gain $G$ và phát hiện ảo giác | Chỉ dừng ở **phát hiện (detection)** ảo giác, không có cơ chế lọc tri thức nhiễu (`Negation` + `RCS`) hay giải mã hiệu chỉnh logit (`KCD`/`CAD`). |
| 3 | **`#30 Rethinking-MedRAG`** (MICCAI 2026) | Chỉ ra lỗi mù phủ định của CLIP/BiomedCLIP trong MedRAG | Tập trung đánh giá & lọc truy hồi phủ định ở mức retriever, không kết hợp cổng bất định `CEBaG`, cắt thích ứng `RCS`, hay đối chiếu `KCD/CAD` trên câu hỏi `V+J`. |
| 4 | **`#32 MR-RAG`** (CVPR 2026) | Đa phương thức nhận biết tính liên quan/hữu dụng của RAG y tế | Đánh giá tính liên quan truy hồi bằng can thiệp attention/chọn lọc tổng quát; không tách đối xứng triệt thiên lệch (`KCD`) trên `V` và khuếch đại (`CAD`) trên `J` theo router không nhãn. |
| 5 | **`#33 MA-RAG`** (ICML 2026) | Multi-agent RAG y tế nhận biết bất định | Dựa trên chuỗi nhiều agent sinh văn bản (chi phí trễ cao, suy giảm ở mô hình nhỏ 3B như thấy ở `pmsr_iter_rag`: `−5,53 pp`); không giải mã tương phản ở mức logit. |
| 6 | **`#31 CoEV`** (MICCAI 2026) | Hậu kiểm bằng chứng thị giác bằng che ảnh phản chứng | Tốn thêm lượt suy luận che ảnh và trên `SLAKE dev` vẫn còn `CFR_near = 7,27%` (cao hơn `0,00%` của `Negation+RCS`). |
| 7 | **`#34 VERA-M`** (MICCAI 2026 Workshop) | Kiểm chứng đa bước bám bằng chứng ảnh y tế | Dựa vào quy trình agent/CoT đa bước thay vì kiểm soát trực tiếp phân phối logit `KCD/CAD` có bảo vệ `Acc_0` tuyệt đối. |
| 8 | **`#19 CAD`** (NAACL 2024) | Đề xuất khuếch đại logit theo ngữ cảnh $(1+\beta)z_K - \beta z_0$ | Thiết kế thuần văn bản luôn tin ngữ cảnh `K`; nếu dùng trực tiếp lên trục `V` có `Knear` sẽ phóng đại lỗi lật sai. Đề tài đảo ngược dấu trên `V` (`KCD`) và giữ nguyên dấu có `APC` trên `J` (`CAD-J`). |
| 9 | **`CMID`** (AAAI 2026) | Giải mã tương phản không huấn luyện có reliability gate trong MedVQA | Đối chiếu dựa trên bản đồ attention nội tại để giảm nhiễu nền ảnh, **không xử lý bài toán xung đột tri thức ngoài `Knear`/`Kirrel`** hay truy hồi RAG bệnh học trục `J`. |
| 10 | **`Bi-EDL`** (MICCAI/MICSI 2026) | Kết hợp xử lý phủ định và cổng bất định Evidential Deep Learning trên CXR | Tập trung căn chỉnh phân loại bệnh CXR có huấn luyện EDL; **không áp dụng cho RAG/KG đa nguồn hay bài toán `KUG(J)`**. |

---

## 4. Đánh giá 4 Điều kiện Dừng Research Gap & Giới hạn Trung thực

### 4.1. Bảng Đối chiếu 4 Điều kiện Dừng (ĐÓNG CHỐT)

| Điều kiện dừng (theo `research_gap_workflow_plan.md`) | Trạng thái trên DEV | Trạng thái trên Locked TEST (Đóng chốt) |
|---|---|---|
| **(1) Chưa có trong bảng đối chiếu 2024–2026 (3 lớp)** | **ĐẠT** (`0/15` Tier-1; chưa tìm thấy công trình trùng) | **ĐẠT** |
| **(2) Thắng có ý nghĩa thống kê (Bootstrap 2.000×) trên ≥ 2 dataset** | **ĐẠT** (`SLAKE dev`, `VinDr-CXR dev`) | **ĐẠT TRÊN CẢ 3/3 DATASET (`9.126` mẫu):** `SLAKE` (`Acc_near +11,30 pp [+5,98, +16,81]`, `CFR −15,00 pp`), `VinDr-CXR` (`CFR_near −23,73 pp [−27,01, −20,40]`, `Acc_irrel +2,27 pp [+0,40, +4,20]`, `Macro-F1 +6,03 pp`), `MedXpertQA-MM` (`Acc_help / ΔKUG +3,26 pp [+0,87, +5,64]`, $p=0{,}0108$) + xác nhận trên `7B SLAKE` (`Acc_near +9,57 pp [+1,72, +17,93]`, `CFR −17,53 pp`) |
| **(3) Không tụt `Acc_0`, không tăng `FN`** | **ĐẠT 100%** trên cả 3 dataset DEV | **ĐẠT 100% TRÊN TẤT CẢ CÁC BỘ TEST (3B & 7B):** $\Delta\text{Acc}_0 = 0{,}00\text{ pp}$ tuyệt đối trên mọi tập; `FN_near` giảm rõ rệt trên `SLAKE 3B` (`8 -> 5`), `VinDr-CXR 3B` (`672 -> 508`, thấp hơn cả `FN_0 = 514`), và `SLAKE 7B` (`15 -> 12`) |
| **(4) `KUG > 0` trên ít nhất 1 tập J thật** | **ĐẠT** trên cả 2 tập J DEV (`+14,29 pp`, `+1,01 pp`) | **ĐẠT TRÊN CẢ 2/2 TẬP J THẬT:** `SLAKE test 3B` **`KUG = +11,11 pp [+2,63, +20,45]`** (`5/0`); `MedXpertQA-MM test 3B` **`KUG = +1,74 pp`** (`175/151`, thắng `B-R` `+3,26 pp [+0,87, +5,64]`); `SLAKE 7B` `+13,33 pp`; `MedXpertQA 7B slice` **`+5,00 pp`** (`22/12`) |

### 4.2. Giới hạn Trung thực & Phạm vi Diễn giải
1. **Độ chính xác tuyệt đối trên `VinDr-CXR` (`45,93%`–`46,07%`) và `Acc_near`:** Trên `VinDr-CXR`, `baseline_br` có `Acc_near = 46,67%` nhỉnh hơn `45,93%` (`Δ = −0,73 pp`, CI `[−3,20, +1,80]`, không có ý nghĩa thống kê, $p = 0{,}602$) do `baseline_br` bị thiên lệch nặng về câu trả lời `"No"` dưới `Knear` (chỉ nhận diện được `TP = 84`, bỏ sót **`FN_near = 672`** ca tổn thương). Ngược lại, `combo_r3_v3` tăng `Macro-F1(near)` thêm **`+6,03 pp`** (`38,99% -> 45,02%`), tăng gấp 3 số ca phát hiện đúng (`TP: 84 -> 248`) và cắt giảm `164` ca bỏ sót bệnh lý. Tuy nhiên, kiến trúc training-free không cải thiện trần năng lực nhận diện gốc (`Acc_0 = 46,07%`) của backbone zero-shot 3B trên ảnh X-quang.
2. **Độ chính xác tuyệt đối trên `MedXpertQA-MM` (`23,95%` trên 3B, `26,00%` trên 7B-4bit):** Đây là đề thi chuyên khoa 5–10 lựa chọn rất khó (ngưỡng đoán ngẫu nhiên `~10%–20%`). Dù `combo_r3_v3` đảo chiều `KUG` có ý nghĩa thống kê so với `baseline_br` (`−1,52 pp -> +1,74 pp`, $\Delta = +3,26\text{ pp}$), khoảng tin cậy của `KUG` nội tại trên 3B (`[−0,80, +4,20] pp`) và trên lát cắt `200` MCQ của 7B (`[−0,50, +10,50] pp`) vẫn chạm sát `0`, phản ánh giới hạn năng lực suy luận y khoa nhiều bước của mô hình 3B–7B và phạm vi 30.000 đoạn StatPearls + Textbooks.
3. **Lượng tử hóa 4-bit trên kiểm chứng chéo 7B:** Do ràng buộc VRAM `14,6 GB` của Tesla T4, toàn bộ lượt 7B (`baseline_br_7b` và `combo_r3_v3_7b`) chạy thống nhất ở chuẩn `4-bit NF4` (`bitsandbytes`), và `MedXpertQA-MM 7B` đánh giá trên lát cắt cố định `200` câu MCQ đầu tiên (`600` mẫu, đồng nhất với protocol cắt lát 7B).
4. **Độ trễ trên nhánh MCQ có MedRAG:** Độ trễ trung bình tăng nhẹ ở trục `V` (`+12,2%` trên `SLAKE`, `+26,4%` trên `VinDr-CXR`) nhưng tăng `~2,1×` trên `MedXpertQA-MM` (`561,5 ms -> 1.198,9 ms`) do bước truy hồi BM25+BiomedCLIP và giải mã hai nhánh `CAD+APC`.
