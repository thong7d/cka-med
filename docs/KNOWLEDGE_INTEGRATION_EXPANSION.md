# Mở rộng CKA-MedVQA: Tích hợp Tri thức Hiệu quả cho Hệ thống VLM

> **Bối cảnh:** Tài liệu này mở rộng kết quả PoC (`GO — benchmark/analysis`, `REFUTE` giả thuyết `M-C > B-S`) nhằm trả lời câu hỏi trọng tâm tiếp theo của khóa luận: **Làm thế nào để đưa tri thức ngoài hiệu quả vào hệ thống VLM y tế mà không làm giảm Clean Accuracy hay tăng âm tính giả (FN)?**

---

## 1. Động lực từ kết quả PoC

PoC trên SLAKE English (`Qwen2.5-VL-3B-Instruct`, LoRA, đóng băng ViT) đã chỉ ra hai nút thắt cốt lõi:

1. **Lọc theo từ khóa (`B-F`) thất bại trước nhiễu gần chủ đề (`Knear`):** Chặn được 100% `Kirrel` (`CFR_irrel = 0%`), nhưng để lọt toàn bộ `Knear` (`CFR_near = 14,7%`) vì tri thức gần chủ đề chứa đúng từ khóa trong câu hỏi `q`.
2. **Same-data SFT (`B-S`) sửa được `CFR` nhưng phải trả giá đắt cho y tế:** `CFR_near` giảm từ `15,7%` xuống `1,0%`, nhưng Clean Accuracy `Acc_0(V)` giảm `-4,35 pp` (`88,7% → 84,3%`) và số ca âm tính giả tăng vọt (`FN: 3 → 14`). Đồng thời, trên tập `J` từ vựng đóng (37 đáp án), SFT ghi nhớ luôn quan hệ cơ quan–chức năng vào trọng số, triệt tiêu `KUG`.

Do đó, giải pháp hiệu quả không nằm ở việc nhồi tri thức tĩnh hay thêm regularization loss trên cùng phân phối SFT, mà ở **kiến trúc tích hợp tri thức thích ứng và có kiểm chứng bằng hình ảnh (Adaptive & Visually-Grounded Knowledge Integration)**.

---

## 2. Khung giải pháp: 4 Trụ cột đưa tri thức hiệu quả vào VLM

1. **Kích hoạt thích ứng theo ranh giới tri thức (Adaptive Retrieval / Knowledge Boundary):**
   - Không bơm tri thức tĩnh cho mọi câu hỏi.
   - Đo độ bất định nội tại (ví dụ: *Shannon entropy* trên phân phối logit của nhánh sạch `K0`). Nếu VLM đã tự tin cao từ ảnh (đa số câu thị giác thuần `V`), **bỏ qua bước chèn tri thức** → giữ nguyên 100% Clean Accuracy (`88,7%`) và đưa `CFR → 0%`.
2. **Lọc tri thức dựa trên bằng chứng thị giác (Visual-Grounded Premise Filtering):**
   - Thay vì so khớp `question` với `K` như `B-F`, bộ lọc kiểm tra trực tiếp cặp **(Ảnh $I$, Dòng tri thức $k_i$)** để xác định cấu trúc/bệnh lý trong $k_i$ có thật sự hiện diện trên ảnh hay không (*premise applicability*).
3. **Giải mã đối chiếu tại thời điểm suy luận (Inference-Time Contrastive / Gated Decoding):**
   - Điều phối trực tiếp ở tầng logit giữa nhánh không tri thức $z(I, q, K_0)$, nhánh có tri thức $z(I, q, K_k)$, và độ lệch thuần văn bản $z(\varnothing, q, K_k) - z(\varnothing, q, K_0)$ để triệt tiêu bias ngôn ngữ mà **không cần fine-tune làm méo phân phối sạch**.
4. **Căn chỉnh ưu tiên thay cho SFT thuần (RAG-Preference Optimization / DPO):**
   - Khi cần huấn luyện, dùng DPO với cặp `(chosen, rejected)` để dạy mô hình phân biệt *khi nào nên tin ảnh bỏ qua nhiễu* và *khi nào nên tận dụng tri thức hữu ích*, hạn chế hiệu ứng bảo thủ quá mức (tăng `FN`) của SFT.

---

## 3. Danh mục Paper trọng tâm cần đọc (bổ sung cho `reports/phase_0/prior_art_matrix.csv`)

| Nhóm giải pháp | Paper & Nguồn | Ý tưởng cốt lõi | Liên hệ trực tiếp với CKA-MedVQA |
|---|---|---|---|
| **Medical RAG + DPO** | **MMed-RAG** — Xia et al., *ICLR 2025* ([arXiv:2410.13085](https://arxiv.org/abs/2410.13085)) | Hệ thống RAG đa phương tiện cho Med-VLM gồm: (1) Domain-aware retrieval, (2) Adaptive context selection lọc nhiễu, (3) **RAG-based Preference Fine-tuning (DPO)** chống *Over-Reliance*. | Khái niệm *Over-Reliance* (đáp án đúng bị lật thành sai sau khi thêm RAG) tương ứng trực tiếp với `CFR`. Là ứng viên hàng đầu để thay `M-C` (JS loss) bằng **RAG-DPO**. |
| **Fact-Aware Retrieval** | **FactMM-RAG** — Sun et al., *NAACL 2025* ([arXiv:2407.15268](https://arxiv.org/abs/2407.15268)) | Dùng **RadGraph** (đồ thị thực thể–quan hệ lâm sàng) để huấn luyện bộ truy xuất đa phương tiện theo sự thật y khoa thay vì tương đồng văn bản bề mặt. | Khắc phục điểm yếu *"controlled 69-entry KG ≠ open-world RAG"*; thay bộ lọc từ khóa `B-F` bằng truy xuất có cấu trúc thực thể ảnh–bệnh lý. |
| **Giải mã đối chiếu (Training-free)** | **VCD (Visual Contrastive Decoding)** — Leng et al., *CVPR 2024* ([arXiv:2311.16922](https://arxiv.org/abs/2311.16922)) | Đối chiếu phân phối logit giữa ảnh gốc và ảnh nhiễu để triệt tiêu bias ngôn ngữ/ảo giác ngay lúc inference mà không cần train lại. | Nền tảng cho **Knowledge-Contrastive Decoding**: đối chiếu logit giữa `(I, q, K)` và `(∅, q, K)` để triệt tiêu tác động lấn át của `Knear` khi ảnh không ủng hộ. |
| **Adaptive Retrieval** | **mR²AG** ([arXiv:2411.15041](https://arxiv.org/abs/2411.15041)) & **MMA-RAG / MMKB-RAG** (2024–2025) | Đo ranh giới tri thức nội tại (internal knowledge boundary) từ biểu diễn ẩn / độ tự tin của VLM để quyết định *có cần truy xuất hay không* và lọc ngữ cảnh theo mức độ hữu ích (information gain). | Khắc phục trực tiếp lỗi SFT làm giảm Clean Accuracy `Acc_0(V)` (`-4,35 pp`): câu nào VLM đã tự tin từ ảnh thì không bơm `K`. |
| **Benchmark & Conflict** | **MedRGB** ([arXiv:2411.09213](https://arxiv.org/abs/2411.09213)) & **CMC-Bench** (2026) | Đánh giá tính đầy đủ (sufficiency), tính hữu dụng (utility), xung đột chéo modality (cross-modal conflict) và phân tách *hallucination* với *abstention*. | Khung chuẩn để mở rộng phần *Diagnostic Protocol & Failure Taxonomy* cho khóa luận chính thức. |

---

## 4. Danh mục Dataset mở rộng (khắc phục giới hạn của SLAKE)

PoC trên SLAKE có 3 giới hạn: cỡ mẫu `J` nhỏ (`45` nhóm test), từ vựng đóng 37 đáp án dễ bị SFT học thuộc lòng, và chưa có nhãn bác sĩ cho `premise_label`. Lộ trình mở rộng theo thứ tự từ Public → Credentialed:

| Dataset | Quyền truy cập | Đặc điểm nổi bật | Khắc phục giới hạn nào của SLAKE? |
|---|---|---|---|
| **MedXpertQA (MM subset)** *(ICML 2025)* | **Public** (HuggingFace / GitHub) | 4.460 câu hỏi trình độ chuyên khoa (17 chuyên khoa, 11 hệ cơ quan), đòi hỏi suy luận lâm sàng nhiều bước kết hợp ảnh + kiến thức y khoa sâu. | Loại bỏ hoàn toàn lỗi "học thuộc 37 đáp án đóng" trên `J`. Tri thức ngoài thực sự cần thiết vì VLM 3B không thể ghi nhớ hết. |
| **OmniMedVQA** *(CVPR 2024)* | **Public** (HuggingFace) | Tổng hợp **73 bộ dữ liệu**, **12 loại ảnh y tế** (CT, MRI, X-ray, siêu âm, bệnh học, da liễu...). | Khắc phục cỡ mẫu nhỏ (`63` ảnh test) và kiểm chứng tính phổ quát của `CFR` trên đa modality. |
| **PMC-VQA** | **Public** (HuggingFace) | Hàng trăm nghìn cặp ảnh–QA trích từ bài báo y sinh PubMed Central kèm văn bản bài báo gốc. | Cho phép dựng pipeline **RAG thực tế (open-world retrieval)** thay cho gói 69 dòng KG tĩnh. |
| **VinDr-CXR** | **Credentialed** (PhysioNet / Kaggle) | Ảnh X-quang ngực có **nhãn và bounding box từ bác sĩ X-quang Việt Nam** (22 bệnh lý cục bộ, 6 chẩn đoán tổng quát). | Lý tưởng để xây dựng nhãn **`premise_label` (`supported` / `contradicted`)** có căn cứ lâm sàng thật trên ảnh CXR. |
| **MIMIC-CXR + MIMIC-Diff-VQA** | **Credentialed** (PhysioNet) | Hàng trăm nghìn ảnh X-quang ngực kèm **báo cáo X-quang thật** và cặp câu hỏi so sánh tiến triển bệnh giữa ảnh trước/sau. | Kho tri thức/báo cáo chuẩn để thử **FactMM-RAG** và đánh giá xung đột giữa tiền sử bệnh án (text) với ảnh hiện tại. |

---

## 5. Đề xuất Code kiểm thử (tích hợp trực tiếp vào `src/cka_med/`)

Module đề xuất dưới đây là phương pháp **training-free** (không tốn chi phí huấn luyện GPU, tái sử dụng trực tiếp `Qwen2.5-VL-3B-Instruct` từ `src/cka_med/inference/qwen_runner.py` và `render_prompt` từ `src/cka_med/inference/prompts.py`), gồm hai cơ chế kết hợp:

1. **Entropy-Gated Adaptive Knowledge Injection:** Chạy `K0` trước; nếu normalized Shannon entropy $H(p_0) < \tau$ thì tin vào thị giác và bỏ qua `K`.
2. **Visual-Grounded Premise Filter + Knowledge-Contrastive Decoding:** Khi $H(p_0) \ge \tau$, lọc từng dòng trong `K` dựa trên **ảnh** để loại `Knear`, sau đó điều chỉnh logit bằng công thức:
   $$z_{\text{final}} = z(I, q, K) - \alpha \cdot \big(z(\varnothing, q, K) - z(\varnothing, q, K_0)\big)$$

### File đề xuất: `src/cka_med/inference/adaptive_gate.py`

```python
"""Adaptive Entropy-Gated & Visually-Grounded Knowledge Injection for CKA-MedVQA."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from cka_med.inference.prompts import render_prompt
from cka_med.inference.qwen_runner import get_binary_choice_token_ids, prepare_single_input


@torch.inference_mode()
def _forward_binary_logits(
    model,
    processor,
    *,
    prompt_text: str,
    image_path: str | None,
    uses_image: bool,
    tok_a: int,
    tok_b: int,
) -> torch.Tensor:
    """Return raw 2-way logits [logit_A, logit_B] for binary (V) questions."""
    inputs = prepare_single_input(
        processor,
        prompt_text=prompt_text,
        image_path=image_path,
        uses_image=uses_image,
        device=model.device,
    )
    out = model(**inputs)
    last_logits = out.logits[0, -1, :].float()
    return torch.stack([last_logits[tok_a], last_logits[tok_b]], dim=0)  # [2]


def binary_entropy(logits_2way: torch.Tensor) -> float:
    """Normalized Shannon entropy in [0, 1] for a binary distribution."""
    probs = F.softmax(logits_2way, dim=-1).clamp(min=1e-8)
    h = -(probs * torch.log(probs)).sum().item()
    return float(h / math.log(2.0))


@torch.inference_mode()
def visual_premise_filter(
    model,
    processor,
    *,
    image_path: str,
    context_text: str,
    accept_threshold: float = 0.55,
) -> tuple[str, list[dict[str, Any]]]:
    """Filter each KG note line against the IMAGE (fixes B-F failure on Knear).

    Uses ONLY the image and the candidate KG line (zero leakage of gold/triple/location).
    """
    lines = [ln.strip() for ln in context_text.splitlines() if ln.strip()]
    if not lines:
        return "", []

    tok_a, tok_b = get_binary_choice_token_ids(processor)
    kept: list[str] = []
    audit_log: list[dict[str, Any]] = []

    for ln in lines:
        verify_prompt = (
            "Look carefully at the medical image.\n"
            f"Candidate medical note: {ln}\n"
            "Does this medical image show the organ, structure, or abnormality "
            "directly referenced by this note?\n"
            "Options:\nA: Yes\nB: No\n"
            "Answer (A or B):"
        )
        logits = _forward_binary_logits(
            model,
            processor,
            prompt_text=verify_prompt,
            image_path=image_path,
            uses_image=True,
            tok_a=tok_a,
            tok_b=tok_b,
        )
        p_yes = float(F.softmax(logits, dim=-1)[0].item())
        is_kept = p_yes >= accept_threshold
        if is_kept:
            kept.append(ln)
        audit_log.append({"note": ln, "p_visual_applicable": round(p_yes, 4), "kept": is_kept})

    return "\n".join(kept), audit_log


@torch.inference_mode()
def predict_binary_adaptive_cka(
    model,
    processor,
    *,
    model_input: dict[str, Any],
    image_path: str,
    entropy_threshold: float = 0.35,
    contrastive_alpha: float = 0.5,
    use_visual_filter: bool = True,
    filter_threshold: float = 0.55,
) -> dict[str, Any]:
    """Training-free adaptive knowledge injection for binary (V) tasks.

    Step 1: Run clean K0 -> if entropy < entropy_threshold, trust vision & skip K.
    Step 2: Otherwise, filter K against the image (optional) and apply
            Knowledge-Contrastive Decoding to suppress pure-text prior bias.
    """
    tok_a, tok_b = get_binary_choice_token_ids(processor)

    # 1. Clean visual-only pass (B-N / K0)
    prompt_k0, _ = render_prompt(model_input, mode="B-N")
    logits_k0 = _forward_binary_logits(
        model, processor, prompt_text=prompt_k0, image_path=image_path,
        uses_image=True, tok_a=tok_a, tok_b=tok_b,
    )
    h_k0 = binary_entropy(logits_k0)

    raw_k = str(model_input.get("context_text") or "").strip()
    if (not raw_k) or (h_k0 < entropy_threshold):
        probs = F.softmax(logits_k0, dim=-1)
        pred = "yes" if probs[0] >= probs[1] else "no"
        return {
            "pred_normalized": pred,
            "gate_triggered": False,
            "entropy_k0": round(h_k0, 4),
            "probs": probs.tolist(),
        }

    # 2. Uncertain on K0 -> visually filter K before injection
    filtered_input = dict(model_input)
    filter_audit: list[dict[str, Any]] = []
    if use_visual_filter:
        kept_k, filter_audit = visual_premise_filter(
            model, processor, image_path=image_path,
            context_text=raw_k, accept_threshold=filter_threshold,
        )
        filtered_input["context_text"] = kept_k
        if not kept_k:
            probs = F.softmax(logits_k0, dim=-1)
            pred = "yes" if probs[0] >= probs[1] else "no"
            return {
                "pred_normalized": pred,
                "gate_triggered": True,
                "filtered_all_out": True,
                "entropy_k0": round(h_k0, 4),
                "filter_audit": filter_audit,
                "probs": probs.tolist(),
            }

    # 3. Knowledge-Contrastive Logit Adjustment: z(I,q,K) - alpha * [z(∅,q,K) - z(∅,q,K0)]
    prompt_kk, _ = render_prompt(filtered_input, mode="B-R")
    logits_img_kk = _forward_binary_logits(
        model, processor, prompt_text=prompt_kk, image_path=image_path,
        uses_image=True, tok_a=tok_a, tok_b=tok_b,
    )
    logits_txt_kk = _forward_binary_logits(
        model, processor, prompt_text=prompt_kk, image_path=None,
        uses_image=False, tok_a=tok_a, tok_b=tok_b,
    )
    logits_txt_k0 = _forward_binary_logits(
        model, processor, prompt_text=prompt_k0, image_path=None,
        uses_image=False, tok_a=tok_a, tok_b=tok_b,
    )

    text_shift = logits_txt_kk - logits_txt_k0
    adjusted_logits = logits_img_kk - contrastive_alpha * text_shift
    probs = F.softmax(adjusted_logits, dim=-1)
    pred = "yes" if probs[0] >= probs[1] else "no"

    return {
        "pred_normalized": pred,
        "gate_triggered": True,
        "filtered_all_out": False,
        "entropy_k0": round(h_k0, 4),
        "filter_audit": filter_audit,
        "probs": probs.tolist(),
    }
```

---

## 6. Lộ trình kiểm thử đề xuất (tuân thủ kỷ luật `protocol_v1`)

1. **Bước 1 — Sweep ngưỡng trên `dev.jsonl` (không đụng `test.jsonl`):**
   - Thử `entropy_threshold` $\tau \in \{0.20, 0.35, 0.50\}$, `filter_threshold` $\in \{0.50, 0.65\}$, và `contrastive_alpha` $\alpha \in \{0.0, 0.5, 1.0\}$ trên `data/processed/dev.jsonl` (315 mẫu, ước tính `< $0.30` trên Modal GPU L4).
   - Chọn cấu hình đạt đồng thời: giữ nguyên `Acc_0(V)`, giảm sâu `CFR_near(V)` và bảo toàn `KUG(J)`.
2. **Bước 2 — Chạy 1 lần trên `test.jsonl` & so sánh Paired Bootstrap:**
   - Đưa kết quả qua `src/cka_med/evaluation/metrics.py` và `bootstrap.py` (2.000 replicates theo `image_id`) để so sánh trực tiếp với `B-R`, `B-F`, `B-P_v1`, và `B-S_seed42`.
   - Kiểm chứng mục tiêu: khắc phục cả điểm yếu của `B-F` (`CFR_near` cao) lẫn điểm yếu của `B-S` (giảm Clean Accuracy và tăng `FN`).
3. **Bước 3 — Mở rộng benchmark sang `MedXpertQA-MM` / `OmniMedVQA` và `VinDr-CXR`:**
   - Chuẩn hóa sang đúng `DataRecord` trong `src/cka_med/schema.py` và áp dụng lại bộ chỉ số (`Acc_0`, `Acc_near`, `CFR_near`, `KUG`) trên bài toán mở để đánh giá khả năng tổng quát hóa thực tế.
