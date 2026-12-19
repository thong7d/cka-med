"""Build the 12-slide GVHD Milestone Presentation (.pptx) + 6 high-DPI PNG charts.

All numbers are sourced verbatim from docs/DUAL_AXIS_A100_BENCHMARK_REPORT.md
(Colab NVIDIA A100-SXM4-80GB, torch.bfloat16).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


OUT_DIR = Path(__file__).resolve().parent
IMG_DIR = OUT_DIR / "img"
IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PPTX = OUT_DIR / "CKA_MedVQA_DualAxis_Comparison_GVHD.pptx"

# Palette
C_NAVY = RGBColor(0x14, 0x2B, 0x4D)
C_BLUE = RGBColor(0x2F, 0x6F, 0xDB)
C_GREEN = RGBColor(0x1F, 0x9D, 0x67)
C_RED = RGBColor(0xD6, 0x45, 0x45)
C_AMBER = RGBColor(0xD9, 0x82, 0x2B)
C_TEAL = RGBColor(0x1B, 0x8A, 0x8F)
C_GREY = RGBColor(0x5A, 0x64, 0x72)
C_DARK = RGBColor(0x1E, 0x29, 0x3B)
C_BG = RGBColor(0xF5, 0xF7, 0xFB)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xD8, 0xE1, 0xEE)
C_LIGHT_BLUE = RGBColor(0xEA, 0xF1, 0xFC)
C_LIGHT_GREEN = RGBColor(0xE8, 0xF6, 0xEF)
C_LIGHT_RED = RGBColor(0xFD, 0xEC, 0xEC)
C_LIGHT_AMBER = RGBColor(0xFE, 0xF5, 0xE7)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEX_NAVY = "#142B4D"
HEX_BLUE = "#2F6FDB"
HEX_GREEN = "#1F9D67"
HEX_RED = "#D64545"
HEX_AMBER = "#D9822B"
HEX_TEAL = "#1B8A8F"
HEX_GREY = "#64748B"

plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================================
# 1. HIGH-DPI CHARTS (300 DPI)
# ============================================================================

def build_chart_1_scale(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Unique test images
    ax = axes[0]
    labels = ["SLAKE\n(PoC gốc)", "VinDr-CXR\n(Trục V)", "MedXpertQA-MM\n(Trục J)", "Tổng mở rộng\n(2 Trục)"]
    vals = [63, 1500, 1382, 2882]
    cols = [HEX_GREY, HEX_BLUE, HEX_TEAL, HEX_GREEN]
    bars = ax.bar(labels, vals, color=cols, width=0.58, edgecolor="none")
    ax.set_title("Số ảnh test duy nhất (×45,7)", fontsize=12, fontweight="bold", color=HEX_NAVY, pad=10)
    ax.set_ylim(0, 3400)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 80, f"{v:,}".replace(",", "."), ha="center", va="bottom", fontsize=10, fontweight="bold", color=HEX_NAVY)
    ax.tick_params(axis="x", labelsize=9)

    # Right: Total test samples
    ax = axes[1]
    vals2 = [480, 4500, 4146, 8646]
    bars2 = ax.bar(labels, vals2, color=cols, width=0.58, edgecolor="none")
    ax.set_title("Tổng mẫu đánh giá test (×18,0)", fontsize=12, fontweight="bold", color=HEX_NAVY, pad=10)
    ax.set_ylim(0, 10200)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars2, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + 220, f"{v:,}".replace(",", "."), ha="center", va="bottom", fontsize=10, fontweight="bold", color=HEX_NAVY)
    ax.tick_params(axis="x", labelsize=9)

    fig.tight_layout(pad=1.6)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_chart_2_calibration(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Quantile range bars for Kirrel vs Knear on VinDr-CXR dev
    ax = axes[0]
    y_pos = [1, 0]
    names = ["Knear\n(Bệnh lý ngực vắng mặt)", "Kirrel\n(Cơ quan ngoài ngực)"]
    # [p10, p25, p50, p75, p90, p95]
    q_knear = [0.319, 0.353, 0.379, 0.400, 0.417, 0.426]
    q_kirrel = [0.164, 0.193, 0.235, 0.264, 0.301, 0.312]

    for y, qs, col in [(1, q_knear, HEX_RED), (0, q_kirrel, HEX_BLUE)]:
        ax.plot([qs[0], qs[5]], [y, y], color=col, lw=3, alpha=0.7)
        ax.barh(y, qs[3] - qs[1], left=qs[1], height=0.28, color=col, alpha=0.35, edgecolor=col, lw=1.8)
        ax.scatter([qs[2]], [y], color=col, s=65, zorder=5)
        ax.text(qs[2], y + 0.21, f"p50={qs[2]:.3f}", ha="center", fontsize=8.5, fontweight="bold", color=col)
        ax.text(qs[4] + 0.004, y - 0.23, f"p90={qs[4]:.3f}", ha="center", fontsize=8, color=col)

    ax.axvline(0.28, color=HEX_AMBER, ls="--", lw=1.8, label="Ngưỡng cũ SLAKE (0,28 / 0,38)")
    ax.axvline(0.38, color=HEX_AMBER, ls="--", lw=1.8)
    ax.axvline(0.44, color=HEX_GREEN, ls="-", lw=2.2, label="Ngưỡng hiệu chỉnh (0,44 / 0,50)")
    ax.axvline(0.50, color=HEX_GREEN, ls="-", lw=2.2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold", color=HEX_NAVY)
    ax.set_xlim(0.14, 0.53)
    ax.set_ylim(-0.55, 1.65)
    ax.set_xlabel("BiomedCLIP max cosine similarity (VinDr-CXR dev, N=900)", fontsize=9.5)
    ax.set_title("Dịch chuyển phân phối tương đồng (Domain Shift)", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: Dev calibration curve (CFR_near drop)
    ax = axes[1]
    cfgs = ["B-R\n(gốc)", "Cal\n0,40/0,45", "Cal\n0,42/0,48", "Cal\n0,44/0,50"]
    cfr_near = [27.52, 10.07, 4.03, 0.67]
    cfr_irrel = [14.77, 0.0, 0.0, 0.0]
    x = np.arange(len(cfgs))
    w = 0.36
    b1 = ax.bar(x - w / 2, cfr_near, width=w, color=[HEX_RED, HEX_AMBER, HEX_TEAL, HEX_GREEN], label="CFR_near (%) ↓")
    b2 = ax.bar(x + w / 2, cfr_irrel, width=w, color=HEX_BLUE, alpha=0.75, label="CFR_irrel (%) ↓")
    for b, v in zip(b1, cfr_near):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_NAVY)
    for b, v in zip(b2, cfr_irrel):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=HEX_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 33)
    ax.set_ylabel("Tỷ lệ lật đúng → sai (%)", fontsize=9.5)
    ax.set_title("Hiệu chỉnh ngưỡng trên VinDr-CXR dev (N=900)", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_chart_3_vindr_test(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: CFR_near & FN_near across 4 models
    ax = axes[0]
    models = ["B-R\n(KG thô)", "B-F\n(Từ khóa)", "UH_Uncal\n(0,28/0,38)", "UH_Cal\n(0,44/0,50)"]
    cfr_n = [29.87, 16.59, 18.90, 1.01]
    cfr_i = [19.34, 0.00, 3.90, 0.00]
    fn_n = [668, 574, 473, 476]
    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w / 2, cfr_n, width=w, color=[HEX_RED, HEX_AMBER, HEX_TEAL, HEX_GREEN], label="CFR_near (%) ↓")
    b2 = ax.bar(x + w / 2, cfr_i, width=w, color=HEX_BLUE, alpha=0.7, label="CFR_irrel (%) ↓")
    for b, v in zip(b1, cfr_n):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_NAVY)
    for b, v in zip(b2, cfr_i):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color=HEX_BLUE)
    for xi, fn in zip(x, fn_n):
        ax.text(xi, -6.2, f"FN={fn}", ha="center", va="top", fontsize=8.5, fontweight="bold", color=HEX_GREEN if fn < 500 else HEX_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 36)
    ax.set_ylabel("Tỷ lệ lật đúng → sai (%)", fontsize=9.5)
    ax.set_title("VinDr-CXR test (N=4.500, 1.500 CXRs)", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: Forest plot of UH_Cal - B-R (95% CI, 2,000x)
    ax = axes[1]
    metrics = ["ΔCFR_near\n(âm = tốt)", "ΔCFR_irrel\n(âm = tốt)", "ΔAcc_near\n(dương = tốt)", "ΔAcc_irrel\n(dương = tốt)", "ΔAcc_0\n(bảo toàn)"]
    pts = [-28.86, -19.34, 0.33, 1.73, 0.00]
    los = [-32.45, -22.35, -2.34, -0.27, 0.00]
    his = [-25.46, -16.45, 2.93, 3.80, 0.00]
    cols = [HEX_GREEN, HEX_GREEN, HEX_BLUE, HEX_BLUE, HEX_GREY]
    yp = np.arange(len(metrics))[::-1]

    ax.axvline(0, color=HEX_NAVY, lw=1.4, ls="--")
    for y, pt, lo, hi, c in zip(yp, pts, los, his, cols):
        ax.plot([lo, hi], [y, y], color=c, lw=3.2)
        ax.scatter([pt], [y], color=c, s=60, zorder=5)
        ax.text(pt, y + 0.25, f"{pt:+.2f} [{lo:+.1f}; {hi:+.1f}]", ha="center", fontsize=8.2, fontweight="bold", color=c)

    ax.set_yticks(yp)
    ax.set_yticklabels(metrics, fontsize=8.8, fontweight="bold", color=HEX_NAVY)
    ax.set_xlim(-36, 10)
    ax.set_ylim(-0.6, 4.8)
    ax.set_xlabel("Hiệu số điểm % (UH_Cal − B-R, 95% CI)", fontsize=9)
    ax.set_title("Image-Cluster Bootstrap (2.000×)", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.6)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_chart_4_7b_transfer(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Acc_near & CFR_near on 3B vs 7B
    ax = axes[0]
    groups = ["3B · B-R", "3B · CRAG_Cal", "7B · B-R", "7B · CRAG_Cal"]
    acc_n = [45.80, 46.13, 48.00, 51.33]
    cfr_n = [29.87, 1.01, 20.78, 1.30]
    x = np.arange(len(groups))
    w = 0.36
    b1 = ax.bar(x - w / 2, acc_n, width=w, color=[HEX_BLUE, HEX_GREEN, HEX_BLUE, HEX_GREEN], label="Acc_near(V) (%) ↑")
    b2 = ax.bar(x + w / 2, cfr_n, width=w, color=HEX_RED, alpha=0.85, label="CFR_near (%) ↓")
    for b, v in zip(b1, acc_n):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_NAVY)
    for b, v in zip(b2, cfr_n):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 62)
    ax.set_title("Chuyển giao Zero-Shot ngưỡng 0,44/0,50: 3B → 7B", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: True Positives detected (TP_near) multiplier on 7B slice (N=900)
    ax = axes[1]
    cats = ["Qwen7B · B-R\n(137,8 ms)", "Qwen7B · CRAG_Cal\n(136,0 ms)"]
    tp_vals = [10, 40]
    fn_vals = [143, 113]
    x2 = np.arange(len(cats))
    b_tp = ax.bar(x2 - 0.19, tp_vals, width=0.35, color=HEX_GREEN, label="TP_near (Phát hiện đúng) ↑")
    b_fn = ax.bar(x2 + 0.19, fn_vals, width=0.35, color=HEX_AMBER, label="FN_near (Bỏ sót bệnh) ↓")
    for b, v in zip(b_tp, tp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=HEX_GREEN)
    for b, v in zip(b_fn, fn_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=HEX_AMBER)
    ax.annotate("TP tăng 4,0×\n(FN giảm 30 ca)", xy=(0.81, 45), xytext=(0.15, 110),
                arrowprops=dict(arrowstyle="->", color=HEX_GREEN, lw=1.8),
                fontsize=9.5, fontweight="bold", color=HEX_GREEN,
                bbox=dict(boxstyle="round,pad=0.3", fc="#E8F6EF", ec=HEX_GREEN))
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 170)
    ax.set_ylabel("Số ca bệnh trên 300 CXRs test", fontsize=9.5)
    ax.set_title("An toàn phát hiện bệnh lý trên Qwen2.5-VL-7B", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_chart_5_medxpert(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: SLAKE J vs MedXpertQA-MM
    ax = axes[0]
    labels = ["SLAKE J (45 nhóm)\nB-R vs CCoT", "MedXpertQA-MM 3B\n(1.382 nhóm)", "MedXpertQA-MM 7B\n(200 nhóm, B-R)"]
    br_vals = [77.78, 21.35, 23.50]
    ccot_vals = [82.22, 21.49, 0.0]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, br_vals, width=w, color=HEX_BLUE, label="B-R Acc_help(J) (%)")
    b2 = ax.bar(x[:2] + w / 2, ccot_vals[:2], width=w, color=HEX_TEAL, label="CCoT Acc_help(J) (%)")
    ax.axhline(20.0, color=HEX_RED, ls="--", lw=1.4, label="Mức đoán ngẫu nhiên 5 đáp án (20%)")
    for b, v in zip(b1, br_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_NAVY)
    for b, v in zip(b2, ccot_vals[:2]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 98)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax.set_title("Acc_help(J): Tập đóng SLAKE vs Thi chuyên khoa", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: Latency & KUG trade-off on MedXpertQA-MM 3B
    ax = axes[1]
    m_labs = ["B-R\n(MedXpertQA-MM)", "CCoT / UnifiedHybrid\n(MedXpertQA-MM)"]
    lats = [206.4, 963.4]
    cols = [HEX_BLUE, HEX_RED]
    bars = ax.bar(m_labs, lats, color=cols, width=0.48)
    for b, v in zip(bars, lats):
        ax.text(b.get_x() + b.get_width() / 2, v + 22, f"{v:.1f} ms", ha="center", va="bottom", fontsize=10, fontweight="bold", color=HEX_NAVY)
    ax.annotate("Chậm hơn 4,67×\nnhưng ΔAcc = +0,14 pp\n(CI [-1,52; +1,74])", xy=(1, 963), xytext=(0.02, 700),
                arrowprops=dict(arrowstyle="->", color=HEX_RED, lw=1.8),
                fontsize=9, fontweight="bold", color=HEX_RED,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FDECEC", ec=HEX_RED))
    ax.set_ylim(0, 1150)
    ax.set_ylabel("Độ trễ trung bình (ms/mẫu, A100)", fontsize=9.5)
    ax.set_title("Chi phí độ trễ của CCoT trên 4.146 mẫu J", fontsize=11, fontweight="bold", color=HEX_NAVY)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def build_chart_6_showdown(path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), dpi=300)
    fig.patch.set_facecolor("white")

    models = ["B-R\n(KG thô)", "BiomedCLIP-CRAG\n(Training-free)", "B-S_SFT\n(LoRA SFT)", "RAG_DPO\n(Decisive DPO)"]
    acc_0 = [86.96, 86.96, 86.96, 68.70]
    acc_n = [76.52, 85.22, 85.22, 68.70]
    cfr_n = [14.00, 5.00, 2.00, 1.27]
    fn_n = [7, 5, 12, 29]

    # Left: Acc_0 vs Acc_near
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w / 2, acc_0, width=w, color=HEX_BLUE, alpha=0.75, label="Acc_0(V) Clean ↑")
    b2 = ax.bar(x + w / 2, acc_n, width=w, color=[HEX_GREY, HEX_GREEN, HEX_TEAL, HEX_RED], label="Acc_near(V) Dưới nhiễu ↑")
    for b, v in zip(b1, acc_0):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=HEX_BLUE)
    for b, v in zip(b2, acc_n):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5)
    ax.set_title("Độ chính xác V (cùng A100 bf16, SLAKE N=480)", fontsize=10.8, fontweight="bold", color=HEX_NAVY)
    ax.legend(loc="lower left", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: FN_near (False Negatives) & CFR_near
    ax = axes[1]
    cols_fn = [HEX_GREY, HEX_GREEN, HEX_AMBER, HEX_RED]
    bars = ax.bar(models, fn_n, width=0.52, color=cols_fn)
    for b, fn, cfr in zip(bars, fn_n, cfr_n):
        ax.text(b.get_x() + b.get_width() / 2, fn + 0.8, f"FN={fn}\n(CFR {cfr:.1f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_NAVY)
    ax.set_ylim(0, 36)
    ax.set_ylabel("Số ca bỏ sót bệnh lý FN_near ↓ (thấp = an toàn)", fontsize=9.2)
    ax.set_title("An toàn Âm tính giả (FN_near): Training-free đạt kết quả tốt nhất", fontsize=10.8, fontweight="bold", color=HEX_NAVY)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


# ============================================================================
# 2. PPTX HELPERS
# ============================================================================

def set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(11.6), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Arial"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.74), Inches(11.6), Inches(0.32))
        stf = sb.text_frame
        stf.word_wrap = True
        stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.font.name = "Arial"
        sp.font.size = Pt(11.5)
        sp.font.color.rgb = C_GREY

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_top = 0
    fp = ftf.paragraphs[0]
    fp.text = "CKA-MedVQA · Báo cáo Tiến độ Mở rộng Quy mô, Domain Calibration, 7B & Đối chứng 3 Hướng tiếp cận (A100-80GB bf16)"
    fp.font.name = "Arial"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_GREY

    pg = slide.shapes.add_textbox(Inches(12.0), Inches(7.12), Inches(0.8), Inches(0.28))
    ptf = pg.text_frame
    ptf.margin_left = ptf.margin_top = 0
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"{page_num} / 12"
    pp.font.name = "Arial"
    pp.font.size = Pt(10)
    pp.font.bold = True
    pp.font.color.rgb = C_NAVY


def add_card(slide, x, y, w, h, title: str = "", bullets: list[str] | None = None,
             bg_color: RGBColor = C_CARD, border_color: RGBColor = C_BORDER,
             title_color: RGBColor = C_NAVY, font_size: int = 11.5):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = bg_color
    shape.line.color.rgb = border_color
    shape.line.width = Pt(1.2)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.14)
    tf.margin_bottom = Inches(0.12)

    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = "Arial"
        p.font.size = Pt(font_size + 1.5)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.space_after = Pt(6)
        first = False

    for b in (bullets or []):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = f"•  {b}"
        p.font.name = "Arial"
        p.font.size = Pt(font_size)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(5)
    return shape


def add_kpi(slide, x, y, w, h, label: str, val: str, sub: str, accent: RGBColor = C_BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = C_CARD
    box.line.color.rgb = accent
    box.line.width = Pt(1.8)

    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.10)

    p0 = tf.paragraphs[0]
    p0.text = label
    p0.font.name = "Arial"
    p0.font.size = Pt(10)
    p0.font.bold = True
    p0.font.color.rgb = C_GREY

    p1 = tf.add_paragraph()
    p1.text = val
    p1.font.name = "Arial"
    p1.font.size = Pt(20)
    p1.font.bold = True
    p1.font.color.rgb = accent
    p1.space_before = Pt(3)
    p1.space_after = Pt(2)

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.name = "Arial"
    p2.font.size = Pt(9.5)
    p2.font.color.rgb = C_DARK


def add_table(slide, x, y, w, h, headers: list[str], rows: list[list[str]], highlight_row: int | None = None, font_size: int = 10.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, htxt in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = htxt
        p.font.name = "Arial"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT

    for ri, row in enumerate(rows):
        is_hl = (highlight_row is not None and ri == highlight_row)
        bg = C_LIGHT_GREEN if is_hl else (C_CARD if ri % 2 == 0 else C_BG)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = "Arial"
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or (ci == 0)
            p.font.color.rgb = C_NAVY if is_hl else C_DARK
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
    return tbl_shape


# ============================================================================
# 3. BUILD 12 SLIDES
# ============================================================================

def build_presentation() -> None:
    c1 = IMG_DIR / "c1_scale_comparison.png"
    c2 = IMG_DIR / "c2_domain_calibration.png"
    c3 = IMG_DIR / "c3_vindr_test_and_boot.png"
    c4 = IMG_DIR / "c4_qwen7b_transfer.png"
    c5 = IMG_DIR / "c5_medxpert_ccot_reality.png"
    c6 = IMG_DIR / "c6_3way_showdown_slake.png"

    build_chart_1_scale(c1)
    build_chart_2_calibration(c2)
    build_chart_3_vindr_test(c3)
    build_chart_4_7b_transfer(c4)
    build_chart_5_medxpert(c5)
    build_chart_6_showdown(c6)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------- SLIDE 1: COVER ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_NAVY)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.35), Inches(13.333), Inches(2.15))
    band.fill.solid()
    band.fill.fore_color.rgb = C_BG
    band.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.75), Inches(0.85), Inches(11.8), Inches(3.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "BÁO CÁO TIẾN ĐỘ KHÓA LUẬN TỐT NGHIỆP · CKA-MedVQA"
    p0.font.name = "Arial"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    p1 = tf.add_paragraph()
    p1.text = "Mở rộng Quy mô 2 Trục, Domain Calibration,\nKiểm chứng Chéo 7B & Đối chứng 3 Hướng tiếp cận"
    p1.font.name = "Arial"
    p1.font.size = Pt(31)
    p1.font.bold = True
    p1.font.color.rgb = C_WHITE
    p1.space_before = Pt(14)
    p1.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "Phần cứng đồng nhất: NVIDIA A100-SXM4-80GB (bfloat16) · Backbones: Qwen2.5-VL-3B & 7B · 2.000× Image-Cluster Bootstrap"
    p2.font.name = "Arial"
    p2.font.size = Pt(13)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    p3 = tf.add_paragraph()
    p3.text = "Nhóm thực hiện: [Điền tên thành viên nhóm]   |   GVHD: [Điền tên GVHD]   |   12/2026"
    p3.font.name = "Arial"
    p3.font.size = Pt(12.5)
    p3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    p3.space_before = Pt(18)

    add_kpi(s, 0.70, 5.62, 2.80, 1.50, "QUY MÔ MỞ RỘNG", "2.882 ảnh", "8.646 mẫu test (×45,7 ảnh SLAKE)", C_BLUE)
    add_kpi(s, 3.75, 5.62, 2.80, 1.50, "AUTO ROUTER", "100,00%", "8.646 / 8.646 mẫu (0 nhãn oracle)", C_TEAL)
    add_kpi(s, 6.80, 5.62, 2.80, 1.50, "VINDR-CXR CFR_near", "1,01%", "Giảm −28,86 pp vs B-R (1.500 CXR)", C_GREEN)
    add_kpi(s, 9.85, 5.62, 2.80, 1.50, "AN TOÀN FN_near", "5 vs 12 / 29", "Thấp hơn 2,4× SFT & 5,8× DPO", C_AMBER)

    # ---------- SLIDE 2: CONTEXT & 3 OPEN GAPS ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Bối cảnh & 3 Vấn đề cần giải quyết sau đợt SLAKE", "Chuyển từ kiểm chứng tập nhỏ sang xác thực quy mô lớn và đối chứng công bằng trên cùng A100 bf16", 2)

    add_card(s, 0.55, 1.25, 3.9, 5.45, "1. Quy mô nhỏ & thiếu nhãn bác sĩ",
             [
                 "SLAKE test chỉ có 63 ảnh duy nhất (115 nhóm V, 45 nhóm J từ vựng đóng 37 đáp án).",
                 "premise_label = null (chưa có nhãn bác sĩ X-quang cho sự tồn tại bệnh lý).",
                 "Giải quyết: Mở rộng sang VinDr-CXR (1.500 CXR đồng thuận ≥ 2 bác sĩ) và MedXpertQA-MM (1.382 MCQ).",
             ], bg_color=C_CARD, border_color=C_BLUE, title_color=C_BLUE, font_size=12)

    add_card(s, 4.72, 1.25, 3.9, 5.45, "2. Phụ thuộc Oracle & Domain Shift",
             [
                 "Bản trước rẽ nhánh cứng theo nhãn task_type (V/J) có sẵn của dataset.",
                 "Chưa biết ngưỡng BiomedCLIP (0,28/0,38) có giữ vững khi đổi miền ảnh & lên mô hình 7B không.",
                 "Giải quyết: Xây Task-Agnostic Unified Router, Domain Calibration trên dev, và kiểm chứng zero-shot lên Qwen2.5-VL-7B.",
             ], bg_color=C_CARD, border_color=C_TEAL, title_color=C_TEAL, font_size=12)

    add_card(s, 8.89, 1.25, 3.9, 5.45, "3. Chưa đối chứng đồng nhất 3 hướng tiếp cận",
             [
                 "Trước đây AG chạy T4 fp16 còn SFT chạy L4 bf16, chưa có đối chứng RAG-DPO.",
                 "Cần kiểm chứng trực tiếp xem Preference Alignment (DPO trên decisive pairs) có khắc phục lỗi FN của SFT không.",
                 "Giải quyết: Chạy đồng nhất BiomedCLIP-CRAG vs B-S_SFT vs RAG_DPO trên cùng A100-80GB bf16.",
             ], bg_color=C_CARD, border_color=C_GREEN, title_color=C_GREEN, font_size=12)

    # ---------- SLIDE 3: ARCHITECTURE & SCALE ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Kiến trúc Unified Hybrid & Mở rộng Quy mô 2 Trục (×45,7 ảnh)", "Loại bỏ hoàn toàn nhãn oracle task_type; dữ liệu chống trùng lặp ảnh 0% giữa dev/test", 3)

    add_card(s, 0.55, 1.18, 12.23, 1.65, "Luồng xử lý Unified Hybrid (Task-Agnostic Router: 8.646 / 8.646 = 100,00% chính xác)",
             [
                 "Đầu vào (Ảnh I + Câu hỏi q + Tri thức K) → Unified Router (chỉ đọc q & answer_choices, 0 đọc nhãn oracle).",
                 "Nhánh V (Thị giác nhị phân, VinDr-CXR): BiomedCLIP-CRAG (Entropy Gate τ=0,35 + BiomedCLIP Filter + Contrastive Decoding).",
                 "Nhánh J (Trắc nghiệm lâm sàng, MedXpertQA-MM): CCoT 2 bước (Sinh Scene Graph 64 token từ ảnh → Đối chiếu K).",
             ], bg_color=C_LIGHT_BLUE, border_color=C_BLUE, title_color=C_NAVY, font_size=11.5)

    s.shapes.add_picture(str(c1), Inches(0.55), Inches(2.98), width=Inches(8.55))

    add_card(s, 9.28, 2.98, 3.50, 3.95, "Kiểm toán Dữ liệu Mở rộng",
             [
                 "VinDr-CXR (V): 67.914 nhãn bác sĩ → đồng thuận ≥ 2 bác sĩ. dev=900 (300 ảnh), test=4.500 (1.500 ảnh: 756 dương, 744 âm).",
                 "Knear thật: ghi chú bệnh lý ngực khác vắng mặt trên ảnh (premise_label = absent_on_image).",
                 "MedXpertQA-MM (J): 1.581 câu đơn ảnh 5 lựa chọn → dev=597 (199 ảnh), test=4.146 (1.382 ảnh).",
                 "SHA-256 + dHash thật, 28/28 unit tests passed.",
             ], bg_color=C_CARD, border_color=C_BORDER, title_color=C_NAVY, font_size=10.5)

    # ---------- SLIDE 4: DOMAIN CALIBRATION ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Phát hiện Domain Shift & Domain Calibration trên VinDr-CXR dev", "Hiệu chỉnh ngưỡng BiomedCLIP hoàn toàn trên dev (N=900, 300 CXRs) — không rò rỉ tập test", 4)

    s.shapes.add_picture(str(c2), Inches(0.55), Inches(1.18), width=Inches(12.23))

    add_card(s, 0.55, 5.75, 5.95, 1.22, "Nguyên nhân ngưỡng SLAKE (0,28/0,38) bị trượt",
             [
                 "Trên VinDr-CXR, cả ảnh và Knear đều thuộc vùng ngực nên điểm cosine cao hơn hẳn (Knear p50=0,379, p90=0,417) → ngưỡng 0,28 để lọt >90% Knear.",
             ], bg_color=C_LIGHT_AMBER, border_color=C_AMBER, title_color=C_AMBER, font_size=10.8)

    add_card(s, 6.75, 5.75, 6.03, 1.22, "Cấu hình tối ưu lựa chọn trên dev: tau_low=0,44, tau_high=0,50, α=1,0",
             [
                 "Kéo CFR_near từ 27,52% → 0,67% (CFR_irrel = 0,00%), giảm FN_near 126 → 91, chạy nhanh hơn B-R (122,4s vs 128,8s).",
             ], bg_color=C_LIGHT_GREEN, border_color=C_GREEN, title_color=C_GREEN, font_size=10.8)

    # ---------- SLIDE 5: VINDR-CXR TEST ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Kết quả Trục V — VinDr-CXR test (N = 4.500, 1.500 CXRs đồng thuận bác sĩ)", "Giảm 96,6% tỷ lệ lật sai CFR_near, giảm 192 ca bỏ sót bệnh lý và nhanh hơn B-R", 5)

    s.shapes.add_picture(str(c3), Inches(0.55), Inches(1.18), width=Inches(12.23))

    add_table(s, 0.55, 5.45, 12.23, 1.55,
              ["Mô hình (A100 bf16)", "Acc_0(V)", "Acc_irrel", "Acc_near", "CFR_irrel", "CFR_near", "FN_near ↓", "TP_near ↑", "Độ trễ (ms)"],
              [
                  ["B-R (KG thô)", "46,20%", "44,47%", "45,80%", "19,34%", "29,87%", "668", "88", "141,4"],
                  ["B-F (Lọc từ khóa)", "46,20%", "46,20%", "47,93%", "0,00%", "16,59%", "574", "182", "139,4"],
                  ["UH_Uncal (0,28/0,38)", "46,20%", "46,73%", "47,47%", "3,90%", "18,90%", "473", "283", "218,3"],
                  ["UH_Cal (0,44/0,50)", "46,20%", "46,20%", "46,13%", "0,00%", "1,01%", "476", "280 (×3,18)", "136,3"],
              ], highlight_row=3, font_size=9.8)

    # ---------- SLIDE 6: QWEN2.5-VL-7B TRANSFER ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Kiểm chứng Chéo Backbone: Qwen2.5-VL-7B-Instruct (Zero-Shot Transfer)", "Giữ nguyên ngưỡng 0,44/0,50 từ 3B sang 7B (VinDr-CXR N=900 / 300 CXRs, không chỉnh lại)", 6)

    s.shapes.add_picture(str(c4), Inches(0.55), Inches(1.18), width=Inches(12.23))

    add_card(s, 0.55, 5.45, 12.23, 1.52, "Kết luận kiểm chứng chéo 3B → 7B (Paired Bootstrap 2.000×, 300 cụm CXR)",
             [
                 "Xung đột tri thức vẫn nghiêm trọng trên 7B: B-R bị CFR_near = 20,78%, CFR_irrel = 14,94% và chỉ phát hiện 10 ca TP_near (FN=143).",
                 "Qwen7B_CRAG_Cal bảo toàn 100% độ chính xác (Acc_0 = Acc_irrel = Acc_near = 51,33%), giảm CFR_near −19,48 pp (CI [-26,28; -12,68]) và CFR_irrel −14,94 pp (CI [-20,83; -9,42]).",
                 "Tăng số ca phát hiện đúng bệnh lý TP_near lên 4,0× (10 → 40) và nhanh hơn B-R (136,0 ms vs 137,8 ms) → ngưỡng lọc có tính độc lập với backbone.",
             ], bg_color=C_LIGHT_GREEN, border_color=C_GREEN, title_color=C_NAVY, font_size=10.8)

    # ---------- SLIDE 7: MEDXPERTQA-MM HONEST FINDING ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Kết quả Trục J — MedXpertQA-MM (N = 4.146 trên 3B & N = 600 trên 7B)", "Phát hiện âm tính quan trọng: CCoT không lặp lại mức +22,22 pp trên câu hỏi thi chuyên khoa khó", 7)

    s.shapes.add_picture(str(c5), Inches(0.55), Inches(1.18), width=Inches(12.23))

    add_card(s, 0.55, 5.38, 6.0, 1.60, "Bằng chứng định lượng (1.382 cụm ảnh, 2.000× Bootstrap)",
             [
                 "3B: B-R đạt Acc_help=21,35% (KUG=−0,87) vs CCoT đạt 21,49% (KUG=+0,14; Δ=+0,14 pp, CI [−1,52; +1,74] — không có ý nghĩa thống kê).",
                 "CCoT chỉ giảm nhẹ số ca lật hại j_harmed (62 → 46) nhưng tăng độ trễ 4,67× (206 → 963 ms).",
             ], bg_color=C_LIGHT_RED, border_color=C_RED, title_color=C_RED, font_size=10.5)

    add_card(s, 6.78, 5.38, 6.0, 1.60, "Ý nghĩa khoa học & Quyết định kiến trúc",
             [
                 "Ngay cả Qwen2.5-VL-7B cũng chỉ đạt 21,0% → 23,5% (+2,5 pp) với gợi ý theo hệ cơ quan.",
                 "Khẳng định bài học CLINHALLU (EMNLP 2026): MedXpertQA-MM cần kho RAG bệnh học chi tiết thay vì CCoT thuần trên 3B → tránh đặt cược sai vào CCoT.",
             ], bg_color=C_LIGHT_BLUE, border_color=C_BLUE, title_color=C_NAVY, font_size=10.5)

    # ---------- SLIDE 8: 3-WAY SHOWDOWN DESIGN ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Thiết kế Đối chứng Công bằng 3 Hướng tiếp cận trên cùng A100 bf16", "So sánh tương đương trên SLAKE (train 1.560 → test 480, 63 cụm ảnh, cùng mô hình nền và độ chính xác số học)", 8)

    add_card(s, 0.55, 1.35, 3.88, 5.30, "Hướng tiếp cận 1 · Training-Free\nBiomedCLIP-CRAG",
             [
                 "Chi phí huấn luyện: $0 (0 tham số cập nhật).",
                 "Không chạm vào trọng số VLM → bảo toàn tuyệt đối phân phối gốc K0.",
                 "3 tầng bảo vệ: Entropy Gate (0,35) + BiomedCLIP Filter (0,28/0,38) + Contrastive Decoding (0,5).",
                 "Không yêu cầu tập dữ liệu fine-tune nội miền.",
             ], bg_color=C_LIGHT_GREEN, border_color=C_GREEN, title_color=C_GREEN, font_size=11.5)

    add_card(s, 4.72, 1.35, 3.88, 5.30, "Hướng tiếp cận 2 · Fine-Tuning\nSame-Data Multi-Context SFT (B-S)",
             [
                 "LoRA r=16, α=32 trên đúng 252 tầng Linear của text decoder (khóa visual & lm_head).",
                 "Huấn luyện 2 epoch trên 1.560 mẫu SLAKE train (avg_loss: 0,203 → 0,060, 1.232s A100).",
                 "Học tối ưu Cross-Entropy trên cả V (K0/Kirrel/Knear) và J (K0/Kirrel/Khelp).",
                 "Đo đánh đổi thực tế trên cùng A100 bf16.",
             ], bg_color=C_LIGHT_BLUE, border_color=C_BLUE, title_color=C_BLUE, font_size=11.5)

    add_card(s, 8.89, 1.35, 3.88, 5.30, "Hướng tiếp cận 3 · Preference Alignment\nRAG-DPO trên Decisive Pairs",
             [
                 "Lấy cảm hứng từ STLLaVA-Med (ACL 2025) & TUNE (2026): khai thác 238 decisive conflict pairs (K0 ≠ Kk) trên train.jsonl (0 nhãn bác sĩ mới).",
                 "Exact binary DPO (β=0,2) dùng disable_adapter() cho π_ref, trọng số 2× trên decisive pairs + SFT anchor trên K0 & J.",
                 "Huấn luyện 2 epoch (avg_loss: 0,533 → 0,214, 1.683s A100).",
             ], bg_color=C_LIGHT_AMBER, border_color=C_AMBER, title_color=C_AMBER, font_size=11.5)

    # ---------- SLIDE 9: 3-WAY SHOWDOWN RESULTS ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Kết quả Đối chứng 3 Hướng tiếp cận (SLAKE test, N = 480, cùng A100 bf16)", "Phương pháp Training-free BiomedCLIP-CRAG đạt cân bằng tối ưu giữa An toàn FN, Độ bền vững và Chi phí", 9)

    s.shapes.add_picture(str(c6), Inches(0.55), Inches(1.15), width=Inches(12.23))

    add_table(s, 0.55, 5.35, 12.23, 1.65,
              ["Mô hình (A100 bf16)", "Train", "Acc_0(V)", "Acc_near(V)", "CFR_near", "FN_near ↓", "Acc_help(J)", "KUG(pp)", "Độ trễ (ms)"],
              [
                  ["B-R (KG thô)", "$0", "86,96%", "76,52%", "14,00%", "7", "75,56%", "+2,22", "193,2"],
                  ["BiomedCLIP-CRAG", "$0", "86,96%", "85,22% (+8,70*)", "5,00% (−9,00*)", "5 (Thấp nhất)", "75,56%", "+2,22", "221,8"],
                  ["B-S_SFT (LoRA)", "1.232s", "86,96%", "85,22% (+8,70*)", "2,00% (−12,00*)", "12 (×2,4)", "91,11%", "+2,22", "275,4"],
                  ["RAG_DPO (Decisive)", "1.683s", "68,70%", "68,70% (−7,83)", "1,27% (−12,73*)", "29 (×5,8)", "93,33%", "0,00", "284,7"],
              ], highlight_row=1, font_size=9.8)

    # ---------- SLIDE 10: CONTRIBUTIONS & LIMITATIONS ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Tổng hợp 4 Đóng góp Học thuật & Giới hạn Trung thực", "Tổng kết các phát hiện đã được kiểm định thống kê và xác định rõ phạm vi nghiên cứu", 10)

    add_card(s, 0.55, 1.25, 6.0, 5.60, "4 Đóng góp đã chứng minh bằng số liệu",
             [
                 "1. Mở rộng giao thức chẩn đoán chống rò rỉ (SHA-256/dHash, 28 unit tests) sang 2.882 ảnh duy nhất (8.646 mẫu), có 1.500 CXR đồng thuận bác sĩ thật (premise_label thật).",
                 "2. BiomedCLIP-CRAG + Domain Calibration + Auto Router (100%): giảm CFR_near 29,87% → 1,01% (−28,86 pp), giảm 192 ca bỏ sót FN_near và nhanh hơn B-R (136,3 ms vs 141,4 ms).",
                 "3. Tổng quát hóa Zero-Shot xuyên backbone 3B → 7B: bảo toàn 100% Acc (51,33%), CFR_near = 1,30%, tăng 4,0× ca phát hiện đúng bệnh lý.",
                 "4. Đối chứng công bằng 3 hướng tiếp cận trên cùng A100 bf16: chứng minh Training-free an toàn FN gấp 2,4× SFT và 5,8× RAG-DPO (tránh suy giảm do thiên lệch âm tính trên tập nhỏ).",
             ], bg_color=C_LIGHT_GREEN, border_color=C_GREEN, title_color=C_GREEN, font_size=11.3)

    add_card(s, 6.78, 1.25, 6.0, 5.60, "Giới hạn Trung thực (Nêu rõ khi bảo vệ)",
             [
                 "1. Trần năng lực thị giác gốc trên CXR bệnh viện thật còn hạn chế (Acc_0 = 46,2% ở 3B; 51,3% ở 7B) — cổng lọc chống lật sai hiệu quả nhưng không thay thế pre-training y tế chuyên sâu.",
                 "2. Trên MedXpertQA-MM, cả 3B lẫn 7B đều tiệm cận mức ngẫu nhiên (~21–23,5%) khi thiếu kho RAG bệnh học chi tiết theo từng bệnh lý.",
                 "3. RAG-DPO suy giảm hiệu năng do thiên lệch âm tính trên tập nhỏ SLAKE (1.560 mẫu) — cần tập cặp lớn hơn hoặc chuẩn hóa DPO cẩn thận nếu tiếp tục nghiên cứu.",
                 "4. Chưa có bác sĩ lâm sàng thẩm định đầu ra cuối cùng → định vị rõ ở mức nghiên cứu kỹ thuật & đánh giá benchmark, không tuyên bố an toàn lâm sàng.",
             ], bg_color=C_LIGHT_AMBER, border_color=C_AMBER, title_color=C_AMBER, font_size=11.3)

    # ---------- SLIDE 11: THESIS LOCK-IN & COMPLETION PLAN ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_BG)
    add_header(s, "Chốt Phạm vi Khóa luận & Kế hoạch Hoàn thiện", "Toàn bộ thực nghiệm lõi đã hoàn tất và sao lưu (223 MB trên Drive) — sẵn sàng viết khóa luận 5 chương", 11)

    add_card(s, 0.55, 1.30, 12.23, 2.25, "Cấu trúc 5 Chương Khóa luận đã đủ 100% số liệu",
             [
                 "Chương 1–2 (Mở đầu & Tổng quan): Đặt vấn đề Knowledge-to-Visual Conflict; đối chiếu 23 bài báo chuẩn (gồm CLINHALLU, CEBaG, TUNE, VCD, PAI, CCoT, CRAG, BiomedCLIP).",
                 "Chương 3 (Phương pháp & Giao thức): Anti-leakage benchmark (SLAKE + VinDr-CXR + MedXpertQA-MM), BiomedCLIP-CRAG + Domain Calibration + Auto Router, và đối chiếu SFT / RAG-DPO.",
                 "Chương 4–5 (Thực nghiệm & Kết luận): Trọn bộ bảng số liệu T4/L4/A100, kiểm định Bootstrap 2.000×, kiểm chứng chéo 7B, đối chứng 3 hướng tiếp cận và giới hạn trung thực.",
             ], bg_color=C_CARD, border_color=C_BLUE, title_color=C_NAVY, font_size=11.3)

    add_card(s, 0.55, 3.85, 3.88, 2.95, "Giai đoạn A (Tuần 1–2)\nCasebook & Đóng gói Repo",
             [
                 "Trích xuất Casebook lỗi định tính trực quan trên ảnh X-quang VinDr-CXR (ca cứu thành công vs ca còn sai).",
                 "Đẩy đầy đủ code, manifest, CSV tổng hợp và REPRODUCE.md sạch lên GitHub.",
             ], bg_color=C_LIGHT_BLUE, border_color=C_BLUE, title_color=C_BLUE, font_size=11)

    add_card(s, 4.72, 3.85, 3.88, 2.95, "Giai đoạn B (Tuần 3–4)\nHoàn thiện Bản thảo 5 Chương",
             [
                 "Viết đầy đủ 5 chương khóa luận bám sát số liệu đã kiểm toán.",
                 "Gửi GVHD phản biện bố cục, bảng biểu và lập luận khoa học.",
             ], bg_color=C_LIGHT_GREEN, border_color=C_GREEN, title_color=C_GREEN, font_size=11)

    add_card(s, 8.89, 3.85, 3.88, 2.95, "Giai đoạn C (Tuần 5)\nChỉnh sửa & Bảo vệ",
             [
                 "Chỉnh sửa theo góp ý của GVHD.",
                 "Hoàn thiện slide bảo vệ hội đồng (15 phút) và bộ Q&A phản biện.",
             ], bg_color=C_LIGHT_AMBER, border_color=C_AMBER, title_color=C_AMBER, font_size=11)

    # ---------- SLIDE 12: THANK YOU ----------
    s = prs.slides.add_slide(blank)
    set_bg(s, C_NAVY)
    tb = s.shapes.add_textbox(Inches(1.0), Inches(2.25), Inches(11.333), Inches(3.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = "Thank You"
    p0.font.name = "Arial"
    p0.font.size = Pt(54)
    p0.font.bold = True
    p0.font.color.rgb = C_WHITE

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = "Q & A — Trao đổi & Nhận góp ý từ Giảng viên Hướng dẫn"
    p1.font.name = "Arial"
    p1.font.size = Pt(18)
    p1.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    p1.space_before = Pt(16)

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.text = "CKA-MedVQA  ·  GitHub: github.com/thong7d/cka-med  ·  Artifacts Backup: Google Drive (223 MB)"
    p2.font.name = "Arial"
    p2.font.size = Pt(12.5)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p2.space_before = Pt(28)

    prs.save(OUT_PPTX)
    print(f"Saved {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_presentation()
