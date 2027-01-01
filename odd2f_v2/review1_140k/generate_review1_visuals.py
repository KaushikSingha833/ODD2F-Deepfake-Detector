r"""
Generates publication-grade Review 1 PNG graphs & real forensic visuals
using ONLY 100% REAL measured predictions on the exact same 300 140K test images.
Also exports a real 140K test face + its real DINOv2 attention / Diff-ELA / boundary
visuals for the animated architecture video.
"""

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import sys
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import torch
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score, accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns

BASE_DIR = Path(r"d:\CMP23-89\Model")
V2_DIR = BASE_DIR / "odd2f_v2"
R1_DIR = V2_DIR / "review1_140k"
ASSETS_DIR = R1_DIR / "video_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V2_DIR))
from forensic_utils import compute_diff_ela_map, extract_patch_forensic_grid, pool_forensic_with_attention
from train_residual_v2 import MultiLayerHead, ODD2Fv2ResidualAdapter, SEEDS, slice_batch

plt.rcParams["font.family"] = "DejaVu Sans"


def get_v2_140k_preds(data):
    te_idx = torch.tensor(
        [i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "test" and d == "140K"],
        dtype=torch.long,
    )
    ml_probs, res_probs = [], []
    with torch.no_grad():
        for sd in SEEDS:
            m1 = MultiLayerHead()
            m1.load_state_dict(torch.load(R1_DIR / "checkpoints" / f"ml_140k_seed{sd}.pth", weights_only=True))
            m1.eval()
            b = slice_batch(data, te_idx, "cpu")
            ml_probs.append(torch.softmax(m1(b), dim=1)[:, 1].numpy())

            m2 = ODD2Fv2ResidualAdapter()
            m2.load_state_dict(torch.load(R1_DIR / "checkpoints" / f"res_140k_seed{sd}.pth", weights_only=True))
            m2.eval()
            res_probs.append(torch.softmax(m2(b), dim=1)[:, 1].numpy())

    ty = data["labels"][te_idx].numpy()
    return te_idx, ty, np.mean(ml_probs, axis=0), np.mean(res_probs, axis=0)


def make_metrics_bar(v1, r1):
    labels = ["Accuracy", "ROC-AUC", "Precision", "Recall", "F1-Score"]
    v1_vals = [v1["acc"], v1["auc"], v1["prec"], v1["rec"], v1["f1"]]
    ml_vals = [r1["multilayer"][k] for k in ["acc", "auc", "prec", "rec", "f1"]]
    v2_vals = [r1["odd2f_v2_residual"][k] for k in ["acc", "auc", "prec", "rec", "f1"]]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#111a2e")

    b1 = ax.bar(x - w, v1_vals, w, label="ODD²F 1.0 (MobileNetV3 + ELA + CBAM)", color="#64748b", edgecolor="#94a3b8", linewidth=0.8)
    b2 = ax.bar(x, ml_vals, w, label="DINOv2 Multi-Layer (140K-only, no Diff-ELA)", color="#38bdf8", edgecolor="#7dd3fc", linewidth=0.8)
    b3 = ax.bar(x + w, v2_vals, w, label="ODD²F 2.0 Residual Diff-ELA (140K-only, 5-Seed Ens.)", color="#10b981", edgecolor="#6ee7b7", linewidth=0.8)

    for bars, col in [(b1, "#cbd5e1"), (b2, "#bae6fd"), (b3, "#a7f3d0")]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    # Gain badges on top of ODD²F 2.0 bars
    for i in range(len(labels)):
        gain = v2_vals[i] - v1_vals[i]
        ax.text(x[i] + w, v2_vals[i] + 2.0, f"+{gain:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#34d399")

    ax.set_ylim(78, 102.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold", color="#e2e8f0")
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold", color="#e2e8f0")
    ax.set_title("ODD²F 1.0 vs ODD²F 2.0 — Real 140K Test Set Comparison (n = 300 Unique Faces)", fontsize=13, fontweight="bold", color="#f8fafc", pad=16)
    ax.tick_params(axis="y", colors="#cbd5e1")
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#475569")

    leg = ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    for t in leg.get_texts():
        t.set_color("#e2e8f0")

    plt.tight_layout()
    plt.savefig(R1_DIR / "v1_vs_v2_metrics_140k.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close()


def make_roc_plot(v1, ty, ml_p, v2_p):
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#111a2e")

    curves = [
        ("ODD²F 2.0 Residual Diff-ELA", ty, v2_p, "#10b981", "-", 2.8),
        ("DINOv2 Multi-Layer (no Diff-ELA)", ty, ml_p, "#38bdf8", "--", 2.2),
        ("ODD²F 1.0 (MobileNetV3)", np.array(v1["trues"]), np.array(v1["probs"]), "#f59e0b", ":", 2.3),
    ]
    for name, y, p, col, ls, lw in curves:
        fpr, tpr, _ = roc_curve(y, p)
        auc_v = roc_auc_score(y, p) * 100
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{name} (AUC = {auc_v:.2f}%)")

    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="-.", linewidth=1.1, label="Random Chance (AUC = 50.00%)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate (Real flagged as Fake)", fontsize=11, fontweight="bold", color="#e2e8f0")
    ax.set_ylabel("True Positive Rate (Correctly detected Real)", fontsize=11, fontweight="bold", color="#e2e8f0")
    ax.set_title("Review 1 ROC Curves — Exact Same 300 140K Test Faces", fontsize=12.5, fontweight="bold", color="#f8fafc", pad=12)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(color="#334155", linestyle="--", alpha=0.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#475569")

    leg = ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9.2)
    for t in leg.get_texts():
        t.set_color("#e2e8f0")

    plt.tight_layout()
    plt.savefig(R1_DIR / "v1_vs_v2_roc_140k.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close()


def make_cm_compare(v1, ty, v2_p):
    cm_v1 = np.array(v1["cm"])
    cm_v2 = confusion_matrix(ty, (v2_p >= 0.5).astype(int))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    fig.patch.set_facecolor("#0b1220")

    configs = [
        (axes[0], cm_v1, f"ODD²F 1.0 (MobileNetV3)\nAcc: {v1['acc']:.2f}% | AUC: {v1['auc']:.2f}%", "Blues"),
        (axes[1], cm_v2, f"ODD²F 2.0 (DINOv2 + Diff-ELA)\nAcc: {accuracy_score(ty, (v2_p>=0.5))*100:.2f}% | AUC: {roc_auc_score(ty, v2_p)*100:.2f}%", "Greens"),
    ]
    for ax, cm, title, cmap in configs:
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False,
            xticklabels=["Fake (0)", "Real (1)"],
            yticklabels=["Fake (0)", "Real (1)"],
            annot_kws={"size": 19, "weight": "bold"},
            ax=ax, linewidths=2, linecolor="#0b1220",
        )
        ax.set_title(title, fontsize=11.8, fontweight="bold", color="#f8fafc", pad=12)
        ax.set_xlabel("Predicted Class", fontsize=10.5, fontweight="bold", color="#cbd5e1")
        ax.set_ylabel("Actual Truth", fontsize=10.5, fontweight="bold", color="#cbd5e1")
        ax.tick_params(colors="#e2e8f0", labelsize=10.5)

    plt.suptitle("Side-by-Side Confusion Matrix — Exact Same 300 140K Test Faces", fontsize=13.5, fontweight="bold", color="#f8fafc", y=1.01)
    plt.tight_layout()
    plt.savefig(R1_DIR / "v1_vs_v2_cm_140k.png", dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()


def draw_box(ax, x, y, w, h, text, fc, ec, tc="#f8fafc", fs=9.2, bold=True):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.6)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.28)


def arrow(ax, x1, y1, x2, y2, col="#94a3b8"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=col, linewidth=1.6)
    ax.add_patch(arr)


def make_arch_compare():
    fig, ax = plt.subplots(figsize=(13.2, 6.8))
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#0b1220")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.95, "Architecture Evolution: ODD²F 1.0  →  ODD²F 2.0", ha="center", va="center", fontsize=16, fontweight="bold", color="#f8fafc")

    # Top panel: ODD²F 1.0
    p1 = FancyBboxPatch((0.02, 0.56), 0.96, 0.34, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#131c31", edgecolor="#475569", linewidth=1.5)
    ax.add_patch(p1)
    ax.text(0.04, 0.87, "ODD²F 1.0 (Legacy Baseline — 88.00% Acc / 95.73% AUC on 140K)", fontsize=11.5, fontweight="bold", color="#fca5a5")

    draw_box(ax, 0.04, 0.66, 0.11, 0.14, "Input Face\n224×224×3", "#1e293b", "#64748b")
    draw_box(ax, 0.19, 0.74, 0.16, 0.10, "RGB MobileNetV3\n(ImageNet 1.2M)", "#1e293b", "#f87171")
    draw_box(ax, 0.19, 0.60, 0.16, 0.10, "Single-Q ELA\n|x − J₉₅| → MobileNet", "#1e293b", "#fb923c")
    draw_box(ax, 0.39, 0.74, 0.14, 0.10, "CBAM (960×1×1)\n⚠ Degenerate Spatial", "#3b1d22", "#f87171", fs=8.0)
    draw_box(ax, 0.39, 0.60, 0.14, 0.10, "CBAM (960×1×1)\n⚠ No Spatial Focus", "#3b1d22", "#fb923c", fs=8.0)
    draw_box(ax, 0.57, 0.66, 0.15, 0.14, "Naive Concat\n(1920-d)\nNo Reliability Gate", "#1e293b", "#94a3b8", fs=8.6)
    draw_box(ax, 0.76, 0.66, 0.10, 0.14, "MLP Head\n512→256→2", "#1e293b", "#94a3b8", fs=8.6)
    draw_box(ax, 0.89, 0.66, 0.075, 0.14, "REAL /\nFAKE", "#2c1e28", "#f87171", fs=9.2)

    for (x1, y1, x2, y2) in [
        (0.15, 0.75, 0.19, 0.79), (0.15, 0.71, 0.19, 0.65),
        (0.35, 0.79, 0.39, 0.79), (0.35, 0.65, 0.39, 0.65),
        (0.53, 0.79, 0.57, 0.75), (0.53, 0.65, 0.57, 0.71),
        (0.72, 0.73, 0.76, 0.73), (0.86, 0.73, 0.89, 0.73),
    ]:
        arrow(ax, x1, y1, x2, y2, "#94a3b8")

    # Bottom panel: ODD²F 2.0
    p2 = FancyBboxPatch((0.02, 0.05), 0.96, 0.46, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor="#0d1b2a", edgecolor="#10b981", linewidth=2.0)
    ax.add_patch(p2)
    ax.text(0.04, 0.48, "ODD²F 2.0 (Proposed — 91.00% Acc / 97.67% AUC on 140K-Only | Cached & 5-Seed Ensemble)", fontsize=11.5, fontweight="bold", color="#6ee7b7")

    draw_box(ax, 0.04, 0.21, 0.105, 0.16, "Input Face\n224×224×3", "#1e293b", "#38bdf8")
    draw_box(ax, 0.175, 0.31, 0.165, 0.13, "Frozen DINOv2\nViT-S/14 (LVD-142M)\nBlocks 6, 9, 12", "#0f2c47", "#38bdf8", fs=8.3)
    draw_box(ax, 0.175, 0.09, 0.165, 0.13, "Multi-Q Diff-ELA\n|x−J₉₅|, |x−J₇₅|,\n|J₉₅−J₇₅| (12×16×16)", "#102f2b", "#10b981", fs=8.1)

    draw_box(ax, 0.375, 0.355, 0.155, 0.085, "Multi-Depth Vec.\nB6+B9+B12+FG (1536-d)", "#0f2c47", "#7dd3fc", fs=7.8)
    draw_box(ax, 0.375, 0.23, 0.155, 0.09, "16×16 Attention Mask\nFG & Boundary Ring", "#1f2a44", "#a78bfa", fs=7.9)
    draw_box(ax, 0.375, 0.09, 0.155, 0.105, "Attn-Masked Pooling\n+ Lightweight CNN\n(ignores empty bg)", "#102f2b", "#34d399", fs=7.9)

    draw_box(ax, 0.565, 0.33, 0.135, 0.11, "Semantic Head\nLN → MLP\n→ sem_logits", "#0f2c47", "#38bdf8", fs=8.1)
    draw_box(ax, 0.565, 0.09, 0.135, 0.11, "Forensic Adapter\nMLP → delta_logits\n(Zero-Init Scale)", "#102f2b", "#10b981", fs=8.1)

    draw_box(ax, 0.735, 0.18, 0.125, 0.18, "Reliability Gate\nα ∈ (0, 1)\nsem + α·Δ_forensic\n(5-Seed Ens.)", "#1e293b", "#facc15", tc="#fef08a", fs=8.1)
    draw_box(ax, 0.885, 0.19, 0.08, 0.16, "REAL /\nFAKE\n+ 4 Maps", "#0d2e24", "#10b981", tc="#6ee7b7", fs=8.8)

    for (x1, y1, x2, y2, c) in [
        (0.145, 0.32, 0.175, 0.37, "#38bdf8"),
        (0.145, 0.25, 0.175, 0.155, "#10b981"),
        (0.34, 0.39, 0.375, 0.395, "#7dd3fc"),
        (0.34, 0.33, 0.375, 0.275, "#a78bfa"),
        (0.34, 0.145, 0.375, 0.145, "#34d399"),
        (0.452, 0.23, 0.452, 0.195, "#a78bfa"),
        (0.53, 0.395, 0.565, 0.385, "#38bdf8"),
        (0.53, 0.145, 0.565, 0.145, "#10b981"),
        (0.70, 0.385, 0.735, 0.30, "#facc15"),
        (0.70, 0.145, 0.735, 0.24, "#facc15"),
        (0.86, 0.27, 0.885, 0.27, "#10b981"),
    ]:
        arrow(ax, x1, y1, x2, y2, c)

    plt.tight_layout()
    plt.savefig(R1_DIR / "v1_vs_v2_arch_compare.png", dpi=220, facecolor=fig.get_facecolor())
    plt.close()


def export_video_assets(data, te_idx, v2_p):
    """Pick a correctly-classified 140K fake face and save its REAL DINOv2 & Diff-ELA maps."""
    # Find a high-confidence fake (label == 0 -> lowest p_real)
    labels = data["labels"][te_idx].numpy()
    fake_pos = np.where(labels == 0)[0]
    best_local = fake_pos[int(np.argmin(v2_p[fake_pos]))]
    global_idx = int(te_idx[best_local])
    img_path = data["paths"][global_idx]
    prob_real = float(v2_p[best_local])
    prob_fake = 1.0 - prob_real

    rgb = Image.open(img_path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    rgb.save(ASSETS_DIR / "input_face.png")

    # Compute real Multi-Q Diff-ELA
    diff_map = compute_diff_ela_map(rgb, size=224)
    grid = extract_patch_forensic_grid(diff_map, grid=16)
    diff_vis = np.clip(np.transpose(diff_map, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    diff_vis = cv2.resize(diff_vis, (256, 256), interpolation=cv2.INTER_CUBIC)
    Image.fromarray(diff_vis).save(ASSETS_DIR / "diff_ela.png")

    # Individual channels
    for ch, name, cmap in [(0, "ela_q95.png", cv2.COLORMAP_INFERNO), (1, "ela_q75.png", cv2.COLORMAP_PLASMA), (2, "ela_slope.png", cv2.COLORMAP_VIRIDIS)]:
        c_arr = np.clip(diff_map[ch] * 255.0, 0, 255).astype(np.uint8)
        c_col = cv2.cvtColor(cv2.applyColorMap(cv2.resize(c_arr, (256, 256)), cmap), cv2.COLOR_BGR2RGB)
        Image.fromarray(c_col).save(ASSETS_DIR / name)

    # Compute real DINOv2 attention heatmap
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    backbone = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager")
    backbone.eval()
    with torch.no_grad():
        inp = proc(images=[rgb], return_tensors="pt")
        out = backbone(pixel_values=inp["pixel_values"], output_attentions=True)
        attn = out.attentions[-1][0, :, 0, 1:].mean(dim=0).numpy().reshape(16, 16)

    a_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    a_up = cv2.resize(a_norm.astype(np.float32), (256, 256), interpolation=cv2.INTER_CUBIC)
    a_heat = cv2.cvtColor(cv2.applyColorMap((np.clip(a_up, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base_np = np.asarray(rgb, dtype=np.uint8)
    attn_ov = cv2.addWeighted(base_np, 0.52, a_heat, 0.48, 0)
    Image.fromarray(attn_ov).save(ASSETS_DIR / "attn_overlay.png")

    b_map = a_norm * (1.0 - a_norm)
    b_norm = (b_map - b_map.min()) / (b_map.max() - b_map.min() + 1e-8)
    b_up = cv2.resize(b_norm.astype(np.float32), (256, 256), interpolation=cv2.INTER_CUBIC)
    b_heat = cv2.cvtColor(cv2.applyColorMap((np.clip(b_up, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA), cv2.COLOR_BGR2RGB)
    b_ov = cv2.addWeighted(base_np, 0.48, b_heat, 0.52, 0)
    Image.fromarray(b_ov).save(ASSETS_DIR / "boundary_overlay.png")

    # 16x16 patch-grid visualization
    grid_img = base_np.copy()
    step = 256 // 16
    for k in range(0, 257, step):
        cv2.line(grid_img, (k, 0), (k, 255), (56, 189, 248), 1)
        cv2.line(grid_img, (0, k), (255, k), (56, 189, 248), 1)
    Image.fromarray(grid_img).save(ASSETS_DIR / "patch_grid.png")

    meta = {
        "image_path": img_path,
        "true_label": "FAKE (140K Test Set)",
        "pred_fake_pct": round(prob_fake * 100, 2),
        "pred_real_pct": round(prob_real * 100, 2),
    }
    with open(ASSETS_DIR / "sample_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Exported real sample video assets:", meta)


def main():
    v1 = json.load(open(R1_DIR / "v1_on_140k.json"))
    r1 = json.load(open(R1_DIR / "results_140k.json"))
    data = torch.load(V2_DIR / "cache" / "features_v2.pt", weights_only=False)
    te_idx, ty, ml_p, v2_p = get_v2_140k_preds(data)

    make_metrics_bar(v1, r1)
    make_roc_plot(v1, ty, ml_p, v2_p)
    make_cm_compare(v1, ty, v2_p)
    make_arch_compare()
    export_video_assets(data, te_idx, v2_p)
    print("All Review 1 graphs & visual assets generated cleanly!")


if __name__ == "__main__":
    main()

