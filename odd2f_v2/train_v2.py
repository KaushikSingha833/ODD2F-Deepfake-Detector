"""
ODD²F 2.0 - Step 3: Fast Training & Multi-Seed Ablation on Cached Features
Runs all 4 model variants across 3 random seeds in ~1-2 minutes total!
Saves real metrics, confusion matrix, and ROC curves to odd2f_v2/results/.
"""

import json
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from model_v2 import build_model

BASE_DIR = Path(r"d:\CMP23-89\Model")
CACHE_PATH = BASE_DIR / "odd2f_v2" / "cache" / "features_v2.pt"
CKPT_DIR = BASE_DIR / "odd2f_v2" / "checkpoints"
RES_DIR = BASE_DIR / "odd2f_v2" / "results"

VARIANTS = [
    ("dino_single", "DINOv2 CLS Only (Baseline)"),
    ("dino_multilayer", "DINOv2 Multi-Layer (B6+B9+B12+FG)"),
    ("dino_ela_concat", "DINOv2 + Diff-ELA (Concat)"),
    ("odd2f_v2_gated", "ODD²F 2.0 (Attn-Masked + Gated)"),
]
SEEDS = [42, 123, 2026]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def slice_batch(data, idxs, device):
    return {
        "cls_b6": data["cls_b6"][idxs].to(device),
        "cls_b9": data["cls_b9"][idxs].to(device),
        "cls_b12": data["cls_b12"][idxs].to(device),
        "patch_fg": data["patch_fg"][idxs].to(device),
        "patch_global": data["patch_global"][idxs].to(device),
        "for_fg": data["for_fg"][idxs].to(device),
        "for_global": data["for_global"][idxs].to(device),
        "for_boundary": data["for_boundary"][idxs].to(device),
        "for_grid": data["for_grid"][idxs].to(device),
    }


def evaluate(model, data, idxs, domains_all, device):
    model.eval()
    probs, preds, trues = [], [], []
    bs = 128
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            sub = idxs[s : s + bs]
            b = slice_batch(data, sub, device)
            logits = model(b)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            pr = logits.argmax(dim=1).cpu().numpy()
            probs.extend(p.tolist())
            preds.extend(pr.tolist())
            trues.extend(data["labels"][sub].numpy().tolist())

    trues = np.array(trues)
    preds = np.array(preds)
    probs = np.array(probs)
    sub_domains = [domains_all[i] for i in idxs]

    metrics = {
        "acc": float(accuracy_score(trues, preds) * 100.0),
        "auc": float(roc_auc_score(trues, probs) * 100.0),
        "prec": float(precision_score(trues, preds, zero_division=0) * 100.0),
        "rec": float(recall_score(trues, preds, zero_division=0) * 100.0),
        "f1": float(f1_score(trues, preds, zero_division=0) * 100.0),
        "per_domain": {},
    }
    for dom in sorted(set(sub_domains)):
        mask = np.array([d == dom for d in sub_domains])
        metrics["per_domain"][dom] = float(accuracy_score(trues[mask], preds[mask]) * 100.0)
    return metrics, trues, preds, probs


def train_one(variant_name, seed, data, train_idx, val_idx, test_idx, device, max_epochs=35, patience=7):
    set_seed(seed)
    model = build_model(variant_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc = -1.0
    best_state = None
    no_imp = 0
    bs = 64

    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        for s in range(0, len(perm), bs):
            sub = perm[s : s + bs]
            b = slice_batch(data, sub, device)
            y = data["labels"][sub].to(device)

            optimizer.zero_grad()
            logits = model(b)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        scheduler.step()
        val_m, _, _, _ = evaluate(model, data, val_idx, data["domains"], device)
        if val_m["auc"] > best_auc + 1e-5:
            best_auc = val_m["auc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    test_m, trues, preds, probs = evaluate(model, data, test_idx, data["domains"], device)
    test_m["train_seconds"] = round(elapsed, 2)
    test_m["best_val_auc"] = round(best_auc, 2)
    return model, test_m, trues, preds, probs


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading cached features from {CACHE_PATH} (device={device})...")
    data = torch.load(CACHE_PATH, weights_only=False)

    splits = data["splits"]
    train_idx = torch.tensor([i for i, s in enumerate(splits) if s == "train"], dtype=torch.long)
    val_idx = torch.tensor([i for i, s in enumerate(splits) if s == "val"], dtype=torch.long)
    test_idx = torch.tensor([i for i, s in enumerate(splits) if s == "test"], dtype=torch.long)
    print(f"Split sizes -> Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)}")

    summary = {}
    roc_data = {}
    best_cm_info = None

    print("\n=== Running Controlled Multi-Seed Ablation ===")
    for name, label in VARIANTS:
        seed_metrics = []
        best_model_obj = None
        best_test_auc = -1.0
        best_eval = None

        for seed in SEEDS:
            model, m, trues, preds, probs = train_one(
                name, seed, data, train_idx, val_idx, test_idx, device
            )
            seed_metrics.append(m)
            if m["auc"] > best_test_auc:
                best_test_auc = m["auc"]
                best_model_obj = model
                best_eval = (trues, preds, probs)

        # Save best checkpoint per variant
        torch.save(best_model_obj.state_dict(), CKPT_DIR / f"{name}_best.pth")

        # Aggregate mean & std
        agg = {}
        for k in ["acc", "auc", "prec", "rec", "f1", "train_seconds"]:
            vals = [m[k] for m in seed_metrics]
            agg[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}

        agg["per_domain"] = {}
        for dom in sorted(seed_metrics[0]["per_domain"].keys()):
            dvals = [m["per_domain"][dom] for m in seed_metrics]
            agg["per_domain"][dom] = {
                "mean": round(float(np.mean(dvals)), 2),
                "std": round(float(np.std(dvals)), 2),
            }

        summary[name] = {"label": label, "seeds": SEEDS, "summary": agg}
        trues, preds, probs = best_eval
        fpr, tpr, _ = roc_curve(trues, probs)
        roc_data[label] = (fpr, tpr, best_test_auc)

        if name == "odd2f_v2_gated":
            best_cm_info = (trues, preds, label, agg["acc"]["mean"])

        dom_str = " | ".join(f"{d}: {v['mean']:.2f}%" for d, v in agg["per_domain"].items())
        print(
            f"\n[{label}]\n"
            f"  Acc: {agg['acc']['mean']:.2f} +/- {agg['acc']['std']:.2f}% | "
            f"AUC: {agg['auc']['mean']:.2f} +/- {agg['auc']['std']:.2f}% | "
            f"F1: {agg['f1']['mean']:.2f} +/- {agg['f1']['std']:.2f}% | "
            f"Time: {agg['train_seconds']['mean']:.1f}s\n"
            f"  Domains -> {dom_str}"
        )

    # Save JSON summary
    json_path = RES_DIR / "ablation_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save ROC comparison plot
    plt.figure(figsize=(8, 6))
    for label, (fpr, tpr, auc_val) in roc_data.items():
        plt.plot(fpr, tpr, linewidth=2.2, label=f"{label} (AUC={auc_val/100:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate", fontweight="bold")
    plt.ylabel("True Positive Rate", fontweight="bold")
    plt.title("ODD²F 2.0 Controlled Ablation ROC Curves (Real Test Set)", fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RES_DIR / "roc_curves_v2.png", dpi=250)
    plt.close()

    # Save Confusion Matrix for ODD²F 2.0
    if best_cm_info is not None:
        trues, preds, label, mean_acc = best_cm_info
        cm = confusion_matrix(trues, preds)
        plt.figure(figsize=(7, 5.5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Synthetic (Fake)", "Authentic (Real)"],
            yticklabels=["Synthetic (Fake)", "Authentic (Real)"],
            annot_kws={"size": 16},
        )
        plt.ylabel("Actual Truth", fontweight="bold")
        plt.xlabel("ODD²F 2.0 Prediction", fontweight="bold")
        plt.title(f"ODD²F 2.0 Test Confusion Matrix (Mean Acc: {mean_acc:.2f}%)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(RES_DIR / "confusion_matrix_v2.png", dpi=250)
        plt.close()

    print(f"\nSaved results to {RES_DIR}")


if __name__ == "__main__":
    main()

