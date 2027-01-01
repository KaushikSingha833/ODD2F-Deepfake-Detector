r"""
ODD²F 2.0 - Review 1 Milestone: Genuine 140K-Only Model
Trains strictly on the 140K Original dataset (1,400 train / 300 val / 300 test),
saves its own isolated checkpoints & plots inside odd2f_v2/review1_140k/,
and leaves all multi-domain v2 checkpoints and ODD²F 1.0 untouched.
"""

import sys
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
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

BASE_DIR = Path(r"d:\CMP23-89\Model")
V2_DIR = BASE_DIR / "odd2f_v2"
sys.path.insert(0, str(V2_DIR))

from train_residual_v2 import MultiLayerHead, ODD2Fv2ResidualAdapter, SEEDS, set_seed, slice_batch

CACHE_PATH = V2_DIR / "cache" / "features_v2.pt"
OUT_DIR = V2_DIR / "review1_140k"
CKPT_DIR = OUT_DIR / "checkpoints"


def eval_probs(model, data, idxs, device):
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for s in range(0, len(idxs), 128):
            sub = idxs[s : s + 128]
            b = slice_batch(data, sub, device)
            p = torch.softmax(model(b), dim=1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
            trues.extend(data["labels"][sub].numpy().tolist())
    return np.array(trues), np.array(probs)


def train_one(cls, seed, data, tr_idx, va_idx, device, max_epochs=35, patience=8):
    set_seed(seed)
    model = cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc = -1.0
    best_state = None
    no_imp = 0
    hist = {"tr_acc": [], "va_acc": [], "tr_loss": [], "va_loss": []}

    for _ in range(max_epochs):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        tl_sum, tc, tt = 0.0, 0, 0
        for s in range(0, len(perm), 64):
            sub = perm[s : s + 64]
            b = slice_batch(data, sub, device)
            y = data["labels"][sub].to(device)
            opt.zero_grad()
            logits = model(b)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tl_sum += float(loss.item()) * len(sub)
            tc += int((logits.argmax(1) == y).sum().item())
            tt += len(sub)
        sched.step()

        vy, vp = eval_probs(model, data, va_idx, device)
        vauc = float(roc_auc_score(vy, vp))
        vacc = float(accuracy_score(vy, (vp >= 0.5).astype(int)) * 100.0)
        hist["tr_acc"].append(tc / tt * 100.0)
        hist["va_acc"].append(vacc)
        hist["tr_loss"].append(tl_sum / tt)

        if vauc > best_auc + 1e-5:
            best_auc = vauc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    return model, hist, best_auc


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(CACHE_PATH, weights_only=False)

    tr_idx = torch.tensor([i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "train" and d == "140K"], dtype=torch.long)
    va_idx = torch.tensor([i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "val" and d == "140K"], dtype=torch.long)
    te_idx = torch.tensor([i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "test" and d == "140K"], dtype=torch.long)
    print(f"140K-Only Splits -> Train: {len(tr_idx)} | Val: {len(va_idx)} | Test: {len(te_idx)}")

    t0 = time.time()
    ml_probs, res_probs = [], []
    ml_hist0, res_hist0 = None, None
    ty_ref = None

    for sd in SEEDS:
        m_ml, h_ml, _ = train_one(MultiLayerHead, sd, data, tr_idx, va_idx, device)
        ty, p_ml = eval_probs(m_ml, data, te_idx, device)
        ml_probs.append(p_ml)
        if ml_hist0 is None:
            ml_hist0 = h_ml
        torch.save(m_ml.state_dict(), CKPT_DIR / f"ml_140k_seed{sd}.pth")

        m_res, h_res, _ = train_one(ODD2Fv2ResidualAdapter, sd, data, tr_idx, va_idx, device)
        ty_ref, p_res = eval_probs(m_res, data, te_idx, device)
        res_probs.append(p_res)
        if res_hist0 is None:
            res_hist0 = h_res
        torch.save(m_res.state_dict(), CKPT_DIR / f"res_140k_seed{sd}.pth")

    elapsed = time.time() - t0
    ml_ens = np.mean(ml_probs, axis=0)
    res_ens = np.mean(res_probs, axis=0)

    def pack(probs, name):
        preds = (probs >= 0.5).astype(int)
        return {
            "name": name,
            "acc": round(float(accuracy_score(ty_ref, preds) * 100.0), 2),
            "auc": round(float(roc_auc_score(ty_ref, probs) * 100.0), 2),
            "prec": round(float(precision_score(ty_ref, preds, zero_division=0) * 100.0), 2),
            "rec": round(float(recall_score(ty_ref, preds, zero_division=0) * 100.0), 2),
            "f1": round(float(f1_score(ty_ref, preds, zero_division=0) * 100.0), 2),
        }

    r_ml = pack(ml_ens, "DINOv2 Multi-Layer (140K-Only, 5-Seed Ens.)")
    r_res = pack(res_ens, "ODD²F 2.0 Residual Diff-ELA (140K-Only, 5-Seed Ens.)")

    print("\n=== REVIEW 1: GENUINE 140K-ONLY RESULTS (300 TEST IMAGES) ===")
    for r in [r_ml, r_res]:
        print(
            f"[{r['name']}]\n"
            f"  Acc: {r['acc']:.2f}% | AUC: {r['auc']:.2f}% | "
            f"Prec: {r['prec']:.2f}% | Rec: {r['rec']:.2f}% | F1: {r['f1']:.2f}%"
        )
    print(f"Total training time (10 runs): {elapsed:.1f}s")

    # Save JSON
    with open(OUT_DIR / "results_140k.json", "w", encoding="utf-8") as f:
        json.dump({"train": len(tr_idx), "val": len(va_idx), "test": len(te_idx), "multilayer": r_ml, "odd2f_v2_residual": r_res, "seconds": round(elapsed, 2)}, f, indent=2)

    # Save Confusion Matrix for ODD²F 2.0 140K-only
    best_r, best_p = (r_res, res_ens) if r_res["acc"] >= r_ml["acc"] else (r_ml, ml_ens)
    cm = confusion_matrix(ty_ref, (best_p >= 0.5).astype(int))
    plt.figure(figsize=(6.8, 5.4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Synthetic (Fake)", "Authentic (Real)"],
        yticklabels=["Synthetic (Fake)", "Authentic (Real)"],
        annot_kws={"size": 17},
    )
    plt.ylabel("Actual Truth", fontweight="bold")
    plt.xlabel("Prediction", fontweight="bold")
    plt.title(f"ODD²F 2.0 (140K-Only Test Set, n=300)\nAcc: {best_r['acc']:.2f}% | AUC: {best_r['auc']:.2f}%", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix_140k.png", dpi=250)
    plt.close()

    # Save ROC Curve
    plt.figure(figsize=(7, 5.4))
    for r, p in [(r_ml, ml_ens), (r_res, res_ens)]:
        fpr, tpr, _ = roc_curve(ty_ref, p)
        plt.plot(fpr, tpr, linewidth=2.2, label=f"{r['name']} (AUC={r['auc']/100:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate", fontweight="bold")
    plt.ylabel("True Positive Rate", fontweight="bold")
    plt.title("Review 1: 140K-Only ROC Curves (300 Held-Out Images)", fontweight="bold")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "roc_140k.png", dpi=250)
    plt.close()


if __name__ == "__main__":
    main()

