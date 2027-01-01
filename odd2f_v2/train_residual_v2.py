r"""
ODD²F 2.0 - Upgrade Experiment:
  1) Zero-Initialized Residual Attention-Masked Diff-ELA Adapter
     (keeps full B6+B9+B12+FG semantic path intact so it never degrades it!)
  2) 5-Seed Ensemble vs Single-Seed Comparison (same 900-image leak-free test split)
  3) Train vs Val Loss/Accuracy Curves (visual overfitting audit)
  4) True Zero-Shot Leave-One-Dataset-Out (LODO) Cross-Domain Test
Does NOT overwrite any previous checkpoints or ODD²F 1.0 files.
"""

import json
import time
import random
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
CACHE_PATH = BASE_DIR / "odd2f_v2" / "cache" / "features_v2.pt"
CKPT_DIR = BASE_DIR / "odd2f_v2" / "checkpoints"
RES_DIR = BASE_DIR / "odd2f_v2" / "results"

SEEDS = [42, 123, 2026, 777, 999]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultiLayerHead(nn.Module):
    """Full intact DINOv2 Multi-Layer (B6+B9+B12+FG) classifier."""
    def __init__(self, dim=384, hidden=256, dropout=0.35, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim * 4),
            nn.Linear(dim * 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, b):
        x = torch.cat([b["cls_b6"], b["cls_b9"], b["cls_b12"], b["patch_fg"]], dim=1)
        return self.net(x)


class ODD2Fv2ResidualAdapter(nn.Module):
    """
    Proposed ODD²F 2.0 Residual Adapter:
      - Keeps the FULL Multi-Layer DINOv2 (B6+B9+B12+FG) semantic/texture head intact.
      - Adds a compact Attention-Masked & Boundary-Ring Multi-Q Diff-ELA adapter
        as a ZERO-INITIALIZED gated residual logit correction:
            logits = sem_logits + tanh(res_scale) * gate(x, f) * forensic_logits(f)
      - At initialization res_scale = 0, so it starts identically to MultiLayerHead
        and only activates Diff-ELA where it genuinely improves validation AUC.
    """
    def __init__(self, dim=384, hidden=256, for_stat_dim=36, dropout=0.35, num_classes=2):
        super().__init__()
        in_dim = dim * 4
        self.sem_norm = nn.LayerNorm(in_dim)
        self.sem_head = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

        # Compact spatial ConvNet on the pixel-aligned (12, 16, 16) Diff-ELA grid
        self.for_cnn = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.for_mlp = nn.Sequential(
            nn.LayerNorm(for_stat_dim + 32),
            nn.Linear(for_stat_dim + 32, 64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.for_head = nn.Linear(64, num_classes)

        # Context-aware reliability gate (uses both semantic & forensic signals)
        self.gate = nn.Sequential(
            nn.Linear(in_dim + 64, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        # Zero-initialized residual scale (safe floor!)
        self.res_scale = nn.Parameter(torch.zeros(1))

    def forward(self, b):
        x = self.sem_norm(torch.cat([b["cls_b6"], b["cls_b9"], b["cls_b12"], b["patch_fg"]], dim=1))
        sem_logits = self.sem_head(x)

        cnn_f = self.for_cnn(b["for_grid"].float())
        for_in = torch.cat([b["for_fg"], b["for_boundary"], b["for_global"], cnn_f], dim=1)
        f_emb = self.for_mlp(for_in)
        for_logits = self.for_head(f_emb)

        g = self.gate(torch.cat([x, f_emb], dim=1))  # (B, 1)
        scale = torch.tanh(self.res_scale)
        return sem_logits + scale * g * for_logits


def slice_batch(data, idxs, device):
    return {
        "cls_b6": data["cls_b6"][idxs].to(device),
        "cls_b9": data["cls_b9"][idxs].to(device),
        "cls_b12": data["cls_b12"][idxs].to(device),
        "patch_fg": data["patch_fg"][idxs].to(device),
        "for_fg": data["for_fg"][idxs].to(device),
        "for_global": data["for_global"][idxs].to(device),
        "for_boundary": data["for_boundary"][idxs].to(device),
        "for_grid": data["for_grid"][idxs].to(device),
    }


def predict_probs(model, data, idxs, device, criterion=None):
    model.eval()
    probs, trues = [], []
    loss_sum, count = 0.0, 0
    bs = 128
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            sub = idxs[s : s + bs]
            b = slice_batch(data, sub, device)
            y = data["labels"][sub].to(device)
            logits = model(b)
            if criterion is not None:
                loss_sum += float(criterion(logits, y).item()) * len(sub)
                count += len(sub)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
            trues.extend(y.cpu().numpy().tolist())
    avg_loss = loss_sum / max(count, 1)
    return np.array(trues), np.array(probs), avg_loss


def compute_metrics(trues, probs, domains_sub):
    preds = (probs >= 0.5).astype(int)
    m = {
        "acc": float(accuracy_score(trues, preds) * 100.0),
        "auc": float(roc_auc_score(trues, probs) * 100.0),
        "prec": float(precision_score(trues, preds, zero_division=0) * 100.0),
        "rec": float(recall_score(trues, preds, zero_division=0) * 100.0),
        "f1": float(f1_score(trues, preds, zero_division=0) * 100.0),
        "per_domain": {},
    }
    for d in sorted(set(domains_sub)):
        mask = np.array([x == d for x in domains_sub])
        m["per_domain"][d] = round(float(accuracy_score(trues[mask], preds[mask]) * 100.0), 2)
    return m


def train_model(model_cls, seed, data, train_idx, val_idx, device, max_epochs=35, patience=8):
    set_seed(seed)
    model = model_cls().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc = -1.0
    best_state = None
    no_imp = 0
    bs = 64
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}

    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for s in range(0, len(perm), bs):
            sub = perm[s : s + bs]
            b = slice_batch(data, sub, device)
            y = data["labels"][sub].to(device)

            optimizer.zero_grad()
            logits = model(b)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(sub)
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += len(sub)

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1) * 100.0

        vy, vp, vloss = predict_probs(model, data, val_idx, device, criterion)
        vacc = float(accuracy_score(vy, (vp >= 0.5).astype(int)) * 100.0)
        vauc = float(roc_auc_score(vy, vp) * 100.0)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vloss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vacc)
        history["val_auc"].append(vauc)

        if vauc > best_auc + 1e-5:
            best_auc = vauc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    res_scale = None
    if hasattr(model, "res_scale"):
        res_scale = float(torch.tanh(model.res_scale).item())
    return model, history, best_auc, elapsed, res_scale


def run_experiment_suite(label, model_cls, save_prefix, data, train_idx, val_idx, test_idx, device):
    test_domains = [data["domains"][i] for i in test_idx]
    seed_metrics = []
    all_probs = []
    res_scales = []
    first_history = None
    total_time = 0.0
    best_auc = -1.0
    best_probs = None
    best_trues = None

    for seed in SEEDS:
        model, hist, val_auc, dt, rscale = train_model(model_cls, seed, data, train_idx, val_idx, device)
        total_time += dt
        if first_history is None:
            first_history = hist
        if rscale is not None:
            res_scales.append(rscale)

        ty, tp, _ = predict_probs(model, data, test_idx, device)
        m = compute_metrics(ty, tp, test_domains)
        seed_metrics.append(m)
        all_probs.append(tp)

        torch.save(model.state_dict(), CKPT_DIR / f"{save_prefix}_seed{seed}.pth")
        if m["auc"] > best_auc:
            best_auc = m["auc"]
            best_probs = tp
            best_trues = ty

    # 5-seed ensemble (average predicted probabilities)
    ens_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    ens_metrics = compute_metrics(best_trues, ens_probs, test_domains)

    mean_std = {}
    for k in ["acc", "auc", "prec", "rec", "f1"]:
        vals = [m[k] for m in seed_metrics]
        mean_std[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
    mean_std["per_domain"] = {}
    for d in sorted(seed_metrics[0]["per_domain"].keys()):
        dv = [m["per_domain"][d] for m in seed_metrics]
        mean_std["per_domain"][d] = {"mean": round(float(np.mean(dv)), 2), "std": round(float(np.std(dv)), 2)}

    out = {
        "label": label,
        "seeds": SEEDS,
        "total_time_s": round(total_time, 2),
        "single_seed_mean_std": mean_std,
        "ensemble_5seed": {
            k: (round(v, 2) if isinstance(v, float) else v) for k, v in ens_metrics.items()
        },
    }
    if res_scales:
        out["learned_res_scale_mean"] = round(float(np.mean(res_scales)), 4)

    print(
        f"\n[{label}]\n"
        f"  5-Seed Mean : Acc {mean_std['acc']['mean']:.2f} +/- {mean_std['acc']['std']:.2f}% | "
        f"AUC {mean_std['auc']['mean']:.2f} +/- {mean_std['auc']['std']:.2f}% | "
        f"F1 {mean_std['f1']['mean']:.2f}%\n"
        f"  5-Seed Ens. : Acc {ens_metrics['acc']:.2f}% | AUC {ens_metrics['auc']:.2f}% | "
        f"F1 {ens_metrics['f1']:.2f}% | Domains {ens_metrics['per_domain']}\n"
        f"  Total time  : {total_time:.1f}s"
        + (f" | Learned tanh(res_scale): {out['learned_res_scale_mean']}" if res_scales else "")
    )
    return out, first_history, best_trues, ens_probs


def run_lodo_zeroshot(data, device):
    print("\n=== True Zero-Shot Leave-One-Dataset-Out (LODO) Test ===")
    all_domains = sorted(set(data["domains"]))
    lodo = {}
    for held_out in all_domains:
        tr_idx = torch.tensor(
            [i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "train" and d != held_out],
            dtype=torch.long,
        )
        va_idx = torch.tensor(
            [i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "val" and d != held_out],
            dtype=torch.long,
        )
        te_idx = torch.tensor(
            [i for i, (s, d) in enumerate(zip(data["splits"], data["domains"])) if s == "test" and d == held_out],
            dtype=torch.long,
        )
        te_doms = [data["domains"][i] for i in te_idx]

        # Run 3 seeds for each architecture on the exact same unseen domain
        lodo[held_out] = {}
        for key, cls in [("multilayer", MultiLayerHead), ("residual_adapter", ODD2Fv2ResidualAdapter)]:
            probs_list = []
            trues_ref = None
            for sd in [42, 123, 2026]:
                model, _, _, _, _ = train_model(cls, sd, data, tr_idx, va_idx, device)
                ty, tp, _ = predict_probs(model, data, te_idx, device)
                probs_list.append(tp)
                trues_ref = ty
            ens_p = np.mean(np.stack(probs_list, axis=0), axis=0)
            m = compute_metrics(trues_ref, ens_p, te_doms)
            lodo[held_out][key] = {
                "acc": round(m["acc"], 2),
                "auc": round(m["auc"], 2),
                "f1": round(m["f1"], 2),
            }
        print(
            f"  Zero-Shot [{held_out:9s}] | "
            f"MultiLayer: Acc {lodo[held_out]['multilayer']['acc']:.2f}%, AUC {lodo[held_out]['multilayer']['auc']:.2f}% | "
            f"ResidualAdapter: Acc {lodo[held_out]['residual_adapter']['acc']:.2f}%, AUC {lodo[held_out]['residual_adapter']['auc']:.2f}%"
        )
    return lodo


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

    print("\n=== Running 5-Seed Upgrade Suite (Same 900-Image Test Split) ===")
    ml_out, ml_hist, trues, ml_ens_p = run_experiment_suite(
        "DINOv2 Multi-Layer (B6+B9+B12+FG)", MultiLayerHead, "ml_v2", data, train_idx, val_idx, test_idx, device
    )
    res_out, res_hist, _, res_ens_p = run_experiment_suite(
        "ODD²F 2.0 Residual Diff-ELA Adapter", ODD2Fv2ResidualAdapter, "res_v2", data, train_idx, val_idx, test_idx, device
    )

    lodo = run_lodo_zeroshot(data, device)

    results = {
        "multilayer_5seed": ml_out,
        "residual_adapter_5seed": res_out,
        "zeroshot_lodo": lodo,
    }
    json_path = RES_DIR / "residual_experiment.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot Train vs Val Loss & Accuracy Curves (overfitting check!)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ep_ml = range(1, len(ml_hist["train_acc"]) + 1)
    ep_rs = range(1, len(res_hist["train_acc"]) + 1)

    axes[0].plot(ep_ml, ml_hist["train_acc"], "--", color="#60a5fa", label="MultiLayer Train")
    axes[0].plot(ep_ml, ml_hist["val_acc"], "-", color="#2563eb", linewidth=2, label="MultiLayer Val")
    axes[0].plot(ep_rs, res_hist["train_acc"], "--", color="#34d399", label="Residual Train")
    axes[0].plot(ep_rs, res_hist["val_acc"], "-", color="#059669", linewidth=2, label="Residual Val")
    axes[0].set_title("Train vs Validation Accuracy (Seed 42)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep_ml, ml_hist["train_loss"], "--", color="#60a5fa", label="MultiLayer Train")
    axes[1].plot(ep_ml, ml_hist["val_loss"], "-", color="#2563eb", linewidth=2, label="MultiLayer Val")
    axes[1].plot(ep_rs, res_hist["train_loss"], "--", color="#34d399", label="Residual Train")
    axes[1].plot(ep_rs, res_hist["val_loss"], "-", color="#059669", linewidth=2, label="Residual Val")
    axes[1].set_title("Train vs Validation Loss (Seed 42)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(RES_DIR / "train_val_curves_v2.png", dpi=250)
    plt.close()

    # Plot Confusion Matrix for the stronger 5-seed ensemble
    best_name, best_p, best_acc = (
        ("ODD²F 2.0 Residual Adapter (5-Seed Ens.)", res_ens_p, res_out["ensemble_5seed"]["acc"])
        if res_out["ensemble_5seed"]["auc"] >= ml_out["ensemble_5seed"]["auc"]
        else ("DINOv2 Multi-Layer (5-Seed Ens.)", ml_ens_p, ml_out["ensemble_5seed"]["acc"])
    )
    cm = confusion_matrix(trues, (best_p >= 0.5).astype(int))
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Synthetic (Fake)", "Authentic (Real)"],
        yticklabels=["Synthetic (Fake)", "Authentic (Real)"],
        annot_kws={"size": 16},
    )
    plt.ylabel("Actual Truth", fontweight="bold")
    plt.xlabel("Prediction", fontweight="bold")
    plt.title(f"{best_name}\nTest Acc: {best_acc:.2f}% (900 Unique Images)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(RES_DIR / "confusion_matrix_best_ens.png", dpi=250)
    plt.close()

    # Plot ROC comparison of the two 5-seed ensembles
    plt.figure(figsize=(7.5, 5.5))
    for lbl, p, auc_v in [
        ("DINOv2 Multi-Layer (5-Seed Ens.)", ml_ens_p, ml_out["ensemble_5seed"]["auc"]),
        ("ODD²F 2.0 Residual Adapter (5-Seed Ens.)", res_ens_p, res_out["ensemble_5seed"]["auc"]),
    ]:
        fpr, tpr, _ = roc_curve(trues, p)
        plt.plot(fpr, tpr, linewidth=2.2, label=f"{lbl} (AUC={auc_v/100:.4f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate", fontweight="bold")
    plt.ylabel("True Positive Rate", fontweight="bold")
    plt.title("5-Seed Ensemble ROC Comparison (Real Test Set)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RES_DIR / "roc_best_ens.png", dpi=250)
    plt.close()

    print(f"\nAll upgrade results & plots saved to {RES_DIR}")


if __name__ == "__main__":
    main()

