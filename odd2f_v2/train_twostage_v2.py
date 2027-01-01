r"""
ODD²F 2.0 - Two-Stage Frozen-Anchor Reliability-Gated Residual Diff-ELA Adapter
Stage 1: Loads & FREEZES the 5-seed Multi-Layer DINOv2 anchor (ml_v2_seed*.pth).
Stage 2: Trains ONLY a compact Attention-Masked Diff-ELA Residual Adapter +
         Reliability Gate on top of the frozen anchor logits, so noisy 32x32
         ELA residuals can never corrupt the semantic DINOv2 backbone.
Zero test-set peeking: early stopping strictly on validation AUC/loss.
"""

import sys
import json
import time
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

BASE_DIR = Path(r"d:\CMP23-89\Model")
V2_DIR = BASE_DIR / "odd2f_v2"
sys.path.insert(0, str(V2_DIR))

from train_residual_v2 import MultiLayerHead, SEEDS, set_seed, slice_batch, compute_metrics

CACHE_PATH = V2_DIR / "cache" / "features_v2.pt"
CKPT_DIR = V2_DIR / "checkpoints"
RES_DIR = V2_DIR / "results"


class FrozenAnchorForensicAdapter(nn.Module):
    """
    Two-Stage ODD²F 2.0 Architecture:
      - Frozen Multi-Layer DINOv2 anchor logits (never degraded!)
      - Trainable Attention-Masked & Boundary-Ring Multi-Q Diff-ELA residual head
      - Reliability Gate observing both forensic signal stats and anchor uncertainty
    """
    def __init__(self, anchor_model: nn.Module, for_stat_dim=36, hidden=48, dropout=0.35):
        super().__init__()
        self.anchor = anchor_model
        for p in self.anchor.parameters():
            p.requires_grad = False

        self.for_cnn = nn.Sequential(
            nn.Conv2d(12, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # Compact forensic embedding: [for_fg(12), for_boundary(12), for_global(12), cnn(24)] = 60
        self.for_mlp = nn.Sequential(
            nn.LayerNorm(for_stat_dim + 24),
            nn.Linear(for_stat_dim + 24, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.for_head = nn.Linear(hidden, 2)

        # Reliability gate uses forensic embedding + anchor probabilities/entropy (60? -> hidden + 3)
        self.gate = nn.Sequential(
            nn.Linear(hidden + 3, 24),
            nn.GELU(),
            nn.Linear(24, 1),
            nn.Sigmoid(),
        )
        # Initialize tiny positive bias only if helpful; scale starts at 0.0 (exact anchor floor!)
        self.res_scale = nn.Parameter(torch.zeros(1))

    def forward(self, b):
        with torch.no_grad():
            self.anchor.eval()
            anchor_logits = self.anchor(b)
            a_prob = torch.softmax(anchor_logits, dim=1)
            # Normalized entropy: 0 when anchor is confident, 1 when uncertain
            entropy = -(a_prob * torch.log(a_prob.clamp_min(1e-7))).sum(dim=1, keepdim=True) / np.log(2.0)

        cnn_f = self.for_cnn(b["for_grid"].float())
        for_in = torch.cat([b["for_fg"], b["for_boundary"], b["for_global"], cnn_f], dim=1)
        f_emb = self.for_mlp(for_in)
        f_logits = self.for_head(f_emb)

        g_in = torch.cat([f_emb, a_prob, entropy], dim=1)
        g = self.gate(g_in)
        return anchor_logits + torch.tanh(self.res_scale) * g * f_logits


def eval_probs(model, data, idxs, device):
    model.eval()
    probs, trues = [], []
    bs = 128
    with torch.no_grad():
        for s in range(0, len(idxs), bs):
            sub = idxs[s : s + bs]
            b = slice_batch(data, sub, device)
            logits = model(b)
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs.extend(p.tolist())
            trues.extend(data["labels"][sub].numpy().tolist())
    return np.array(trues), np.array(probs)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(CACHE_PATH, weights_only=False)
    splits = data["splits"]
    train_idx = torch.tensor([i for i, s in enumerate(splits) if s == "train"], dtype=torch.long)
    val_idx = torch.tensor([i for i, s in enumerate(splits) if s == "val"], dtype=torch.long)
    test_idx = torch.tensor([i for i, s in enumerate(splits) if s == "test"], dtype=torch.long)
    test_doms = [data["domains"][i] for i in test_idx]
    val_doms = [data["domains"][i] for i in val_idx]

    ml_test_probs, ts_test_probs = [], []
    ml_val_probs, ts_val_probs = [], []
    scales = []
    t0 = time.time()

    print("=== Training Two-Stage Frozen-Anchor ODD²F 2.0 (5 Seeds) ===")
    for seed in SEEDS:
        set_seed(seed)
        anchor = MultiLayerHead().to(device)
        anchor.load_state_dict(torch.load(CKPT_DIR / f"ml_v2_seed{seed}.pth", map_location=device, weights_only=True))
        anchor.eval()

        # Baseline anchor predictions
        vy, vp_a = eval_probs(anchor, data, val_idx, device)
        ty, tp_a = eval_probs(anchor, data, test_idx, device)
        ml_val_probs.append(vp_a)
        ml_test_probs.append(tp_a)
        anchor_val_auc = float(roc_auc_score(vy, vp_a))

        model = FrozenAnchorForensicAdapter(anchor).to(device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=4e-4, weight_decay=2e-2)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
        max_epochs = 25
        patience = 6
        bs = 64

        best_val_auc = anchor_val_auc
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        no_imp = 0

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

            vy_c, vp_c = eval_probs(model, data, val_idx, device)
            vauc = float(roc_auc_score(vy_c, vp_c))
            if vauc > best_val_auc + 1e-5:
                best_val_auc = vauc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        model.load_state_dict(best_state)
        torch.save(model.state_dict(), CKPT_DIR / f"twostage_v2_seed{seed}.pth")
        vy_f, vp_f = eval_probs(model, data, val_idx, device)
        ty_f, tp_f = eval_probs(model, data, test_idx, device)
        ts_val_probs.append(vp_f)
        ts_test_probs.append(tp_f)
        sc = float(torch.tanh(model.res_scale).item())
        scales.append(sc)
        print(
            f"  Seed {seed:4d} | Val AUC: {anchor_val_auc*100:.2f}% -> {best_val_auc*100:.2f}% | "
            f"Test Acc: {accuracy_score(ty_f, (tp_f>=0.5).astype(int))*100:.2f}% | tanh(scale): {sc:.4f}"
        )

    elapsed = time.time() - t0
    ml_ens = np.mean(ml_test_probs, axis=0)
    ts_ens = np.mean(ts_test_probs, axis=0)
    ml_v_ens = np.mean(ml_val_probs, axis=0)
    ts_v_ens = np.mean(ts_val_probs, axis=0)

    ml_m = compute_metrics(ty, ml_ens, test_doms)
    ts_m = compute_metrics(ty, ts_ens, test_doms)

    # Faces-only (140K + StyleGAN2)
    fmask = np.array([d != "CIFAKE" for d in test_doms])
    ml_face_acc = float(accuracy_score(ty[fmask], (ml_ens[fmask] >= 0.5).astype(int)) * 100.0)
    ml_face_auc = float(roc_auc_score(ty[fmask], ml_ens[fmask]) * 100.0)
    ts_face_acc = float(accuracy_score(ty[fmask], (ts_ens[fmask] >= 0.5).astype(int)) * 100.0)
    ts_face_auc = float(roc_auc_score(ty[fmask], ts_ens[fmask]) * 100.0)

    print("\n=== FINAL 5-SEED ENSEMBLE COMPARISON (STRICT VAL SELECTION) ===")
    print(
        f"[Multi-Layer DINOv2]  All3 Acc: {ml_m['acc']:.2f}% | AUC: {ml_m['auc']:.2f}% | F1: {ml_m['f1']:.2f}% | "
        f"Faces Acc: {ml_face_acc:.2f}% | Faces AUC: {ml_face_auc:.2f}% | Domains: {ml_m['per_domain']}"
    )
    print(
        f"[Two-Stage ODD²F 2.0] All3 Acc: {ts_m['acc']:.2f}% | AUC: {ts_m['auc']:.2f}% | F1: {ts_m['f1']:.2f}% | "
        f"Faces Acc: {ts_face_acc:.2f}% | Faces AUC: {ts_face_auc:.2f}% | Domains: {ts_m['per_domain']}"
    )
    print(f"Total time: {elapsed:.1f}s | Mean tanh(res_scale): {np.mean(scales):.4f}")

    # Gate diagnostic: mean gate weight per domain on test set
    gate_stats = {}
    model.eval()
    with torch.no_grad():
        for dom in sorted(set(test_doms)):
            d_idxs = torch.tensor([int(test_idx[i]) for i, d in enumerate(test_doms) if d == dom], dtype=torch.long)
            b = slice_batch(data, d_idxs, device)
            al = model.anchor(b)
            ap = torch.softmax(al, dim=1)
            ent = -(ap * torch.log(ap.clamp_min(1e-7))).sum(dim=1, keepdim=True) / np.log(2.0)
            cf = model.for_cnn(b["for_grid"].float())
            fe = model.for_mlp(torch.cat([b["for_fg"], b["for_boundary"], b["for_global"], cf], dim=1))
            g = model.gate(torch.cat([fe, ap, ent], dim=1)).cpu().numpy()
            gate_stats[dom] = round(float(g.mean()), 4)
    print(f"Mean Reliability Gate per Domain (seed {SEEDS[-1]}): {gate_stats}")

    out = {
        "multilayer_5seed": {
            "all3": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ml_m.items()},
            "faces_only": {"acc": round(ml_face_acc, 2), "auc": round(ml_face_auc, 2)},
            "val_auc": round(float(roc_auc_score(vy, ml_v_ens) * 100.0), 2),
        },
        "twostage_odd2f_v2_5seed": {
            "all3": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ts_m.items()},
            "faces_only": {"acc": round(ts_face_acc, 2), "auc": round(ts_face_auc, 2)},
            "val_auc": round(float(roc_auc_score(vy, ts_v_ens) * 100.0), 2),
            "mean_tanh_res_scale": round(float(np.mean(scales)), 4),
            "gate_by_domain": gate_stats,
        },
        "total_seconds": round(elapsed, 2),
    }
    with open(RES_DIR / "twostage_v2.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()

