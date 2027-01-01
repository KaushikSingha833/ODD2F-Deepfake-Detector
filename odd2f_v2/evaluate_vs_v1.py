"""
ODD²F 2.0 - Step 4: Fair Side-by-Side Comparison Against Untouched ODD²F 1.0
Loads ODD²F 1.0 (MobileNetV3+ELA+CBAM) READ-ONLY and evaluates it on the EXACT SAME
held-out test split (metadata.csv, split == 'test') used to evaluate ODD²F 2.0.
"""

import sys
import csv
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torchvision.transforms as transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE_DIR = Path(r"d:\CMP23-89\Model")
sys.path.insert(0, str(BASE_DIR))

from model import ODD2F  # untouched ODD²F 1.0
from ela_utils import compute_ela  # untouched ODD²F 1.0

META_PATH = BASE_DIR / "odd2f_v2" / "splits" / "metadata.csv"
V1_CKPT = BASE_DIR / "checkpoints" / "best_model.pth"
V2_RES = BASE_DIR / "odd2f_v2" / "results" / "ablation_summary.json"
OUT_JSON = BASE_DIR / "odd2f_v2" / "results" / "v1_vs_v2_comparison.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating untouched ODD²F 1.0 on held-out test split (device={device})...")

    model = ODD2F().to(device)
    model.load_state_dict(torch.load(V1_CKPT, map_location=device, weights_only=True))
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_rows = []
    with open(META_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                row["label"] = int(row["label"])
                test_rows.append(row)

    trues, preds, probs, doms = [], [], [], []
    t0 = time.time()
    bs = 32
    with torch.no_grad():
        for s in tqdm(range(0, len(test_rows), bs), desc="ODD²F 1.0 test eval"):
            chunk = test_rows[s : s + bs]
            rgbs, elas, ys, ds = [], [], [], []
            for r in chunk:
                try:
                    rgb = Image.open(r["path"]).convert("RGB")
                    ela = compute_ela(r["path"]).convert("RGB")
                    rgbs.append(tf(rgb))
                    elas.append(tf(ela))
                    ys.append(r["label"])
                    ds.append(r["domain"])
                except Exception:
                    continue
            if not rgbs:
                continue
            out = model(torch.stack(rgbs).to(device), torch.stack(elas).to(device))
            p = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
            pr = out.argmax(dim=1).cpu().numpy()
            probs.extend(p.tolist())
            preds.extend(pr.tolist())
            trues.extend(ys)
            doms.extend(ds)

    elapsed = time.time() - t0
    trues, preds, probs = np.array(trues), np.array(preds), np.array(probs)
    v1_metrics = {
        "label": "ODD²F 1.0 (MobileNetV3 + ELA + CBAM)",
        "num_test": int(len(trues)),
        "eval_seconds": round(elapsed, 2),
        "acc": round(float(accuracy_score(trues, preds) * 100.0), 2),
        "auc": round(float(roc_auc_score(trues, probs) * 100.0), 2),
        "prec": round(float(precision_score(trues, preds, zero_division=0) * 100.0), 2),
        "rec": round(float(recall_score(trues, preds, zero_division=0) * 100.0), 2),
        "f1": round(float(f1_score(trues, preds, zero_division=0) * 100.0), 2),
        "per_domain": {},
    }
    for d in sorted(set(doms)):
        mask = np.array([x == d for x in doms])
        v1_metrics["per_domain"][d] = round(float(accuracy_score(trues[mask], preds[mask]) * 100.0), 2)

    print("\n=== SIDE-BY-SIDE ON EXACT SAME TEST SPLIT ===")
    print(
        f"[ODD²F 1.0] Acc: {v1_metrics['acc']:.2f}% | AUC: {v1_metrics['auc']:.2f}% | "
        f"F1: {v1_metrics['f1']:.2f}% | Domains: {v1_metrics['per_domain']}"
    )

    result = {"v1_baseline": v1_metrics}
    if V2_RES.exists():
        with open(V2_RES, "r", encoding="utf-8") as f:
            v2_data = json.load(f)
        result["v2_ablation"] = v2_data
        for k, v in v2_data.items():
            s = v["summary"]
            dom_s = {d: val["mean"] for d, val in s["per_domain"].items()}
            print(
                f"[{v['label']}] Acc: {s['acc']['mean']:.2f}% | AUC: {s['auc']['mean']:.2f}% | "
                f"F1: {s['f1']['mean']:.2f}% | Domains: {dom_s}"
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved comparison to {OUT_JSON}")


if __name__ == "__main__":
    main()

