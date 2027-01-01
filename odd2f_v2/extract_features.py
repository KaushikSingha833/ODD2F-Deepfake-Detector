"""
ODD²F 2.0 - Step 2: One-Time Feature Extraction & Caching
Extracts and caches:
  - DINOv2 ViT-S/14 multi-depth CLS tokens (Block 6, Block 9, Block 12)
  - DINOv2 foreground-attention-weighted patch token (Block 12)
  - DINOv2 global mean patch token (Block 12)
  - Multi-Quality Differential ELA grid (12, 16, 16) + attention-masked & boundary vectors
Runs ONCE and saves to odd2f_v2/cache/features_v2.pt so all training & ablations take seconds!
"""

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import csv
import time
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

from forensic_utils import (
    compute_diff_ela_map,
    extract_patch_forensic_grid,
    pool_forensic_with_attention,
)

BASE_DIR = Path(r"d:\CMP23-89\Model")
META_PATH = BASE_DIR / "odd2f_v2" / "splits" / "metadata.csv"
CACHE_DIR = BASE_DIR / "odd2f_v2" / "cache"
CACHE_PATH = CACHE_DIR / "features_v2.pt"
MODEL_ID = "facebook/dinov2-small"


def load_metadata(meta_path: Path):
    rows = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["label"] = int(row["label"])
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="0 = all images")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | AMP FP16: {use_amp} | Batch size: {args.batch_size}")

    rows = load_metadata(META_PATH)
    if args.limit > 0:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} entries from {META_PATH}")

    print(f"Loading {MODEL_ID} (eager attention for CLS->patch maps)...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager").to(device)
    model.eval()

    cls_b6_list, cls_b9_list, cls_b12_list = [], [], []
    patch_fg_list, patch_global_list = [], []
    fg_for_list, global_for_list, bound_for_list = [], [], []
    grid_for_list = []
    labels, domains, splits, paths = [], [], [], []

    t0 = time.time()
    bs = args.batch_size

    with torch.no_grad():
        for start in tqdm(range(0, len(rows), bs), desc="Extracting features"):
            batch_rows = rows[start : start + bs]
            pil_imgs = []
            diff_grids = []
            valid_rows = []

            for r in batch_rows:
                try:
                    with Image.open(r["path"]) as im:
                        rgb = im.convert("RGB").copy()
                    pil_imgs.append(rgb)
                    dmap = compute_diff_ela_map(rgb, size=224)
                    diff_grids.append(extract_patch_forensic_grid(dmap, grid=16))
                    valid_rows.append(r)
                except Exception:
                    continue

            if not pil_imgs:
                continue

            inputs = processor(images=pil_imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    output_attentions=True,
                )

            # Hidden states tuple: index 0 = embeddings, index 1..12 = Transformer blocks 1..12
            hs = outputs.hidden_states
            b6 = hs[6][:, 0, :].float().cpu()
            b9 = hs[9][:, 0, :].float().cpu()
            b12_all = hs[12].float()
            b12_cls = b12_all[:, 0, :].cpu()
            b12_patches = b12_all[:, 1:, :]  # (B, 256, 384)

            # Last layer attention: (B, heads, 257, 257) -> CLS->patch mean over heads
            last_attn = outputs.attentions[-1].float()  # (B, H, 257, 257)
            cls_to_patch = last_attn[:, :, 0, 1:].mean(dim=1)  # (B, 256)
            attn_norm = cls_to_patch / (cls_to_patch.sum(dim=1, keepdim=True) + 1e-8)

            # Attention-weighted foreground patch embedding vs uniform global patch mean
            patch_fg = (b12_patches * attn_norm.unsqueeze(-1)).sum(dim=1).cpu()
            patch_global = b12_patches.mean(dim=1).cpu()

            cls_to_patch_np = cls_to_patch.cpu().numpy()

            for i, r in enumerate(valid_rows):
                fg_v, gl_v, bd_v = pool_forensic_with_attention(diff_grids[i], cls_to_patch_np[i])
                fg_for_list.append(torch.from_numpy(fg_v))
                global_for_list.append(torch.from_numpy(gl_v))
                bound_for_list.append(torch.from_numpy(bd_v))
                grid_for_list.append(torch.from_numpy(diff_grids[i]).half())

                labels.append(r["label"])
                domains.append(r["domain"])
                splits.append(r["split"])
                paths.append(r["path"])

            cls_b6_list.append(b6)
            cls_b9_list.append(b9)
            cls_b12_list.append(b12_cls)
            patch_fg_list.append(patch_fg)
            patch_global_list.append(patch_global)

    elapsed = time.time() - t0
    data = {
        "cls_b6": torch.cat(cls_b6_list, dim=0),
        "cls_b9": torch.cat(cls_b9_list, dim=0),
        "cls_b12": torch.cat(cls_b12_list, dim=0),
        "patch_fg": torch.cat(patch_fg_list, dim=0),
        "patch_global": torch.cat(patch_global_list, dim=0),
        "for_fg": torch.stack(fg_for_list, dim=0),
        "for_global": torch.stack(global_for_list, dim=0),
        "for_boundary": torch.stack(bound_for_list, dim=0),
        "for_grid": torch.stack(grid_for_list, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "domains": domains,
        "splits": splits,
        "paths": paths,
        "meta": {
            "model_id": MODEL_ID,
            "num_samples": len(labels),
            "extract_seconds": round(elapsed, 2),
            "device": str(device),
        },
    }

    torch.save(data, CACHE_PATH)
    size_mb = CACHE_PATH.stat().st_size / (1024 * 1024)
    print(f"\nSaved {len(labels)} cached samples to {CACHE_PATH} ({size_mb:.1f} MB)")
    print(f"Total extraction time: {elapsed:.1f}s ({len(labels) / max(elapsed, 1e-6):.1f} img/s)")


if __name__ == "__main__":
    main()

