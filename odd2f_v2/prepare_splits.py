r"""
ODD²F 2.0 - Step 1: Leakage-Free Dataset Split & Format Audit
Reads STRICTLY READ-ONLY from existing dataset folders in d:\CMP23-89\Model\.
Writes only to d:\CMP23-89\Model\odd2f_v2\splits\metadata.csv.
"""

import os
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np

SEED = 42
PER_CLASS_PER_DOMAIN = 1000  # 1000 real + 1000 fake = 2000 per domain (6000 total)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 0.15

BASE_DIR = Path(r"d:\CMP23-89\Model")
OUT_DIR = BASE_DIR / "odd2f_v2" / "splits"
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_image(path: Path, hash_size: int = 8) -> str:
    with Image.open(path) as img:
        img = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.int16)
        diff = arr[:, 1:] > arr[:, :-1]
        bits = "".join("1" if b else "0" for b in diff.flatten())
        return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def collect_files(dirs, max_scan=None):
    files = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        entries = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS)
        files.extend(entries)
    if max_scan is not None and len(files) > max_scan:
        rng = random.Random(SEED)
        rng.shuffle(files)
        files = files[:max_scan]
    return files


def select_unique_images(candidates, target_count, seen_md5, seen_dhash, rng):
    candidates = list(candidates)
    rng.shuffle(candidates)
    selected = []
    skipped_md5 = 0
    skipped_dhash = 0
    skipped_err = 0

    for p in candidates:
        if len(selected) >= target_count:
            break
        try:
            m = md5_file(p)
            if m in seen_md5:
                skipped_md5 += 1
                continue
            dh = dhash_image(p)
            if dh in seen_dhash:
                skipped_dhash += 1
                continue
            seen_md5.add(m)
            seen_dhash.add(dh)
            selected.append((p, m, dh))
        except Exception:
            skipped_err += 1
            continue

    return selected, skipped_md5, skipped_dhash, skipped_err


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sources = {
        "140K": {
            "real": [BASE_DIR / "archive" / "real_vs_fake" / "real-vs-fake" / "test" / "real"],
            "fake": [BASE_DIR / "archive" / "real_vs_fake" / "real-vs-fake" / "test" / "fake"],
        },
        "CIFAKE": {
            "real": [
                BASE_DIR / "cifake_master_dataset" / "train" / "real",
                BASE_DIR / "cifake_master_dataset" / "valid" / "real",
            ],
            "fake": [
                BASE_DIR / "cifake_master_dataset" / "train" / "fake",
                BASE_DIR / "cifake_master_dataset" / "valid" / "fake",
            ],
        },
        "StyleGAN2": {
            "real": [
                BASE_DIR / "stylegan_dataset" / "train" / "real",
                BASE_DIR / "stylegan_dataset" / "valid" / "real",
            ],
            "fake": [
                BASE_DIR / "stylegan_dataset" / "train" / "fake",
                BASE_DIR / "stylegan_dataset" / "valid" / "fake",
            ],
        },
    }

    seen_md5 = set()
    seen_dhash = set()
    rows = []

    print("=== Building Leakage-Free 70:15:15 Stratified Splits ===")
    for domain, cls_dirs in sources.items():
        for label_name, label_idx in [("fake", 0), ("real", 1)]:
            candidates = collect_files(cls_dirs[label_name], max_scan=3000)
            chosen, dup_m, dup_d, errs = select_unique_images(
                candidates, PER_CLASS_PER_DOMAIN, seen_md5, seen_dhash, rng
            )
            if len(chosen) < PER_CLASS_PER_DOMAIN:
                print(
                    f"[WARN] {domain}/{label_name}: only found {len(chosen)} unique images "
                    f"(target {PER_CLASS_PER_DOMAIN})."
                )
            rng.shuffle(chosen)
            n = len(chosen)
            n_train = int(round(n * TRAIN_RATIO))
            n_val = int(round(n * VAL_RATIO))

            for i, (p, m, dh) in enumerate(chosen):
                if i < n_train:
                    split = "train"
                elif i < n_train + n_val:
                    split = "val"
                else:
                    split = "test"
                rows.append({
                    "path": str(p),
                    "label": label_idx,
                    "label_name": label_name,
                    "domain": domain,
                    "split": split,
                    "ext": p.suffix.lower(),
                    "md5": m,
                    "dhash": dh,
                })

            print(
                f"  {domain:10s} | {label_name:4s} | kept={n:4d} "
                f"(train={n_train}, val={n_val}, test={n - n_train - n_val}) | "
                f"skipped dup_md5={dup_m}, dup_dhash={dup_d}, err={errs}"
            )

    csv_path = OUT_DIR / "metadata.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "label", "label_name", "domain", "split", "ext", "md5", "dhash"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Audit file format distribution (PNG vs JPG shortcut detector!)
    print("\n=== File Format Audit (Watch for PNG vs JPG shortcuts!) ===")
    ext_counts = Counter((r["domain"], r["label_name"], r["ext"]) for r in rows)
    for (dom, lbl, ext), cnt in sorted(ext_counts.items()):
        print(f"  {dom:10s} | {lbl:4s} | {ext:6s} : {cnt}")

    # Verify zero MD5 / dHash overlap across splits
    split_md5 = {s: set(r["md5"] for r in rows if r["split"] == s) for s in ["train", "val", "test"]}
    overlap = (
        len(split_md5["train"] & split_md5["val"])
        + len(split_md5["train"] & split_md5["test"])
        + len(split_md5["val"] & split_md5["test"])
    )
    print(f"\n=== Leakage Check ===")
    print(f"  Total unique images : {len(rows)}")
    print(f"  Cross-split MD5 overlap : {overlap} (must be 0)")
    print(f"  Saved metadata to   : {csv_path}")


if __name__ == "__main__":
    main()
