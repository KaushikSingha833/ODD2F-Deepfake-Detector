"""
ODD²F 2.0 - Multi-Quality Differential ELA & Patch-Aligned Forensic Utilities
Computes a 3-channel forensic residual tensor aligned to DINOv2's 16x16 patch grid:
  Ch 0: |x - J_95(x)|  (high-quality subtle compression residual)
  Ch 1: |x - J_75(x)|  (medium-quality compression residual)
  Ch 2: |J_95(x) - J_75(x)| (inter-quality compression slope)
"""

import io
import numpy as np
from PIL import Image


def jpeg_roundtrip(img_rgb: Image.Image, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    img_rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        return np.asarray(recomp.convert("RGB"), dtype=np.float32)


def compute_diff_ela_map(img_rgb: Image.Image, size: int = 224) -> np.ndarray:
    """
    Returns float32 array of shape (3, size, size) scaled to [0, 1].
    Each channel captures grayscale magnitude of a distinct compression differential.
    """
    resized = img_rgb.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    orig = np.asarray(resized, dtype=np.float32)
    j95 = jpeg_roundtrip(resized, quality=95)
    j75 = jpeg_roundtrip(resized, quality=75)

    # Per-pixel RGB mean absolute residual, scaled cleanly
    r_95 = np.abs(orig - j95).mean(axis=2) / 255.0
    r_75 = np.abs(orig - j75).mean(axis=2) / 255.0
    r_slope = np.abs(j95 - j75).mean(axis=2) / 255.0

    # Mild monotonic amplification (no clipping distortion of relative rank)
    diff_map = np.stack([r_95 * 10.0, r_75 * 6.0, r_slope * 8.0], axis=0)
    return np.clip(diff_map, 0.0, 1.0).astype(np.float32)


def extract_patch_forensic_grid(diff_map: np.ndarray, grid: int = 16) -> np.ndarray:
    """
    Aggregates (3, 224, 224) Multi-Q Diff-ELA map into a (12, 16, 16) grid
    aligned 1-to-1 with DINOv2 ViT-S/14 patch tokens (224 / 14 = 16).
    For each of the 3 channels, extracts 4 stats per 14x14 patch:
      [mean, std, max, p90]
    """
    c, h, w = diff_map.shape
    p = h // grid  # 14 for 224x224
    # Reshape into (3, grid, grid, p*p)
    patches = diff_map.reshape(c, grid, p, grid, p).transpose(0, 1, 3, 2, 4).reshape(c, grid, grid, p * p)

    mean = patches.mean(axis=-1)
    std = patches.std(axis=-1)
    mx = patches.max(axis=-1)
    p90 = np.percentile(patches, 90, axis=-1)

    grid_feats = np.concatenate([mean, std, mx, p90], axis=0)  # (12, 16, 16)
    return grid_feats.astype(np.float32)


def pool_forensic_with_attention(grid_feats: np.ndarray, attn_map: np.ndarray):
    """
    Pools (12, 16, 16) forensic grid using DINOv2's CLS->patch foreground attention (16, 16).
    Returns:
      fg_vec       (12,) : foreground-focused forensic residual (ignores white background!)
      global_vec   (12,) : uniform average across all patches
      boundary_vec (12,) : ring-weighted around subject-background boundary
    """
    flat_f = grid_feats.reshape(grid_feats.shape[0], -1)  # (12, 256)
    w = attn_map.reshape(-1).astype(np.float32)
    w = np.clip(w, 0.0, None)
    w_max = w.max()
    if w_max > 1e-8:
        w_norm = w / w_max
    else:
        w_norm = np.ones_like(w)

    # Foreground weights (normalized sum = 1)
    fg_w = w_norm / (w_norm.sum() + 1e-8)
    fg_vec = (flat_f * fg_w[None, :]).sum(axis=1)

    # Uniform global average
    global_vec = flat_f.mean(axis=1)

    # Boundary weights: peaks where foreground probability is ~0.5 (face/hair edge)
    b_raw = w_norm * (1.0 - w_norm)
    b_w = b_raw / (b_raw.sum() + 1e-8)
    boundary_vec = (flat_f * b_w[None, :]).sum(axis=1)

    return fg_vec.astype(np.float32), global_vec.astype(np.float32), boundary_vec.astype(np.float32)

