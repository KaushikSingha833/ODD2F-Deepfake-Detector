r"""
ODD²F 2.0 - Professional Forensic Web UI Backend (Flask)
Completely isolated inside d:\CMP23-89\Model\odd2f_v2\ui\.
Reads ODD²F 1.0 checkpoint READ-ONLY for optional live side-by-side comparison.
"""

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import io
import sys
import json
import time
import base64
from pathlib import Path

import numpy as np
from PIL import Image
import cv2
import torch
import torchvision.transforms as transforms
from transformers import AutoImageProcessor, AutoModel
from flask import Flask, render_template, request, jsonify

# Paths
UI_DIR = Path(__file__).resolve().parent
V2_DIR = UI_DIR.parent
ROOT_DIR = V2_DIR.parent

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(ROOT_DIR))

from forensic_utils import (
    compute_diff_ela_map,
    extract_patch_forensic_grid,
    pool_forensic_with_attention,
)
from model_v2 import build_model
from train_twostage_v2 import FrozenAnchorForensicAdapter
from train_residual_v2 import MultiLayerHead, SEEDS
from model import ODD2F  # untouched ODD²F 1.0 (read-only)
from ela_utils import compute_ela  # untouched ODD²F 1.0 (read-only)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "facebook/dinov2-small"

# Global lazy-loaded state
PROCESSOR = None
BACKBONE = None
ANCHORS_ML = []        # 5-seed DINOv2 Multi-Layer ensemble (94.67% Acc / 98.65% AUC)
MODELS_TWOSTAGE = []   # 5-seed Two-Stage ODD²F 2.0 ensemble (94.78% Acc / 98.63% AUC)
MODEL_V1 = None
V1_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def heatmap_overlay(rgb_img: Image.Image, map_16x16: np.ndarray, colormap=cv2.COLORMAP_INFERNO, alpha=0.52) -> Image.Image:
    base = np.asarray(rgb_img.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8)
    m = np.clip(map_16x16.astype(np.float32), 0.0, None)
    if m.max() > 1e-8:
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    m_up = cv2.resize(m, (384, 384), interpolation=cv2.INTER_CUBIC)
    m_up = np.clip(m_up, 0.0, 1.0)
    heat = cv2.applyColorMap((m_up * 255).astype(np.uint8), colormap)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base, 1.0 - alpha, heat, alpha, 0.0)
    return Image.fromarray(blended)


def render_diff_ela_visual(diff_map: np.ndarray) -> Image.Image:
    """Renders (3, 224, 224) Multi-Q Diff-ELA as a crisp RGB forensic visualization."""
    vis = np.transpose(diff_map, (1, 2, 0))  # (224, 224, 3)
    vis = np.clip(vis * 255.0, 0, 255).astype(np.uint8)
    vis = cv2.resize(vis, (384, 384), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(vis)


def load_models():
    global PROCESSOR, BACKBONE, ANCHORS_ML, MODELS_TWOSTAGE, MODEL_V1
    if BACKBONE is not None:
        return

    print(f"[ODD²F 2.0 UI] Loading {MODEL_ID} on {DEVICE}...")
    PROCESSOR = AutoImageProcessor.from_pretrained(MODEL_ID)
    BACKBONE = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager").to(DEVICE)
    BACKBONE.eval()

    ANCHORS_ML = []
    MODELS_TWOSTAGE = []
    print(f"[ODD²F 2.0 UI] Loading 5-seed Two-Stage ODD²F 2.0 + Multi-Layer ensembles...")
    for sd in SEEDS:
        anchor = MultiLayerHead().to(DEVICE)
        anchor.load_state_dict(
            torch.load(V2_DIR / "checkpoints" / f"ml_v2_seed{sd}.pth", map_location=DEVICE, weights_only=True)
        )
        anchor.eval()
        ANCHORS_ML.append(anchor)

        ts_anchor = MultiLayerHead().to(DEVICE)
        ts_model = FrozenAnchorForensicAdapter(ts_anchor).to(DEVICE)
        ts_model.load_state_dict(
            torch.load(V2_DIR / "checkpoints" / f"twostage_v2_seed{sd}.pth", map_location=DEVICE, weights_only=True)
        )
        ts_model.eval()
        MODELS_TWOSTAGE.append(ts_model)

    v1_ckpt = ROOT_DIR / "checkpoints" / "best_model.pth"
    if v1_ckpt.exists():
        print("[ODD²F 2.0 UI] Loading untouched ODD²F 1.0 checkpoint (read-only)...")
        MODEL_V1 = ODD2F().to(DEVICE)
        MODEL_V1.load_state_dict(torch.load(v1_ckpt, map_location=DEVICE, weights_only=True))
        MODEL_V1.eval()
    print("[ODD²F 2.0 UI] All models ready!")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metrics")
def api_metrics():
    comp_path = V2_DIR / "results" / "v1_vs_v2_comparison.json"
    if comp_path.exists():
        with open(comp_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Comparison metrics not found"}), 404


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    raw_bytes = file.read()
    try:
        orig_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image file: {e}"}), 400

    orig_w, orig_h = orig_img.size
    fmt = Path(file.filename).suffix.upper().lstrip(".") or "IMAGE"
    include_v1 = request.form.get("include_v1", "1") == "1"

    load_models()
    t0 = time.time()

    # Multi-Q Differential ELA
    diff_map = compute_diff_ela_map(orig_img, size=224)
    grid_feats = extract_patch_forensic_grid(diff_map, grid=16)

    # DINOv2 forward pass (single pass serves both v2 heads!)
    inputs = PROCESSOR(images=[orig_img], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)

    with torch.no_grad():
        outputs = BACKBONE(
            pixel_values=pixel_values,
            output_hidden_states=True,
            output_attentions=True,
        )
        hs = outputs.hidden_states
        b6 = hs[6][:, 0, :].float()
        b9 = hs[9][:, 0, :].float()
        b12_all = hs[12].float()
        b12_cls = b12_all[:, 0, :]
        b12_patches = b12_all[:, 1:, :]

        last_attn = outputs.attentions[-1].float()
        cls_to_patch = last_attn[:, :, 0, 1:].mean(dim=1)  # (1, 256)
        attn_norm = cls_to_patch / (cls_to_patch.sum(dim=1, keepdim=True) + 1e-8)
        patch_fg = (b12_patches * attn_norm.unsqueeze(-1)).sum(dim=1)

        attn_np = cls_to_patch[0].cpu().numpy().reshape(16, 16)
        fg_v, gl_v, bd_v = pool_forensic_with_attention(grid_feats, attn_np)

        batch = {
            "cls_b6": b6,
            "cls_b9": b9,
            "cls_b12": b12_cls,
            "patch_fg": patch_fg,
            "for_fg": torch.from_numpy(fg_v).unsqueeze(0).to(DEVICE),
            "for_global": torch.from_numpy(gl_v).unsqueeze(0).to(DEVICE),
            "for_boundary": torch.from_numpy(bd_v).unsqueeze(0).to(DEVICE),
            "for_grid": torch.from_numpy(grid_feats).unsqueeze(0).to(DEVICE),
        }

        ml_prob_list = [torch.softmax(m(batch), dim=1)[0].cpu().numpy() for m in ANCHORS_ML]
        ml_probs = np.mean(ml_prob_list, axis=0)

        ts_prob_list = [torch.softmax(m(batch), dim=1)[0].cpu().numpy() for m in MODELS_TWOSTAGE]
        ts_probs = np.mean(ts_prob_list, axis=0)

        # Live Reliability Gate score (average across 5 seeds)
        gate_vals = []
        for m in MODELS_TWOSTAGE:
            al = m.anchor(batch)
            ap = torch.softmax(al, dim=1)
            ent = -(ap * torch.log(ap.clamp_min(1e-7))).sum(dim=1, keepdim=True) / np.log(2.0)
            cf = m.for_cnn(batch["for_grid"].float())
            fe = m.for_mlp(torch.cat([batch["for_fg"], batch["for_boundary"], batch["for_global"], cf], dim=1))
            g_val = float(m.gate(torch.cat([fe, ap, ent], dim=1)).item())
            gate_vals.append(g_val)
        mean_gate = float(np.mean(gate_vals))

    v2_ms = round((time.time() - t0) * 1000.0, 1)

    def pack_result(probs, name, subtitle):
        p_fake = float(probs[0]) * 100.0
        p_real = float(probs[1]) * 100.0
        is_fake = p_fake >= p_real
        return {
            "name": name,
            "subtitle": subtitle,
            "verdict": "FAKE" if is_fake else "REAL",
            "confidence": round(p_fake if is_fake else p_real, 2),
            "prob_fake": round(p_fake, 2),
            "prob_real": round(p_real, 2),
        }

    models_out = {
        "primary": pack_result(ts_probs, "ODD²F 2.0 (Final)", "Two-Stage 5-Seed Ensemble (94.78% Acc)"),
        "gated": pack_result(ml_probs, "DINOv2 Multi-Layer", "5-Seed No-ELA Ablation (94.67% Acc)"),
    }

    # Optional live untouched ODD²F 1.0 prediction
    if include_v1 and MODEL_V1 is not None:
        t1 = time.time()
        ela_v1 = compute_ela(orig_img).convert("RGB")
        with torch.no_grad():
            out_v1 = MODEL_V1(
                V1_TRANSFORM(orig_img).unsqueeze(0).to(DEVICE),
                V1_TRANSFORM(ela_v1).unsqueeze(0).to(DEVICE),
            )
            p_v1 = torch.softmax(out_v1, dim=1)[0].cpu().numpy()
        v1_ms = round((time.time() - t1) * 1000.0, 1)
        models_out["v1"] = pack_result(p_v1, "ODD²F 1.0 (Backup)", "MobileNetV3 + ELA + CBAM (89.67% Acc)")
        models_out["v1"]["latency_ms"] = v1_ms

    # Generate visual forensic maps
    attn_norm_01 = (attn_np - attn_np.min()) / (attn_np.max() - attn_np.min() + 1e-8)
    boundary_map = attn_norm_01 * (1.0 - attn_norm_01)

    orig_thumb = orig_img.resize((384, 384), Image.Resampling.BILINEAR)
    attn_img = heatmap_overlay(orig_img, attn_np, colormap=cv2.COLORMAP_JET, alpha=0.48)
    boundary_img = heatmap_overlay(orig_img, boundary_map, colormap=cv2.COLORMAP_MAGMA, alpha=0.52)
    diff_ela_img = render_diff_ela_visual(diff_map)

    return jsonify({
        "filename": file.filename,
        "resolution": f"{orig_w} × {orig_h}",
        "format": fmt,
        "device": str(DEVICE).upper(),
        "latency_ms": v2_ms,
        "models": models_out,
        "visuals": {
            "original": pil_to_b64(orig_thumb, fmt="JPEG"),
            "attention": pil_to_b64(attn_img, fmt="JPEG"),
            "diff_ela": pil_to_b64(diff_ela_img, fmt="PNG"),
            "boundary": pil_to_b64(boundary_img, fmt="JPEG"),
        },
        "stats": {
            "ela_q95_mean": round(float(fg_v[0]), 4),
            "ela_q75_mean": round(float(fg_v[1]), 4),
            "ela_slope_mean": round(float(fg_v[2]), 4),
            "reliability_gate": round(mean_gate, 4),
        },
    })


if __name__ == "__main__":
    load_models()
    print("\n" + "=" * 54)
    print("  ODD²F 2.0 Forensic Studio running at:")
    print("  http://127.0.0.1:5050")
    print("=" * 54 + "\n")
    app.run(host="127.0.0.1", port=5050, debug=False)
