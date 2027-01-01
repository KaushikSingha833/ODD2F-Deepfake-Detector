r"""
Renders a smooth 1280x720 30-FPS animated MP4 video of the ODD²F 2.0 working
architecture using REAL DINOv2 attention, boundary-ring, and Multi-Q Diff-ELA maps
extracted from a real 140K test face.

Output: d:\CMP23-89\Model\odd2f_v2\review1_140k\odd2f_v2_working_animation.mp4
"""

import json
import math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

R1_DIR = Path(r"d:\CMP23-89\Model\odd2f_v2\review1_140k")
ASSETS = R1_DIR / "video_assets"
OUT_MP4 = R1_DIR / "odd2f_v2_working_animation.mp4"

W, H = 1280, 720
FPS = 30
TOTAL_SEC = 21.0
TOTAL_FRAMES = int(FPS * TOTAL_SEC)

# Colors (RGB for PIL)
BG = (8, 13, 24)
SURFACE = (15, 23, 42)
SURFACE2 = (22, 33, 56)
CYAN = (56, 189, 248)
BLUE = (96, 165, 250)
GREEN = (16, 185, 129)
EMERALD = (110, 231, 183)
PURPLE = (167, 139, 250)
AMBER = (250, 204, 21)
RED = (239, 68, 68)
WHITE = (241, 245, 249)
MUTED = (148, 163, 184)


def load_font(size, bold=False):
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
    )
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


F_TITLE = load_font(34, True)
F_SUB = load_font(19, False)
F_HEAD = load_font(22, True)
F_BODY = load_font(17, False)
F_SMALL = load_font(14, False)
F_SMALL_B = load_font(14, True)
F_BIG = load_font(44, True)
F_TAG = load_font(15, True)


def ease_out(x):
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def blend_alpha(img: Image.Image, overlay: Image.Image, alpha: float):
    if alpha <= 0.01:
        return
    a = max(0.0, min(1.0, alpha))
    tmp = Image.blend(img, overlay, a)
    img.paste(tmp)


def draw_rounded_card(draw, box, fill=SURFACE, outline=CYAN, width=2, radius=16):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def paste_img_card(canvas, draw, pil_img, x, y, size, border_col, label, sublabel=""):
    draw_rounded_card(draw, (x - 8, y - 8, x + size + 8, y + size + 52), fill=SURFACE2, outline=border_col, width=2, radius=14)
    resized = pil_img.resize((size, size), Image.Resampling.BILINEAR)
    canvas.paste(resized, (x, y))
    draw.text((x + size // 2, y + size + 16), label, font=F_SMALL_B, fill=WHITE, anchor="mm")
    if sublabel:
        draw.text((x + size // 2, y + size + 36), sublabel, font=F_SMALL, fill=MUTED, anchor="mm")


def draw_pulse_arrow(draw, x1, y1, x2, y2, col, t, pulses=2):
    draw.line((x1, y1, x2, y2), fill=(col[0] // 2, col[1] // 2, col[2] // 2), width=4)
    # Arrowhead
    ang = math.atan2(y2 - y1, x2 - x1)
    ah = 11
    p1 = (x2 - ah * math.cos(ang - 0.5), y2 - ah * math.sin(ang - 0.5))
    p2 = (x2 - ah * math.cos(ang + 0.5), y2 - ah * math.sin(ang + 0.5))
    draw.polygon([(x2, y2), p1, p2], fill=col)
    for k in range(pulses):
        u = (t * 0.9 + k / pulses) % 1.0
        px = x1 + (x2 - x1) * u
        py = y1 + (y2 - y1) * u
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=tuple(min(255, c + 60) for c in col))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=WHITE)


def make_grid_bg():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    for gx in range(0, W, 40):
        draw.line((gx, 0, gx, H), fill=(16, 26, 46), width=1)
    for gy in range(0, H, 40):
        draw.line((0, gy, W, gy), fill=(16, 26, 46), width=1)
    return img


def draw_header_footer(draw, stage_idx, stage_title, t_norm):
    # Top bar
    draw.rectangle((0, 0, W, 74), fill=(11, 18, 34))
    draw.line((0, 74, W, 74), fill=(36, 54, 84), width=2)
    draw.rounded_rectangle((28, 17, 178, 56), radius=10, fill=(37, 99, 235), outline=CYAN, width=1)
    draw.text((103, 36), "ODD²F 2.0", font=F_HEAD, fill=WHITE, anchor="mm")
    draw.text((200, 36), stage_title, font=F_HEAD, fill=WHITE, anchor="lm")

    # Stage pill
    pill_txt = f"STAGE {stage_idx} / 6"
    draw.rounded_rectangle((W - 170, 20, W - 28, 53), radius=16, fill=(20, 42, 68), outline=CYAN, width=1)
    draw.text((W - 99, 36), pill_txt, font=F_TAG, fill=CYAN, anchor="mm")

    # Bottom progress bar
    draw.rectangle((0, H - 10, W, H), fill=(15, 23, 42))
    pw = int(W * max(0.0, min(1.0, t_norm)))
    draw.rectangle((0, H - 10, pw, H), fill=CYAN)


def main():
    meta = json.load(open(ASSETS / "sample_meta.json"))
    im_input = Image.open(ASSETS / "input_face.png").convert("RGB")
    im_grid = Image.open(ASSETS / "patch_grid.png").convert("RGB")
    im_attn = Image.open(ASSETS / "attn_overlay.png").convert("RGB")
    im_diff = Image.open(ASSETS / "diff_ela.png").convert("RGB")
    im_bound = Image.open(ASSETS / "boundary_overlay.png").convert("RGB")
    im_q95 = Image.open(ASSETS / "ela_q95.png").convert("RGB")
    im_q75 = Image.open(ASSETS / "ela_q75.png").convert("RGB")
    im_slope = Image.open(ASSETS / "ela_slope.png").convert("RGB")

    bg_base = make_grid_bg()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_MP4), fourcc, FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError("Could not open OpenCV VideoWriter!")

    # Scene schedule (seconds)
    # 0..3.0 : S1 Input & Intro
    # 3.0..6.5 : S2 Dual-Stream Split
    # 6.5..10.2 : S3 Multi-Depth DINOv2 & Attention
    # 10.2..13.8 : S4 Attention-Masked Diff-ELA & Boundary Ring
    # 13.8..17.2 : S5 Zero-Init Residual & Reliability Gate
    # 17.2..21.0 : S6 5-Seed Verdict & V1->V2 Gain
    for fidx in range(TOTAL_FRAMES):
        t = fidx / FPS
        t_norm = t / TOTAL_SEC
        canvas = bg_base.copy()
        draw = ImageDraw.Draw(canvas)

        if t < 3.0:
            p = ease_out(t / 1.0)
            draw_header_footer(draw, 1, "Working Architecture Animation — Input Face", t_norm)
            draw.text((W // 2, 130), "How ODD²F 2.0 Detects Deepfakes", font=F_TITLE, fill=WHITE, anchor="mm")
            draw.text((W // 2, 172), "Multi-Depth DINOv2 ViT-S/14  +  Attention-Masked Multi-Q Diff-ELA  +  Reliability Gate", font=F_SUB, fill=CYAN, anchor="mm")

            sz = int(230 + 30 * p)
            x0 = W // 2 - sz // 2
            y0 = 225
            paste_img_card(canvas, draw, im_input, x0, y0, sz, CYAN, "Input Face Image (224 × 224 × 3)", meta["true_label"])

            draw_rounded_card(draw, (280, 585, 1000, 660), fill=SURFACE, outline=(56, 189, 248), width=2)
            draw.text((W // 2, 622), "Real face from held-out 140K test set — traced step-by-step through the pipeline", font=F_BODY, fill=EMERALD, anchor="mm")

        elif t < 6.5:
            lt = t - 3.0
            p = ease_out(lt / 0.8)
            draw_header_footer(draw, 2, "Dual-Stream Split: Semantic ViT + Multi-Q Forensic ELA", t_norm)

            paste_img_card(canvas, draw, im_input, 56, 250, 178, CYAN, "Input RGB", "224 × 224 × 3")

            # Top arrow -> Patch Grid
            draw_pulse_arrow(draw, 244, 310, 355, 225, CYAN, lt, 2)
            paste_img_card(canvas, draw, im_grid, 368, 122, 178, CYAN, "DINOv2 Patch Grid", "16 × 16 tokens (14×14 px)")
            draw_pulse_arrow(draw, 558, 211, 645, 211, CYAN, lt, 2)
            draw_rounded_card(draw, (655, 140, 1210, 282), fill=(13, 35, 58), outline=CYAN, width=2)
            draw.text((932, 182), "Stream 1 — Frozen DINOv2 ViT-S/14", font=F_HEAD, fill=CYAN, anchor="mm")
            draw.text((932, 218), "Self-supervised on 142M images (LVD-142M)", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((932, 250), "Captures global facial geometry, symmetry & lighting", font=F_SMALL, fill=MUTED, anchor="mm")

            # Bottom arrow -> 3 Diff-ELA Channels
            draw_pulse_arrow(draw, 244, 370, 355, 480, GREEN, lt, 2)
            paste_img_card(canvas, draw, im_q95, 368, 392, 150, (251, 146, 60), "Ch 1: Q95 ELA", "|x − J₉₅(x)|")
            paste_img_card(canvas, draw, im_q75, 556, 392, 150, PURPLE, "Ch 2: Q75 ELA", "|x − J₇₅(x)|")
            paste_img_card(canvas, draw, im_slope, 744, 392, 150, GREEN, "Ch 3: Slope", "|J₉₅ − J₇₅|")
            draw_pulse_arrow(draw, 906, 467, 945, 467, GREEN, lt, 1)
            draw_rounded_card(draw, (955, 392, 1218, 594), fill=(12, 40, 36), outline=GREEN, width=2)
            draw.text((1086, 440), "Stream 2", font=F_HEAD, fill=EMERALD, anchor="mm")
            draw.text((1086, 474), "Multi-Q Diff-ELA", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((1086, 514), "More robust than", font=F_SMALL, fill=MUTED, anchor="mm")
            draw.text((1086, 536), "single q=95 ELA", font=F_SMALL, fill=MUTED, anchor="mm")
            draw.text((1086, 558), "in ODD²F 1.0", font=F_SMALL, fill=EMERALD, anchor="mm")

            draw.text((W // 2, 650), "Both streams run ONCE per image and are cached for fast multi-seed training", font=F_BODY, fill=MUTED, anchor="mm")

        elif t < 10.2:
            lt = t - 6.5
            draw_header_footer(draw, 3, "Multi-Depth Transformer Features + Foreground Attention", t_norm)

            paste_img_card(canvas, draw, im_grid, 55, 225, 200, CYAN, "16 × 16 Patch Tokens", "256 patches + CLS")

            blocks = [
                (340, 145, "Block 6  (384-d)", "Fine skin texture & micro-edges", BLUE),
                (340, 275, "Block 9  (384-d)", "Mid-level facial blending cues", CYAN),
                (340, 405, "Block 12 (384-d)", "Global anatomy & semantics", PURPLE),
            ]
            for i, (bx, by, btitle, bdesc, bcol) in enumerate(blocks):
                active = lt >= i * 0.55
                draw_pulse_arrow(draw, 265, 315, bx - 10, by + 48, bcol if active else (60, 75, 95), lt, 2 if active else 0)
                draw_rounded_card(draw, (bx, by, bx + 340, by + 96), fill=(18, 32, 56) if active else SURFACE, outline=bcol if active else (60, 75, 95), width=3 if active else 1)
                draw.text((bx + 170, by + 32), btitle, font=F_HEAD, fill=bcol if active else MUTED, anchor="mm")
                draw.text((bx + 170, by + 66), bdesc, font=F_SMALL, fill=WHITE if active else MUTED, anchor="mm")

            # Concat note -> Semantic Vector
            draw_pulse_arrow(draw, 690, 193, 760, 300, BLUE, lt, 1)
            draw_pulse_arrow(draw, 690, 323, 760, 323, CYAN, lt, 2)
            draw_pulse_arrow(draw, 690, 453, 760, 346, PURPLE, lt, 1)

            draw_rounded_card(draw, (768, 250, 962, 396), fill=(15, 42, 72), outline=CYAN, width=2)
            draw.text((865, 294), "1536-d", font=F_TITLE, fill=CYAN, anchor="mm")
            draw.text((865, 336), "B6+B9+B12+FG", font=F_SMALL_B, fill=WHITE, anchor="mm")
            draw.text((865, 362), "Multi-Depth Fusion", font=F_SMALL, fill=EMERALD, anchor="mm")

            paste_img_card(canvas, draw, im_attn, 995, 200, 225, PURPLE, "REAL DINOv2 Attention", "CLS → patch focus map")

            draw_rounded_card(draw, (140, 565, 1140, 645), fill=SURFACE, outline=PURPLE, width=2)
            draw.text((W // 2, 605), "Key Insight: Intermediate blocks (6 & 9) keep forensic texture cues that Block 12 alone throws away!", font=F_BODY, fill=WHITE, anchor="mm")

        elif t < 13.8:
            lt = t - 10.2
            draw_header_footer(draw, 4, "Attention-Masked Diff-ELA & Boundary-Ring Isolation", t_norm)

            paste_img_card(canvas, draw, im_attn, 56, 125, 180, PURPLE, "1. Attention Mask", "Where is the face?")
            paste_img_card(canvas, draw, im_diff, 56, 395, 180, GREEN, "2. Multi-Q Diff-ELA", "12 × 16 × 16 grid")

            draw_pulse_arrow(draw, 248, 225, 355, 290, PURPLE, lt, 2)
            draw_pulse_arrow(draw, 248, 495, 355, 410, GREEN, lt, 2)

            draw_rounded_card(draw, (365, 240, 585, 455), fill=(26, 28, 58), outline=AMBER, width=3)
            draw.text((475, 295), "Attention-Masked", font=F_HEAD, fill=AMBER, anchor="mm")
            draw.text((475, 328), "Forensic Pooling", font=F_HEAD, fill=AMBER, anchor="mm")
            draw.text((475, 376), "Ignores blank white", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((475, 404), "studio backgrounds!", font=F_BODY, fill=EMERALD, anchor="mm")

            draw_pulse_arrow(draw, 595, 315, 675, 260, PURPLE, lt, 2)
            draw_pulse_arrow(draw, 595, 385, 675, 470, GREEN, lt, 2)

            paste_img_card(canvas, draw, im_bound, 685, 145, 200, (244, 114, 182), "Boundary Ring", "attn × (1 − attn)")
            draw_rounded_card(draw, (685, 420, 902, 540), fill=(12, 42, 36), outline=GREEN, width=2)
            draw.text((793, 458), "Lightweight CNN", font=F_HEAD, fill=EMERALD, anchor="mm")
            draw.text((793, 492), "12→24→32 (GroupNorm)", font=F_SMALL, fill=WHITE, anchor="mm")
            draw.text((793, 518), "Spatial residual cues", font=F_SMALL, fill=MUTED, anchor="mm")

            draw_pulse_arrow(draw, 895, 245, 975, 330, (244, 114, 182), lt, 2)
            draw_pulse_arrow(draw, 912, 480, 975, 370, GREEN, lt, 2)

            draw_rounded_card(draw, (985, 275, 1225, 420), fill=(14, 40, 38), outline=EMERALD, width=3)
            draw.text((1105, 322), "68-d", font=F_TITLE, fill=EMERALD, anchor="mm")
            draw.text((1105, 362), "Forensic Vector", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((1105, 392), "FG + Ring + Global + CNN", font=F_SMALL, fill=MUTED, anchor="mm")

            draw.text((W // 2, 645), "Fixes ODD²F 1.0's degenerate 1×1 CBAM & uniform white-background blindness", font=F_BODY, fill=EMERALD, anchor="mm")

        elif t < 17.2:
            lt = t - 13.8
            p = ease_out(lt / 1.4)
            draw_header_footer(draw, 5, "Zero-Initialized Residual Fusion & Learned Reliability Gate", t_norm)

            draw_rounded_card(draw, (80, 175, 420, 315), fill=(15, 42, 72), outline=CYAN, width=2)
            draw.text((250, 218), "Semantic Head", font=F_HEAD, fill=CYAN, anchor="mm")
            draw.text((250, 254), "Multi-Layer DINOv2 (1536-d)", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((250, 286), "→ sem_logits", font=F_SMALL_B, fill=BLUE, anchor="mm")

            draw_rounded_card(draw, (80, 385, 420, 525), fill=(12, 42, 36), outline=GREEN, width=2)
            draw.text((250, 428), "Forensic Residual Adapter", font=F_HEAD, fill=EMERALD, anchor="mm")
            draw.text((250, 464), "Attn-Masked Diff-ELA (68-d)", font=F_BODY, fill=WHITE, anchor="mm")
            draw.text((250, 496), "→ Δ_forensic logits", font=F_SMALL_B, fill=GREEN, anchor="mm")

            draw_pulse_arrow(draw, 430, 245, 550, 315, CYAN, lt, 3)
            draw_pulse_arrow(draw, 430, 455, 550, 385, GREEN, lt, 3)

            draw_rounded_card(draw, (560, 235, 920, 465), fill=(30, 30, 52), outline=AMBER, width=3)
            draw.text((740, 278), "Learned Reliability Gate", font=F_HEAD, fill=AMBER, anchor="mm")
            draw.text((740, 322), "logits = sem + tanh(s) · α · Δ", font=F_HEAD, fill=WHITE, anchor="mm")

            # Animated gate meter
            gate_val = 0.67 * p
            bar_x, bar_y, bar_w, bar_h = 610, 368, 260, 28
            draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), radius=10, fill=(15, 23, 42), outline=(90, 105, 130), width=1)
            draw.rounded_rectangle((bar_x, bar_y, bar_x + int(bar_w * gate_val), bar_y + bar_h), radius=10, fill=AMBER)
            draw.text((740, 424), f"Gate α = {gate_val:.2f}  (higher on sharp faces)", font=F_SMALL_B, fill=AMBER, anchor="mm")

            draw_pulse_arrow(draw, 930, 350, 1005, 350, AMBER, lt, 2)
            draw_rounded_card(draw, (1015, 275, 1220, 425), fill=(18, 36, 52), outline=EMERALD, width=3)
            draw.text((1117, 320), "5-Seed", font=F_TITLE, fill=EMERALD, anchor="mm")
            draw.text((1117, 362), "Ensemble", font=F_HEAD, fill=WHITE, anchor="mm")
            draw.text((1117, 396), "Low Variance", font=F_SMALL, fill=MUTED, anchor="mm")

            draw.text((W // 2, 608), "Starts at scale s = 0 so the Diff-ELA branch can only ADD useful forensic signal!", font=F_BODY, fill=WHITE, anchor="mm")

        else:
            lt = t - 17.2
            p = ease_out(lt / 1.1)
            draw_header_footer(draw, 6, "Final Classification Verdict & Review 1 Results (140K)", t_norm)

            paste_img_card(canvas, draw, im_input, 70, 150, 210, RED, "Tested 140K Face", "Ground Truth: FAKE")

            fake_pct = meta["pred_fake_pct"] * p
            real_pct = meta["pred_real_pct"] * p

            draw_rounded_card(draw, (335, 140, 1205, 390), fill=(38, 16, 22), outline=RED, width=3)
            draw.text((375, 182), "5-SEED ENSEMBLE SOFTMAX OUTPUT", font=F_TAG, fill=(252, 165, 165), anchor="lm")
            draw.text((375, 238), "SYNTHETIC  (FAKE)", font=F_BIG, fill=(248, 113, 113), anchor="lm")
            draw.text((1165, 238), f"{fake_pct:.2f}%", font=F_BIG, fill=WHITE, anchor="rm")

            # Fake bar
            bx, bw = 375, 790
            draw.rounded_rectangle((bx, 290, bx + bw, 326), radius=12, fill=(15, 23, 42))
            draw.rounded_rectangle((bx, 290, bx + int(bw * fake_pct / 100.0), 326), radius=12, fill=RED)
            draw.text((bx, 354), f"Fake Probability: {fake_pct:.2f}%", font=F_BODY, fill=(252, 165, 165), anchor="lm")
            draw.text((bx + bw, 354), f"Real Probability: {real_pct:.2f}%", font=F_BODY, fill=EMERALD, anchor="rm")

            # Review 1 Comparison Banner
            draw_rounded_card(draw, (70, 445, 620, 620), fill=SURFACE2, outline=(100, 116, 139), width=2)
            draw.text((345, 488), "ODD²F 1.0  (MobileNetV3)", font=F_HEAD, fill=MUTED, anchor="mm")
            draw.text((345, 538), "88.00% Acc  ·  95.73% AUC", font=F_HEAD, fill=WHITE, anchor="mm")
            draw.text((345, 582), "Prec: 90.71%  |  Rec: 84.67%  |  F1: 87.59%", font=F_SMALL, fill=MUTED, anchor="mm")

            draw_rounded_card(draw, (660, 445, 1205, 620), fill=(11, 40, 32), outline=GREEN, width=3)
            draw.text((932, 488), "ODD²F 2.0  (DINOv2 + Diff-ELA)", font=F_HEAD, fill=EMERALD, anchor="mm")
            draw.text((932, 538), "91.00% Acc  ·  97.67% AUC", font=F_HEAD, fill=WHITE, anchor="mm")
            draw.text((932, 582), "+3.00% Acc  ·  +1.94% AUC  ·  +3.07% F1", font=F_SMALL_B, fill=EMERALD, anchor="mm")

            draw.text((W // 2, 668), "Next in Review 2: Multi-Domain Training (StyleGAN2 + CIFAKE) & Zero-Shot Generalization", font=F_BODY, fill=CYAN, anchor="mm")

        frame_bgr = cv2.cvtColor(np.asarray(canvas, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Saved animated architecture video: {OUT_MP4} ({mb:.2f} MB, {TOTAL_FRAMES} frames @ {FPS} FPS)")


if __name__ == "__main__":
    main()
