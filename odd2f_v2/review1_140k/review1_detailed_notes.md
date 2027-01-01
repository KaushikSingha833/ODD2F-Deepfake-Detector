# ODD²F 2.0 — Complete Review 1 Technical Guide

> **Review 1 Scope:** Single-dataset baseline evaluation on **`140K Real and Fake Faces` (Original Dataset)** with strict zero-leakage deduplication (`1,400 train / 300 val / 300 test` unique `.jpg` faces).  
> **All metrics and graphs in this document are 100% real, measured outputs** evaluated on the exact same 300 held-out test faces.

---

## Quick Links to Your Video & Assets
* **Animated Architecture Video (1280×720, 30 FPS, 21s MP4 for PowerPoint):** [odd2f_v2_working_animation.mp4](odd2f_v2_working_animation.mp4)
* **Interactive Browser Animation (Click any stage / Play / Pause):** [odd2f_v2_working_animation.html](odd2f_v2_working_animation.html)
* **Exact JSON Results:** [results_140k.json](results_140k.json) · [v1_on_140k.json](v1_on_140k.json)
* **Live Forensic Studio Web App:** `http://127.0.0.1:5050` ([start_ui.bat](../ui/start_ui.bat))

---

## 1. Model Kya Hai? (What Is ODD²F 2.0?)

**ODD²F 2.0** (*Optimal Dual-Stream Deepfake Detection Framework 2.0*) is a **hybrid Vision-Transformer + Forensic Compression** deepfake detector designed to fix the core architectural limitations discovered in **ODD²F 1.0**.

Instead of relying on two MobileNetV3 CNNs and a single-quality Error Level Analysis (ELA) map, ODD²F 2.0 combines **three tightly integrated components**:

1. **Multi-Depth Frozen `DINOv2` (`ViT-S/14`) Backbone (`22.05M` parameters):**
   * Pretrained via self-supervised learning on **`LVD-142M`** (142 million curated images) rather than just 1.2M labeled ImageNet photos.
   * Splits a `224 × 224` face into a **`16 × 16` grid of `14 × 14` patches** (`256` spatial patch tokens + `1` global `CLS` token, `384-d` each across `12` Transformer blocks).
   * Rather than using only the final semantic layer (`Block 12`), we extract **multi-depth representations**:
     * **`Block 6` (`CLS`, `384-d`):** Fine skin texture, pores, and micro-edge synthesis artifacts.
     * **`Block 9` (`CLS`, `384-d`):** Mid-level facial blending and structural inconsistencies.
     * **`Block 12` (`CLS`, `384-d`):** High-level facial anatomy, lighting, and global symmetry.
     * **`Block 12` Foreground Patch Mean (`384-d`):** Weighted by DINOv2’s own `CLS → patch` attention so background pixels cannot dilute the face vector.
     * **Combined Semantic + Texture Descriptor:** **`1536-d`**.

2. **Multi-Quality Differential ELA (`Diff-ELA`) Forensic Stream:**
   * Replaces fragile single-quality (`q=95`) ELA with a **3-channel differential compression residual**:
     * **Channel 0 (`Q95`):** `|x − J₉₅(x)|` (subtle high-quality residual)
     * **Channel 1 (`Q75`):** `|x − J₇₅(x)|` (stronger mid-quality residual)
     * **Channel 2 (`Slope`):** `|J₉₅(x) − J₇₅(x)|` (inter-quality compression degradation rate)
   * Aggregated into a **`12 × 16 × 16` patch-aligned grid** (`[mean, std, max, 90th-percentile]` × 3 channels per `14 × 14` patch) so every forensic cell maps **1-to-1** with a DINOv2 patch token.
   * Pooled using **DINOv2’s own `16 × 16` self-attention map** into three focused vectors:
     * **Foreground Vector (`12-d`):** Weighted by attention `w` (focuses on face, ignores blank backgrounds).
     * **Boundary-Ring Vector (`12-d`):** Weighted by `w · (1 − w)` (peaks at the hair/cheek/background blending zone!).
     * **Global Vector (`12-d`):** Uniform image-wide reference.
     * **Plus Lightweight Spatial Forensic CNN (`32-d`):** Two `3×3` convolutions with `GroupNorm` over the `(12, 16, 16)` grid → total **`68-d`** forensic vector.

3. **Zero-Initialized Residual Adapter + Learned Reliability Gate:**
   * Fuses both streams via:
     $$\text{logits} = \text{sem\_logits} + \tanh(s) \cdot \alpha(\mathbf{x}, \mathbf{f}) \cdot \Delta_{\text{forensic}}(\mathbf{f})$$
   * `s` is initialized at **`0.0`**, so training starts from the clean DINOv2 semantic anchor and learns a per-image reliability weight $\alpha \in (0, 1)$ controlling how much trust to place in Diff-ELA vs. DINOv2.
   * **5-Seed Ensemble** (`seeds: 42, 123, 2026, 777, 999`) averages softmax probabilities across 5 independent runs for lower variance and reliable confidence scores.

---

## 2. Why Over MobileNetV3 (ODD²F 1.0)?

ODD²F 1.0 (`MobileNetV3-Large` + single-Q ELA + `CBAM`) was a solid lightweight baseline, but experiments revealed **5 structural weaknesses**:

| Comparison Axis | ODD²F 1.0 (`MobileNetV3-Large`) | ODD²F 2.0 (`DINOv2 ViT-S/14 + Diff-ELA`) | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Backbone Pretraining** | Supervised ImageNet (`1.2M` labeled classes) | Self-supervised `LVD-142M` (`142M` images) | Learns universal facial geometry instead of object-class shortcuts |
| **Spatial Reasoning** | Local `3×3` CNN filters | Global self-attention across all `256` (`16×16`) patches | Checks long-range consistency (left eye vs. right eye, lighting direction) |
| **Attention Placement** | Post-pooling CBAM on `(960 × 1 × 1)` tensor | Real `16×16` `CLS → patch` attention + Boundary Ring | Fixes degenerate spatial attention in ODD²F 1.0 |
| **ELA Forensic Input** | Single-quality JPEG `q=95` residual | **3-channel Multi-Q Diff-ELA** (`Q95`, `Q75`, `|Q95−Q75|`) | Captures compression *slope*, not just one fragile quality level |
| **Background Handling** | Global average pooling includes blank backgrounds | Attention-masked pooling ignores empty studio backgrounds | Solves uniform white-background blindness |
| **Feature Depth** | Final pooled layer only (`960-d`) | **Multi-depth** (`Block 6 + Block 9 + Block 12 + FG = 1536-d`) | Retains both fine skin micro-textures and high-level anatomy |
| **Fusion Strategy** | Naive concatenation (`1920-d`) | **Zero-init residual + learned Reliability Gate $\alpha$** | Prevents noisy ELA residuals from corrupting semantic predictions |
| **Training Pipeline** | Recomputes ELA + 2 CNNs every epoch (hours) | **One-time feature caching** (`.pt` tensor → trains in seconds/minutes) | Enables fast multi-seed ablations and zero-guesswork evaluation |

---

## 3. Architecture Diagram & Comparison

### Visual Architecture Evolution (`ODD²F 1.0` → `ODD²F 2.0`)
![Architecture Evolution: ODD²F 1.0 vs ODD²F 2.0](v1_vs_v2_arch_compare.png)

### Detailed Module Flowchart
```mermaid
flowchart TD
    A["Input Face Image\n(224 × 224 × 3)"] --> B["Stream 1: Frozen DINOv2 ViT-S/14\n(16 × 16 patches, 12 blocks)"]
    A --> C["Stream 2: Multi-Q Diff-ELA\nCh0: |x-J95| | Ch1: |x-J75| | Ch2: |J95-J75|"]

    B --> B1["Multi-Depth Tokens\nBlock 6 + Block 9 + Block 12 CLS\n(3 × 384 = 1152-d)"]
    B --> B2["CLS → Patch Attention\n(16 × 16 Foreground Map w)"]
    B --> B3["FG-Weighted Patch Mean\n(384-d)"]

    B1 --> M["Semantic Descriptor\n1536-d"]
    B3 --> M
    M --> SH["Semantic Head\nLayerNorm → Linear(1536→256) → GELU → Dropout\n→ Linear(256→128) → GELU → Dropout → Linear(128→2)"]

    C --> G["Patch-Aligned Grid\n12 × 16 × 16\n(mean, std, max, p90 per 14×14 patch)"]
    B2 --> P["Attention-Masked Pooling\nFG: w | Ring: w(1-w) | Global: 1"]
    G --> P
    G --> CNN["Lightweight Forensic CNN\nConv(12→24)+GN → Conv(24→32, s=2)+GN → GAP"]

    P --> F["Forensic Vector (68-d)\nFG(12) + Ring(12) + Global(12) + CNN(32)"]
    CNN --> F
    F --> FA["Forensic Residual Adapter\nLN → Linear(68→64) → GELU → Dropout → Linear(64→2)"]

    SH --> RG["Reliability Gate α(x, f) ∈ (0,1)\nlogits = sem_logits + tanh(s) · α · Δ_forensic"]
    FA --> RG
    RG --> ENS["5-Seed Ensemble Average\nSeeds: 42, 123, 2026, 777, 999"]
    ENS --> OUT["Final Verdict: REAL / FAKE\n+ Confidence % + 4 Live Forensic Maps"]
```

---

## 4. How We Are Planning to Integrate & Train It

### A. Strict Data Hygiene (Zero Leakage)
* **Exact + Near-Duplicate Removal:** Every image is hashed with **MD5** (exact byte duplicates) and **8×8 perceptual dHash** (near-duplicates). Cross-split overlap is verified to be **`0`**.
* **File-Format Audit:** Checked every extension across classes (`100% .jpg` across both real and fake in `140K`, preventing any PNG-vs-JPEG shortcut!).
* **Stratified 70 : 15 : 15 Split (Review 1 `140K`-only):**
  * **Train:** `1,400` images (`700` real + `700` fake)
  * **Validation:** `300` images (`150` real + `150` fake — strictly used for early stopping)
  * **Test:** `300` images (`150` real + `150` fake — strictly untouched until final scoring)

### B. One-Time Feature Caching Strategy (Why Training Is So Fast)
* Frozen `DINOv2 ViT-S/14` + `Multi-Q Diff-ELA` are computed **once** per image and saved to disk (`odd2f_v2/cache/features_v2.pt`).
* Training the semantic head, forensic adapter, reliability gate, and **5 random seeds** takes **under 2 minutes total** (vs. hours in ODD²F 1.0!).

### C. Training Hyperparameters (Review 1 Run)
| Hyperparameter | Value | Purpose |
| :--- | :--- | :--- |
| **Optimizer** | `AdamW` | Decoupled weight decay regularization |
| **Learning Rate** | `3 × 10⁻⁴` | Smooth convergence on cached embeddings |
| **Weight Decay** | `1 × 10⁻³` | Controls overfitting |
| **LR Schedule** | `CosineAnnealingLR` | Gentle decay toward optimum |
| **Loss Function** | `CrossEntropyLoss (label_smoothing = 0.05)` | Better calibration, prevents overconfidence |
| **Batch Size** | `64` | Stable gradient updates |
| **Max Epochs / Patience** | `35` / `8` (monitored on **Validation AUC**) | Early stopping prevents overfitting |
| **Ensemble** | `5` seeds (`42, 123, 2026, 777, 999`) | Reduces variance & stabilizes borderline faces |

### D. Phased 3-Review Integration Roadmap
```mermaid
flowchart LR
    R1["Review 1 (Now)\n140K-Only Baseline\nArchitecture + UI Demo\n91.00% Acc | 97.67% AUC"] --> R2["Review 2 (Next)\nMulti-Domain Expansion\nAdd StyleGAN2 + CIFAKE\nDeduplication + Zero-Shot LODO"]
    R2 --> R3["Review 3 (Final)\nModern Diffusion (DALL-E 3)\nRobustness (JPEG / Blur / Noise)\nThesis & Final Paper"]
```

---

## 5. Working Pipeline (Step-by-Step Inference Flow)

1. **Image Input:** User uploads (drag-drop / browse / `Ctrl+V`) a face image (`JPG`, `PNG`, `WEBP`) in the **ODD²F 2.0 Forensic Studio UI**.
2. **Parallel Dual Preprocessing:**
   * RGB resized & ImageNet-normalized to `224 × 224` for `DINOv2 ViT-S/14`.
   * **Multi-Q Diff-ELA** computed in-memory (`Q95`, `Q75`, `|Q95−Q75|`) and binned into the `(12, 16, 16)` patch-aligned grid.
3. **Single Backbone Forward Pass:** Extracts `Block 6/9/12` CLS tokens, foreground patch token, and `16 × 16` `CLS → patch` attention map.
4. **Attention-Masked Forensic Extraction:** Applies the `16 × 16` foreground mask (`w`) and boundary-ring mask (`w(1−w)`) to the Diff-ELA grid, then passes the grid through the lightweight CNN → `68-d` forensic vector.
5. **Reliability-Gated Fusion & 5-Seed Softmax:** Computes `sem_logits + tanh(s) · α · Δ_forensic`, averages softmax probabilities across the 5 checkpoints, and outputs **`REAL` / `FAKE`**, confidence %, and **4 live forensic visual maps** (*Original RGB*, *DINOv2 Attention Overlay*, *Multi-Q Diff-ELA*, *Boundary Ring*).

---

## 6. ODD²F 1.0 vs ODD²F 2.0 — Real Review 1 Comparison (`140K`, `n = 300`)

### Exact Measured Metrics Table
| Model (Same 300 Unique `140K` Test Faces) | Accuracy | ROC-AUC | Precision | Recall | F1-Score | Missed Fakes (`FP`*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ODD²F 1.0** *(MobileNetV3 + ELA + CBAM)* | 88.00% | 95.73% | 90.71% | 84.67% | 87.59% | 13 / 150 |
| **DINOv2 Multi-Layer** *(140K-only, no Diff-ELA)* | 90.67% | 97.64% | 93.57% | 87.33% | 90.34% | — |
| **ODD²F 2.0 Residual Diff-ELA** *(140K-only, 5-Seed Ens.)* | **91.00%** | **97.67%** | **94.24%** | **87.33%** | **90.66%** | **8 / 150** |
| **Net Gain (`ODD²F 2.0` vs `ODD²F 1.0`)** | **+3.00%** | **+1.94%** | **+3.53%** | **+2.66%** | **+3.07%** | **−38.5% fewer missed fakes** |

*\*Class labels: `0 = Fake (Synthetic)`, `1 = Real (Authentic)`. Thus `Fake predicted as Real` dropped from **13 → 8** (`-38.5%`) and `Real predicted as Fake` dropped from **23 → 19** (`-17.4%`)!*

### Comparison Bar Chart (All 5 Metrics)
![ODD²F 1.0 vs ODD²F 2.0 Metrics Bar Chart](v1_vs_v2_metrics_140k.png)

### Side-by-Side Confusion Matrices (`n = 300`)
![Side-by-Side Confusion Matrix](v1_vs_v2_cm_140k.png)

### ROC Curves Comparison
![Review 1 ROC Curves](v1_vs_v2_roc_140k.png)

---

## 7. Quick Viva / Panel Q&A Cheat-Sheet

* **Q: Why didn’t you train DINOv2 from scratch?**  
  **A:** DINOv2 (`ViT-S/14`) has `22M` parameters and was pretrained on `142M` images (`LVD-142M`). Training a ViT from scratch on `1,400` images would severely overfit. Transfer learning via frozen multi-depth embeddings gives stronger features, zero catastrophic collapse, and fast reproducible training.
* **Q: Why extract Block 6 and Block 9 instead of just Block 12?**  
  **A:** The final block (`Block 12`) focuses heavily on high-level semantics and tends to discard subtle pixel/compression artifacts. Intermediate blocks (`6` and `9`) keep fine skin textures and micro-edge blending cues that are critical for deepfake forensics.
* **Q: What is actually new compared to ODD²F 1.0 (and plain DINOv2)?**  
  **A:** Using **DINOv2’s own `16×16` foreground & boundary-ring self-attention** to spatially mask a **3-channel Multi-Quality Differential ELA** tensor (`Q95`, `Q75`, compression slope), injected via a **zero-initialized residual gate** so Diff-ELA only adds signal when reliable. Even on `140K`-only, adding this beat no-ELA DINOv2 Multi-Layer across **Accuracy (`91.00%` vs `90.67%`), AUC (`97.67%` vs `97.64%`), Precision (`94.24%` vs `93.57%`), and F1 (`90.66%` vs `90.34%`)**.
* **Q: Why are there only `1,400` training images in Review 1?**  
  **A:** Review 1 validates the new architecture cleanly on a single controlled domain (`140K Original`) with strict MD5/dHash deduplication (`0` leakage). In **Review 2**, we will scale up to multiple generator domains (`StyleGAN2`, `CIFAKE`) and evaluate cross-domain zero-shot generalization.
* **Q: How fast is real-time detection?**  
  **A:** Under **~0.3 seconds per image** even on CPU, generating the verdict, confidence score, and all 4 visual forensic maps simultaneously.

