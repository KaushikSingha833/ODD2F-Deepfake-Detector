"""
ODD²F 2.0 - Modular Model Definitions for Controlled Ablation
All variants operate on cached DINOv2 + Multi-Q Differential ELA features.
"""

import torch
import torch.nn as nn


class DINOv2SingleProbe(nn.Module):
    """Standard published baseline: frozen DINOv2 Block-12 CLS -> MLP."""
    def __init__(self, dim=384, hidden=256, dropout=0.3, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, b):
        return self.net(b["cls_b12"])


class DINOv2MultiLayerProbe(nn.Module):
    """Multi-depth DINOv2 (Block 6 + Block 9 + Block 12 CLS + foreground patch)."""
    def __init__(self, dim=384, hidden=256, dropout=0.3, num_classes=2):
        super().__init__()
        in_dim = dim * 4
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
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


class DINOv2DiffELAConcat(nn.Module):
    """Naive concat ablation: DINOv2 Block-12 CLS + unmasked global Diff-ELA."""
    def __init__(self, dino_dim=384, for_dim=12, hidden=256, dropout=0.3, num_classes=2):
        super().__init__()
        self.for_proj = nn.Sequential(
            nn.LayerNorm(for_dim),
            nn.Linear(for_dim, 64),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            nn.LayerNorm(dino_dim + 64),
            nn.Linear(dino_dim + 64, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, b):
        f = self.for_proj(b["for_global"])
        x = torch.cat([b["cls_b12"], f], dim=1)
        return self.net(x)


class ODD2Fv2Gated(nn.Module):
    """
    Proposed ODD²F 2.0:
      - Multi-Depth DINOv2 semantic/texture stream (Block 6 + 9 + 12 + fg patch)
      - Attention-Masked & Boundary-Ring Multi-Q Diff-ELA forensic stream
        + lightweight spatial ConvNet on the patch-aligned (12, 16, 16) Diff-ELA grid
      - Learned Reliability Gate alpha in (0, 1) balancing semantic vs forensic trust per image
    """
    def __init__(self, dino_dim=384, for_stat_dim=36, proj_dim=192, dropout=0.35, num_classes=2):
        super().__init__()
        # Semantic + multi-depth texture branch
        self.sem_branch = nn.Sequential(
            nn.LayerNorm(dino_dim * 4),
            nn.Linear(dino_dim * 4, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(proj_dim),
        )

        # Compact spatial forensic CNN over (12, 16, 16) patch-aligned Diff-ELA grid
        self.for_cnn = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # Combined forensic branch: [fg_masked (12), boundary_ring (12), global (12), cnn (64)]
        self.for_branch = nn.Sequential(
            nn.LayerNorm(for_stat_dim + 64),
            nn.Linear(for_stat_dim + 64, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(proj_dim),
        )

        # Per-image reliability gate (learns when to trust Diff-ELA vs DINOv2)
        self.gate = nn.Sequential(
            nn.Linear(proj_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, proj_dim),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, b):
        sem_in = torch.cat([b["cls_b6"], b["cls_b9"], b["cls_b12"], b["patch_fg"]], dim=1)
        sem_feat = self.sem_branch(sem_in)

        cnn_feat = self.for_cnn(b["for_grid"].float())
        for_in = torch.cat([b["for_fg"], b["for_boundary"], b["for_global"], cnn_feat], dim=1)
        for_feat = self.for_branch(for_in)

        alpha = self.gate(torch.cat([sem_feat, for_feat], dim=1))
        gated_mix = alpha * sem_feat + (1.0 - alpha) * for_feat
        # Keep residual semantic anchor + reliability-gated fusion
        fused = torch.cat([gated_mix, sem_feat - for_feat], dim=1)
        return self.classifier(fused)


def build_model(name: str):
    if name == "dino_single":
        return DINOv2SingleProbe()
    if name == "dino_multilayer":
        return DINOv2MultiLayerProbe()
    if name == "dino_ela_concat":
        return DINOv2DiffELAConcat()
    if name == "odd2f_v2_gated":
        return ODD2Fv2Gated()
    raise ValueError(f"Unknown model name: {name}")

