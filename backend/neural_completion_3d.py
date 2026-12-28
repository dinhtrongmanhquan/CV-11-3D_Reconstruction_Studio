"""
PyTorch 3D Neural Shape & Color Completion Network (`ResUNet3DCompletion`) for CV-11.

Takes a partial 3D voxel volume [B, 4, 96, 96, 96] (Occupancy [1] + RGB [3])
reconstructed from sparse/incomplete views (2-5 images) and infers the COMPLETE
3D occupancy + RGB color volume [B, 4, 96, 96, 96] learned from dense 49-view DTU scans!

Lightweight enough for RTX 3050 4 GB VRAM (FP16 AMP: ~1.1 GB peak VRAM) while
retaining multi-scale skip connections + global 3D context to bridge occluded
surfaces, missing backs, and low-texture holes cleanly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g1 = min(groups, out_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g1, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g1, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class GlobalContext3D(nn.Module):
    """Squeeze-and-Excitation 3D bottleneck so the network reasons globally over the full 3D object."""

    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(16, ch // reduction)
        self.fc = nn.Sequential(
            nn.Linear(ch, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _, _ = x.shape
        w = x.mean(dim=(2, 3, 4))
        w = self.fc(w).view(b, c, 1, 1, 1)
        return x * w


class ResUNet3DCompletion(nn.Module):
    def __init__(self, in_ch: int = 4, base_ch: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6  # 24, 48, 96, 144

        # Encoder: 96 -> 48 -> 24 -> 12 -> 6
        self.enc1 = ResBlock3D(in_ch, c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ResBlock3D(c2, c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = ResBlock3D(c3, c3)
        self.down3 = nn.Conv3d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc4 = ResBlock3D(c4, c4)
        self.down4 = nn.Conv3d(c4, c4, kernel_size=3, stride=2, padding=1, bias=False)

        # Bottleneck at 6x6x6 with global 3D object reasoning
        self.mid1 = ResBlock3D(c4, c4)
        self.gctx = GlobalContext3D(c4)
        self.mid2 = ResBlock3D(c4, c4)

        # Decoder: 6 -> 12 -> 24 -> 48 -> 96
        self.dec4 = ResBlock3D(c4 + c4, c4)
        self.dec3 = ResBlock3D(c4 + c3, c3)
        self.dec2 = ResBlock3D(c3 + c2, c2)
        self.dec1 = ResBlock3D(c2 + c1, c1)

        # Dual Output Heads: Occupancy Logit [1] + RGB Color [3]
        self.occ_head = nn.Conv3d(c1, 1, kernel_size=1)
        self.rgb_head = nn.Conv3d(c1, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))

        m = self.mid2(self.gctx(self.mid1(self.down4(e4))))

        d4 = self.dec4(torch.cat([F.interpolate(m, size=e4.shape[2:], mode="trilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[2:], mode="trilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False), e1], dim=1))

        occ_logit = self.occ_head(d1)
        rgb_pred = torch.sigmoid(self.rgb_head(d1))
        return occ_logit, rgb_pred
