"""
Classic Single-Stage PyTorch MVSNet (Yao et al., ECCV 2018) tailored for CV-11
sparse-view training & comparison against CasMVSNet on RTX 3050 4 GB VRAM.

Architecture:
  1. 2D Multi-scale FeatureNet (downsamples 1/4 resolution, 32 feature channels)
  2. Differentiable Homography Warping across D=64 depth hypotheses
  3. Variance-based Cost Volume aggregation (works for arbitrary 2/3/5+ views!)
  4. 3D UNet Cost Volume Regularization -> Probability Volume (softmax)
  5. Soft-Argmin Depth Regression + Photometric Confidence Map (sum of top-4 neighbor probs)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnReLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ConvBnReLU3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FeatureNet2D(nn.Module):
    def __init__(self, out_ch: int = 32):
        super().__init__()
        self.conv0 = ConvBnReLU(3, 8, 3, 1, 1)
        self.conv1 = ConvBnReLU(8, 8, 3, 1, 1)
        self.conv2 = ConvBnReLU(8, 16, 5, 2, 2)
        self.conv3 = ConvBnReLU(16, 16, 3, 1, 1)
        self.conv4 = ConvBnReLU(16, 16, 3, 1, 1)
        self.conv5 = ConvBnReLU(16, out_ch, 5, 2, 2)
        self.conv6 = ConvBnReLU(out_ch, out_ch, 3, 1, 1)
        self.feature = nn.Conv2d(out_ch, out_ch, 3, 1, 1)

    def forward(self, x):
        x = self.conv1(self.conv0(x))
        x = self.conv4(self.conv3(self.conv2(x)))
        x = self.conv6(self.conv5(x))
        return self.feature(x)


class CostRegNet3D(nn.Module):
    def __init__(self, in_ch: int = 32):
        super().__init__()
        self.conv0 = ConvBnReLU3D(in_ch, 8)
        self.conv1 = ConvBnReLU3D(8, 16, s=2)
        self.conv2 = ConvBnReLU3D(16, 16)
        self.conv3 = ConvBnReLU3D(16, 32, s=2)
        self.conv4 = ConvBnReLU3D(32, 32)
        self.conv5 = ConvBnReLU3D(32, 64, s=2)
        self.conv6 = ConvBnReLU3D(64, 64)

        self.conv7 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, 3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )
        self.conv9 = nn.Sequential(
            nn.ConvTranspose3d(32, 16, 3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
        )
        self.conv11 = nn.Sequential(
            nn.ConvTranspose3d(16, 8, 3, padding=1, output_padding=1, stride=2, bias=False),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
        )
        self.prob = nn.Conv3d(8, 1, 3, stride=1, padding=1)

    def forward(self, x):
        c0 = self.conv0(x)
        c2 = self.conv2(self.conv1(c0))
        c4 = self.conv4(self.conv3(c2))
        x = self.conv6(self.conv5(c4))
        x = c4 + F.interpolate(self.conv7(x), size=c4.shape[2:], mode="trilinear", align_corners=False)
        x = c2 + F.interpolate(self.conv9(x), size=c2.shape[2:], mode="trilinear", align_corners=False)
        x = c0 + F.interpolate(self.conv11(x), size=c0.shape[2:], mode="trilinear", align_corners=False)
        return self.prob(x).squeeze(1)  # [B, D, H, W]


def homo_warp(src_fea: torch.Tensor, src_proj: torch.Tensor, ref_proj: torch.Tensor, depth_values: torch.Tensor):
    """Differentiable homography warping [B, C, H, W] -> [B, C, D, H, W]."""
    b, c, h, w = src_fea.shape
    num_d = depth_values.shape[1]

    with torch.no_grad():
        proj = torch.matmul(src_proj, torch.inverse(ref_proj))
        rot = proj[:, :3, :3]
        trans = proj[:, :3, 3:4]
        y, x = torch.meshgrid(
            torch.arange(0, h, dtype=torch.float32, device=src_fea.device),
            torch.arange(0, w, dtype=torch.float32, device=src_fea.device),
            indexing="ij",
        )
        xyz = torch.stack([x.reshape(-1), y.reshape(-1), torch.ones(h * w, device=src_fea.device)])  # [3, HW]
        xyz = xyz.unsqueeze(0).repeat(b, 1, 1)  # [B, 3, HW]
        rot_xyz = torch.matmul(rot, xyz).unsqueeze(2).repeat(1, 1, num_d, 1) * depth_values.view(b, 1, num_d, 1)
        proj_xyz = rot_xyz + trans.view(b, 3, 1, 1)
        z_raw = proj_xyz[:, 2:3]
        z_valid = z_raw > 1e-6
        proj_xy = proj_xyz[:, :2] / torch.where(z_valid, z_raw, torch.ones_like(z_raw))
        denom_x = max((w - 1) / 2.0, 1.0)
        denom_y = max((h - 1) / 2.0, 1.0)
        proj_x_norm = proj_xy[:, 0] / denom_x - 1.0
        proj_y_norm = proj_xy[:, 1] / denom_y - 1.0
        # Push points behind the reference/source camera strictly outside [-1, 1] so padding_mode="zeros" discards them
        z_ok = z_valid.squeeze(1)
        proj_x_norm = torch.where(z_ok, proj_x_norm, torch.full_like(proj_x_norm, -2.0))
        proj_y_norm = torch.where(z_ok, proj_y_norm, torch.full_like(proj_y_norm, -2.0))
        grid = torch.stack([proj_x_norm, proj_y_norm], dim=-1).view(b, num_d * h, w, 2)

    warped = F.grid_sample(
        src_fea, grid.to(src_fea.dtype), mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return warped.view(b, c, num_d, h, w)


class MVSNetClassic(nn.Module):
    """Classic single-stage MVSNet (ECCV 2018) returning full-res upsampled depth + confidence."""

    def __init__(self, ndepths: int = 64):
        super().__init__()
        self.ndepths = ndepths
        self.feature = FeatureNet2D(out_ch=32)
        self.cost_reg = CostRegNet3D(in_ch=32)

    def forward(self, imgs: torch.Tensor, proj_mats_q: torch.Tensor, depth_values: torch.Tensor):
        """
        imgs: [B, V, 3, H, W]
        proj_mats_q: [B, V, 4, 4] (K_1/4 @ Extrinsic)
        depth_values: [B, D]
        """
        b, v, _, h_full, w_full = imgs.shape
        imgs_list = torch.unbind(imgs, dim=1)
        projs = torch.unbind(proj_mats_q, dim=1)
        feats = [self.feature(im) for im in imgs_list]

        ref_feat, src_feats = feats[0], feats[1:]
        ref_proj, src_projs = projs[0], projs[1:]

        with torch.amp.autocast("cuda", enabled=False):
            ref_feat32 = ref_feat.float()
            ref_vol = ref_feat32.unsqueeze(2).repeat(1, 1, depth_values.shape[1], 1, 1)
            vol_sum = ref_vol
            vol_sq_sum = ref_vol * ref_vol
            for sf, sp in zip(src_feats, src_projs):
                wvol = homo_warp(sf.float(), sp.float(), ref_proj.float(), depth_values.float())
                vol_sum = vol_sum + wvol
                vol_sq_sum = vol_sq_sum + wvol * wvol

            cost_vol = (vol_sq_sum / v - (vol_sum / v) ** 2).clamp(0.0, 1e4)
            prob_logits = self.cost_reg(cost_vol)
            prob_vol = F.softmax(prob_logits.float(), dim=1)  # [B, D, H/4, W/4]
            depth_q = torch.sum(prob_vol * depth_values.float()[:, :, None, None], dim=1)  # [B, H/4, W/4]

        # Classic MVSNet photometric confidence: sum of 4 adjacent depth probabilities around argmax
        with torch.no_grad():
            prob_sum4 = 4.0 * F.avg_pool3d(
                F.pad(prob_vol.unsqueeze(1), (0, 0, 0, 0, 1, 2)), (4, 1, 1), stride=1, padding=0
            ).squeeze(1)
            d_idx = torch.argmax(prob_vol, dim=1, keepdim=True)
            conf_q = torch.gather(prob_sum4, 1, d_idx).squeeze(1).clamp(0.0, 1.0)

        depth_full = F.interpolate(depth_q.unsqueeze(1), size=(h_full, w_full), mode="bilinear", align_corners=False).squeeze(1)
        conf_full = F.interpolate(conf_q.unsqueeze(1), size=(h_full, w_full), mode="bilinear", align_corners=False).squeeze(1)
        return {"depth": depth_full, "depth_q": depth_q, "photometric_confidence": conf_full}
