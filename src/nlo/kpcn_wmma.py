"""FP16 Tensor-Core Convex Spatiotemporal Kernel-Predicting Network (KPCN-WMMA, exp_031).

Bit-compatible with `rust/crates/nlo_cuda/kernels/kpcn_wmma.cu` and reuses
`neural_recon_wmma.cu`'s Tensor-Core NHWC `1x1` WMMA + `3x3` depthwise ops.
Zero additive RGB residuals: outputs strictly convex non-negative softmax spatial
filter weights + learned temporal blend gates (`alpha_d`, `alpha_s`, `alpha_dir`).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


KPCN_IN_PIX_CH = 24
KPCN_H_CH = 16
KPCN_UNSHUFFLED_CH = KPCN_IN_PIX_CH * 4 + KPCN_H_CH  # 112
KPCN_OUT_CH = 28
KPCN_HEAD_CH = KPCN_OUT_CH * 4 + KPCN_H_CH  # 128 (exact 2x64 WMMA!)


class KpcnWmmaNet(nn.Module):
    """65,648-param PixelUnshuffle + Depthwise-3x3 + 1x1-WMMA Recurrent KPCN U-Net."""

    def __init__(self) -> None:
        super().__init__()
        # Identical encoder-decoder to NeuralReconWMMA (proven ~2.54 ms CudaGraph @ 720p!)
        self.stem_pw0 = nn.Conv2d(KPCN_UNSHUFFLED_CH, 48, kernel_size=1)
        self.stem_dw = nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48)
        self.stem_pw1 = nn.Conv2d(48, 48, kernel_size=1)

        self.e1_pw0 = nn.Conv2d(48, 64, kernel_size=1)
        self.e1_dw = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.e1_pw1 = nn.Conv2d(64, 64, kernel_size=1)

        self.b_pw0 = nn.Conv2d(64, 96, kernel_size=1)
        self.b_dw0 = nn.Conv2d(96, 96, kernel_size=3, padding=2, dilation=2, groups=96)
        self.b_pw1 = nn.Conv2d(96, 96, kernel_size=1)
        self.b_dw1 = nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96)
        self.b_pw2 = nn.Conv2d(96, 64, kernel_size=1)

        self.d1_pw0 = nn.Conv2d(128, 64, kernel_size=1)
        self.d1_dw = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.d1_pw1 = nn.Conv2d(64, 48, kernel_size=1)

        self.d0_pw0 = nn.Conv2d(96, 48, kernel_size=1)
        self.d0_dw = nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48)
        self.d0_pw1 = nn.Conv2d(48, 48, kernel_size=1)

        # Head: 48 -> 128 (0..111 PixelShuffle(2) -> 28 ch, 112..127 -> 16ch h_curr)
        self.head_pw = nn.Conv2d(48, KPCN_HEAD_CH, kernel_size=1)

        with torch.no_grad():
            self.head_pw.bias.zero_()
            nn.init.normal_(self.head_pw.weight, mean=0.0, std=0.02)
            # Calm sensible bias init: start near gentle temporal smoothing & center-weighted kernels
            # ch 23..25 = alpha_d, alpha_s, alpha_dir; ch 26 = beta_d7; ch 27 = beta_dir
            for sub in range(4):
                self.head_pw.bias[4 * 4 + sub] = 0.6     # diffuse s=1 center logit
                self.head_pw.bias[13 * 4 + sub] = 0.6    # diffuse s=3 center logit
                self.head_pw.bias[18 * 4 + sub] = 1.0    # spec cross center logit
                self.head_pw.bias[23 * 4 + sub] = -1.8   # alpha_d ~ 0.18
                self.head_pw.bias[24 * 4 + sub] = -1.2   # alpha_s ~ 0.28
                self.head_pw.bias[25 * 4 + sub] = -1.4   # alpha_dir ~ 0.25
                self.head_pw.bias[26 * 4 + sub] = 0.0    # beta_d7 ~ 0.5
                self.head_pw.bias[27 * 4 + sub] = 0.0    # beta_dir ~ 0.5

    def ordered_layers(self) -> List[Tuple[str, nn.Conv2d, int]]:
        layers = [
            ("stem_pw0", self.stem_pw0),
            ("stem_dw", self.stem_dw),
            ("stem_pw1", self.stem_pw1),
            ("e1_pw0", self.e1_pw0),
            ("e1_dw", self.e1_dw),
            ("e1_pw1", self.e1_pw1),
            ("b_pw0", self.b_pw0),
            ("b_dw0", self.b_dw0),
            ("b_pw1", self.b_pw1),
            ("b_dw1", self.b_dw1),
            ("b_pw2", self.b_pw2),
            ("d1_pw0", self.d1_pw0),
            ("d1_dw", self.d1_dw),
            ("d1_pw1", self.d1_pw1),
            ("d0_pw0", self.d0_pw0),
            ("d0_dw", self.d0_dw),
            ("d0_pw1", self.d0_pw1),
            ("head_pw", self.head_pw),
        ]
        out: List[Tuple[str, nn.Conv2d, int]] = []
        off = 0
        for name, mod in layers:
            out.append((name, mod, off))
            off += mod.weight.numel() + mod.bias.numel()
        return out

    def total_params(self) -> int:
        return sum(m.weight.numel() + m.bias.numel() for _, m, _ in self.ordered_layers())

    def forward(self, pix24: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`pix24 [B, 24, H, W]`, `h_prev [B, 16, H/2, W/2]` -> `(ctrl28 [B, 28, H, W], h_curr [B, 16, H/2, W/2])`."""
        x = torch.cat([F.pixel_unshuffle(pix24, 2), h_prev], dim=1)
        s0 = F.silu(self.stem_pw0(x))
        skip0 = F.silu(self.stem_pw1(self.stem_dw(s0))) + s0
        p0 = F.avg_pool2d(skip0, 2)
        e1_0 = F.silu(self.e1_pw0(p0))
        skip1 = F.silu(self.e1_pw1(self.e1_dw(e1_0))) + e1_0
        p1 = F.avg_pool2d(skip1, 2)
        b0 = F.silu(self.b_pw0(p1))
        b1 = F.silu(self.b_pw1(self.b_dw0(b0))) + b0
        bot = F.silu(self.b_pw2(self.b_dw1(b1)))
        u1 = torch.cat([F.interpolate(bot, scale_factor=2.0, mode="nearest"), skip1], dim=1)
        d1 = F.silu(self.d1_pw1(self.d1_dw(F.silu(self.d1_pw0(u1)))))
        u0 = torch.cat([F.interpolate(d1, scale_factor=2.0, mode="nearest"), skip0], dim=1)
        d0 = F.silu(self.d0_pw1(self.d0_dw(F.silu(self.d0_pw0(u0)))))
        out128 = self.head_pw(d0)
        ctrl28 = F.pixel_shuffle(out128[:, 0:112], 2)
        h_curr = torch.tanh(out128[:, 112:128].clamp(-10.0, 10.0))
        return ctrl28, h_curr

    def export_flat_weights(self) -> np.ndarray:
        buf = np.zeros(self.total_params(), dtype=np.float32)
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                w = layer.weight.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                b = layer.bias.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                buf[off : off + w.size] = w
                buf[off + w.size : off + w.size + b.size] = b
        return buf

    def load_flat_weights(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float32).ravel()
        if arr.size != self.total_params():
            raise ValueError(f"Expected {self.total_params()} floats, got {arr.size}")
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                nw, nb = layer.weight.numel(), layer.bias.numel()
                layer.weight.copy_(torch.from_numpy(arr[off : off + nw].copy()).reshape(layer.weight.shape).to(layer.weight.device))
                layer.bias.copy_(torch.from_numpy(arr[off + nw : off + nw + nb].copy()).reshape(layer.bias.shape).to(layer.bias.device))


KPCN_TOTAL_PARAMS = KpcnWmmaNet().total_params()
assert KPCN_TOTAL_PARAMS == 65648, f"Expected 65648, got {KPCN_TOTAL_PARAMS}"


def save_kpcn_bin(path: str | Path, weights: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(weights, dtype=np.float32).ravel()
    assert arr.size == KPCN_TOTAL_PARAMS
    with p.open("wb") as f:
        f.write(b"KPCN")
        f.write(struct.pack("<I", KPCN_TOTAL_PARAMS))
        f.write(arr.tobytes())
    return p


def load_kpcn_bin(path: str | Path) -> np.ndarray:
    data = Path(path).read_bytes()
    if data[:4] != b"KPCN":
        raise ValueError(f"Invalid KPCN magic in {path}")
    n = struct.unpack("<I", data[4:8])[0]
    if n != KPCN_TOTAL_PARAMS:
        raise ValueError(f"Expected {KPCN_TOTAL_PARAMS} params, got {n}")
    return np.frombuffer(data[8:], dtype=np.float32).copy()


def _unfold_dilated_3x3(x: torch.Tensor, step: int) -> torch.Tensor:
    """`x [B, C, H, W]` -> `[B, 9, C, H, W]` with zero padding for out-of-bounds."""
    bsz, ch, h, w = x.shape
    xp = F.pad(x, (step, step, step, step), mode="constant", value=0.0)
    taps = []
    for dy in (-1, 0, 1):
        y0 = (dy + 1) * step
        for dx in (-1, 0, 1):
            x0 = (dx + 1) * step
            taps.append(xp[:, :, y0 : y0 + h, x0 : x0 + w])
    return torch.stack(taps, dim=1)


def _unfold_5tap(x: torch.Tensor, diag: bool) -> torch.Tensor:
    xp = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
    h, w = x.shape[-2], x.shape[-1]
    offs = ((0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)) if diag else ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    return torch.stack([xp[:, :, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dx, dy in offs], dim=1)


def kpcn_apply_differentiable(
    ctrl28: torch.Tensor,
    diff_cur: torch.Tensor,
    spec_cur: torch.Tensor,
    dir_cur: torch.Tensor,
    diff_prev_w: torch.Tensor,
    spec_prev_w: torch.Tensor,
    dir_prev_w: torch.Tensor,
    val_d: torch.Tensor,
    val_s: torch.Tensor,
    pos_t: torch.Tensor,
    norm_r: torch.Tensor,
    mat_id: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable mirror of `kpcn_update_state_and_blend_kernel` + 3-pass `kpcn_convex_spatial_kernel`.

    Returns `(diff_den, spec_den, dir_den, diff_hist, spec_hist, dir_hist)`.
    """
    valid = (pos_t[:, 3:4] >= 0.0).float()
    depth = pos_t[:, 3:4].clamp(min=0.0)
    pos = pos_t[:, 0:3]
    nrm = norm_r[:, 0:3]
    rough = norm_r[:, 3:4]

    # Temporal blend
    alpha_d = torch.where(val_d >= 0.05, 0.04 + 0.96 * torch.sigmoid(ctrl28[:, 23:24]), torch.ones_like(val_d))
    alpha_s = torch.where(val_s >= 0.05, 0.06 + 0.94 * torch.sigmoid(ctrl28[:, 24:25]), torch.ones_like(val_s))
    alpha_r = torch.where(val_d >= 0.05, 0.06 + 0.94 * torch.sigmoid(ctrl28[:, 25:26]), torch.ones_like(val_d))

    diff_h = ((1.0 - alpha_d) * diff_prev_w + alpha_d * diff_cur) * valid
    spec_h = ((1.0 - alpha_s) * spec_prev_w + alpha_s * spec_cur).clamp(min=0.0) * valid
    dir_h = ((1.0 - alpha_r) * dir_prev_w + alpha_r * dir_cur).clamp(min=0.0) * valid

    d_cur = diff_h
    s_cur = spec_h
    r_cur = dir_h
    beta_d7 = torch.sigmoid(ctrl28[:, 26:27]).unsqueeze(1)
    beta_dir = torch.sigmoid(ctrl28[:, 27:28]).unsqueeze(1)

    for pass_id, step in ((0, 1), (1, 3), (2, 7)):
        pos_n = _unfold_dilated_3x3(pos, step)
        nrm_n = _unfold_dilated_3x3(nrm, step)
        val_n = _unfold_dilated_3x3(valid, step)
        mid_n = _unfold_dilated_3x3(mat_id, step)
        d_n = _unfold_dilated_3x3(d_cur, step)

        nd = (nrm.unsqueeze(1) * nrm_n).sum(dim=2, keepdim=True)
        dp = ((pos_n - pos.unsqueeze(1)) * nrm.unsqueeze(1)).sum(dim=2, keepdim=True).abs()
        d_ptol = (0.22 * depth).clamp(min=0.07) * (1.0 + 0.15 * float(step))
        is_ctr = torch.zeros((1, 9, 1, 1, 1), device=pos.device, dtype=pos.dtype)
        is_ctr[:, 4] = 1.0
        mask_d = (val_n > 0.5) & ((is_ctr > 0.5) | ((nd >= 0.40) & (dp <= d_ptol.unsqueeze(1))))

        logits_d = ctrl28[:, (0 if pass_id == 0 else 9) : (9 if pass_id == 0 else 18)].clamp(-8.0, 8.0).unsqueeze(2)
        logits_d = logits_d - logits_d.amax(dim=1, keepdim=True)
        w_d = torch.exp(logits_d) * mask_d.float()
        if pass_id == 2:
            w_d = w_d * torch.where(is_ctr > 0.5, torch.ones_like(beta_d7), beta_d7)
        w_d = w_d / w_d.sum(dim=1, keepdim=True).clamp(min=1e-8)
        d_cur = (w_d * d_n).sum(dim=1) * valid

        if pass_id == 0:
            r_n = _unfold_dilated_3x3(r_cur, 1)
            r_ptol = (0.06 * depth).clamp(min=0.020)
            same_m = (mid_n - mat_id.unsqueeze(1)).abs() < 0.25
            mask_r = (val_n > 0.5) & (is_ctr < 0.5) & same_m & (nd >= 0.78) & (dp <= r_ptol.unsqueeze(1))
            w_r = torch.where(is_ctr > 0.5, torch.ones_like(beta_dir), (beta_dir * 0.45) * mask_r.float())
            w_r = w_r / w_r.sum(dim=1, keepdim=True).clamp(min=1e-8)
            r_cur = (w_r * r_n).sum(dim=1).clamp(min=0.0) * valid

        if pass_id in (0, 1):
            diag = pass_id == 1
            pos_s = _unfold_5tap(pos, diag)
            nrm_s = _unfold_5tap(nrm, diag)
            val_s_n = _unfold_5tap(valid, diag)
            mid_s = _unfold_5tap(mat_id, diag)
            rgh_s = _unfold_5tap(rough, diag)
            s_n = _unfold_5tap(s_cur, diag)
            is_c5 = torch.zeros((1, 5, 1, 1, 1), device=pos.device, dtype=pos.dtype)
            is_c5[:, 0] = 1.0
            nd_s = (nrm.unsqueeze(1) * nrm_s).sum(dim=2, keepdim=True)
            dp_s = ((pos_s - pos.unsqueeze(1)) * nrm.unsqueeze(1)).sum(dim=2, keepdim=True).abs()
            s_ptol = (0.08 * depth).clamp(min=0.025)
            same_ms = (mid_s - mat_id.unsqueeze(1)).abs() < 0.25
            mask_s = (val_s_n > 0.5) & ((is_c5 > 0.5) | (same_ms & (nd_s >= 0.65) & (dp_s <= s_ptol.unsqueeze(1)) & ((rough.unsqueeze(1) - rgh_s).abs() <= 0.10)))
            logits_s = ctrl28[:, 18:23].clamp(-8.0, 8.0).unsqueeze(2)
            logits_s = logits_s - logits_s.amax(dim=1, keepdim=True)
            w_s = torch.exp(logits_s) * mask_s.float()
            w_s = w_s / w_s.sum(dim=1, keepdim=True).clamp(min=1e-8)
            s_filt = (w_s * s_n).sum(dim=1).clamp(min=0.0) * valid
            do_s = (rough >= (0.055 if pass_id == 0 else 0.12)).float()
            s_cur = do_s * s_filt + (1.0 - do_s) * s_cur

    return d_cur, s_cur, r_cur, diff_h, spec_h, dir_h


def kpcn_composite_torch(
    diff_den: torch.Tensor,
    spec_den: torch.Tensor,
    dir_den: torch.Tensor,
    diff_alb_w: torch.Tensor,
    spec_alb_sf: torch.Tensor,
    emit: torch.Tensor,
    pos_t: torch.Tensor,
    vol: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = (pos_t[:, 3:4] >= 0.0).float()
    dk = (diff_alb_w[:, 0:3] * diff_alb_w[:, 3:4]).clamp(min=0.03)
    sk = (spec_alb_sf[:, 0:3] * spec_alb_sf[:, 3:4]).clamp(min=0.03)
    rgb = (diff_den + dir_den).clamp(min=0.0) * dk + spec_den.clamp(min=0.0) * sk
    if vol is not None:
        rgb = rgb + vol.clamp(min=0.0)
    return (emit + rgb * valid).clamp(min=0.0)


def _ssim_loss(pred_tm: torch.Tensor, gt_tm: torch.Tensor) -> torch.Tensor:
    mu_p = F.avg_pool2d(pred_tm, 7, stride=1, padding=3)
    mu_g = F.avg_pool2d(gt_tm, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(pred_tm * pred_tm, 7, stride=1, padding=3) - mu_p * mu_p
    sig_g = F.avg_pool2d(gt_tm * gt_tm, 7, stride=1, padding=3) - mu_g * mu_g
    sig_pg = F.avg_pool2d(pred_tm * gt_tm, 7, stride=1, padding=3) - mu_p * mu_g
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_p * mu_g + c1) * (2 * sig_pg + c2)) / ((mu_p * mu_p + mu_g * mu_g + c1) * (sig_p.clamp(min=0) + sig_g.clamp(min=0) + c2))
    return (1.0 - ssim).mean()


def kpcn_loss(pred_hdr: torch.Tensor, gt_hdr: torch.Tensor) -> torch.Tensor:
    p = pred_hdr.clamp(min=0.0, max=100.0)
    g = gt_hdr.clamp(min=0.0, max=100.0)
    ptm = p / (1.0 + p)
    gtm = g / (1.0 + g)
    l1_tm = F.l1_loss(ptm, gtm)
    l_ssim = _ssim_loss(ptm, gtm)
    gx_p = ptm[:, :, :, 1:] - ptm[:, :, :, :-1]
    gx_g = gtm[:, :, :, 1:] - gtm[:, :, :, :-1]
    gy_p = ptm[:, :, 1:, :] - ptm[:, :, :-1, :]
    gy_g = gtm[:, :, 1:, :] - gtm[:, :, :-1, :]
    l_grad = 0.5 * (F.l1_loss(gx_p, gx_g) + F.l1_loss(gy_p, gy_g))
    l_hdr = ((p - g).abs() / (g.detach() + 0.05)).clamp(max=10.0).mean()
    # Mild energy-mean term discourages asymmetric darkening bias on heavy-tailed 1-spp CV GI
    pm = ptm.mean(dim=(2, 3))
    gm = gtm.mean(dim=(2, 3))
    l_energy = F.l1_loss(pm, gm)
    return l1_tm + 0.35 * l_ssim + 0.15 * l_grad + 0.10 * l_hdr + 0.12 * l_energy
