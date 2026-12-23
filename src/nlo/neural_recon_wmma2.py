"""Geometry-Guided Full-Res Residual Neural Reconstruction (`NeuralReconWMMA2`, exp_026).

Reuses the ultra-fast 61,728-param FP16 Tensor-Core PixelUnshuffle U-Net backbone from
`neural_recon_wmma.py`, but decomposes light cleanly:
  1) Preserves full-res direct lighting (`direct_diff`, `direct_spec`) with learned temporal +
     3x3 plane/edge spatial filtering (zero H/2 downsampling of direct shadow/neon colors!).
  2) Preserves crisp full-res mirrors & parallax-temporal glossy reflections (`rough < 0.08..0.30`).
  3) Uses 4-tap tangent-plane + normal + mat_id joint-bilateral upsampling on U-Net coarse
     channels (`0..15`) plus full-res PixelShuffle(2) micro-detail (`16..31`) to reconstruct
     noise-free, leak-free indirect GI from `NeuralField64+` + `1/9` plane-gathered probes.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neural_recon_wmma import NRW_TOTAL_PARAMS, NeuralReconWMMA


NRW2_AUX_CH = 39
NRW2_TOTAL_PARAMS = NRW_TOTAL_PARAMS


class NeuralReconWMMA2(NeuralReconWMMA):
    """61,728-param FP16 Tensor-Core backbone outputting full-48 head features `[B, 48, H/2, W/2]`."""

    def forward_head48(self, pix24: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([F.pixel_unshuffle(pix24, 2), h_prev], dim=1)  # [B, 112, H/2, W/2]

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

        head48 = self.head_pw(d0)
        h_curr = torch.tanh(head48[:, 32:48])
        return head48, h_curr


def save_wmma2_unet_bin(path: str | Path, weights: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(weights, dtype=np.float32).ravel()
    assert arr.size == NRW2_TOTAL_PARAMS
    with p.open("wb") as f:
        f.write(struct.pack("<I", NRW2_TOTAL_PARAMS))
        f.write(arr.tobytes())
    return p


def load_wmma2_unet_bin(path: str | Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    n = struct.unpack("<I", raw[:4])[0]
    if n != NRW2_TOTAL_PARAMS:
        raise ValueError(f"Corrupt WMMA2 UNet bin header {n} != {NRW2_TOTAL_PARAMS}")
    return np.frombuffer(raw[4:], dtype=np.float32).copy()


def _bilateral_upsample_2x(feat_h2: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """Exact 4-tap tangent-plane joint-bilateral upsample from `[B, C, H/2, W/2]` -> `[B, C, H, W]`.

    Matches `nrw2_pregather_full_kernel` + `nrw2_decode_composite_kernel` coordinate math identically.
    """
    b, c, h2, w2 = feat_h2.shape
    h, w = h2 * 2, w2 * 2
    device = feat_h2.device

    xs = torch.arange(w, device=device, dtype=torch.float32)
    ys = torch.arange(h, device=device, dtype=torch.float32)
    fx2 = 0.5 * (xs + 0.5) - 0.5
    fy2 = 0.5 * (ys + 0.5) - 0.5

    x0 = torch.clamp(torch.floor(fx2).long(), 0, w2 - 1)
    y0 = torch.clamp(torch.floor(fy2).long(), 0, h2 - 1)
    x1 = torch.clamp(x0 + 1, max=w2 - 1)
    y1 = torch.clamp(y0 + 1, max=h2 - 1)

    flat = feat_h2.reshape(b, c, h2 * w2)
    idx00 = (y0[:, None] * w2 + x0[None, :]).reshape(-1)
    idx10 = (y0[:, None] * w2 + x1[None, :]).reshape(-1)
    idx01 = (y1[:, None] * w2 + x0[None, :]).reshape(-1)
    idx11 = (y1[:, None] * w2 + x1[None, :]).reshape(-1)

    t00 = flat[:, :, idx00].reshape(b, c, h, w)
    t10 = flat[:, :, idx10].reshape(b, c, h, w)
    t01 = flat[:, :, idx01].reshape(b, c, h, w)
    t11 = flat[:, :, idx11].reshape(b, c, h, w)

    return (
        t00 * w_up[:, 0:1]
        + t10 * w_up[:, 1:2]
        + t01 * w_up[:, 2:3]
        + t11 * w_up[:, 3:4]
    )


def _warp_full(buf: torch.Tensor, warp_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather `[B, C, H, W]` at valid pixel index `warp_idx [B, H*W]` (`-1` => zero & mask=0)."""
    b, c, h, w = buf.shape
    hw = h * w
    flat_idx = warp_idx.reshape(b, hw).long()
    valid = (flat_idx >= 0).reshape(b, 1, h, w)
    safe_idx = torch.clamp(flat_idx, min=0).unsqueeze(1).expand(b, c, hw)
    warped = torch.gather(buf.reshape(b, c, hw), 2, safe_idx).reshape(b, c, h, w)
    return torch.where(valid, warped, torch.zeros_like(warped)), valid


def decode_wmma2_hdr(
    head48: torch.Tensor,
    aux39: torch.Tensor,
    prev_dir_d: torch.Tensor,
    prev_dir_s: torch.Tensor,
    prev_ind_d: torch.Tensor,
    prev_spec: torch.Tensor,
    warp_full: torch.Tensor,
    spec_warp_full: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Geometry-guided residual full-res decoder matching `nrw2_decode_composite_kernel`.

    `aux39` layout:
      0..2  dd_raw      3..5  dd_filt      6..8  ds_raw      9..11 ds_filt
      12..14 nn_diff    15..17 nn_spec     18..20 probe_gth   21..23 spec_cb
      24..26 dk         27..29 sk          30..32 emit_vol    33 surf   34 rough
      35..38 w_up[0..3]
    """
    dd_raw = aux39[:, 0:3]
    dd_filt = aux39[:, 3:6]
    ds_raw = aux39[:, 6:9]
    ds_filt = aux39[:, 9:12]
    nn_diff = aux39[:, 12:15].clamp(min=0.0)
    nn_spec = aux39[:, 15:18].clamp(min=0.0)
    probe_gth = aux39[:, 18:21].clamp(min=0.0)
    spec_cb = aux39[:, 21:24].clamp(min=0.0)
    dk = aux39[:, 24:27]
    sk = aux39[:, 27:30]
    emit_vol = aux39[:, 30:33]
    surf = aux39[:, 33:34]
    rough = aux39[:, 34:35]
    w_up = aux39[:, 35:39]

    up16 = _bilateral_upsample_2x(head48[:, 0:16], w_up)
    fine4 = F.pixel_shuffle(head48[:, 16:32], 2)

    fine_ind_d = 0.35 * torch.tanh(fine4[:, 0:3])
    ao_micro = 0.65 + 0.55 * torch.sigmoid(fine4[:, 3:4])

    res_d = torch.expm1(F.softplus(up16[:, 0:3].clamp(-12.0, 3.8)))
    res_s = torch.expm1(F.softplus(up16[:, 3:6].clamp(-12.0, 3.8)))
    alpha_dir = 0.15 + 0.85 * torch.sigmoid(up16[:, 6:7])
    beta_dir_s = torch.sigmoid(up16[:, 7:8])
    alpha_ind_d = 0.10 + 0.80 * torch.sigmoid(up16[:, 8:9])
    w_nf_d = 1.50 * torch.sigmoid(up16[:, 9:10])
    w_probe_d = 1.50 * torch.sigmoid(up16[:, 10:11])
    w_spec_net = torch.sigmoid(up16[:, 11:12])
    alpha_ind_s = 0.15 + 0.70 * torch.sigmoid(up16[:, 12:13])
    w_nf_s = 1.50 * torch.sigmoid(up16[:, 13:14])

    p_dd, v_full = _warp_full(prev_dir_d, warp_full)
    p_ds, _ = _warp_full(prev_dir_s, warp_full)
    p_id, _ = _warp_full(prev_ind_d, warp_full)
    p_sp, v_spec = _warp_full(prev_spec, spec_warp_full)

    dd_s = dd_raw + beta_dir_s * (dd_filt - dd_raw)
    ds_s = ds_raw + beta_dir_s * (ds_filt - ds_raw)
    dir_d_curr = torch.where(v_full, p_dd + alpha_dir * (dd_s - p_dd), dd_s)
    dir_s_curr = torch.where(v_full, p_ds + alpha_dir * (ds_s - p_ds), ds_s)

    ind_d_est = (w_probe_d * probe_gth + w_nf_d * nn_diff + 0.25 * res_d + fine_ind_d).clamp(min=0.0) * ao_micro
    ind_d_curr = torch.where(v_full, p_id + alpha_ind_d * (ind_d_est - p_id), ind_d_est)

    spec_temp = torch.where(v_spec, p_sp + alpha_ind_s * (spec_cb - p_sp), spec_cb)
    neural_s = w_nf_s * nn_spec + 0.25 * res_s
    r_gate = torch.clamp((rough - 0.08) / 0.22, 0.0, 1.0)
    w_ns = r_gate * w_spec_net
    ind_s_curr = spec_temp + w_ns * (neural_s - spec_temp)

    hdr = (emit_vol + surf * ((dir_d_curr + ind_d_curr) * dk + (dir_s_curr + ind_s_curr) * sk)).clamp(min=0.0)
    state = {
        "dir_d": dir_d_curr,
        "dir_s": dir_s_curr,
        "ind_d": ind_d_curr,
        "spec": ind_s_curr,
    }
    return hdr, state


def nrw2_temporal_loss(pred_hdr: torch.Tensor, gt_hdr: torch.Tensor) -> torch.Tensor:
    """Loss combining tonemapped L2 + L1 + spatial Sobel gradient sharpness + color-preserving rel HDR."""
    gt_c = gt_hdr.clamp(min=0.0)
    tm_p = pred_hdr / (1.0 + pred_hdr)
    tm_g = gt_c / (1.0 + gt_c)
    l_mse = F.mse_loss(tm_p, tm_g)
    l_l1 = F.l1_loss(tm_p, tm_g)
    dx_p = tm_p[:, :, :, 1:] - tm_p[:, :, :, :-1]
    dx_g = tm_g[:, :, :, 1:] - tm_g[:, :, :, :-1]
    dy_p = tm_p[:, :, 1:, :] - tm_p[:, :, :-1, :]
    dy_g = tm_g[:, :, 1:, :] - tm_g[:, :, :-1, :]
    l_edge = F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g)
    l_hdr = (((pred_hdr - gt_c) ** 2) / (gt_c.detach() ** 2 + 0.05)).mean()
    return 0.65 * l_mse + 0.20 * l_l1 + 0.30 * l_edge + 0.12 * l_hdr
