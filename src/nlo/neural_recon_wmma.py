"""FP16 Tensor-Core PixelUnshuffle Recurrent U-Net (NeuralReconWMMA) for exp_025.

Bit-compatible between PyTorch training (`nn.Conv2d` / `F.pixel_unshuffle` / `F.pixel_shuffle`)
and `neural_recon_wmma.cu` (`sm_86` `wmma` NHWC FP16 Tensor Core execution).
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


NRW_IN_PIX_CH = 24
NRW_HIST_CH = 16
NRW_UNSHUFFLED_CH = NRW_IN_PIX_CH * 4 + NRW_HIST_CH  # 96 + 16 = 112 (7 * 16 exact WMMA!)
NRW_OUT_PIX_CH = 8  # PixelShuffle(2) from 32 channels (0..31), plus 16 hidden state (32..47) -> 48 exact!


class NeuralReconWMMA(nn.Module):
    """60.8K-param PixelUnshuffle + Depthwise-3x3 + 1x1-WMMA Recurrent U-Net."""

    def __init__(self) -> None:
        super().__init__()
        # Stem (H/2, W/2): 112 -> 48
        self.stem_pw0 = nn.Conv2d(NRW_UNSHUFFLED_CH, 48, kernel_size=1)
        self.stem_dw = nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48)
        self.stem_pw1 = nn.Conv2d(48, 48, kernel_size=1)

        # Encoder 1 (H/4, W/4): 48 -> 64
        self.e1_pw0 = nn.Conv2d(48, 64, kernel_size=1)
        self.e1_dw = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.e1_pw1 = nn.Conv2d(64, 64, kernel_size=1)

        # Bottleneck (H/8, W/8): 64 -> 96 -> 64 (dilated 3x3 + 3x3)
        self.b_pw0 = nn.Conv2d(64, 96, kernel_size=1)
        self.b_dw0 = nn.Conv2d(96, 96, kernel_size=3, padding=2, dilation=2, groups=96)
        self.b_pw1 = nn.Conv2d(96, 96, kernel_size=1)
        self.b_dw1 = nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96)
        self.b_pw2 = nn.Conv2d(96, 64, kernel_size=1)

        # Decoder 1 (H/4, W/4): concat(64, 64) = 128 -> 48
        self.d1_pw0 = nn.Conv2d(128, 64, kernel_size=1)
        self.d1_dw = nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64)
        self.d1_pw1 = nn.Conv2d(64, 48, kernel_size=1)

        # Decoder 0 (H/2, W/2): concat(48, 48) = 96 -> 48
        self.d0_pw0 = nn.Conv2d(96, 48, kernel_size=1)
        self.d0_dw = nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48)
        self.d0_pw1 = nn.Conv2d(48, 48, kernel_size=1)

        # Linear output head: 48 -> 48 (32 PixelShuffle -> 8 pix ch, 16 tanh -> h_curr)
        self.head_pw = nn.Conv2d(48, 48, kernel_size=1)

        with torch.no_grad():
            # Neutral bias init so untrained output starts calm rather than blowing out
            self.head_pw.bias.zero_()
            nn.init.normal_(self.head_pw.weight, mean=0.0, std=0.02)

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

    def forward_token_feat(self, pix24: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run on `[B, 24, H, W]` and `[B, 16, H/2, W/2]`; returns `(raw8 [B, 8, H, W], h_curr [B, 16, H/2, W/2])`."""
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

        out48 = self.head_pw(d0)
        raw8 = F.pixel_shuffle(out48[:, 0:32], 2)
        h_curr = torch.tanh(out48[:, 32:48])
        return raw8, h_curr

    def forward(self, pix24: torch.Tensor, h_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_token_feat(pix24, h_prev)

    def export_flat_weights(self) -> np.ndarray:
        n = self.total_params()
        buf = np.zeros(n, dtype=np.float32)
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                w = layer.weight.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                b = layer.bias.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                buf[off : off + w.size] = w
                buf[off + w.size : off + w.size + b.size] = b
        return buf

    def load_flat_weights(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float32).ravel()
        expected = self.total_params()
        if arr.size != expected:
            raise ValueError(f"Expected {expected} floats, got {arr.size}")
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                nw = layer.weight.numel()
                nb = layer.bias.numel()
                w = torch.from_numpy(arr[off : off + nw].copy()).reshape(layer.weight.shape)
                b = torch.from_numpy(arr[off + nw : off + nw + nb].copy()).reshape(layer.bias.shape)
                layer.weight.copy_(w.to(layer.weight.device))
                layer.bias.copy_(b.to(layer.bias.device))


NRW_TOTAL_PARAMS = NeuralReconWMMA().total_params()


def save_wmma_unet_bin(path: str | Path, weights: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(weights, dtype=np.float32).ravel()
    assert arr.size == NRW_TOTAL_PARAMS
    with p.open("wb") as f:
        f.write(struct.pack("<I", NRW_TOTAL_PARAMS))
        f.write(arr.tobytes())
    return p


def load_wmma_unet_bin(path: str | Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    n = struct.unpack("<I", raw[:4])[0]
    if n != NRW_TOTAL_PARAMS:
        raise ValueError(f"Corrupt WMMA UNet bin header {n} != {NRW_TOTAL_PARAMS}")
    return np.frombuffer(raw[4:], dtype=np.float32).copy()


def decode_wmma_hdr(raw8: torch.Tensor, aux16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bounded log-residual HDR decode `[B, 8, H, W]` + `[B, 16, H, W]` -> `(hdr_rgb, fin_d, fin_s)`.

    Matches `nrw_decode_composite_kernel` identically:
    `aux16`: `0..2: dk`, `3..5: sk`, `6..8: emit_vol`, `9: surf`, `10..12: nn_diff`, `13..15: nn_spec`.
    """
    add_ds = torch.expm1(F.softplus(raw8[:, 0:6].clamp(-12.0, 4.5)))  # max <= expm1(4.51) ~ 90.0 (explosion-proof!)
    g_d = 2.0 * torch.sigmoid(raw8[:, 6:7])
    g_s = 2.0 * torch.sigmoid(raw8[:, 7:8])

    nn_d = aux16[:, 10:13].clamp(min=0.0)
    nn_s = aux16[:, 13:16].clamp(min=0.0)
    fin_d = add_ds[:, 0:3] + nn_d * g_d
    fin_s = add_ds[:, 3:6] + nn_s * g_s

    dk = aux16[:, 0:3]
    sk = aux16[:, 3:6]
    emit_vol = aux16[:, 6:9]
    surf = aux16[:, 9:10]

    hdr = (emit_vol + surf * (fin_d * dk + fin_s * sk)).clamp(min=0.0)
    return hdr, fin_d * surf, fin_s * surf


def nrw_temporal_loss(pred_hdr: torch.Tensor, gt_hdr: torch.Tensor) -> torch.Tensor:
    """Loss combining tonemapped L2 + L1 + spatial Sobel/finite-diff edge sharpness + bounded log HDR."""
    gt_c = gt_hdr.clamp(min=0.0)
    tm_p = pred_hdr / (1.0 + pred_hdr)
    tm_g = gt_c / (1.0 + gt_c)
    l_mse = F.mse_loss(tm_p, tm_g)
    l_l1 = F.l1_loss(tm_p, tm_g)
    # Finite-difference edge gradient term sharpens specular edges & shadows without SVGF!
    dx_p = tm_p[:, :, :, 1:] - tm_p[:, :, :, :-1]
    dx_g = tm_g[:, :, :, 1:] - tm_g[:, :, :, :-1]
    dy_p = tm_p[:, :, 1:, :] - tm_p[:, :, :-1, :]
    dy_g = tm_g[:, :, 1:, :] - tm_g[:, :, :-1, :]
    l_edge = F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g)
    l_hdr = (((pred_hdr - gt_c) ** 2) / (gt_c.detach() ** 2 + 0.05)).mean()
    return 0.60 * l_mse + 0.20 * l_l1 + 0.25 * l_edge + 0.12 * l_hdr
