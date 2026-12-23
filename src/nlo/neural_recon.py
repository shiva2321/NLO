"""Offline-Trained Generalizable 3-Scale Neural Reconstructor U-Net (exp_024 Option 3).

Exact PyTorch twin of `rust/crates/nlo_cuda/kernels/neural_recon_unet.cu` (`74,204` FP32 params).
Input:  [B, 24, H, W] (raw 1-spp direct + sparse 1/16 GI probes or NeuralField64+ + G-buffer + prev frame)
Output: [B, 12, H, W] (pre-softplus log1p predictions: diff_direct[3], spec_direct[3], diff_gi[3], spec_gi[3])
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

UNET_TOTAL_PARAMS = 74204


class OfflineGenUNet(nn.Module):
    """Compact 3-scale geometry-aware NCHW U-Net matching `neural_recon_unet.cu` bit-compatibly."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(24, 12, kernel_size=1, padding=0)
        self.e0 = nn.Conv2d(12, 12, kernel_size=3, padding=1)
        self.e1_0 = nn.Conv2d(12, 32, kernel_size=3, padding=1)
        self.e1_1 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.b_0 = nn.Conv2d(32, 48, kernel_size=3, padding=1)
        self.b_1 = nn.Conv2d(48, 48, kernel_size=3, padding=2, dilation=2)
        self.b_2 = nn.Conv2d(48, 32, kernel_size=3, padding=1)
        self.dec1_0 = nn.Conv2d(64, 32, kernel_size=1, padding=0)
        self.dec1_1 = nn.Conv2d(32, 24, kernel_size=3, padding=1)
        self.dec0_0 = nn.Conv2d(36, 16, kernel_size=1, padding=0)
        self.dec0_1 = nn.Conv2d(16, 12, kernel_size=3, padding=1)

        nn.init.constant_(self.dec0_1.bias, -0.5)

    def ordered_layers(self) -> List[Tuple[str, nn.Conv2d, int]]:
        return [
            ("stem", self.stem, 0),
            ("e0", self.e0, 300),
            ("e1_0", self.e1_0, 1608),
            ("e1_1", self.e1_1, 5096),
            ("b_0", self.b_0, 14344),
            ("b_1", self.b_1, 28216),
            ("b_2", self.b_2, 49000),
            ("dec1_0", self.dec1_0, 62856),
            ("dec1_1", self.dec1_1, 64936),
            ("dec0_0", self.dec0_0, 71872),
            ("dec0_1", self.dec0_1, 72464),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip0 = F.relu(self.e0(F.relu(self.stem(x))))
        p0 = F.avg_pool2d(skip0, kernel_size=2, stride=2)

        x1 = F.relu(self.e1_0(p0))
        skip1 = F.relu(self.e1_1(x1))
        p1 = F.avg_pool2d(skip1, kernel_size=2, stride=2)

        b = F.relu(self.b_0(p1))
        b = F.relu(self.b_1(b))
        b = F.relu(self.b_2(b))

        u1 = F.interpolate(b, scale_factor=2, mode="nearest")
        d1 = F.relu(self.dec1_0(torch.cat([u1, skip1], dim=1)))
        d1 = F.relu(self.dec1_1(d1))

        u0 = F.interpolate(d1, scale_factor=2, mode="nearest")
        d0 = F.relu(self.dec0_0(torch.cat([u0, skip0], dim=1)))
        return self.dec0_1(d0)

    def export_flat_weights(self) -> np.ndarray:
        """Export exact 163,748-float array matching `neural_recon_unet.cu`."""
        buf = np.zeros(UNET_TOTAL_PARAMS, dtype=np.float32)
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                w = layer.weight.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                b = layer.bias.detach().cpu().contiguous().numpy().ravel().astype(np.float32)
                buf[off : off + w.size] = w
                buf[off + w.size : off + w.size + b.size] = b
        return buf

    def load_flat_weights(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=np.float32).ravel()
        if arr.size != UNET_TOTAL_PARAMS:
            raise ValueError(f"Expected {UNET_TOTAL_PARAMS} floats, got {arr.size}")
        with torch.no_grad():
            for _name, layer, off in self.ordered_layers():
                nw = layer.weight.numel()
                nb = layer.bias.numel()
                w = torch.from_numpy(arr[off : off + nw].copy()).reshape(layer.weight.shape)
                b = torch.from_numpy(arr[off + nw : off + nw + nb].copy()).reshape(layer.bias.shape)
                layer.weight.copy_(w.to(layer.weight.device))
                layer.bias.copy_(b.to(layer.bias.device))


def save_unet_weights_bin(path: str | Path, weights: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(weights, dtype=np.float32).ravel()
    assert arr.size == UNET_TOTAL_PARAMS
    with p.open("wb") as f:
        f.write(struct.pack("<I", UNET_TOTAL_PARAMS))
        f.write(arr.tobytes())
    return p


def load_unet_weights_bin(path: str | Path) -> np.ndarray:
    p = Path(path)
    raw = p.read_bytes()
    n = struct.unpack("<I", raw[:4])[0]
    if n != UNET_TOTAL_PARAMS:
        raise ValueError(f"Corrupt UNet bin header {n} != {UNET_TOTAL_PARAMS}")
    return np.frombuffer(raw[4:], dtype=np.float32).copy()


def decode_and_remodulate(raw12: torch.Tensor, aux10: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode [B, 12, H, W] network output using [B, 10, H, W] modulation tensors.

    Returns `(hdr_rgb [B, 3, H, W], demod_diff [B, 3, H, W], demod_spec [B, 3, H, W])`.
    Matches `unet_decode_composite_kernel` identically.
    """
    pos_val = torch.expm1(F.softplus(raw12.clamp(-16.0, 16.0)))
    dd = pos_val[:, 0:3]
    ds = pos_val[:, 3:6]
    gd = pos_val[:, 6:9]
    gs = pos_val[:, 9:12]

    fin_d = dd + gd
    fin_s = ds + gs

    dk = aux10[:, 0:3]
    sk = aux10[:, 3:6]
    emit_vol = aux10[:, 6:9]
    surf = aux10[:, 9:10]

    hdr = (emit_vol + surf * (fin_d * dk + fin_s * sk)).clamp(min=0.0)
    return hdr, fin_d * surf, fin_s * surf


def composite_hdr_and_tm_loss(
    pred_hdr: torch.Tensor,
    gt_hdr: torch.Tensor,
) -> torch.Tensor:
    """Combined tonemapped L1/MSE + HDR relative-L2 loss optimized directly on rendered output."""
    tm_p = pred_hdr / (1.0 + pred_hdr)
    tm_g = gt_hdr.clamp(min=0.0) / (1.0 + gt_hdr.clamp(min=0.0))
    l_tm_mse = F.mse_loss(tm_p, tm_g)
    l_tm_l1 = F.l1_loss(tm_p, tm_g)
    rel_hdr = ((pred_hdr - gt_hdr.clamp(min=0.0)) ** 2) / (gt_hdr.clamp(min=0.0).detach() ** 2 + 0.05)
    l_hdr = rel_hdr.mean()
    return 0.65 * l_tm_mse + 0.25 * l_tm_l1 + 0.15 * l_hdr
