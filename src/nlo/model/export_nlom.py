"""Binary `.nlom` weight serialization for zero-Python Rust CPU/CUDA execution."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from nlo.model.ufno_fgmres import SpectralLightPreconditioner


NLOM_MAGIC = b"NLOM"
NLOM_VERSION = 1


def _ordered_param_tensors(model: SpectralLightPreconditioner) -> list[torch.Tensor]:
    return [
        model.opt_e0.weight,
        model.opt_e0.bias,
        model.opt_e1.weight,
        model.opt_e1.bias,
        model.opt_e2.weight,
        model.opt_e2.bias,
        model.opt_gdir.weight,
        model.opt_gdir.bias,
        model.e0.weight,
        model.e1.weight,
        model.e2.weight,
        model.fno_e2.weights,
        model.w_e2.weight,
        model.d1.weight,
        model.d0.weight,
        model.harm_out.weight,
        model.sc[0].weight,
        model.sc[0].bias,
        model.sc[2].weight,
        model.sc[2].bias,
    ]


def export_nlom_weights(model: SpectralLightPreconditioner, path: str | Path) -> Path:
    """Export `SpectralLightPreconditioner` weights to compact little-endian `.nlom` binary."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIII", NLOM_MAGIC, NLOM_VERSION, int(model.base_width), int(model.modes))
    arrays = [t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().ravel() for t in _ordered_param_tensors(model)]
    payload = np.concatenate(arrays).astype("<f4", copy=False).tobytes()
    out.write_bytes(header + payload)
    return out


def load_nlom_weights(path: str | Path) -> SpectralLightPreconditioner:
    """Reload a `SpectralLightPreconditioner` cleanly from `.nlom` binary bytes."""
    raw = Path(path).read_bytes()
    if len(raw) < 16:
        raise ValueError("Truncated .nlom header")
    magic, version, base_width, modes = struct.unpack("<4sIII", raw[:16])
    if magic != NLOM_MAGIC:
        raise ValueError(f"Invalid magic {magic!r}")
    if version != NLOM_VERSION:
        raise ValueError(f"Unsupported .nlom version {version}")

    model = SpectralLightPreconditioner(base_width=base_width, modes=modes)
    flat = np.frombuffer(raw[16:], dtype="<f4")
    expected = sum(p.numel() for p in _ordered_param_tensors(model))
    if flat.size != expected:
        raise ValueError(f"Parameter count mismatch: got {flat.size}, expected {expected}")

    offset = 0
    with torch.no_grad():
        for t in _ordered_param_tensors(model):
            n = t.numel()
            chunk = torch.from_numpy(flat[offset : offset + n].copy()).view_as(t)
            t.copy_(chunk)
            offset += n
    return model
