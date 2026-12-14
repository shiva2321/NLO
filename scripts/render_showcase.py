"""Generate real full-resolution showcase gallery from native Rust+CUDA solves and GPU inverse lighting."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import nlo_rs
from nlo.inverse.lighting_opt import _compose_scene_with_lamps
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import generate_scene
from nlo.viz.presets import PRESET_NAMES, build_preset_scene
from nlo.viz.renderer import render_scene_rgb_uint8


def _snp(sc):
    return (
        np.ascontiguousarray(sc.solid[0, 0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].detach().cpu().numpy(), dtype=np.float32),
        float(sc.phase_g),
    )


def render_aa_rust(cu: nlo_rs.RustCudaSolver, sc, eng: CudaRadiativeTransport2D, method: str, max_sw: int, tol: float | None, n_aa: int = 8, exposure: float = 1.25):
    dev = sc.solid.device
    s_np = _snp(sc)
    acc = None
    last_sw, last_ms, last_rel = 0, 0.0, 0.0
    for k in range(n_aa):
        phase = ((k * 0.6180339887) % 1.0) * (2.0 * math.pi / eng.num_dirs) if n_aa > 1 else 0.0
        eng.set_angle_offset(phase)
        rad_np, sw, rel, k_ms, _ = cu.solve(method, *s_np, eng.num_dirs, max_sw, tol, phase)
        rad_t = torch.from_numpy(rad_np).unsqueeze(0).to(dev)
        rgb = render_scene_rgb_uint8(eng, rad_t, sc, exposure=exposure).astype(np.float32)
        acc = rgb if acc is None else (acc + rgb)
        last_sw, last_ms, last_rel = sw, k_ms, rel
    eng.set_angle_offset(0.0)
    return np.clip(acc / n_aa, 0, 255).astype(np.uint8), last_sw, last_ms, last_rel


def main() -> None:
    dev = torch.device("cuda")
    cu = nlo_rs.RustCudaSolver("results/exp_007_ufno_plus/ufno_plus.nlom", 0)
    eng128 = CudaRadiativeTransport2D(128, 128, 32, step_size=1.0).to(dev)
    eng64 = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(dev)

    # Warmup
    sc_w = build_preset_scene(PRESET_NAMES[0], 128, 128, dev)
    _ = render_aa_rust(cu, sc_w, eng128, "ufno_fgmres", 20, 1e-3, n_aa=1)
    _ = render_aa_rust(cu, sc_w, eng128, "gmres", 20, 1e-3, n_aa=1)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), dpi=140, facecolor="#111317")
    fig.suptitle(
        "Neural Light Optimizer — Real Rust+CUDA (sm_86 CUBIN) Live Engine & Inverse GI Gallery",
        color="white",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    # Panels 1..3: Real 128x128 D=32 spoke-free presets rendered with native Rust+CUDA
    show_presets = [
        ("Cornell Box + Fog", 1.25),
        ("God-Rays Slit Chamber (g=0.65)", 1.35),
        ("High-Albedo Labyrinth", 1.25),
    ]
    for ax, (pname, expo) in zip(axes[0], show_presets):
        sc = build_preset_scene(pname, 128, 128, dev)
        img, sw, k_ms, rel = render_aa_rust(cu, sc, eng128, "ufno_fgmres", 40, 1e-3, n_aa=8, exposure=expo)
        ax.imshow(img, interpolation="bilinear")
        ax.set_title(
            f"{pname}\n128x128 D=32 AA | {sw} sw | {k_ms:.1f} ms kern | rel={rel:.1e}",
            color="#e6edf3",
            fontsize=10.5,
        )
        ax.axis("off")

    # Panel 4 & 5: Tight 4-Sweep Real-Time Budget comparison (GMRES vs U-FNO+FGMRES on held-out TEST_SEED=2004)
    sc_t = generate_scene(seed=2004, height=64, width=64, channels=3, device=dev)
    img_ref, _, _, _ = render_aa_rust(cu, sc_t, eng64, "gmres", 80, 1e-6, n_aa=4, exposure=1.2)
    img_gm4, sw_g4, ms_g4, rel_g4 = render_aa_rust(cu, sc_t, eng64, "gmres", 4, None, n_aa=4, exposure=1.2)
    img_uf4, sw_u4, ms_u4, rel_u4 = render_aa_rust(cu, sc_t, eng64, "ufno_fgmres", 4, None, n_aa=4, exposure=1.2)

    axes[1, 0].imshow(img_gm4, interpolation="bilinear")
    axes[1, 0].set_title(
        f"Budget=4 Sweeps: Unprecond GMRES (test_2004)\n4 sw | {ms_g4:.2f} ms | rel_res={rel_g4:.2e} (underlit bounces)",
        color="#ff9b8a",
        fontsize=10.0,
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(img_uf4, interpolation="bilinear")
    axes[1, 1].set_title(
        f"Budget=4 Sweeps: U-FNO + FGMRES (test_2004)\n4 sw | {ms_u4:.2f} ms | rel_res={rel_u4:.2e} (full bounce GI)",
        color="#7ee787",
        fontsize=10.0,
    )
    axes[1, 1].axis("off")

    # Panel 6: Real GPU Projected L-BFGS Inverse Lighting at 128x128 D=32
    H, W = 128, 128
    base_sc = build_preset_scene("Dual-Lamp Inverse Arena", H, W, dev)
    base_sc.wall_emission.zero_()
    base_sc.vol_emission.zero_()
    lamp_masks = torch.zeros((2, 1, H, W), device=dev)
    r = max(2, H // 16)
    lamp_masks[0, 0, int(0.18 * H) - r : int(0.18 * H) + r, int(0.18 * W) - r : int(0.18 * W) + r] = 1.0
    lamp_masks[1, 0, int(0.82 * H) - r : int(0.82 * H) + r, int(0.82 * W) - r : int(0.82 * W) + r] = 1.0
    base_sc.solid *= 1.0 - lamp_masks.max(dim=0, keepdim=True).values

    tgt_phi = torch.zeros((1, 3, H, W), device=dev)
    tgt_msk = torch.zeros((1, 1, H, W), device=dev)
    tgt_phi[:, :, : H // 2, : W // 2] = torch.tensor([1.4, 0.55, 0.10], device=dev).view(1, 3, 1, 1)
    tgt_phi[:, :, H // 2 :, W // 2 :] = torch.tensor([0.10, 0.65, 1.4], device=dev).view(1, 3, 1, 1)
    tgt_msk[:, :, 3:-3, 3:-3] = 1.0 - base_sc.solid[:, :, 3:-3, 3:-3]

    masks_np = np.ascontiguousarray(lamp_masks[:, 0].cpu().numpy(), dtype=np.float32)
    init_np = np.full((2, 3), 1.5, dtype=np.float32)
    powers_np, _rad_opt, losses, inv_ms = cu.optimize_lamps(
        *_snp(base_sc), 32, masks_np, init_np,
        np.ascontiguousarray(tgt_phi[0].cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(tgt_msk[0, 0].cpu().numpy(), dtype=np.float32),
        24, 0.30, 12, True,
    )
    sc_opt = _compose_scene_with_lamps(base_sc, lamp_masks, torch.from_numpy(powers_np).to(dev))
    img_inv, _, _, _ = render_aa_rust(cu, sc_opt, eng128, "ufno_fgmres", 30, 1e-4, n_aa=8, exposure=1.2)
    axes[1, 2].imshow(img_inv, interpolation="bilinear")
    p0_s = ",".join(f"{v:.1f}" for v in powers_np[0])
    p1_s = ",".join(f"{v:.1f}" for v in powers_np[1])
    axes[1, 2].set_title(
        f"GPU Inverse Lighting (Rust L-BFGS 128x128)\n{inv_ms:.0f} ms (24 steps) | loss {losses[0]:.2f}->{losses[-1]:.3f}\nL1=[{p0_s}] L2=[{p1_s}]",
        color="#79c0ff",
        fontsize=10.0,
    )
    axes[1, 2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = Path("results/exp_008_rust_cuda/showcase_examples.png")
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_path} (gm4 vs uf4 rel: {rel_g4:.2e} vs {rel_u4:.2e}, inv {inv_ms:.0f} ms)")


if __name__ == "__main__":
    main()
