"""Paired per-scene delta and 7-family cluster bootstrap analysis for exp_022 (n=28 = 7 families x 4 seeds)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "exp_022_nbsrf5_neural_first" / "results.json"


def paired_family_bootstrap(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    higher_is_better: bool = False,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, int, int, float, float]:
    """Compute paired mean/sd delta (A - B) and 95% cluster-bootstrap CI over the 7 scene families."""
    d = a_vals - b_vals
    a_fam = np.array([a_vals[fi::7] for fi in range(7)], dtype=np.float64)
    b_fam = np.array([b_vals[fi::7] for fi in range(7)], dtype=np.float64)
    d_fam = (a_fam - b_fam).mean(axis=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 7, size=(n_boot, 7))
    boot_means = d_fam[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    seed_wins = int(np.sum(d > 0.0)) if higher_is_better else int(np.sum(d < 0.0))
    fam_wins = int(np.sum(d_fam > 0.0)) if higher_is_better else int(np.sum(d_fam < 0.0))
    return float(d.mean()), float(d.std(ddof=1)), seed_wins, fam_wins, float(ci_lo), float(ci_hi)


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    summary = data["summary_720p"]
    pairs = [
        ("NBSRF5_HWRT", "NBSRF3_HWRT"),
        ("NBSRF5_HWRT", "Ablation_NoShadowHead"),
        ("NBSRF5_HWRT", "Ablation_NoGuide"),
        ("NBSRF5_HWRT", "Null_UniformCV"),
    ]
    print("=== Paired Per-Scene & 7-Family Cluster Bootstrap (10,000 resamples, A - B) ===")
    for metric, hib in [("tm_mse", False), ("tm_ssim", True), ("total_ms", False)]:
        print(f"\n[{metric}]")
        for a_name, b_name in pairs:
            a = np.asarray(summary[a_name][metric]["values"], dtype=np.float64)
            b = np.asarray(summary[b_name][metric]["values"], dtype=np.float64)
            mean_d, sd_d, sw, fw, lo, hi = paired_family_bootstrap(a, b, higher_is_better=hib)
            print(
                f"  {a_name:14s} - {b_name:22s}: mean={mean_d:+.6f} (sd={sd_d:.6f}) | "
                f"scenes={sw}/28 | families={fw}/7 | fam_boot_95CI=[{lo:+.6f}, {hi:+.6f}]"
            )


if __name__ == "__main__":
    main()
