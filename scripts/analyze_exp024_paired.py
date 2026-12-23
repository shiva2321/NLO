"""Paired per-scene deltas and family-cluster bootstrap 95% CIs for exp_024_pure_neural_vs_offline_gen."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))
from results_meta import build_meta, write_results
from nlo.game_gi import EXP24_FAMILIES, TEST_SEEDS_EXP24


def paired_cluster_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    families: List[str],
    n_boot: int = 10000,
    seed: int = 202624,
) -> Dict[str, object]:
    """Paired delta (A - B) with cluster bootstrap over scene families (B=10000)."""
    diff = vals_a - vals_b
    n_scenes = len(diff)
    fam_names = list(dict.fromkeys(families))
    fam_groups = {
        fam: np.asarray([i for i, f in enumerate(families) if f == fam], dtype=np.int64)
        for fam in fam_names
    }
    fam_means = {fam: float(np.mean(diff[idxs])) for fam, idxs in fam_groups.items()}
    fam_arr = np.asarray([fam_means[f] for f in fam_names], dtype=np.float64)
    n_fam = len(fam_arr)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_fam, size=n_fam)
        boot_means[b] = float(np.mean(fam_arr[draw]))

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean_delta": float(np.mean(diff)),
        "median_delta": float(np.median(diff)),
        "mean_pct": float(100.0 * np.mean(diff) / max(float(np.mean(vals_b)), 1e-12)),
        "cluster_boot_ci95": [float(ci_lo), float(ci_hi)],
        "scenes_a_lt_b": int(np.sum(diff < 0.0)),
        "n_scenes": n_scenes,
        "families_a_lt_b": int(np.sum(fam_arr < 0.0)),
        "n_families": n_fam,
        "per_family_mean_delta": fam_means,
    }


def main() -> None:
    out_dir = ROOT / "results" / "exp_024_pure_neural_vs_offline_gen"
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    summary = data["summary_table"]
    scenes = data["scenes"]
    families = [s["family"] for s in scenes]
    unseen2_mask = np.asarray([f in ("BotanicalAtrium", "NordicFoundry") for f in families], dtype=bool)
    foundry_mask = np.asarray([f == "NordicFoundry" for f in families], dtype=bool)

    pairs = [
        # Option 1 vs baselines & controls
        ("PureNeural_Online", "MullerNRC_SVGF_HWRT"),
        ("PureNeural_Online", "NBSRF5_NoShadowHead_HWRT"),
        ("PureNeural_Online", "Null_NoRecon_NeuralFieldOnly"),
        ("PureNeural_Online", "Null_RawSparseNoNet"),
        ("PureNeural_Online", "Null_Untrained_PureNeural"),
        ("PureNeural_Online", "Null_BlindZero_PureNeural"),
        # Option 3 vs baselines, controls & Option 1
        ("OfflineGen_ZeroShot", "MullerNRC_SVGF_HWRT"),
        ("OfflineGen_ZeroShot", "NBSRF5_NoShadowHead_HWRT"),
        ("OfflineGen_ZeroShot", "Null_Untrained_OfflineGen"),
        ("OfflineGen_ZeroShot", "Null_BlindZero_OfflineGen"),
        ("OfflineGen_ZeroShot", "PureNeural_Online"),
        # Option 3 + Online Adaptation vs Zero-Shot & Option 1
        ("OfflineGen_OnlineAdapt", "OfflineGen_ZeroShot"),
        ("OfflineGen_OnlineAdapt", "PureNeural_Online"),
        ("OfflineGen_OnlineAdapt", "NBSRF5_NoShadowHead_HWRT"),
    ]

    metrics = ("tm_mse", "hdr_mse", "tm_ssim", "total_ms")
    report: Dict[str, object] = {
        "n_scenes": len(families),
        "n_families": len(EXP24_FAMILIES),
        "comparisons": {},
    }

    for a, b in pairs:
        if a not in summary or b not in summary:
            continue
        comp_key = f"{a} - {b}"
        comp: Dict[str, object] = {}
        print(f"\n=== Paired: {comp_key} (n={len(families)}, {len(EXP24_FAMILIES)} families) ===")
        for m in metrics:
            va = np.asarray(summary[a][m]["values"], dtype=np.float64)
            vb = np.asarray(summary[b][m]["values"], dtype=np.float64)
            st = paired_cluster_bootstrap(va, vb, families)
            u2_delta = float(np.mean(va[unseen2_mask] - vb[unseen2_mask]))
            u2_wins = int(np.sum((va[unseen2_mask] - vb[unseen2_mask]) < 0.0))
            nf_delta = float(np.mean(va[foundry_mask] - vb[foundry_mask]))
            nf_wins = int(np.sum((va[foundry_mask] - vb[foundry_mask]) < 0.0))
            st["unseen2_delta"] = u2_delta
            st["unseen2_a_lt_b"] = u2_wins
            st["foundry_delta"] = nf_delta
            st["foundry_a_lt_b"] = nf_wins
            comp[m] = st
            lo, hi = st["cluster_boot_ci95"]
            print(
                f"  {m:8s}: mean={st['mean_delta']:+.6f} ({st['mean_pct']:+.2f}%) "
                f"CI95=[{lo:+.6f}, {hi:+.6f}] | wins(A<B): {st['scenes_a_lt_b']}/{st['n_scenes']} "
                f"({st['families_a_lt_b']}/{st['n_families']} fams) | Unseen2={u2_delta:+.6f} ({u2_wins}/8)"
            )
        report["comparisons"][comp_key] = comp

    meta = build_meta(
        exp_id="exp_024_paired_bootstrap",
        seeds=list(TEST_SEEDS_EXP24),
        tuning_seeds=[],
        config={"bootstrap_replicates": 10000, "n_families": len(EXP24_FAMILIES)},
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", report, meta)
    print(f"\nSaved {out_dir / 'paired_analysis.json'}")


if __name__ == "__main__":
    main()
