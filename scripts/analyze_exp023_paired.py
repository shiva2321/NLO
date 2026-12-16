"""Paired per-scene deltas and family-cluster bootstrap 95% CIs for exp_023_consolidation_audit."""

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
from nlo.game_gi import EXP23_FAMILIES, TEST_SEEDS_EXP23


def paired_cluster_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    families: List[str],
    n_boot: int = 10000,
    seed: int = 202612,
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
    out_dir = ROOT / "results" / "exp_023_consolidation_audit"
    res_path = out_dir / "results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))
    summary = data["summary_table"]
    scenes = data["scenes"]
    families = [s["family"] for s in scenes]
    atrium_mask = np.asarray([f == "BotanicalAtrium" for f in families], dtype=bool)

    pairs = [
        ("NBSRF5_NoShadowHead_HWRT", "NBSRF5_WithShadowHead_HWRT"),
        ("NBSRF5_NoShadowHead_HWRT", "NBSRF3_HWRT"),
        ("NBSRF5_NoShadowHead_HWRT", "NBSRF3_NoShad_HWRT"),
        ("NBSRF5_NoShadowHead_HWRT", "MullerNRC_SVGF_HWRT"),
        ("NBSRF5_NoShadowHead_HWRT", "Null_UniformCV_NoShad"),
        ("MullerNRC_SVGF_HWRT", "SingleHead_NRC_Old"),
        ("MullerNRC_SVGF_HWRT", "Null_Untrained_Muller"),
        ("MullerNRC_SVGF_HWRT", "Null_BlindZero_Muller"),
    ]

    metrics = ("tm_mse", "hdr_mse", "tm_ssim", "total_ms")
    report: Dict[str, object] = {"n_scenes": len(families), "n_families": len(EXP23_FAMILIES), "comparisons": {}}

    for a, b in pairs:
        comp_key = f"{a} - {b}"
        comp: Dict[str, object] = {}
        print(f"\n=== Paired: {comp_key} (n={len(families)}, {len(EXP23_FAMILIES)} families) ===")
        for m in metrics:
            va = np.asarray(summary[a][m]["values"], dtype=np.float64)
            vb = np.asarray(summary[b][m]["values"], dtype=np.float64)
            st = paired_cluster_bootstrap(va, vb, families)
            atrium_delta = float(np.mean(va[atrium_mask] - vb[atrium_mask]))
            atrium_wins = int(np.sum((va[atrium_mask] - vb[atrium_mask]) < 0.0))
            st["botanical_atrium_delta"] = atrium_delta
            st["botanical_atrium_a_lt_b"] = atrium_wins
            comp[m] = st
            lo, hi = st["cluster_boot_ci95"]
            print(
                f"  {m:8s}: mean={st['mean_delta']:+.6f} ({st['mean_pct']:+.2f}%) "
                f"CI95=[{lo:+.6f}, {hi:+.6f}] | wins(A<B): {st['scenes_a_lt_b']}/{st['n_scenes']} scenes, "
                f"{st['families_a_lt_b']}/{st['n_families']} fams | Atrium={atrium_delta:+.6f} ({atrium_wins}/4)"
            )
        report["comparisons"][comp_key] = comp

    out_path = out_dir / "paired_audit.json"
    meta = build_meta(
        exp_id="exp_023_consolidation_audit_paired",
        seeds=list(TEST_SEEDS_EXP23),
        config={
            "source_results": "results/exp_023_consolidation_audit/results.json",
            "n_boot": 10000,
            "boot_seed": 202612,
            "families": list(EXP23_FAMILIES),
        },
        repo_root=ROOT,
    )
    write_results(out_path, report, meta)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
