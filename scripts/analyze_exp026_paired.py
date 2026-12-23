"""Paired per-scene deltas and family-cluster bootstrap 95% CIs for exp_026_neural_pt_res."""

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
from nlo.game_gi import EXP25_FAMILIES, TEST_SEEDS_EXP25


def paired_cluster_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    families: List[str],
    n_boot: int = 10000,
    seed: int = 202626,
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
    out_dir = ROOT / "results" / "exp_026_neural_pt_res"
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    summary = data["summary_table"]
    scenes = data["scenes"]
    families = [s["family"] for s in scenes]
    unseen3_mask = np.asarray([f in ("BotanicalAtrium", "NordicFoundry", "CathedralVault") for f in families], dtype=bool)
    cathedral_mask = np.asarray([f == "CathedralVault" for f in families], dtype=bool)

    pairs = [
        ("NeuralPT_Res", "NeuralPT_WMMA"),
        ("NeuralPT_Res", "NBSRF5_NoShadowHead_HWRT"),
        ("NeuralPT_Res", "MullerNRC_SVGF_HWRT"),
        ("NeuralPT_Res", "Null_NoOnlineNF_Res"),
        ("NeuralPT_Res", "Null_NoSpecRay_Res"),
        ("NeuralPT_Res", "Null_Untrained_Res"),
        ("NeuralPT_Res", "Null_BlindZero_Res"),
        ("NeuralPT_Res", "Null_RawSparseNoNet"),
        ("NeuralPT_Res", "PureMC_1spp"),
        ("NeuralPT_Res", "PureMC_EqualTime"),
    ]

    metrics = ("tm_mse", "hdr_mse", "tm_ssim", "total_ms")
    report: Dict[str, object] = {
        "n_scenes": len(families),
        "n_families": len(EXP25_FAMILIES),
        "comparisons": {},
    }

    for a, b in pairs:
        if a not in summary or b not in summary:
            continue
        comp_key = f"{a} - {b}"
        comp: Dict[str, object] = {}
        print(f"\n=== Paired: {comp_key} (n={len(families)}, {len(EXP25_FAMILIES)} families) ===")
        for m in metrics:
            va = np.asarray(summary[a][m]["values"], dtype=np.float64)
            vb = np.asarray(summary[b][m]["values"], dtype=np.float64)
            res = paired_cluster_bootstrap(va, vb, families)
            comp[m] = res
            lo, hi = res["cluster_boot_ci95"]
            print(
                f"  {m:8s}:",
                round(float(res["mean_delta"]), 5),
                round(float(res["mean_pct"]), 2),
                f"[{lo:+.5f}, {hi:+.5f}]",
                f"{res['scenes_a_lt_b']}/{res['n_scenes']}",
                f"{res['families_a_lt_b']}/{res['n_families']}",
            )
            if m == "tm_mse":
                u3_a, u3_b = va[unseen3_mask], vb[unseen3_mask]
                c_a, c_b = va[cathedral_mask], vb[cathedral_mask]
                comp["unseen3_tm_mse_delta"] = {
                    "mean_delta": float(np.mean(u3_a - u3_b)),
                    "n": int(len(u3_a)),
                    "scenes_a_lt_b": int(np.sum(u3_a < u3_b)),
                }
                comp["cathedral_tm_mse_delta"] = {
                    "mean_delta": float(np.mean(c_a - c_b)),
                    "n": int(len(c_a)),
                    "scenes_a_lt_b": int(np.sum(c_a < c_b)),
                }
                print(
                    f"    unseen3 delta={comp['unseen3_tm_mse_delta']['mean_delta']:+.5f} "
                    f"({comp['unseen3_tm_mse_delta']['scenes_a_lt_b']}/{comp['unseen3_tm_mse_delta']['n']}) | "
                    f"CathedralVault delta={comp['cathedral_tm_mse_delta']['mean_delta']:+.5f} "
                    f"({comp['cathedral_tm_mse_delta']['scenes_a_lt_b']}/{comp['cathedral_tm_mse_delta']['n']})"
                )
        report["comparisons"][comp_key] = comp

    meta = build_meta(
        exp_id="exp_026_paired_bootstrap",
        seeds=list(TEST_SEEDS_EXP25),
        config={"n_boot": 10000, "clusters": list(EXP25_FAMILIES)},
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", report, meta)
    print(f"\nWrote {out_dir / 'paired_analysis.json'}")


if __name__ == "__main__":
    main()
