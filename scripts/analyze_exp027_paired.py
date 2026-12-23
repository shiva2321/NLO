"""Paired per-scene deltas and family-cluster bootstrap 95% CIs for exp_027_zerodata_kpn."""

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
from nlo.game_gi import EXP25_FAMILIES, TEST_SEEDS_EXP25, VAL_SEEDS_EXP25


def paired_cluster_bootstrap(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    families: List[str],
    n_boot: int = 10000,
    seed: int = 202627,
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
    out_dir = ROOT / "results" / "exp_027_zerodata_kpn"
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    summary = data["summary_table"]
    scenes = data["scenes"]
    families = [s["family"] for s in scenes]
    unseen3_mask = np.asarray([f in ("BotanicalAtrium", "NordicFoundry", "CathedralVault") for f in families], dtype=bool)
    cathedral_mask = np.asarray([f == "CathedralVault" for f in families], dtype=bool)

    pairs = [
        ("ZeroData_N2N_KPN", "ZeroData_ReBLUR_Fixed"),
        ("ZeroData_N2N_KPN", "NBSRF5_NoShadowHead_HWRT"),
        ("ZeroData_N2N_KPN", "MullerNRC_SVGF_HWRT"),
        ("ZeroData_N2N_KPN", "Null_Untrained_KPN"),
        ("ZeroData_N2N_KPN", "Null_UniformKernel"),
        ("ZeroData_N2N_KPN", "Null_BlindZero_KPN"),
        ("ZeroData_N2N_KPN", "PureMC_1spp"),
        ("ZeroData_N2N_KPN", "PureMC_EqualTime"),
        ("ZeroData_ReBLUR_Fixed", "NBSRF5_NoShadowHead_HWRT"),
        ("ZeroData_ReBLUR_Fixed", "MullerNRC_SVGF_HWRT"),
    ]

    metrics = ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "total_ms")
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
                f"  {m:9s}: delta={res['mean_delta']:+.6f} ({res['mean_pct']:+.2f}%) "
                f"CI95=[{lo:+.6f}, {hi:+.6f}] A<B={res['scenes_a_lt_b']}/{res['n_scenes']} "
                f"(fam {res['families_a_lt_b']}/{res['n_families']})"
            )

        u3: Dict[str, object] = {}
        for m in metrics:
            va = np.asarray(summary[a][m]["values"], dtype=np.float64)[unseen3_mask]
            vb = np.asarray(summary[b][m]["values"], dtype=np.float64)[unseen3_mask]
            uf = [f for f, flag in zip(families, unseen3_mask) if flag]
            r_u3 = paired_cluster_bootstrap(va, vb, uf, seed=202628)
            u3[m] = r_u3
        comp["unseen3"] = u3

        c10: Dict[str, object] = {}
        for m in metrics:
            va = np.asarray(summary[a][m]["values"], dtype=np.float64)[cathedral_mask]
            vb = np.asarray(summary[b][m]["values"], dtype=np.float64)[cathedral_mask]
            c10[m] = {
                "mean_delta": float(np.mean(va - vb)),
                "scenes_a_lt_b": int(np.sum(va < vb)),
                "n_scenes": int(len(va)),
            }
        comp["cathedral_unseen"] = c10
        print(
            f"  Unseen3  tm_mse={u3['tm_mse']['mean_delta']:+.6f} ({u3['tm_mse']['scenes_a_lt_b']}/12) "
            f"ssim={u3['tm_ssim']['mean_delta']:+.5f} ({12 - u3['tm_ssim']['scenes_a_lt_b']}/12 higher) | "
            f"Cathedral tm_mse={c10['tm_mse']['mean_delta']:+.6f} ({c10['tm_mse']['scenes_a_lt_b']}/4)"
        )
        report["comparisons"][comp_key] = comp

    meta = build_meta(
        exp_id="exp_027_paired_analysis",
        seeds=list(TEST_SEEDS_EXP25),
        tuning_seeds=list(VAL_SEEDS_EXP25),
        config={"bootstrap_replicates": 10000, "clusters": len(EXP25_FAMILIES)},
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", report, meta)
    print(f"\nSaved {out_dir / 'paired_analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
