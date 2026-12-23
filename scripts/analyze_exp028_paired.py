"""Paired 10-family cluster bootstrap analysis for exp_028_nbsrf6_sh_cv (B=10000)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def paired_cluster_bootstrap(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    metric: str,
    lower_is_better: bool = True,
    n_boot: int = 10_000,
    seed: int = 20261220,
) -> Dict[str, Any]:
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    deltas = np.asarray([float(a[metric]) - float(b[metric]) for a, b in zip(rows_a, rows_b)], dtype=np.float64)
    fams = sorted({a["fam"] for a in rows_a})
    fam_idx = {f: [i for i, a in enumerate(rows_a) if a["fam"] == f] for f in fams}
    fam_means = np.asarray([float(np.mean(deltas[fam_idx[f]])) for f in fams], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, len(fams), size=len(fams))
        boot_means[bi] = float(np.mean(fam_means[pick]))

    wins = int(np.sum(deltas < 0.0)) if lower_is_better else int(np.sum(deltas > 0.0))
    fam_wins = int(np.sum(fam_means < 0.0)) if lower_is_better else int(np.sum(fam_means > 0.0))
    unseen3 = {"BotanicalAtrium", "NordicFoundry", "CathedralVault"}
    u3_d = np.asarray([d for a, d in zip(rows_a, deltas) if a["fam"] in unseen3])
    u3_wins = int(np.sum(u3_d < 0.0)) if lower_is_better else int(np.sum(u3_d > 0.0))
    cat_d = np.asarray([d for a, d in zip(rows_a, deltas) if a["fam"] == "CathedralVault"])
    cat_wins = int(np.sum(cat_d < 0.0)) if lower_is_better else int(np.sum(cat_d > 0.0))

    return {
        "n": int(len(deltas)),
        "mean_delta": float(np.mean(deltas)),
        "sd_delta": float(np.std(deltas, ddof=1)),
        "ci95_lo": float(np.percentile(boot_means, 2.5)),
        "ci95_hi": float(np.percentile(boot_means, 97.5)),
        "min_delta": float(np.min(deltas)),
        "max_delta": float(np.max(deltas)),
        "wins": f"{wins}/{len(deltas)}",
        "family_wins": f"{fam_wins}/{len(fams)}",
        "unseen3_wins": f"{u3_wins}/{len(u3_d)}",
        "cathedral_wins": f"{cat_wins}/{len(cat_d)}",
    }


def main() -> None:
    out_dir = ROOT / "results" / "exp_028_nbsrf6_sh_cv"
    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    rec = data["records"]

    pairs = [
        # Core Path B raw neural engine tests
        ("NBSRF6_SH2_RawCV", "NBSRF6_SH0_RawCV", "SH2 vs SH0 (RawCV)"),
        ("NBSRF6_SH2_RawCV", "NBSRF5_RawCV", "V6 SH2 vs V5 (RawCV)"),
        # Component ablations
        ("NBSRF6_SH2_EC", "NBSRF6_SH0_EC", "SH2 vs SH0 (Full EC)"),
        ("NBSRF6_SH2_EC", "NBSRF6_SH1_EC", "SH2 vs SH1 (Full EC)"),
        ("NBSRF6_SH2_EC", "NBSRF6_SH2_NoReplay", "Replay vs NoReplay"),
        ("NBSRF6_SH2_EC", "NBSRF6_SH2_OldReBLUR", "EC ReBLUR vs OldReBLUR"),
        # Baselines
        ("NBSRF6_SH2_EC", "ZeroData_ReBLUR_Fixed", "V6 SH2+EC vs ReBLUR_Fixed (m17)"),
        ("NBSRF6_SH2_EC", "NBSRF5_NoShadowHead_HWRT", "V6 SH2+EC vs N-BSRF 5.0 (m10)"),
        ("NBSRF6_SH2_EC", "MullerNRC_SVGF_HWRT", "V6 SH2+EC vs Muller-2021 (m11)"),
        # Null controls
        ("NBSRF6_SH2_EC", "Null_Untrained_V6", "V6 SH2+EC vs Null_Untrained_V6"),
        ("NBSRF6_SH2_EC", "Null_BlindZero_V6", "V6 SH2+EC vs Null_BlindZero_V6"),
        ("NBSRF6_SH2_EC", "PureMC_EqualTime", "V6 SH2+EC vs PureMC_EqualTime"),
    ]

    metrics = [
        ("tm_mse", True),
        ("hdr_mse", True),
        ("tm_ssim", False),
        ("grad_l1", True),
        ("total_ms", True),
    ]

    audit: Dict[str, Any] = {}
    for a, b, label in pairs:
        key = f"{a}_minus_{b}"
        audit[key] = {"label": label}
        print(f"\n=== {label} ({a} - {b}) ===", flush=True)
        for m, lib in metrics:
            if m == "total_ms" and (a.endswith("RawCV") or b.endswith("RawCV") or b.startswith("PureMC")):
                continue
            res = paired_cluster_bootstrap(rec[a], rec[b], m, lower_is_better=lib)
            audit[key][m] = res
            print(
                f"  {m:10s}: {res['mean_delta']:+.6f} CI95=[{res['ci95_lo']:+.6f}, {res['ci95_hi']:+.6f}] "
                f"wins={res['wins']} fam={res['family_wins']} u3={res['unseen3_wins']} cat={res['cathedral_wins']}",
                flush=True,
            )

    (out_dir / "paired_analysis.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir / 'paired_analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
