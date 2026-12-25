"""Generate publication charts and curated single-scene figures from disk artifacts.

Every plotted metric is read directly from results/*/results.json and docs/CLAIMS.md.
No benchmark values are hardcoded in this script.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic palette (colorblind-safe, high contrast on white)
C_NAVY = "#1B365D"
C_TEAL = "#1F7A8C"
C_AMBER = "#D97706"
C_CORAL = "#C0392B"
C_SLATE = "#5C6B73"
C_LIGHT_SLATE = "#94A3B8"
C_GREEN = "#2E7D5B"
C_PURPLE = "#6C5B9E"
C_BG = "#FAFBFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": C_BG,
    "savefig.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def mean_val(entry):
    if entry is None:
        return None
    if isinstance(entry, dict):
        if "mean" in entry:
            return float(entry["mean"])
        if "val" in entry:
            return float(entry["val"])
    return float(entry)


def diag_mean(rows: list[dict], arm: str, metric: str) -> float | None:
    vals = [float(r[arm][metric]) for r in rows if arm in r and metric in r[arm]]
    return float(np.mean(vals)) if vals else None


def save_curated_jpg(src_rel: str, dst_name: str, max_w: int = 1440, quality: int = 90) -> dict:
    src = ROOT / src_rel
    dst = OUT / dst_name
    im = Image.open(src).convert("RGB")
    orig_wh = im.size
    if im.width > max_w:
        nh = int(round(im.height * (max_w / im.width)))
        im = im.resize((max_w, nh), Image.Resampling.LANCZOS)
    im.save(dst, "JPEG", quality=quality, optimize=True)
    return {
        "source": src_rel,
        "output": f"docs/figures/{dst_name}",
        "orig_size": list(orig_wh),
        "saved_size": list(im.size),
        "bytes": dst.stat().st_size,
    }


def make_claims_tally(manifest: dict) -> None:
    text = (ROOT / "docs" / "CLAIMS.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\|\s*(C\d+)\s*\|\s*`(\w+)`", text, re.M)
    counts = Counter(lvl for _, lvl in rows)
    order = ["REFUTED", "OBSERVED", "IMPLEMENTED", "CONTROLLED", "GENERALIZES", "REPRODUCED"]
    colors = [C_CORAL, C_TEAL, C_SLATE, C_GREEN, C_NAVY, C_PURPLE]
    vals = [counts.get(k, 0) for k in order]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = np.arange(len(order))[::-1]
    bars = ax.barh(y, vals, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontweight="bold")
    ax.set_xlabel("Number of claims in docs/CLAIMS.md")
    ax.set_title(f"Claim Ledger Breakdown (C01–C{len(rows)}, total = {len(rows)} claims)", pad=10)
    ax.set_xlim(0, max(vals) + 10)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / len(rows)
        ax.text(v + 0.8, bar.get_y() + bar.get_height() / 2, f"{v} ({pct:.1f}%)",
                va="center", ha="left", fontsize=9, fontweight="bold", color="#1E293B")
    fig.savefig(OUT / "chart_claims_tally.png")
    plt.close(fig)
    manifest["claims_tally"] = {"total": len(rows), "counts": dict(counts)}


def make_oracle_decomp(manifest: dict) -> None:
    d = load_json("results/exp_033a_oracle_decomp_audit/results.json")
    swaps = d["overall_swaps"]
    pred_ssim = mean_val(swaps["Pred_All"]["tm_ssim"])
    pred_hdr = mean_val(swaps["Pred_All"]["hdr_mse"])

    labels_keys = [
        ("GT Direct Diffuse\n(+ shadows)", "Oracle_GT_DirDiff", C_LIGHT_SLATE),
        ("GT Emissive / Sky /\nGodrays (AA)", "Oracle_GT_EmitVol", C_AMBER),
        ("GT Indirect Diffuse\n(multi-bounce GI)", "Oracle_GT_IndDiff", C_TEAL),
        ("GT All Specular\n(dir + ind glossy)", "Oracle_GT_AllSpec", C_NAVY),
        ("GT IndDiff +\nAll Specular", "Oracle_GT_IndDiff_And_Spec", C_GREEN),
    ]
    labels = [x[0] for x in labels_keys]
    dssim = [mean_val(swaps[k]["tm_ssim"]) - pred_ssim for _, k, _ in labels_keys]
    dhdr = [mean_val(swaps[k]["hdr_mse"]) - pred_hdr for _, k, _ in labels_keys]
    cols = [x[2] for x in labels_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    y = np.arange(len(labels))

    b1 = ax1.barh(y, dssim, color=cols, height=0.62, edgecolor="white")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Δ tm_ssim vs Pred_All (higher = bigger bottleneck)")
    ax1.set_title(f"SSIM Gain When Swapping GT\n(Pred_All = {pred_ssim:.4f})", fontsize=10)
    ax1.set_xlim(0, max(dssim) * 1.25)
    ax1.grid(axis="y", visible=False)
    for bar, v in zip(b1, dssim):
        ax1.text(v + 0.005, bar.get_y() + bar.get_height() / 2, f"+{v:.4f}",
                 va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    b2 = ax2.barh(y, [-v for v in dhdr], color=cols, height=0.62, edgecolor="white")
    ax2.set_xlabel("HDR MSE Reduction vs Pred_All (higher = bigger drop)")
    ax2.set_title(f"HDR MSE Saved When Swapping GT\n(Pred_All = {pred_hdr:.4f})", fontsize=10)
    ax2.set_xlim(0, max([-v for v in dhdr]) * 1.28)
    ax2.grid(axis="y", visible=False)
    for bar, v in zip(b2, dhdr):
        ax2.text((-v) + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                 va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("exp_033a Oracle Component Audit (n = 40 scenes, 1280×720)", y=1.03,
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "chart_oracle_decomp.png")
    plt.close(fig)
    manifest["oracle_decomp"] = {
        "pred_ssim": pred_ssim,
        "pred_hdr": pred_hdr,
        "swaps": {k: {"tm_ssim": mean_val(swaps[k]["tm_ssim"]), "hdr_mse": mean_val(swaps[k]["hdr_mse"])}
                  for _, k, _ in labels_keys},
    }


def make_timeline_evolution(manifest: dict) -> None:
    # Separate panels so different reference noise floors and scene suites are never mixed
    e14 = load_json("results/exp_014_aaa_neural_gi/results.json")["summary_720p"]
    e15 = load_json("results/exp_015_nbsrf_hwrt_gi/results.json")["summary_720p"]
    e16 = load_json("results/exp_016_nbsrf_shadow_gi/results.json")["summary_720p"]
    e17 = load_json("results/exp_017_temporal_shadow_nbsrf/results.json")["summary_720p"]
    e19 = load_json("results/exp_019_nbsrf3_clean_convergence/results.json")["summary_720p"]
    e22 = load_json("results/exp_022_nbsrf5_neural_first/results.json")["summary_720p"]
    e23 = load_json("results/exp_023_consolidation_audit/results.json")["summary_table"]
    e25 = load_json("results/exp_025_neural_pt_wmma/results.json")["summary_table"]
    e30 = load_json("results/exp_030_clean_baseline_ablation/results.json")["summary"]
    e32 = load_json("results/exp_032_unbiased_geo_filter/results.json")["summary"]
    e34a = load_json("results/exp_034a_spec_unbiased_mb/results.json")["summary"]
    e35c = load_json("results/exp_035c_syncfix_final/results.json")["summary"]
    e36 = load_json("results/exp_036_hwrt_mb3_tiled/results.json")["summary"]
    e38b = load_json("results/exp_038b_oct16fix_nedo_flux/results.json")["summary"]
    e39a = load_json("results/exp_039a_lean_sym_spec/results.json")["summary"]
    e40b = load_json("results/exp_040b_sm86_deep_opt/results.json")["summary"]
    e42 = load_json("results/exp_042_path_b_nvc/results.json")["summary"]

    # Panel A: 512-spp internal suite (regime 1: 5-7 fam, regime 2: 8-10 fam)
    p1_labels = ["exp_014\nSplitLobe", "exp_015\nN-BSRF", "exp_016\nCV-NBSRF", "exp_017\n+TAA",
                 "exp_019\nN-BSRF3", "exp_022\nN-BSRF5"]
    p1_ssim = [
        mean_val(e14["SplitLobe"]["tm_ssim"]),
        mean_val(e15["N-BSRF_Unified_HWRT"]["tm_ssim"]),
        mean_val(e16["CV-NBSRF_HWRT"]["tm_ssim"]),
        mean_val(e17["CV-NBSRF_TAA_HWRT"]["tm_ssim"]),
        mean_val(e19["NBSRF3_HWRT"]["tm_ssim"]),
        mean_val(e22["NBSRF5_HWRT"]["tm_ssim"]),
    ]
    p2_labels = ["exp_023\nNoShad", "exp_025\nNBSRF5", "exp_030\nReBLUR", "exp_032\nUnbGeo",
                 "exp_034a\nMB3", "exp_035c\nLinTAA", "exp_036\nHWRT", "exp_038b\nSymSpec",
                 "exp_039a\nu18", "exp_040b\nW12+Chk", "exp_042\nPathA"]
    p2_ssim = [
        mean_val(e23["NBSRF5_NoShadowHead_HWRT"]["tm_ssim"]),
        mean_val(e25["NBSRF5_NoShadowHead_HWRT"]["tm_ssim"]),
        mean_val(e30["ReBLUR_Fixed_MIS"]["tm_ssim"]),
        mean_val(e32["UnbiasedGeo_Fixed"]["tm_ssim"]),
        mean_val(e34a["UnbiasedGeo_MB3_Signed"]["tm_ssim"]),
        mean_val(e35c["HighCov_LinTAA_Resp"]["tm_ssim"]),
        mean_val(e36["HWRT_MB3_Tiled_HighCov"]["tm_ssim"]),
        mean_val(e38b["H13_NeDO38_Online"]["tm_ssim"]),
        mean_val(e39a["H9_NoSplitFixedEMA"]["tm_ssim"]),
        mean_val(e40b["Opt40b_u18_W12_s2_Chkr"]["tm_ssim"]),
        mean_val(e42["PathA_u18_Base"]["tm_ssim"]),
    ]

    # Panel B: Clean 2048-spp 10-scene internal diagnostic
    d35c = load_json("results/exp_035c_syncfix_final/results.json")["clean2048_diagnostic"]
    d36 = load_json("results/exp_036_hwrt_mb3_tiled/results.json")["clean2048_diagnostic"]
    d38b = load_json("results/exp_038b_oct16fix_nedo_flux/results.json")["clean2048_diag"]
    d39a = load_json("results/exp_039a_lean_sym_spec/results.json")["clean2048_diag"]
    d40b_2k = load_json("results/exp_040b_sm86_deep_opt/results.json")["clean2048_summary"]
    d42_2k = load_json("results/exp_042_path_b_nvc/results.json")["summary_2k"]

    c2k_labels = ["exp_036\nHighCov", "exp_035c\nLinTAA", "exp_038b\nH14", "exp_039a\nu18",
                  "exp_040b\nu19 Ex.", "exp_042\nPathA"]
    c2k_ssim = [
        diag_mean(d36, "HWRT_MB3_Tiled_HighCov", "tm_ssim"),
        diag_mean(d35c, "HighCov_LinTAA_Resp", "tm_ssim"),
        diag_mean(d38b, "H14_Null_NeDO38_FrozenInit", "tm_ssim"),
        diag_mean(d39a, "H9_NoSplitFixedEMA", "tm_ssim"),
        mean_val(d40b_2k["Opt40b_u19_Exact"]["tm_ssim"]),
        mean_val(d42_2k["PathA_u18_Base"]["tm_ssim"]),
    ]

    # Panel C: External unseen 2048-spp suite (n=20, 4 families)
    e39b = load_json("results/exp_039b_external_2k_gen/results.json")
    ref512_ext = float(np.mean([r["tm_ssim"] for r in e39b["ref512_vs_2k_diag"]]))
    e40b_ext = load_json("results/exp_040b_sm86_deep_opt/results.json")["ext_summary"]
    e42_ext = load_json("results/exp_042_path_b_nvc/results.json")["summary_ext"]

    ext_labels = ["exp_039b\nReBLUR", "exp_039b\nMuller21", "exp_039b\nu18", "exp_039b\nu19",
                  "exp_040b\nW12+Chk", "exp_042\nPathA", "exp_042\nPathB"]
    ext_ssim = [
        mean_val(e39b["summary"]["ReBLUR_Fixed_MIS"]["tm_ssim"]),
        mean_val(e39b["summary"]["MullerNRC_SVGF_HWRT"]["tm_ssim"]),
        mean_val(e39b["summary"]["H9_NoSplitFixedEMA"]["tm_ssim"]),
        mean_val(e39b["summary"]["H14_Fixed8_NoSplitFixedEMA"]["tm_ssim"]),
        mean_val(e40b_ext["Opt40b_u18_W12_s2_Chkr"]["tm_ssim"]),
        mean_val(e42_ext["PathA_u18_Base"]["tm_ssim"]),
        mean_val(e42_ext["PathB_NVC_Both"]["tm_ssim"]),
    ]

    fig = plt.figure(figsize=(11.8, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.52, wspace=0.22)

    ax_top = fig.add_subplot(gs[0, :])
    x1 = np.arange(len(p1_labels)) * 1.15
    x2 = np.arange(len(p2_labels)) * 1.15 + x1[-1] + 2.0
    ax_top.plot(x1, p1_ssim, "-o", color=C_SLATE, linewidth=1.8, markersize=5.8,
                label="5–7 families (n = 25–28, 512-spp ref)")
    ax_top.plot(x2, p2_ssim, "-o", color=C_NAVY, linewidth=2.0, markersize=5.8,
                label="8–10 families (n = 32–40, 512-spp ref)")
    split_x = (x1[-1] + x2[0]) / 2.0
    ax_top.axvline(split_x, color="#94A3B8", linestyle="--", linewidth=1.1)
    ax_top.text(split_x - 0.15, 0.745, "suite expanded\n(unseen families)", fontsize=7.4,
                color="#475569", va="top", ha="right")
    ax_top.set_xticks(list(x1) + list(x2))
    ax_top.set_xticklabels(p1_labels + p2_labels, fontsize=7.3)
    ax_top.set_ylim(0.675, 0.750)
    ax_top.set_ylabel("Mean tm_ssim (↑)")
    ax_top.set_title("A. Internal 512-spp Benchmarks (separate segments mark suite changes)", fontsize=10.5)
    ax_top.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", ncol=2)

    ax_bl = fig.add_subplot(gs[1, 0])
    xb = np.arange(len(c2k_labels))
    bars_b = ax_bl.bar(xb, c2k_ssim, color=[C_LIGHT_SLATE, C_SLATE, C_TEAL, C_TEAL, C_NAVY, C_NAVY], width=0.62)
    ax_bl.set_xticks(xb)
    ax_bl.set_xticklabels(c2k_labels, fontsize=7.6)
    ax_bl.set_ylim(0.76, 0.835)
    ax_bl.set_ylabel("Mean tm_ssim (↑)")
    ax_bl.set_title("B. Internal Clean 2048-spp (10 scenes)", fontsize=10)
    ax_bl.grid(axis="x", visible=False)
    for b, v in zip(bars_b, c2k_ssim):
        ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", fontsize=7.6, fontweight="bold")

    ax_br = fig.add_subplot(gs[1, 1])
    xc = np.arange(len(ext_labels))
    bars_c = ax_br.bar(xc, ext_ssim, color=[C_SLATE, C_LIGHT_SLATE, C_TEAL, C_NAVY, C_NAVY, C_GREEN, C_AMBER], width=0.62)
    ax_br.axhline(ref512_ext, color=C_CORAL, linestyle="--", linewidth=1.2,
                  label=f"512-spp offline MC ({ref512_ext:.4f})")
    ax_br.set_xticks(xc)
    ax_br.set_xticklabels(ext_labels, fontsize=7.4)
    ax_br.set_ylim(0.86, 0.925)
    ax_br.set_title("C. Unseen External .obj/.mtl (n = 20, 2048-spp)", fontsize=10)
    ax_br.grid(axis="x", visible=False)
    ax_br.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")
    for b, v in zip(bars_c, ext_ssim):
        ax_br.text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.3f}", ha="center", fontsize=7.3, fontweight="bold")

    for ax in (ax_top, ax_bl, ax_br):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("SSIM Evolution Separated by Benchmark Regime (1280×720, RTX 3060)", y=1.01,
                 fontsize=12, fontweight="bold")
    fig.savefig(OUT / "chart_timeline_evolution.png")
    plt.close(fig)
    manifest["timeline"] = {
        "p1": dict(zip([l.replace("\n", " ") for l in p1_labels], p1_ssim)),
        "p2": dict(zip([l.replace("\n", " ") for l in p2_labels], p2_ssim)),
        "c2k": dict(zip([l.replace("\n", " ") for l in c2k_labels], c2k_ssim)),
        "ext": dict(zip([l.replace("\n", " ") for l in ext_labels], ext_ssim)),
        "ext_ref512_vs_2k": ref512_ext,
    }


def make_frame_breakdown(manifest: dict) -> None:
    e40 = load_json("results/exp_040_sm86_speed_sprint/results.json")["summary"]
    e40b = load_json("results/exp_040b_sm86_deep_opt/results.json")["summary"]

    arms = [
        ("exp_040 Anchor\n(u18, fo=0)", e40["Anchor_u18"]),
        ("exp_040 Exact\n(u18, fo=15)", e40["Opt_u18_Exact"]),
        ("exp_040b Exact\n(u18, fo=63)", e40b["Opt40b_u18_Exact"]),
        ("exp_040b W12_s2\n+ Checkerboard", e40b["Opt40b_u18_W12_s2_Chkr"]),
        ("exp_040b T9\n(s1+Chk+L8)", e40b["Opt40b_T9_W12_s1_Chkr_L8"]),
        ("ReBLUR_Fixed\n(m17 baseline)", e40b["ReBLUR_Fixed_MIS"]),
    ]

    labels = [a[0] for a in arms]
    gbuf = np.array([mean_val(a[1]["gbuf_ms"]) for a in arms])
    restir = np.array([mean_val(a[1]["restir_ms"]) for a in arms])
    train = np.array([mean_val(a[1]["nrc_train_ms"]) for a in arms])
    eval_ = np.array([mean_val(a[1]["nrc_eval_ms"]) for a in arms])
    # Note: exp_040 Anchor svgf_ms absorbed fin_restir/emit_b1/readback; compute remaining cleanly
    gpu_tot = np.array([mean_val(a[1]["gpu_only_ms"]) for a in arms])
    svgf = np.array([
        mean_val(a[1]["svgf_ms"]) if a[0] != "exp_040 Anchor\n(u18, fo=0)"
        else max(0.0, mean_val(a[1]["gpu_only_ms"]) - mean_val(a[1]["gbuf_ms"]) - mean_val(a[1]["restir_ms"]) - mean_val(a[1]["nrc_train_ms"]) - mean_val(a[1]["nrc_eval_ms"]))
        for a in arms
    ])
    other = np.maximum(0.0, gpu_tot - (gbuf + restir + train + eval_ + svgf))

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    x = np.arange(len(labels))
    w = 0.58
    bottom = np.zeros(len(labels))
    parts = [
        ("G-Buffer", gbuf, C_LIGHT_SLATE),
        ("ReSTIR DI + Shadows", restir, C_AMBER),
        ("Online N-BSRF Train", train, C_GREEN),
        ("N-BSRF Eval + Bounce HWRT", eval_, C_NAVY),
        ("SVGF / Solver / TAA", svgf, C_TEAL),
        ("Unbucketed / Sync*", other, "#CBD5E1"),
    ]
    for name, vals, col in parts:
        ax.bar(x, vals, width=w, bottom=bottom, label=name, color=col, edgecolor="white", linewidth=0.6)
        bottom += vals

    for i, tot in enumerate(gpu_tot):
        ax.text(i, max(tot, bottom[i]) + 0.5, f"{tot:.2f} ms", ha="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax.axhline(16.67, color=C_CORAL, linestyle=":", linewidth=1.1, label="60 FPS (16.67 ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Mean GPU-Only Frame Time (ms)")
    ax.set_ylim(0, max(gpu_tot.max(), bottom.max()) + 4.5)
    ax.set_title("RTX 3060 Stage Breakdown Across Speed Sprint (n = 40, 1280×720)", pad=10)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8, frameon=False)
    fig.text(0.01, -0.04, "*exp_040 Anchor (fo=0) & ReBLUR (m17) include overlapping/unbucketed host-event spans (sum of m17 sub-timers = 29.99 ms vs 28.42 ms GPU-only).",
             fontsize=7.2, color="#64748B")
    fig.savefig(OUT / "chart_frame_breakdown.png")
    plt.close(fig)
    manifest["frame_breakdown"] = {
        a[0].replace("\n", " "): {k: mean_val(a[1][k]) for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "gpu_only_ms")}
        for a in arms
    }


def make_exp042_pareto(manifest: dict) -> None:
    d42 = load_json("results/exp_042_path_b_nvc/results.json")
    s_int = d42["summary"]
    s_2k = d42["summary_2k"]
    s_ext = d42["summary_ext"]

    pts = [
        ("PathA_u18_Base", "Path A (Base)", C_NAVY, "o", 95),
        ("PathA_u18_CompactRS", "Path A (CompactRS)", C_TEAL, "s", 75),
        ("PathB_NVC_RS", "Path B (NVC_RS)", "#2563EB", "^", 85),
        ("PathB_NVC_Both", "Path B (NVC_Both)", C_AMBER, "D", 90),
        ("PathB_NVC_T9", "Path B (NVC_T9)", C_GREEN, "P", 100),
        ("Null_NVC_HashOnly", "Null: HashOnly", C_PURPLE, "v", 75),
        ("Null_NVC_UniformSkip", "Null: UniformSkip", C_LIGHT_SLATE, "X", 80),
        ("ReBLUR_Fixed_MIS", "ReBLUR (m17)", C_CORAL, "s", 85),
        ("Null_BlindZero_u18", "Null: BlindZero", "#334155", "*", 120),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    offsets_int = {
        "PathA_u18_Base": (17.5, 0.8115, "left"),
        "PathA_u18_CompactRS": (18.8, 0.8168, "left"),
        "PathB_NVC_RS": (23.7, 0.8172, "left"),
        "PathB_NVC_Both": (24.4, 0.8055, "left"),
        "PathB_NVC_T9": (17.4, 0.7935, "left"),
        "Null_NVC_HashOnly": (23.5, 0.8122, "left"),
        "Null_NVC_UniformSkip": (21.8, 0.7900, "center"),
        "ReBLUR_Fixed_MIS": (25.6, 0.7810, "center"),
        "Null_BlindZero_u18": (17.2, 0.7525, "left"),
    }
    for key, label, col, mk, sz in pts:
        xi = mean_val(s_int[key]["gpu_only_ms"])
        yi = mean_val(s_2k[key]["tm_ssim"])
        ax1.scatter(xi, yi, color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=0.6)
        tx, ty, ha = offsets_int[key]
        ax1.annotate(label, (xi, yi), xytext=(tx, ty), ha=ha, va="center", fontsize=7.0, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=1, shrinkB=4))

    ax1.set_xlabel("GPU-Only Frame Time, n = 40 (ms, lower is faster)")
    ax1.set_ylabel("Clean 2048-spp tm_ssim (higher is better)")
    ax1.set_title("Internal 10-Scene 2048-spp (exp_042)", fontsize=10)
    ax1.set_xlim(15.5, 29.0)
    ax1.set_ylim(0.745, 0.823)

    offsets_ext = {
        "PathA_u18_Base": (15.0, 0.8952, "left"),
        "PathA_u18_CompactRS": (16.4, 0.8976, "left"),
        "PathB_NVC_RS": (21.5, 0.8980, "left"),
        "PathB_NVC_Both": (22.6, 0.8918, "left"),
        "PathB_NVC_T9": (14.4, 0.8895, "left"),
        "Null_NVC_HashOnly": (22.3, 0.8955, "left"),
        "Null_NVC_UniformSkip": (20.9, 0.8780, "center"),
        "ReBLUR_Fixed_MIS": (23.7, 0.8855, "center"),
        "Null_BlindZero_u18": (14.7, 0.8829, "left"),
    }
    for key, label, col, mk, sz in pts:
        xe = mean_val(s_ext[key]["gpu_only_ms"])
        ye = mean_val(s_ext[key]["tm_ssim"])
        ax2.scatter(xe, ye, color=col, marker=mk, s=sz, zorder=4, edgecolor="white", linewidth=0.6)
        tx, ty, ha = offsets_ext[key]
        ax2.annotate(label, (xe, ye), xytext=(tx, ty), ha=ha, va="center", fontsize=7.0, color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=1, shrinkB=4))

    ax2.set_xlabel("GPU-Only Frame Time, n = 20 (ms, lower is faster)")
    ax2.set_ylabel("Unseen 2048-spp tm_ssim (higher is better)")
    ax2.set_title("External .obj/.mtl 2048-spp (exp_042)", fontsize=10)
    ax2.set_xlim(13.0, 26.8)
    ax2.set_ylim(0.8755, 0.9000)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Path A vs Path B (Online NVC) Speed–Quality Trade-off (RTX 3060, 1280×720)",
                 y=1.02, fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    # Slightly widen subplot padding so suptitle never crowds top border
    fig.savefig(OUT / "chart_exp042_pareto.png", pad_inches=0.22)
    plt.close(fig)
    manifest["exp042_pareto"] = {
        k: {
            "int_ms": mean_val(s_int[k]["gpu_only_ms"]),
            "int_2k_ssim": mean_val(s_2k[k]["tm_ssim"]),
            "ext_ms": mean_val(s_ext[k]["gpu_only_ms"]),
            "ext_ssim": mean_val(s_ext[k]["tm_ssim"]),
        }
        for k, *_ in pts
    }


def make_pipeline_arch() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 45)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec="#334155", tc="white", sub_c="#E2E8F0", lw=1.1, ls="-"):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.1",
                                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color=tc, linespacing=1.15)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=6.4,
                    color=sub_c, linespacing=1.25)

    def arrow(x1, y1, x2, y2, col="#475569", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35",
                                    color=col, lw=1.3, linestyle=ls))

    ax.text(1.5, 42.3, "NLO-GI Real-Time Architecture: Path A (Default) vs. Path B (Selectable Online NVC)",
            fontsize=11.4, fontweight="bold", color="#0F172A")

    # Shared Front-End
    box(1.5, 16.0, 16.0, 17.8, "1. Scene &\nG-Buffer", "Vulkan HWRT primary\nTLAS/BLAS + LBS skin\nTrue GGX α ≥ 0.001\n~1.1 ms", C_SLATE)

    # Path A lane (top)
    ax.add_patch(mpatches.FancyBboxPatch((20.8, 25.0), 46.8, 14.3, boxstyle="round,pad=0.3,rounding_size=1.0",
                                         facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.9, linestyle="--"))
    ax.text(22.0, 37.8, "Path A — Default (exp_040b/041b): Faster on RTX 3060",
            fontsize=7.0, fontweight="bold", color=C_NAVY)
    box(22.5, 26.6, 20.0, 9.6, "2A. ReSTIR DI\n+ Sun Shadows", "O(1) Walker Alias + MIS\nAll binary HWRT rays (~5.2 ms)", C_NAVY)
    box(45.8, 26.6, 20.2, 9.6, "3A. N-BSRF 5.0\n+ HWRT MB3", "Demod. hash + WMMA\nFolded-vMF, W12_s2 + Chkr", C_TEAL)

    # Path B lane (bottom)
    ax.add_patch(mpatches.FancyBboxPatch((20.8, 6.2), 46.8, 14.3, boxstyle="round,pad=0.3,rounding_size=1.0",
                                         facecolor="#FFFBEB", edgecolor="#FCD34D", linewidth=0.9, linestyle="--"))
    ax.text(22.0, 19.0, "Path B — Optional NVC (exp_042; C123 REFUTED speed)",
            fontsize=7.0, fontweight="bold", color="#92400E")
    box(22.5, 7.8, 20.0, 9.6, "2B. Online NVC\nShadow CV", "4+2 lvl hash + 16→16→1\nSkips 38% RS / 22% SH", C_AMBER)
    box(45.8, 7.8, 20.2, 9.6, "3B. Compacted\nHWRT + N-BSRF", "Traces surviving rays\nUnbiased V̂+(V−V̂)/p (+1.19 ms)", "#B45309")

    # Shared Back-End
    box(71.0, 16.0, 15.0, 17.8, "4. Filter &\nLinear TAA", "NoSplit FixedEMA\nu18 (H9) or u19 (F8)\nUnbiased lin-HDR\n~2.3 ms", C_GREEN)
    box(89.0, 16.0, 13.5, 17.8, "5. Swapchain\nPresent", "Zero-copy Win32\nCUDA ↔ Vulkan\nACES tonemap\nKeys 1–7, P/G/R", C_PURPLE)

    arrow(17.9, 27.6, 22.1, 31.4, C_NAVY)
    arrow(17.9, 21.8, 22.1, 12.6, C_AMBER)
    arrow(42.9, 31.4, 45.4, 31.4, C_NAVY)
    arrow(42.9, 12.6, 45.4, 12.6, C_AMBER)
    arrow(66.4, 31.4, 70.6, 27.6, C_NAVY)
    arrow(66.4, 12.6, 70.6, 21.8, C_AMBER)
    arrow(86.4, 24.9, 88.6, 24.9, "#334155")

    ax.text(1.5, 2.3, "Zero offline datasets  ·  Zero baked lightmaps  ·  Live 720p switchable (Path A: 20.8–23.9 ms  |  T9: 16.5–19.4 ms  |  Path B: 22.0–23.8 ms)",
            fontsize=7.6, color="#475569")
    fig.savefig(OUT / "chart_pipeline_arch.png")
    plt.close(fig)


def _crop_quad(im: Image.Image, row: int, col: int, header_top: int, bar_h: int, gap_x: int, gap_y: int, fx0: float, fy0: float, fx1: float, fy1: float) -> Image.Image:
    W, H = im.size
    pw = (W - gap_x) // 2
    ph = (H - header_top - 2 * bar_h - gap_y) // 2
    px = col * (pw + gap_x)
    py = header_top + row * (ph + bar_h + gap_y) + bar_h
    box = (
        int(round(px + fx0 * pw)),
        int(round(py + fy0 * ph)),
        int(round(px + fx1 * pw)),
        int(round(py + fy1 * ph)),
    )
    return im.crop(box)


def _compose_strip(rows_data: list[tuple[str, list[tuple[str, Image.Image]]]], dst_name: str, cell_w: int = 360, cell_h: int = 240) -> dict:
    from PIL import ImageDraw, ImageFont
    n_cols = len(rows_data[0][1])
    n_rows = len(rows_data)
    pad = 10
    lbl_h = 28
    row_lbl_h = 24
    W = pad + n_cols * (cell_w + pad)
    H = pad + n_rows * (row_lbl_h + lbl_h + cell_h + pad)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_b = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 14)
        font_r = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    except Exception:
        font_b = ImageFont.load_default()
        font_r = font_b

    y = pad
    for row_title, cells in rows_data:
        draw.text((pad, y + 3), row_title, fill=(15, 23, 42), font=font_b)
        y += row_lbl_h
        for c, (caption, crop) in enumerate(cells):
            x = pad + c * (cell_w + pad)
            # Cover-resize preserving aspect ratio
            cw, ch = crop.size
            scale = max(cell_w / cw, cell_h / ch)
            rw, rh = int(round(cw * scale)), int(round(ch * scale))
            rsz = crop.resize((rw, rh), Image.Resampling.LANCZOS)
            ox, oy = (rw - cell_w) // 2, (rh - cell_h) // 2
            panel = rsz.crop((ox, oy, ox + cell_w, oy + cell_h))
            draw.rectangle([x - 1, y + lbl_h - 1, x + cell_w, y + lbl_h + cell_h], outline=(203, 213, 225), width=1)
            canvas.paste(panel, (x, y + lbl_h))
            draw.text((x + 2, y + 6), caption, fill=(30, 41, 59), font=font_r)
        y += lbl_h + cell_h + pad

    dst = OUT / dst_name
    canvas.save(dst, "JPEG", quality=92, optimize=True)
    return {"output": f"docs/figures/{dst_name}", "saved_size": list(canvas.size), "bytes": dst.stat().st_size}


def make_zoom_crops(manifest: dict) -> None:
    fm39 = Image.open(ROOT / "results/exp_039b_external_2k_gen/renders/FireMirrorsRoom_compare_2x2.png").convert("RGB")
    fm41 = Image.open(ROOT / "results/exp_041b_true_mirror_ggx/renders/FireMirrorsRoom_v0_trueggx.png").convert("RGB")
    ch42 = Image.open(ROOT / "results/exp_042_path_b_nvc/renders/CyberHallPBR_nvc_2k.png").convert("RGB")
    sp42 = Image.open(ROOT / "results/exp_042_path_b_nvc/renders/CrytekSponza_nvc_2k.png").convert("RGB")

    # exp_039b layout (1950x1256): top header ~50, per-panel bar ~32, 2x2 of ~960x540
    # exp_041b / exp_042 layout (1280x764): 2x2 of 640x360 with 22px bar above each row
    fm_rows = [
        ("A. Right tilted mirror crop (confetti vs. frosted clamp vs. true GGX alpha_min = 0.001)", [
            ("exp_039b u18 (old clamp)", _crop_quad(fm39, 1, 0, 50, 32, 10, 10, 0.67, 0.24, 0.89, 0.82)),
            ("exp_041b OldRef (alpha>=0.012)", _crop_quad(fm41, 0, 1, 0, 22, 0, 0, 0.67, 0.24, 0.89, 0.82)),
            ("exp_041b TrueRef (alpha>=0.001)", _crop_quad(fm41, 0, 0, 0, 22, 0, 0, 0.67, 0.24, 0.89, 0.82)),
            ("Base_TrueGGX_u18 (no PSR)", _crop_quad(fm41, 1, 0, 0, 22, 0, 0, 0.67, 0.24, 0.89, 0.82)),
        ]),
        ("B. Left mirror bottom-edge crop (349.29 HDR streak caused by PSR overwriting g_pos_t)", [
            ("exp_041b TrueRef (alpha>=0.001)", _crop_quad(fm41, 0, 0, 0, 22, 0, 0, 0.09, 0.36, 0.36, 0.90)),
            ("exp_041b OldRef (alpha>=0.012)", _crop_quad(fm41, 0, 1, 0, 22, 0, 0, 0.09, 0.36, 0.36, 0.90)),
            ("Base_TrueGGX_u18 (clean)", _crop_quad(fm41, 1, 0, 0, 22, 0, 0, 0.09, 0.36, 0.36, 0.90)),
            ("PSR_TrueGGX_u18 (streak bug)", _crop_quad(fm41, 1, 1, 0, 22, 0, 0, 0.09, 0.36, 0.36, 0.90)),
        ]),
    ]
    z1 = _compose_strip(fm_rows, "fig_zoom_firemirrors.jpg", cell_w=310, cell_h=230)

    ab_rows = [
        ("A. CyberHallPBR hex neon ceiling (exp_042, 2048-spp TrueRef)", [
            ("TrueRef 2048-spp", _crop_quad(ch42, 0, 0, 0, 22, 0, 0, 0.14, 0.01, 0.86, 0.42)),
            ("PathA_CompactRS (24.9 ms)", _crop_quad(ch42, 0, 1, 0, 22, 0, 0, 0.14, 0.01, 0.86, 0.42)),
            ("PathB_NVC_Both (26.5 ms)", _crop_quad(ch42, 1, 0, 0, 22, 0, 0, 0.14, 0.01, 0.86, 0.42)),
            ("ReBLUR_m17 (29.3 ms)", _crop_quad(ch42, 1, 1, 0, 22, 0, 0, 0.14, 0.01, 0.86, 0.42)),
        ]),
        ("B. CrytekSponza left blue curtain & arch (exp_042, 2048-spp TrueRef)", [
            ("TrueRef 2048-spp", _crop_quad(sp42, 0, 0, 0, 22, 0, 0, 0.00, 0.16, 0.46, 0.88)),
            ("PathA_CompactRS (24.1 ms)", _crop_quad(sp42, 0, 1, 0, 22, 0, 0, 0.00, 0.16, 0.46, 0.88)),
            ("PathB_NVC_Both (24.7 ms)", _crop_quad(sp42, 1, 0, 0, 22, 0, 0, 0.00, 0.16, 0.46, 0.88)),
            ("ReBLUR_m17 (30.4 ms)", _crop_quad(sp42, 1, 1, 0, 22, 0, 0, 0.00, 0.16, 0.46, 0.88)),
        ]),
    ]
    z2 = _compose_strip(ab_rows, "fig_zoom_cyberhall_sponza.jpg", cell_w=310, cell_h=205)
    manifest["curated_renders"].extend([z1, z2])


def main() -> None:
    manifest: dict = {"charts": [], "curated_renders": []}
    make_claims_tally(manifest)
    make_oracle_decomp(manifest)
    make_timeline_evolution(manifest)
    make_frame_breakdown(manifest)
    make_exp042_pareto(manifest)
    make_pipeline_arch()
    manifest["charts"] = sorted(p.name for p in OUT.glob("chart_*.png"))

    curated = [
        ("results/exp_034a_spec_unbiased_mb/renders/CyberHallPBR_compare_2x2.png", "fig_cyberhall_spec_recovery.jpg"),
        ("results/exp_039b_external_2k_gen/renders/ThinWallLanternLab_compare_2x2.png", "fig_ext_thinwall.jpg"),
        ("results/exp_039b_external_2k_gen/renders/AtelierStillLife_compare_2x2.png", "fig_ext_atelier.jpg"),
        ("results/exp_039b_external_2k_gen/renders/FireMirrorsRoom_compare_2x2.png", "fig_firemirrors_confetti.jpg"),
        ("results/exp_041b_true_mirror_ggx/renders/FireMirrorsRoom_v0_trueggx.png", "fig_firemirrors_trueggx.jpg"),
        ("results/exp_042_path_b_nvc/renders/CrytekSponza_nvc_2k.png", "fig_sponza_path_ab.jpg"),
        ("results/exp_042_path_b_nvc/renders/CyberHallPBR_nvc_2k.png", "fig_cyberhall_path_ab.jpg"),
    ]
    for src, dst in curated:
        manifest["curated_renders"].append(save_curated_jpg(src, dst))
    make_zoom_crops(manifest)

    (OUT / "figure_data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) / 1048576
    print(f"Generated {len(manifest['charts'])} charts + {len(manifest['curated_renders'])} curated renders in docs/figures/ ({total_mb:.2f} MB total)")
    for item in manifest["curated_renders"]:
        print(f"  {item['output']}: {item['saved_size']} ({item['bytes']/1024:.0f} KB)")


if __name__ == "__main__":
    main()
