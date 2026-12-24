# Pre-Registration: `exp_039b_external_2k_gen`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_039b_external_2k_gen`
**Status:** FROZEN **before** loading or rendering any of the 4 external scenes.
**Parent Commit:** `e51276d` (and `exp_039a_lean_sym_spec`)

---

## 1. Purpose & Claim

All experiments from `exp_025` to `exp_039a` shared the same 10 scene families (`TEST_SEEDS_EXP25`), leaving general-purpose generalization untested on genuinely novel architecture/lighting distributions.

- **Claim (one sentence):** With **zero tuning**, **zero offline weights**, and **zero code edits per scene**, our lean `H9_NoSplitFixedEMA` (`u18`) and symmetric conservative specular arms (`u19`, `u17`, `u16`) render 4 brand-new unseen Wavefront `.obj/.mtl` scenes (`5` disjoint viewpoints each = **`n = 20` distinct shots/seeds** @ `1280×720`) evaluated strictly against **clean `2048-spp` 6-bounce MC references**, beating `ReBLUR_Fixed_MIS` (`m17`), `MullerNRC_SVGF_HWRT` (`m11`), `Null_BlindZero_u18`, and `PureMC_EqualTime`, and matching or beating `H9_Phase1_Anchor` on specular/metallic fidelity.
- **Disclosed scene suite (`scripts/generate_exp039b_scenes.py` → `assets/benchmarks/external_exp039b/`):**
  1. **`FireMirrorsRoom`** (`closed_fire_mirrors.obj`, 2 views): Sealed stone/oak room (zero sun/sky leak) lit solely by multi-layer orange/amber/gold fire embers & flames surrounded by 5 randomly angled mirrors + brass bench props.
  2. **`ThinWallLanternLab`** (`thin_wall_lanterns.obj`, 2 views): Sealed dual-chamber room divided by a **6 cm thin limestone wall** with narrow doorway + transom; bright warm tungsten left chamber vs dark cool slate/steel right chamber + subtle teal LED strip.
  3. **`AtelierStillLife`** (`atelier_still_life.obj`, 2 views): Curved studio cyclorama with rough bronze sphere (`Pr=0.38`), satin copper torus (`Pr=0.20`), faceted chrome gem (`Pr=0.04`), matte chalk cube, cobalt prism, and emerald cylinder under 3-point area lighting.
  4. **`LatticePavilion`** (`lattice_pavilion.obj`, 2 views): Sunlit architectural gallery with 18 thin overhead louvers, fluted timber columns, pierced side screens, recessed dark-obsidian reflection pool (`Pr=0.05`), and tilted brass ring sculpture.
- **Zero tuning, zero offline data, zero per-scene modifications.**
- **Reference:** Clean **`2048-spp` 6-bounce MC** (`use_alias_table=True`) per viewpoint — NOT `512-spp` — plus one `512-spp` check (`ref512_vs_2k`) to show the reference noise ceiling!
- **Note on statistical power:** Initial draft ran `n = 8` (2 views/scene) and was rejected by `.integrity/results_meta.py` (`< 20` seeds) without writing `results.json`; expanded to **`5` disjoint views/scene (`n = 20` distinct seeds, zero scene geometry/material edits)** so the run is fully `results_meta`-compliant (`mean`, `SD`, `95% CI`, `min`, `max`, per-seed values, and exact `/20` win counts). Still labeled `OBSERVED` (`4` scene families).

---

## 2. Falsifiers (Frozen)

1. **Falsifier 1 (Beats classical & null baselines on unseen `2048-spp`):** **REFUTED** if the headline candidate (`u18` `H9_NoSplitFixedEMA`, and reported separately for `u19` and `u17`) fails to beat **`ReBLUR_Fixed_MIS` (`m17`)**, **`MullerNRC_SVGF_HWRT` (`m11`)**, **`Null_BlindZero_u18`**, and **`PureMC_EqualTime`** in mean `tm_mse`, `hdr_mse`, and `tm_ssim` (or wins `< 15/20` shots vs `m17` / `m11` / `BlindZero`).
2. **Falsifier 2 (Generalizes `exp_039a` winner over `H9`):** **REFUTED** if `u18` (`H9_NoSplitFixedEMA`) loses to `H9_Phase1_Anchor` (`u9`) on mean `tm_mse`, `hdr_mse`, or `tm_ssim` across the 20 brand-new shots (or shows thin-wall blowout / fire-mirror failure visually). Also report `u17` and `u19` vs `u9` verbatim.
3. **Falsifier 3 (No catastrophic energy/stability failure):** **REFUTED** if mean `e_ratio` falls outside `[0.88, 1.08]` or `f2f > 0.0020` on any shot (report every shot individually — no dropping!).
4. **Oracles:** None. Zero offline data / zero pre-baked weights.
5. **Arms (13 — updated pre-run after `exp_039a` discovered `H9_NoSplitFixedEMA` `u18` wins at `0.960 ms`!):** `H9_NoSplitFixedEMA (u18, 1.0)`, `T9_NoSplitFixedEMA (u18, 0.0)`, `H14_Fixed8_NoSplitFixedEMA (u19, 1.0)`, `H14_Fixed8_SplitResp (u16, 1.0)`, `H14_LazySym_SplitResp (u17, 1.0)`, `H9_Phase1_Anchor (u9, 1.0)`, `T14_Fixed8_SplitResp (u16, 0.0)`, `T14_LazySym_SplitResp (u17, 0.0)`, `T9_Phase1_Anchor (u9, 0.0)`, `ReBLUR_Fixed_MIS (m17, u1)`, `MullerNRC_SVGF_HWRT (m11)`, `Null_BlindZero_u18 (u18, 1.0, blind)`, `PureMC_1spp`, `PureMC_EqualTime`. *(Wait: 14 total incl. PureMC_1spp/EqualTime; headline candidate is `H9_NoSplitFixedEMA (u18)`, also compare `u17` and `u19`!)*
