# Pre-Registration: `exp_038b_oct16fix_nedo_flux`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_038b_oct16fix_nedo_flux`
**Status:** FROZEN **before** running validation tuning or test evaluation after the `nedo_unpack_oct16` bug fix.
**Supersedes:** `exp_038_lobe_split_nedo_spec` (validation-only `tuning_log.json`, zero test seeds run). Also discloses that **`exp_037_nedo_flux_solver` (`cc64501`) was severely confounded by the same `nedo_unpack_oct16` decoding bug!**

---

## 1. Critical Bug Discovery & Fix (`exp_037` and `exp_038` Post-Mortem)

Pixel-level forensics on `TexturedVilla #32003` caught **three helper mismatches** between `nedo_flux.cu` and `kpcn_wmma.cu`:
1. **`nedo_unpack_oct16` (catastrophic bug):** `kpcn_pack_oct16` encodes `pack_gb.y` as two **`uint16` SNORM integers** (`((ox*32767)+32768) | (((oy*32767)+32768) << 16)`), whereas `nedo_unpack_oct16` decoded `pack_gb.y` as **`half2` (IEEE FP16)**. That corrupted every single normal vector in `exp_037` and `exp_038` tuning, causing `nd = np · nq` to reject almost every neighbor (explaining `2.23×` higher Laplacian variance, `15.112` vs `1.336` border fireflies, diffuse salt-and-pepper grain, `e_ratio` drop, and `f2f` jump). `nedo_audit_invariants` missed it because its synthetic tile packed normals with `half2` instead of `uint16` SNORM.
2. **`nedo_reconstruct_rel_pos`:** Used `- jx, - jy` instead of `+ jx, + jy` (matching `kpcn_reconstruct_rel_pos`).
3. **`nedo_f3_to_h4`:** Lacked `[-60000, 60000]` clamping before FP16 conversion (matching `kpcn_f3_to_h4`).

All three helpers are now fixed to match `kpcn_wmma.cu` bit-for-bit, `pack_oct` in both invariant audits matches `kpcn_pack_oct16`, and a **live-scene pixel-level parity check** (`u14_h9d_lzs` vs `u9` on `TexturedVilla` / `CyberHallPBR`!) is executed BEFORE tuning.

---

## 2. Claim, Headline Metrics, and Falsifiers (Frozen)

- **Claim:** With `nedo_unpack_oct16`, jitter sign, and FP16 clamp fixed, replacing the spatial filter inside Phase 1 `unc_mode = 9` with the validation-selected zero-offline-data **lazy-symmetric / lobe-split NeDO flux solver** (`cap_lazy_sym` `c_pq = w_pq / (1 + max(S_p, S_q))` and/or `H9`-D + online symmetric NeDO-S, `shared_h8` `1,283` params, `train_every ∈ {2, 4}`) matches/beats `H9_Phase1_Anchor` on paired `tm_mse`, `hdr_mse`, and `tm_ssim` (with non-regressing `grad_l1`, `e_ratio >= 0.945`, `f2f <= 0.0011`), beats `FrozenInit` online (`tm_mse`, `grad_l1`), satisfies `SkinnedArena 24f <= 0.00090` and `2048-spp tm_ssim >= 0.8052`, and charges all amortized training spikes inside `mean solver_ms <= H9_mean_solver_ms + 0.50 ms`.
- **Falsifiers:** Identical to `exp_038/PREREG.md` (`Falsifier 1` through `Falsifier 5`). Explicitly note `Falsifier 5` status verbatim for both `spec_only=True` and `spec_only=False` (do NOT loosen `max_rel_fd <= 1e-2`).
- **Validation tuning (`VAL_SEEDS_EXP25`, `n = 21`, legacy 7 families only, `8` configs identical to `exp_038/PREREG.md`):**
  - Logs to `results/exp_038b_oct16fix_nedo_flux/tuning_log.json`.
  - Selection rule: among configs clearing `mean_solver_ms <= Anchor + 0.50 ms` AND `tm_ssim >= Anchor - 0.002`, pick lowest `tm_mse` (ties by `hdr_mse`); fallback `ssim_ok` → fastest `mean_solver_ms`; fallback all → fastest `mean_solver_ms`.
- **Frozen test (`TEST_SEEDS_EXP25`, `n = 40 = 10 families × 4 seeds @ 1280×720`, `512-spp` MC ref + `SkinnedArena 24f` + `2048-spp` 10-scene + 7 renders):**
  - Same arms as `exp_038`: `H13`, `H14` (`FrozenInit`), `H15` (Opposite `lobe_mode`), `H9`, `T13`, `T14`, `T9`, `ReBLUR_Fixed_MIS`, `NBSRF5_NoShadowHead_HWRT`, `Null_BlindZero_NeDO38`, `PureMC_1spp`, `PureMC_EqualTime`.
  - **Disclosed limitation:** `TEST_SEEDS_EXP25` is seed-disjoint from `VAL_SEEDS_EXP25`, but these 10 families have been observed across `exp_025..exp_037`.
