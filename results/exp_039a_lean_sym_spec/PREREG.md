# Pre-Registration: `exp_039a_lean_sym_spec`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_039a_lean_sym_spec`
**Status:** FROZEN **before** editing kernels or running benchmarks.
**Parent Commit:** `e51276d` (`exp_038b_oct16fix_nedo_flux`)

---

## 1. Critical Pre-Run Discovery (`exp_037` / `exp_038b` Confound)

While inspecting `cuda_aaa_gi.rs:8085–8091` before coding `exp_039a`, we found a **hidden temporal/split confound** in `exp_037` and `exp_038b`:
- `H9` (`unc_mode = 9`) executed **`split_mode = 1, resp_mode = 1`** (`reproject` computed `C_hat`, `p0` filtered zero-mean residual `R_ind = L - C_hat`, and `blend` used adaptive `n_d_cap = 12, n_s_cap = 8..16` with `dg` reactive reset).
- `H13`, `H14`, and `H15` (`unc_mode = 13..15`) were **omitted** from the `split_mode_i` and `resp_mode_i` match arms, so they executed **`split_mode = 0, resp_mode = 0`** (`reproject` zeroed `chat_d/chat_s`, `nedo38_prep` still read zero `C_hat` so it filtered total radiance, and `blend` took the `else` branch with **fixed EMA `alpha_d = 0.15, alpha_s = 0.25, alpha_r = 0.20`**!).

Therefore, `exp_039a` uses a **clean `2×2` factorial + `LazySym` design** to separate (a) pure symmetric conservative specular flux from (b) the hidden `NoSplit + FixedEMA (0.15/0.25/0.20)` confound — while stripping out all `h8` embedding, MLP params, global `s_s_sum` buffers, and training launches.

---

## 2. Claim, Metrics, and Falsifiers (Frozen)

- **Claim (one sentence):** Fusing zero-parameter (`dz ≡ 0`) pure-SMEM symmetric conservative specular flux directly into `H9`'s 3-pass tiled spatial filter (**`u16` `H14_Fixed8_SplitResp`**, **`u17` `H14_LazySym_SplitResp`**; diffuse/direct/split/temporal bit-for-bit identical to `H9`) improves `tm_mse`, `hdr_mse`, and `tm_ssim` over `H9` at `<= +0.25 ms` (`Fixed8`) / `+0.50 ms` (`LazySym`) `solver_ms`, AND the `2×2` controls (**`u18` `H9_NoSplitFixedEMA`**, **`u19` `H14_Fixed8_NoSplitFixedEMA`**) quantify exactly how much of `exp_038b`'s `H14 − H9` gain came from symmetric specular flux versus the unintended `NoSplit + FixedEMA (0.15/0.25/0.20)` switch.
- **Zero tuning, zero offline data, zero neural logit weights.**
- **Headline task metrics (direction):** `tm_mse` (↓), `hdr_mse` (↓), `tm_ssim` (↑), `grad_l1` (↓), `e_ratio` (→ `1.0`), `f2f` (↓).
- **Complete GPU-only stage timers (excl. PCIe readback):** `gbuf_ms`, `restir_ms`, `nrc_train_ms`, `nrc_eval_ms`, `solver_ms`, `taa_ms` (CUDA event around TAA resolve), `gpu_only_ms`, `total_ms`.

### Falsifiers
1. **Falsifier 1 (Pure single-factor specular effect vs `H9` on `n = 40`):** **REFUTED** for `u16` (`H14_Fixed8_SplitResp`) or `u17` (`H14_LazySym_SplitResp`) if paired 10-family cluster-bootstrap `95% CI` fails to exclude `0` favorably on `>= 2` of `{tm_mse, hdr_mse, tm_ssim}`, OR any of `{tm_mse, hdr_mse, tm_ssim, grad_l1}` is strictly worse (`CI95` excl. `0` unfavorable), OR `e_ratio < 0.945`, OR `f2f > 0.0011`.
2. **Falsifier 2 (Lean speed gate):** **REFUTED** for `u16` if mean `solver_ms > H9_mean_solver_ms + 0.25 ms`; **REFUTED** for `u17` if mean `solver_ms > H9_mean_solver_ms + 0.50 ms`.
3. **Falsifier 3 (2×2 Confound Decomposition & `LazySym` vs `Fixed8`):**
   - Pure symmetric-specular effect at matched `SplitResp`: `u16 − u9` and `u17 − u9`.
   - Pure symmetric-specular effect at matched `NoSplitFixedEMA`: `u19 − u18`.
   - Confound effect (`NoSplitFixedEMA − SplitResp`): `u18 − u9` and `u19 − u16`.
   - `LazySym` vs `Fixed8`: `u17 − u16` (checks whether `cap_lazy_sym` closes `grad_l1` / `f2f`).
   Report all deltas honestly with zero cherry-picking.
4. **Falsifier 4 (`SkinnedArena 24f` & clean `2048-spp`):** **REFUTED** if the winning lean `SplitResp` arm gives `SkinnedArena 24f tm_mse > 0.00090` OR `2048-spp` 10-scene `tm_ssim < 0.8052`. *(Also report `u18` & `u19` on both!)*
5. **Falsifier 5 (Strict invariants & live-scene parity):**
   - Fixed legacy `nedo_audit_invariants` (`cuda_aaa_gi.rs:9029`, `uint16` SNORM `pack_oct`): must pass `sym_err == 0.0`, `max_prin_viol == 0.0`, `cons_err < 1e-8` (record `max_rel_fd` verbatim without loosening `1e-2`).
   - New `lean_sym_spec_audit_invariants` (`cap_mode ∈ {0, 2}`, `pass_k ∈ {0, 1, 2}`, synthetic AND live-scene G-buffer tile): must pass `sym_err == 0.0`, `max_prin_viol == 0.0`, `cons_err < 1e-8` (FP64 host conservation check on exact kernel flux weights).
   - Live-scene parity (`TexturedVilla` & `CyberHallPBR`): compare `u19` (`H14_Fixed8_NoSplitFixedEMA`) vs `exp_038b` `u14` (`H14_Null_NeDO38_FrozenInit`, `lobe_mode=1, cap_s=0`) and report exact `mean_abs` / `max_abs`.

---

## 3. Frozen Test Protocol

- **Evaluation set:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, `512-spp` MC ref) + dynamic `SkinnedArena 24f` (`#34004`, `dt = 0.12`) + clean `2048-spp` 10-scene diagnostic + `7` `2×2` visual renders.
- **Disclosed limitation:** These 10 families have historical exposure (`exp_025..exp_038b`); fresh external-scene generalization is tested separately in `exp_039b_external_2k_gen`.
- **Arms (13, all re-run in same script):**
  - `H14_Fixed8_SplitResp` (`m19, u16, tau=1.0`)
  - `H14_LazySym_SplitResp` (`m19, u17, tau=1.0`)
  - `H9_Phase1_Anchor` (`m19, u9, tau=1.0`, bit-for-bit untouched `kpcn_spatial_p0/p1/p2`)
  - `H9_NoSplitFixedEMA` (`m19, u18, tau=1.0`)
  - `H14_Fixed8_NoSplitFixedEMA` (`m19, u19, tau=1.0`, lean repro of `exp_038b` `H14`)
  - `T14_Fixed8_SplitResp` (`m19, u16, tau=0.0`)
  - `T14_LazySym_SplitResp` (`m19, u17, tau=0.0`)
  - `T9_Phase1_Anchor` (`m19, u9, tau=0.0`)
  - `ReBLUR_Fixed_MIS` (`m17, u1`)
  - `NBSRF5_NoShadowHead_HWRT` (`m10, u0`)
  - `Null_BlindZero_H14Lean` (`m19, u17, tau=1.0, blind_zero=True`)
  - `PureMC_1spp`
  - `PureMC_EqualTime`
- **Oracles:** None. Zero offline data / zero pre-baked weights.
- **Tuning budget:** `0` configs tuned.
