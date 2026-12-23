# Summary: `exp_034_glossy_multibounce` (HALTED AT 5-SCENE PROBE — Superseded by `exp_034a_spec_unbiased_mb`)

**Status:** Halted before `n=40` frozen run per `GEMINI.md` §2.2 / §12 after Step 0 reference audit + 1-pixel forensic dump + 5-scene probe uncovered a separate upstream bias bug in `kpcn_wmma.cu:125-153` that corrupted `MB3(m19)`'s freshly restored glossy reflections.

## Key Artifacts Produced
- [step0_ref_audit.json](file:///d:/Neural_fluids/results/exp_034_glossy_multibounce/step0_ref_audit.json) (`1280×720` `Ref_512_A` vs `Ref_512_B` noise ceiling + `4,096-spp` `CrytekSponza #33000` check)
- [CrytekSponza_512_vs_4096.png](file:///d:/Neural_fluids/results/exp_034_glossy_multibounce/renders/CrytekSponza_512_vs_4096.png)

## 1. Step 0 Reference Noise Ceiling (`1280×720`, `512-spp` A vs B)
- `CrytekSponza #33000`: `SSIM(A,B) = 0.4707`, `tm_mse = 0.00281`, `hdr = 0.0124` (lower than `exp_033b` 4-seed mean `m19 = 0.4844`).
- `BunnyTeapotGallery #33001`: `SSIM(A,B) = 0.7292`, `tm_mse = 0.00086`, `hdr = 0.0035`.
- `CyberHallPBR #33005`: `SSIM(A,B) = 0.8295`, `tm_mse = 0.00177`, `hdr = 0.0209`.
- `NordicFoundry #33008`: `SSIM(A,B) = 0.7183`, `tm_mse = 0.00118`, `hdr = 0.0046`.
- `CathedralVault #33009`: `SSIM(A,B) = 0.7213`, `tm_mse = 0.00129`, `hdr = 0.0196`.
- `CrytekSponza #33000` vs `4,096-spp` (`272.6s`, `mean_512 = 0.16892`, `mean_4k = 0.16889`): **NO hash-grid light leak** (`dark_arch_upper`: `512=[0.0514, 0.0312, 0.0152] (z=0.10)`, `4k=[0.0508, 0.0311, 0.0152] (z=0.01)`, `m19=[0.0540, 0.0298, 0.0165]`; `dark_arch_mid`: `512=[0.0522, 0.0511, 0.0786] (z=0.25)`, `4k=[0.0528, 0.0512, 0.0783] (z=0.01)`, `m19=[0.0595, 0.0527, 0.0737]`). Whole-image `m19_vs_4k` = **`tm_mse = 0.002351`, `tm_ssim = 0.6983`** (vs `ref512_vs_4k = 0.5933`, `m19_vs_512 = 0.4800`).

## 2. Bugs Found & Why `exp_034` Was Superseded
1. **WIP bitmask collision (fixed):** Initial `0x08000000U` bit on `cv_pix_kind` collided with `0x0FFFFFFFU` in `tlas_trace.cu` (`5151, 6882`), `hash_nbsrf_v5.cu:913`, and `hash_nbsrf_v6.cu:1167`, shifting `pix` by `+134,217,728` and triggering `CUDA_ERROR_ILLEGAL_ADDRESS`. Fixed by widening mask to `0x07FFFFFFU` and keeping `do_mb3_cont` strictly in `tlas_v5`.
2. **Biased premature `fmaxf(cur_s, 0.0f)` + tight `cap_l` in `kpcn_wmma.cu:125-153`:** With `0x07FFFFFFU` fixed (`task-10005`), `MB3(m19)` restored `CyberHallPBR #33005` metallic ceiling **unclamped** to `[0.1798, 0.3185, 0.1787]` vs GT `[0.1703, 0.3255, 0.1785]` (`sp_e = 1.003`), **but** `kpcn_wmma.cu:153` clamped negative signed CV residuals to `0.0`, injecting **`+37%` fake red** (`[0.1798 → 0.2460, 0.3145, 0.2075]`), and `cap_l = 4.5 * mean + 0.60` destroyed `-21.4%` whole-image specular on `CrytekSponza #33000` (`0.920 → 0.706`, floor `[0.1602 → 0.1014]`).
3. **SW-BVH latency cost:** `CyberHallPBR` hit `44.04 ms` (`+13 ms` vs `m17`) because `b_ext = 2, 3` traced via SW BVH inside `tlas_v5_gi_shade_hits_kernel`.

Per `GEMINI.md` §2.2, we kept this halt on record and pre-registered the combined fix as [exp_034a_spec_unbiased_mb](../exp_034a_spec_unbiased_mb/PREREG.md).
