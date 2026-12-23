# Halted Pre-Run: `exp_034c_denoiser_fix`

**Date (UTC):** 2026-12-23
**Status:** HALTED before `n=40` run (`task-10270` sanity probe caught severe diffuse energy loss from `cap_d = 16.0 * mean_8nbr + 6.0`).
**Pre-Registration:** [PREREG.md](PREREG.md)

## Finding From Sanity Probe (`task-10270`)
- **`cap_d = 16.0 * mean_8nbr + 6.0` in demodulated irradiance space destroyed `-23%` energy on `CrytekSponza #33000`** (`e_ratio = 0.658`, `tm_mse = 0.00486`, `tm_ssim = 0.4633` vs `0.852 / 0.00313 / 0.5008` without `cap_d`), because sparse `p_d = 0.28` sunlit bounce hits divided by small dark-albedo `dk` exceed `16 * mean_8nbr + 6.0` even though `diff_raw*dk` mean is only `0.085`.
- **Every other `exp_034c` change showed strong gains in the same probe:**
  - `CathedralVault #33009`: `NoGuide(u4)` `tm_ssim = 0.6833` (beat `m17 0.6731`), `tm = 0.00262 < 0.00266`, `hdr = 0.1801 < 0.2314`, `f2f = 0.00161` (down from `0.00258`), `dn = 7.91 ms < m17 8.22 ms`; zoomed crop `cathedral_exp034c_crop.png` confirmed smooth-mirror emerald/ruby confetti largely cleared with sharp grout lines.
  - `CyberHallPBR #33005`: `NoGuide(u4)` `ssim = 0.5800`, `grad = 0.05294`, `f2f = 0.01115`, `dn = 7.68 ms < m17 7.96 ms`.
  - `InstancedColonnade1M #33002`: `NoGuide(u4)` `ssim = 0.6970`, `f2f = 0.00262`, `dn = 7.35 ms < m17 7.50 ms`.
  - `BunnyTeapotGallery #33001`: `NoGuide(u4)` `tm = 0.00195`, `hdr = 0.1045`, `ssim = 0.7611`, `f2f = 0.00055`, `dn = 7.54 ms < m17 7.87 ms`.

Superseded cleanly by **`exp_034c2_denoiser_clean`** (`cap_d` removed; all other fixes identical).
