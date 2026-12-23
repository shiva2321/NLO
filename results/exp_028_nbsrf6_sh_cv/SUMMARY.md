# Summary: `exp_028_nbsrf6_sh_cv`

**Note on `results.json`:** [run_exp028.py](file:///d:/Neural_fluids/scripts/run_exp028.py) completed all 40/40 held-out scenes, the 24-frame dynamic stress test, printed the full summary table, and saved all 2×2 renders before throwing `TypeError: write_results() missing 1 required positional argument: 'meta'` on the final line (fixed afterward in `run_exp028.py`). All numbers below are copied verbatim from `task-9181` stdout and the follow-up per-family `RawCV` spike diagnostic (`task-9190`). No per-seed arrays were hand-reconstructed.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` MC ref)

Tuned config (selected strictly on `VAL_SEEDS_EXP25`, `n=21`): `v6_s12_lr012_e88_eps04` (`train_steps=12, train_rays=2048, lr=0.012, ema_decay=0.88, loss_eps=0.04`).

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `e_ratio (spz)` | `total_ms (tr, sg)` |
|---|---:|---:|---:|---:|---:|
| `NBSRF6_SH2_EC` | `0.00364 ± 0.00114` | `0.4360` | `0.6856` | `0.961 (0.770)` | `32.01 (4.87, 8.24)` |
| `NBSRF6_SH0_EC` | `0.00364 ± 0.00113` | `0.4357` | `0.6850` | `0.959 (0.770)` | `29.61 (4.24, 8.02)` |
| `NBSRF6_SH1_EC` | `0.00366 ± 0.00114` | `0.4362` | `0.6841` | `0.961 (0.770)` | `31.70 (5.11, 8.34)` |
| `NBSRF6_SH2_NoReplay` | `0.00382 ± 0.00115` | `0.4398` | `0.6810` | `0.947 (0.725)` | `33.18 (5.56, 8.35)` |
| `NBSRF6_SH2_OldReBLUR` | `0.00366 ± 0.00112` | `0.4196` | `0.6821` | `0.949 (0.749)` | `31.72 (4.82, 8.16)` |
| `NBSRF6_SH2_RawCV` | `0.01864 ± 0.00363` | `115.9837` | `0.3330` | `1.102 (1.076)` | `26.76` |
| `NBSRF6_SH0_RawCV` | `0.02125 ± 0.00418` | `116.0731` | `0.3255` | `1.099 (1.086)` | `24.63` |
| `Null_Untrained_V6` | `0.00935 ± 0.00209` | `0.4795` | `0.6304` | `0.829 (0.569)` | `26.15` |
| `Null_BlindZero_V6` | `0.00709 ± 0.00144` | `0.4601` | `0.5938` | `1.150 (1.094)` | `27.79` |
| `ZeroData_ReBLUR_Fixed` (`m17`) | `0.00339 ± 0.00103` | `0.4176` | `0.6982` | `0.928 (0.721)` | `29.32 (5.11, 8.12)` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00371 ± 0.00127` | `0.3634` | `0.6884` | `0.886 (0.718)` | `28.06 (5.16, 7.59)` |
| `NBSRF5_RawCV` (`m10`, no filter) | `0.02275 ± 0.00473` | `1.3994` | `0.3340` | `1.040 (1.069)` | `23.84` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00394 ± 0.00126` | `0.3739` | `0.6919` | `0.878 (0.717)` | `35.57 (4.00, 8.69)` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6140` | `0.3166` | `1.000 (0.998)` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4247` | `0.2396` | `0.999 (0.996)` | `—` |

## What Worked (Verified)
1. **Path B Core (`SH2-CV` Raw pre-denoiser neural engine):** `NBSRF6_SH2_RawCV` (`0.01864`, `SSIM 0.3330`) beat `SH0_RawCV` (`0.02125`, `SSIM 0.3255`, `-12.3%`) and `NBSRF5_RawCV` (`0.02275`, `-18.1%`). On the 10-family `task-9190` diagnostic (`128-spp` ref), **`SH2` beat `SH0` on `10/10` families** in raw `tm_mse` (`-1.3%` to `-23.7%`, incl. `TexturedVilla -23.7%`, `CathedralVault -20.4%`, `BotanicalAtrium -20.3%`).
2. **HWRT Harvest + Replay:** `NBSRF6_SH2_EC` (`0.00364`, `32.01 ms`, `tr=4.87 ms`) beat `NoReplay` (`0.00382`, `33.18 ms`, `tr=5.56 ms`).
3. **Energy Recovery:** `e_ratio` rose from `0.886` (`m10`) / `0.928` (`m17`) to `0.961` (`CrytekSponza`: `0.718 -> 0.770`).

## What Failed (`REFUTED` Falsifiers)
1. **Full-Pipeline vs `m17`:** `NBSRF6_SH2_EC` (`0.00364`, `SSIM 0.6856`) beat `m10` (`0.00371`) and `m11` (`0.00394`), **but trailed `ZeroData_ReBLUR_Fixed` (`m17`: `0.00339`, `SSIM 0.6982`, `29.32 ms`)**.
2. **Speed:** `32.01 ms > 28.0 ms` (`SH2` added `+2.40 ms` over `SH0` due to unconditional 27×48 scalar FP32 dot products in `eval_primary`).
3. **Root cause of `hdr_mse = 116.0` & muddy reflections:** `task-9190` traced `m17` and `m18` `RawCV` HDR spikes (`CyberHallPBR mx=3791, hdr=44.1`; `CathedralVault mx=3042, hdr=8.53`; `BotanicalAtrium mx=1540, hdr=3.87`) vs `m10` (`mx=95, hdr=4.36`) to **luma-only `l_cap = 80.0` letting pure blue/magenta neon (`luma_w = 0.0722`) reach `1,108+` HDR**, compounded by `EC ReBLUR` loosening `s_firefly`/`cap_l` on specular lobes (smearing metallic ceilings/floors in `CyberHallPBR` and `NordicFoundry`). Also diffuse `l_cap` was raised `24.0 -> 32.0`, causing slight over-brightness on `InstancedColonnade1M` (`e=1.04`) and `CathedralVault` (`e=1.02`).
