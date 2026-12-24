# Experiment Summary: `exp_041b_true_mirror_ggx`

**Date (UTC):** `2026-12-24`
**Parent Commit:** `7569fca` (`exp_041`)
**Command:** `python -u scripts/run_exp041b.py` (`elapsed = 1285.8s`, `non_finite_count = 0`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_041b_true_mirror_ggx/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_041b_true_mirror_ggx/results.json) · local-only renders `renders/{FireMirrorsRoom_v0,FireMirrorsRoom_v2,CyberHallPBR,CathedralVault}_trueggx.png`
**GPU Environment:** RTX 3060, `1280×720`, start `util=0.0%, vram=1803.0 MB, temp=62.0 °C, sm=1777.0 MHz`, end `util=36.0%, vram=5966.0 MB, temp=76.0 °C, sm=1897.0 MHz`.

---

## 1. Claim & Key Findings

**Lowering the 8 legacy GGX `alpha >= 0.012f` clamps in [tlas_trace.cu](file:///d:/Neural_fluids/rust/crates/nlo_cuda/kernels/tlas_trace.cu) to `alpha >= 0.001f` (with cancellation-safe `ggx_d_f` and `cos2` sampling, behind `fast_opts & 1024`) improved quality across `n = 20` `2048-spp` shots at zero speed penalty (`Base_TrueGGX_u18` vs `Base_OldGGX_u18`: `18/20 tm_mse`, `18/20 hdr_mse`, `18/20 tm_ssim [+0.0052]`, `20/20 grad_l1`, `+0.014 ms`), and visually eliminated mirror frost/confetti without PSR. Conversely, 2-bounce Mirror PSR (`PSR_TrueGGX_u18`, F1) was decisively REFUTED against the true-mirror `2048-spp` reference (`0/5` on `FireMirrorsRoom`, `5/20 tm_mse`, `3/20 tm_ssim`, `2/20 grad_l1`, `+0.564 ms`).**

Claim ledger entries: **`C120` (`OBSERVED`)**, **`C121` (`REFUTED`)**.

---

## 2. Headline Results (`n = 20` Distinct Seeds, `48f`, `2048-spp` True-Mirror Ref)

| Arm | `gpu_only_ms` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Base_TrueGGX_u18`** | **`21.95`** | **`0.00144`** | `0.1218` | **`0.8583`** | **`0.01437`** | `0.9623` | `0.00044` |
| `Base_OldGGX_u18` | `21.93` | `0.00155` | `0.1258` | `0.8531` | `0.01449` | `0.9639` | `0.00043` |
| `PSR_TrueGGX_u18` | `22.51` | `0.00160` | `0.1196` | `0.8526` | `0.01448` | `0.9953` | `0.00047` |
| `PSR_TrueGGX_u19` | `23.36` | `0.00158` | **`0.1188`** | `0.8548` | `0.01457` | `0.9948` | `0.00049` |
| `ReBLUR_TrueGGX_m17` | `26.24` | `0.00159` | `0.2201` | `0.8458` | `0.01448` | `0.9096` | `0.00038` |
| `Null_BlindZero_PSR_TrueGGX` | `16.15` | `0.00230` | `0.1228` | `0.8210` | `0.01467` | `0.9680` | `0.00000` |

### `FireMirrorsRoom` Subset (`v0..v4`, `n = 5`, `2048-spp`)

| Arm | `gpu_only_ms` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` |
|---|---:|---:|---:|---:|---:|---:|
| **`Base_TrueGGX_u18`** | **`22.44`** | `0.00070` | **`0.1092`** | **`0.9305`** | `0.00568` | `0.9008` |
| `Base_OldGGX_u18` | `22.64` | `0.00077` | `0.1111` | `0.9252` | `0.00582` | `0.9066` |
| `PSR_TrueGGX_u18` | `23.30` | `0.00114` | `0.1193` | `0.9107` | `0.00594` | `1.0300` |
| `ReBLUR_TrueGGX_m17` | `28.19` | **`0.00058`** | `0.1515` | `0.9237` | **`0.00563`** | `0.8197` |

### `OldRef (alpha >= 0.012)` vs `TrueRef (alpha >= 0.001)` Parity (`2048-spp`)

- `FireMirrorsRoom_v0`: `true/old = 0.9985`, `ssim = 0.9688`, `tm_mse = 0.000159`
- `FireMirrorsRoom_v1`: `true/old = 0.9838`, `ssim = 0.9765`, `tm_mse = 0.000074`
- `FireMirrorsRoom_v2`: `true/old = 0.9912`, `ssim = 0.9704`, `tm_mse = 0.000059`
- `FireMirrorsRoom_v3`: `true/old = 0.9980`, `ssim = 0.9645`, `tm_mse = 0.000133`
- `FireMirrorsRoom_v4`: `true/old = 0.9951`, `ssim = 0.9632`, `tm_mse = 0.000163`
- `CyberHallPBR`: `true/old = 0.9993`, `ssim = 0.9642`, `tm_mse = 0.001270`

---

## 3. Paired Deltas (`n = 20`)

- **`Base_TrueGGX_u18` vs `Base_OldGGX_u18`:** `tm_mse -0.000103 CI95[-0.000193, -0.000014] (18/20)`, `hdr_mse -0.004063 (18/20)`, `tm_ssim +0.005218 CI95[+0.002386, +0.008050] (18/20)`, `grad_l1 -0.000117 CI95[-0.000179, -0.000056] (20/20)`, `gpu_only_ms +0.014 ms CI95[-0.125, +0.152] (8/20)`.
- **`Base_TrueGGX_u18` vs `ReBLUR_TrueGGX_m17`:** `gpu_only_ms -4.299 ms CI95[-5.032, -3.566] (20/20)`, `hdr_mse -0.098337 (20/20)`, `tm_ssim +0.012554 CI95[+0.002992, +0.022115] (18/20)`, `grad_l1 -0.000108 CI95[-0.000213, -0.000004] (11/20)`, `tm_mse -0.000147 CI95[-0.000362, +0.000068] (15/20)`.
- **`PSR_TrueGGX_u18` vs `Base_TrueGGX_u18`:** `tm_mse +0.000153 CI95[+0.000057, +0.000249] (5/20)`, `hdr_mse -0.002231 (6/20)`, `tm_ssim -0.005735 CI95[-0.010098, -0.001371] (3/20)`, `grad_l1 +0.000108 CI95[+0.000051, +0.000166] (2/20)`, `gpu_only_ms +0.564 ms CI95[+0.402, +0.727] (1/20)`.
- **`PSR_TrueGGX_u18` vs `BlindZero`:** `tm_mse -0.000707 (19/20)`, `tm_ssim +0.031557 (19/20)`, `grad_l1 -0.000185 (19/20)`, `hdr_mse -0.003204 (10/20)`.

---

## 4. What Failed & Falsifier Verdicts

| Falsifier | Verdict | Exact Evidence |
|---|---|---|
| **F1 (`PSR_TrueGGX_u18` vs `Base_TrueGGX_u18`)** | **REFUTED** | Lost `tm_mse` (`5/20`), `tm_ssim` (`3/20`), `grad_l1` (`2/20`), speed (`+0.564 ms`, `1/20`), and `0/5` across all metrics on `FireMirrorsRoom`. Root causes diagnosed on smoke PNGs: (1) `tlas_psr_shade_kernel` replaces `g_pos_t` with the reflected room hit while downstream `ReSTIR` computes `wo = norm3(cam.pos - h.pos)` (wrong view angle -> `349.29` HDR streak on `v0` mirror bottom edge even in `gi_mode=0`), (2) `brass` (`Pr=0.18`) texture roughness falls under `0.05` on `v2`, triggering PSR on brushed metal. **PSR remains OFF by default** (`fast_opts & 256`). |
| **F2 (GGX `alpha_min=0.001` numerical safety)** | **PASS** | `non_finite_count = 0`; all `true/old` mean ratios in `[0.9838, 0.9993]` (within `[0.85, 1.15]`). |
| **F3 (`PSR_TrueGGX_u18` vs `ReBLUR_TrueGGX_m17` & `BlindZero`)** | **Partial (speed/hdr PASS; `tm_mse`/`ssim` tied/crossed 0)** | Beat `m17` on speed (`-3.734 ms, 20/20`) and `hdr_mse` (`18/20`), crossed `0` on `tm_mse`/`tm_ssim`; beat `BlindZero` `19/20` on `tm_mse`/`tm_ssim`/`grad_l1`. Meanwhile `Base_TrueGGX_u18` (no PSR) beat `m17` on speed (`20/20`), `hdr_mse` (`20/20`), `tm_ssim` (`18/20`), and `grad_l1` (`11/20`). |

---

## 5. Limitations

- `n = 20` shots (`10` internal families + `10` external shots across `4` families, `1` seed each) is mixed-suite single-seed per family, so claims are recorded at **`OBSERVED`** (not `REPRODUCED`/`CONTROLLED` across `>= 20` independent seeds per suite).
- `git_dirty = True` in `_meta` because `tlas_trace.cu`/`cuda_aaa_gi.rs`/`hybrid_gi.rs`/`nlo_py/src/lib.rs` carried the uncommitted `exp_041b` toggle during the run.
- `ReBLUR_TrueGGX_m17` beat `Base_TrueGGX_u18` on `FireMirrorsRoom (n=5)` `tm_mse` (`0.00058` vs `0.00070`) and `grad_l1` (`0.00563` vs `0.00568`), while `Base_TrueGGX_u18` beat `m17` on `tm_ssim` (`0.9305` vs `0.9237`), `hdr_mse` (`0.1092` vs `0.1515`), `e_ratio` (`0.9008` vs `0.8197`), and speed (`-5.75 ms`).
