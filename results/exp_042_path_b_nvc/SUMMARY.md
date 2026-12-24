# Experiment Summary: `exp_042_path_b_nvc`

**Date (UTC):** `2026-12-24`
**Parent Commit:** `ec46921` (`exp_041b`)
**Command:** `python -u scripts/run_exp042.py` (`elapsed = 3002.7s`, `non_finite_count = 0`, `p_uni = 0.6581` frozen from `VAL_SEEDS_EXP25[:4]`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_042_path_b_nvc/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_042_path_b_nvc/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_042_path_b_nvc/paired_analysis.json) · local-only renders `renders/{CrytekSponza,CyberHallPBR}_nvc_2k.png`
**GPU Environment:** RTX 3060, `1280×720`, true-mirror GGX (`fast_opts & 1024`, `alpha_min = 0.001f`), start `util=0.0%, vram=1788.0 MB, temp=55.0 °C, sm=1777.0 MHz`, end `util=92.0%, vram=6035.0 MB, temp=74.0 °C, sm=1912.0 MHz`.

---

## 1. Claim & Key Findings

**Path B (`NVC`, online L2-resident multi-res hash + `16→16→1` ReLU MLP trained via BCE + AdamW on traced HWRT shadow rays) genuinely replaced `37.7%` of ReSTIR spatial shadow rays (`rs_k = 0.623`) and `22.3%` of MB3 bounce-NEE shadow rays (`sh_k = 0.777`; `PathB_NVC_RS` replaced `58.9%` of `rs_vk` rays), ran with `non_finite_count = 0`, passed dynamic stability (`Dyn24f +0.44%`), and decisively beat ray-budget-matched `Null_NVC_UniformSkip` (`p_uni = 0.6581`) on all 4 quality metrics (`F2 PASS`). However, it decisively FAILED F1 (speed vs `PathA_u18_CompactRS`: `+1.192 ms`, `0/40`) and F3 (`Null_NVC_HashOnly` matched quality while running `-0.811 ms` faster, `40/40`), because RTX 3060 RT Cores trace short binary shadow rays faster than CUDA-core FP32 trilinear hash+MLP queries can skip them (even dropping `34.2%` of shadow rays for free in `UniformSkip` saved only `-0.110 ms`).**

Claim ledger entries: **`C122` (`OBSERVED`)**, **`C123` (`REFUTED`)**.

---

## 2. Headline Results (`TEST_SEEDS_EXP25`, `n = 40`, `48f`, `512-spp` / `10×2048-spp`)

| Arm | `gpu_only_ms` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `rs_k` | `sh_k` | `2k ssim` | `Dyn24f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PathA_u18_Base`** | **`22.33`** | **`0.00238`** | **`0.1670`** | `0.7192` | `0.02732` | `0.9670` | `0.00019` | `1.000` | `1.000` | `0.8073` | — |
| `PathA_u18_CompactRS` | `22.55` | `0.00238` | `0.1670` | **`0.7193`** | **`0.02731`** | `0.9671` | `0.00019` | `1.000` | `1.000` | `0.8073` | `0.000650` |
| `PathB_NVC_RS` | `23.18` | `0.00238` | `0.1670` | `0.7192` | `0.02732` | `0.9673` | `0.00019` | **`0.411`** | `1.000` | `0.8073` | `0.000650` |
| `PathB_NVC_Both` | `23.75` | `0.00238` | `0.1670` | `0.7189` | `0.02732` | `0.9670` | `0.00019` | `0.623` | **`0.777`** | `0.8069` | `0.000653` |
| `PathB_NVC_T9` | **`19.40`** | `0.00244` | `0.1675` | `0.7135` | `0.02745` | `0.9617` | `0.00019` | `0.573` | `0.790` | `0.8003` | `0.000649` |
| `Null_NVC_UniformSkip` | `22.44` | `0.00243` | `0.1673` | `0.7134` | `0.02734` | `0.9437` | `0.00019` | `0.658` | `0.658` | `0.8006` | `0.000640` |
| `Null_NVC_Untrained` | `23.35` | `0.00238` | `0.1670` | `0.7192` | `0.02732` | `0.9671` | `0.00019` | `1.000` | `1.000` | **`0.8074`** | — |
| `Null_NVC_HashOnly` | `22.93` | `0.00238` | `0.1670` | `0.7190` | `0.02732` | `0.9672` | `0.00019` | `0.671` | `0.769` | `0.8070` | `0.000653` |
| `ReBLUR_Fixed_MIS` | `26.83` | `0.00271` | `0.3365` | `0.7007` | `0.02746` | `0.9205` | **`0.00016`** | `1.000` | `1.000` | `0.7881` | `0.000758` |
| `Null_BlindZero_u18` | `16.53` | `0.00363` | `0.1743` | `0.6732` | `0.02756` | `0.9358` | `0.00000` | `1.000` | `1.000` | `0.7527` | — |

### External `exp_039b` Suite (`n = 20`, `2048-spp`)

| Arm | `gpu_only_ms` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `rs_k` | `sh_k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`PathA_u18_Base`** | **`20.82`** | `0.00120` | `0.0632` | `0.8941` | `0.01237` | `0.9639` | `1.000` | `1.000` |
| `PathA_u18_CompactRS` | `20.93` | `0.00120` | `0.0632` | `0.8941` | `0.01237` | `0.9640` | `1.000` | `1.000` |
| `PathB_NVC_RS` | `21.29` | `0.00120` | `0.0632` | `0.8941` | `0.01237` | `0.9643` | `0.549` | `1.000` |
| `PathB_NVC_Both` | `22.02` | `0.00121` | `0.0632` | `0.8938` | `0.01238` | `0.9642` | `0.735` | `0.735` |
| `PathB_NVC_T9` | **`17.18`** | `0.00123` | `0.0634` | `0.8910` | `0.01244` | `0.9616` | `0.702` | `0.737` |
| `Null_NVC_UniformSkip` | `20.87` | `0.00141` | `0.0625` | `0.8802` | `0.01243` | `0.9238` | `0.744` | `0.658` |
| `Null_NVC_Untrained` | `21.73` | `0.00120` | `0.0632` | `0.8942` | `0.01237` | `0.9643` | `1.000` | `1.000` |
| `Null_NVC_HashOnly` | `21.27` | `0.00121` | `0.0632` | `0.8939` | `0.01238` | `0.9642` | `0.741` | `0.763` |
| `ReBLUR_Fixed_MIS` | `24.28` | **`0.00119`** | `0.0937` | `0.8883` | `0.01252` | `0.9210` | `1.000` | `1.000` |
| `Null_BlindZero_u18` | `14.06` | `0.00153` | `0.0641` | `0.8829` | `0.01247` | `0.9481` | `1.000` | `1.000` |

---

## 3. What Failed & Falsifier Verdicts (Paired 10-Family Bootstrap)

| Falsifier | Verdict | Exact Evidence |
|---|---|---|
| **F1 (`PathB_NVC_Both` vs `PathA_u18_CompactRS`)** | **REFUTED (speed & tiny quality loss)** | Internal: `gpu_only_ms +1.192 ms CI[+0.959, +1.411] (0/40, 0/10)`, `tm_mse +0.000003 (9/40)`, `tm_ssim -0.000311 (2/40)`, `grad_l1 +0.000008 (2/40)`. External: `+1.087 ms (0/20, 0/4)`. Note: `CompactRS_vs_Base` itself added `+0.225 ms (10/40)` from host count readback. |
| **F2 (`PathB_NVC_Both` vs `Null_NVC_UniformSkip`)** | **PASS (quality)** | Internal: `tm_mse -0.000046 CI[-0.000107, -0.000006] (33/40, 8/10)`, `hdr_mse -0.000321 (37/40, 9/10)`, `tm_ssim +0.005534 CI[+0.000525, +0.012326] (30/40, 7/10)`, `grad_l1 -0.000016 (33/40, 9/10)`. External: `tm_mse -0.000201 (19/20, 4/4)`, `tm_ssim +0.013653 (17/20, 4/4)`, `grad_l1 -0.000058 (18/20, 4/4)`. |
| **F3 (`PathB_NVC_Both` vs `Untrained` & `HashOnly`)** | **REFUTED** | vs `Untrained`: `tm_mse +0.000002 (10/40)`, `tm_ssim -0.000282 (2/40)`, `+0.397 ms (4/40)` (`Untrained` keeps `p ≈ 1.0`). vs `HashOnly`: tied quality (`tm_ssim -0.000057 CI[-0.000217, +0.000115]`, `grad_l1 ~0.000000`), **`+0.811 ms` slower (`0/40, 0/10`)**. |
| **F4 (`Dyn24f`)** | **PASS** | `0.000653` vs `0.000650` (`+0.44% << +10%`); beat `ReBLUR_Fixed_MIS` (`0.000758`). |
| **F5 (vs `ReBLUR_Fixed_MIS` & `BlindZero`)** | **Speed/HDR/SSIM PASS** | `NVC_T9` beat `ReBLUR` by `-7.427 ms (40/40)` int / `-7.098 ms (20/20)` ext, `hdr_mse 40/40` int / `18/20` ext, `tm_ssim 25/40` int / `15/20` ext. `NVC_Both` beat `BlindZero` `40/40` on `tm_mse`/`tm_ssim`/`grad_l1` internal. |

---

## 4. Limitations & Architectural Takeaway

- **Root cause:** On RTX 3060 Hardware RT Cores, tracing ~2–3M short binary shadow rays costs `< 0.9 ms` total, leaving no headroom for inline CUDA-core FP32 trilinear hash+MLP queries (`~1.2 ms`) to pay for themselves in wall-clock time. Where `NVC` *could* pay off is **software RT / non-RT GPUs** or **multi-bounce glossy radiance queries** (`ev_fin = 5.50 ms` inside `N-BSRF`), not short HWRT shadow rays.
- **Both paths remain selectable** in the engine API and Live Interactive Viewer (`Path A` default recommended for speed + quality; `Path B NVC` selectable for side-by-side comparison and shadow-ray replacement inspection, honestly labeled with `C123 REFUTED` for speed on RTX 3060).
- Note: `rs_k` on `LatticePavilion` stayed `1.00` because `has_godrays` skips compaction on sunlit fog scenes while keeping `rs` early-out active.
