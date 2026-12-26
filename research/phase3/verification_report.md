# Phase 3 Stage 3.1 Independent Verification Report (`Statistician`)

**Verifier:** Statistician (author never verifies own work)  
**Verification Date (UTC):** `2026-12-25` (`measured`)  
**Targets Audited:** [run_phase3_models.py](file:///c:/Users/lgtm/Documents/trade/research/phase3/run_phase3_models.py), [phase3_stage1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_results.json), [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md), [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet), and [phase3_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.md)  
**Verification Script:** [verify_phase3.py](file:///c:/Users/lgtm/Documents/trade/research/phase3/verify_phase3.py)  
**Exact Rerun Command:** `$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase3/verify_phase3.py`  
**Overall Result:** **`PASS=32 | FAIL=0 | WARN=0` (`34.9s`, `measured`)** — **Gate 3A Negative Result Verified: `0/4` pass → HARD STOP Phase 3 (Stage 3.2 Transformer NOT trained; retain `E6_tsmom_volnorm_12`).**

> *Note on non-blocking prose/drift flags:* Three checks (`2g`, `3c`, `3h`) passed with `severity="WARN"` as documented discrepancies between prereg/report prose and exact runtime data (details in Sec 4). Zero bugs explain `M1–M4`'s failure.

---

## 1. Check Matrix Summary (`measured`)

| Group | Checks | Result | Key Verified Measurements |
| --- | :---: | :---: | --- |
| **1. Prereg Lock** | `1a–1c` | **`3/3` PASS** | SHA-256 `421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C` exact match across `.md`, `.sha256`, and JSON. |
| **2. `trials.parquet` Ledger** | `2a–2g` | **`7/7` PASS** | **`2,511`** data rows (`2,512` lines incl. header): `2,106` Phase 2 (`567+567+324+324+162+162`) + **`405`** Phase 3 Stage 3.1 (`45 × 9`). Exact **`K_nominal = 162`** unique sanitized Selection configs (`63+36+18+45`). `0` duplicates, `0` dropped/hidden runs (`max|diff| = 0.00e+00`), `0` Stage 3.2 / Transformer / Final rows, `0` `PASS_GATE_3A`. |
| **3. Accounting, Gate 3A & Diagnostics** | `3a–3h` | **`8/8` PASS** | `60` sims (`45` primary + `15` info legacy `alt5_pit`), `0` ruin. Max `conservation_err_usdt = 8.822e-11` (`<= 1e-9`); `max_eq_diff = 9.095e-13`; `max_4dp_comp_diff = 1.59e-4`. Fixed-cost monotonicity exact (`0` fails, `max_lin_err = 5.03e-5`). `taker_2x < taker_1x` for all `5` models (`max|bps_ratio - 2.0| = 0.00149`). Gate 3A `C1/C2/C3` booleans exact (`0` mismatches, `0/4` pass). Ridge `alpha` counts match (`M1 h=24: 54 inf + 8×1e6`, `n_ic_bars = 8×168 = 1,344`). |
| **4. Code, OI, Seal & Stage 3.2 Audit** | `4a–4d` | **`4/4` PASS** | `0` forbidden imports (`torch/tf/jax/ccxt/binance/requests/urllib/httpx/websockets`). `0` OI feature references in AST. `assert_unsealed(`, `max_ts < SEALED_CUTOFF_MS`, in-fold scaling (`mu_f/sd_f` inside CV loop), `t_max = t_refit - (h + 2)`, and Purge Gap 1 exclusion (`sub_m[p1_lo:p1_hi, :] = False`) all verified. `0` Stage 3.2 / Transformer / checkpoint files and `0` plots in `research/phase3/`. |
| **5. Raw-Data Spot-Checks & Indep. DSR** | `5a–5j` | **`10/10` PASS** | Raw parquet `max(open_time_ms)` = `2023-12-17T23:00:00+00:00` (`< 2023-12-18 00:00Z`), `corrupt_pbar = 0`. `62` weekly refits (`init t_max(h=24) = 2022-10-09T22:00:00+00:00`, Gap 1 `2022-10-11` excluded). `compute_features_14_fast` vs `features.py` (`4` coins × `3` windows): exact NaN mask, `max|diff| = 4.929e-14`. Perturbation canary (`1.37×` future corruption): `0.00e+00` past diff. Clean-start fold-0 Ridge `M1/M2`: exact `alpha[0]` (`inf` / `1e6`), `max|diff| = 0.00e+00`. Clean-start fold-0 LightGBM `M3/M4`: `tr_pb diff = 0.00e+00`, non-crossing (`OOS dPB`: `M3 +0.001541`, `M4 -0.000240`). Full 62-week `M0_unconditional` replay: `PB = 0.221931`, **`PnL diff = $0.00e+00`**, **`SR diff = 0.00e+00`**, `med|mu_hat_24| = 0.00106`, `med|f_24| = 0.00030` (consistent decimal fractions, zero unit bug). Independent `DSR` matches JSON (`max|diff| = 4.73e-05`); `var_sr_hourly` matches `trials.parquet` (`rel_diff = 3.50e-03`). Report matches JSON (`9/9`). |

---

## 2. Independent Cumulative DSR Table (`Selection`, `acct_10k_top30`, `taker_1x`, `measured`)

Independent Bailey & López de Prado (2014) formula (`scipy.stats`, zero author helper imports).  
Cumulative `K_nominal = 162` (`117` Phase 2 + `45` Phase 3 Stage 3.1), `var_sr_hourly = 9.705308e-05` (`trials.parquet` rounded-SR cross-check: `9.739302e-05`), **`SR_0(K=162) = 2.4858` ann**.  
Empirical eigenvalue participation ratios: **`K_eff_10k = 5.1225`** (`round → 5`, `17` non-flat) | **`K_eff_all = 8.4415`** (`round → 8`, `153` non-flat).  
*(Phase 2-only baseline for reference: `var_sr_hourly = 8.597972e-05`, `K_eff_10k = 3.8272`, `K_eff_all = 6.0520`.)*

| Strategy / Model | Net SR (`1x`) | `DSR (K=162)` Indep | `DSR (K=162)` JSON | `DSR (K_eff=5)` | `DSR (K_eff=8)` | Prior Anchor DSR |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`E6_tsmom_volnorm_12`** *(replay `1x`, `LogG=+0.152395`)* | `+1.1591` | **`0.0730`** *(csv var: `0.0724`)* | — | **`0.5260`** *(cont `5.12`: `0.5201`)* | **`0.4192`** *(cont `8.44`: `0.4080`)* | `0.1068` (`K=99`), `0.1172` (`K=117` P2 `V`) |
| *`E6_tsmom_volnorm_12` (frozen R2 JSON stats `1x`)* | `+1.1586` | **`0.0730`** | — | — | — | `0.1068` (`K=99`), `0.1173` (`K=117`) |
| *`E6_tsmom_volnorm_12` (replay `taker_2x`)* | `+0.4677` | **`0.0139`** | — | — | — | `0.0232` (`K=99`) |
| `M0_unconditional` *(null benchmark)* | `-0.8806` | **`0.0001`** *(live replay: `0.0001`)* | `0.0001` | `0.0165` | `0.0083` | — |
| `M1_ridge_14` | `-1.0373` | **`0.0001`** | `0.0001` | `0.0108` | `0.0052` | — |
| `M2_ridge_18` | `-0.7213` | **`0.0003`** | `0.0003` | `0.0243` | `0.0126` | — |
| `M3_lgbm_14` | `-1.3630` | **`0.0000`** | `0.0000` | `0.0038` | `0.0016` | — |
| `M4_lgbm_18` | `-0.4006` | **`0.0009`** | `0.0009` | `0.0515` | `0.0289` | — |

---

## 3. Gate 3A Decision Verification (`acct_10k_top30`, `taker_1x`, `measured`)

Locked thresholds ([phase3_preregistration.md Sec 5.2](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.md)): `E0 LogG = 0.0`, `E5 LogG = +0.016634`, `E6 LogG = +0.152258`, `E6 NSR = +1.1586`.

| Model | `ΔPB (M0−M)` / `L95_1s` | `Mean IC(h24)` / `L95_1s` | C1 | LogG `1x` / `2x` | C2 | NSR `1x` | C3 | `P(ΔLogG>0)` vs E6 | Gate 3A |
| --- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: |
| **`M1_ridge_14`** | `+0.000005` / `-0.000021` | `+0.00481` / `-0.03020` | **FAIL** | `-0.150843` / `-0.184212` | **FAIL** | `-1.0373` | **FAIL** | `0.050` | **FAIL** |
| **`M2_ridge_18`** | `-0.000029` / `-0.000257` | `-0.02191` / `-0.04020` | **FAIL** | `-0.108133` / `-0.192243` | **FAIL** | `-0.7213` | **FAIL** | `0.029` | **FAIL** |
| **`M3_lgbm_14`** | `-0.000679` / `-0.001181` | `-0.00884` / `-0.02116` | **FAIL** | `-0.191872` / `-0.319369` | **FAIL** | `-1.3630` | **FAIL** | `0.047` | **FAIL** |
| **`M4_lgbm_18`** | `-0.000614` / `-0.001267` | `-0.00157` / `-0.01644` | **FAIL** | `-0.064298` / `-0.214063` | **FAIL** | `-0.4006` | **FAIL** | `0.091` | **FAIL** |

- **Why failure is genuine (not a bug):** Clean-start parity against `features.py`, causality canary, single-fold Ridge/LightGBM checks, decimal-fraction unit check (`mu_hat_24` vs `f_24`), and exact full-window `M0` replay all agree to `0.00e+00` (`4.9e-14` for pandas-vs-loop rolling windows). Ridge chooses `alpha = inf` in `54/62` (`M1 h=24`) and `62/62` (`M1 h=4`) refits — directly indicating zero linear predictability above noise. Shallow LightGBM overfits slightly (`OOS - Train` pinball gap `+0.001921` / `+0.002752`) and loses money post-cost.

---

## 4. Non-Blocking Discrepancies / Documentation Notes (`measured`)

1. **`trials.parquet` naming & column schema (`2g`):** Appended rows use `phase = phase3_stage1` (prereg prose wrote `phase3_stage31`) and `net_pnl_usdt` as the 4th of 9 metrics (matching existing Phase 2 schema; `be_sr_log` stored in `notes`, JSON, and report). Transparently disclosed in `phase3_stage1_report.md`.
2. **Between-rebalance MTM gross drift (`3c`):** `6/60` sims exhibit `max_gross_exposure > 1.0 + 1e-12` purely from MTM drift between daily rebalances: `M4_lgbm_18/acct_10k_top30/taker_2x = 1.0277`, `taker_1x = 1.0270`, `maker_70 = 1.0264`; `M3_lgbm_14/acct_10k_top30/taker_2x = 1.0250`, `taker_1x = 1.0248`, `maker_70 = 1.0231`. Trade-time leverage cap in `round_portfolio_no_leverage` is strictly asserted `<= 1.0 + 1e-12`. `phase3_stage1_report.md` line 166 prose wrote `<= 1.027668 (<= 1.0 + 1e-12)`, conflating MTM drift with the trade-time cap.
3. **Minor prose typos (`3h`, `5a`):** Prereg prose labeled `[q_10, q_90]` as "`90%`" (actually nominal **`80%`**; measured `M0–M4` coverage **`80.5%–81.0%`**, well-calibrated; `[q_02, q_98]` nominal `96%`, measured **`95.6%–95.7%`**). Unsealed parquet contains **`136`** symbols (`102` live-spec + `34` delisted-proxy), vs `137` (`103` + `34`) in prereg prose. `M1 h=4` prints `+nan (+nan)` in the diagnostic table because all `62/62` refits selected `alpha = inf` (constant predictions, `0` IC bars).

---

## 5. Governance & Final-Slice Statement

- **Final 50% + Purge Gap 2 (`>= 2023-12-18 00:00:00 UTC`) remain strictly sealed.** Zero reads, zero stats, zero plots, zero debugging.
- **Stage 3.2 (Transformer) is NOT authorized and NOT executed.** Phase 3 Stage 3.1 stops cleanly at Gate 3A ("no"), retaining the simpler validated Phase 2 anchor (`E6_tsmom_volnorm_12`, `DSR(K=162) = 0.0730`, **still not significant at `0.95` on Selection alone**).
