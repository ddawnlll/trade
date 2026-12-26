# Phase 3 Independent Red Team Review — Stage 3.1 (`M0`–`M4`) & Gate 3A

**Reviewer:** Independent Red Teamer (strict isolation — zero reads of `research/round1/*`, `docs/DECISIONS.md`, or sealed Final slice `>= 2023-12-18 00:00Z`)  
**Review Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Artifacts:** [phase3_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.md), [phase3_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.sha256), [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md), [run_phase3_models.py](file:///c:/Users/lgtm/Documents/trade/research/phase3/run_phase3_models.py), [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md), [phase3_stage1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_results.json), [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Number-Labeling Convention:** `measured` = directly computed/verified in this review; `sourced (ref)` = quoted from linked source/doc; `assumed` = assumption/stress level.

---

## Executive Verdict

- **Phase 3 Close Verdict:** **`PASS — STOP before Transformer`** (`Gate 3A: FAIL` stands; **do NOT train Stage 3.2 Transformer**).
- **Objection Counts:** **`0 BLOCKING`** / **`5 NON-BLOCKING`** (`RT-P3-01` .. `RT-P3-05`).
- **Core Answer — Was `M0–M4` failure genuine (not a code bug)?** **YES.** Zero implementation bugs sabotaged `M1–M4`. However, our forensics uncovered **two genuine preregistration/design weaknesses** (`RT-P3-01` bear-market intercept poisoning + `RT-P3-02` cross-sectional IC Simpson's Paradox) that exaggerated losses and misaligned Criterion 1 — **yet even after surgically removing those effects in counterfactual ablations, NO ML model beats `E6_tsmom_volnorm_12` or clears `taker_2x`!**
- **Governance Caveat:** Retaining `E6_tsmom_volnorm_12` over `M0–M4` does **NOT** validate `E6` for live deployment (`E6 DSR(K=117) = 0.1172` per `RT-P2-04`, `measured` [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md); increasing `K_nominal` from `117 → 162` strictly lowers `E6`'s DSR further).

---

## 1. Mandatory Verification Checks (All Clean)

| Check | Result (`measured`) | Evidence |
| --- | --- | --- |
| **Prereg SHA-256 Lock** | **EXACT MATCH** | `421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C` matches `phase3_preregistration.sha256`. |
| **Sealed-Slice Integrity (`< 2023-12-18 00:00Z`)** | **CLEAN (`0` sealed reads)** | `warmup_2020_12.parquet`: `max_ms = 1609455600000`; `hourly_panel.parquet`: `max_ms = 1702854000000` (`2023-12-17T23:00:00Z`) `< 1702857600000`. Runtime `assert_unsealed(...)` enforced. |
| **Walk-Forward Causality & Purge Gaps** | **CLEAN** | `62` refits (`2022-10-11` → `2023-12-11`), every refit enforces `t <= t_refit - (h + 2)` (`t_max + h + 1 < t_refit`), Purge Gap 1 (`2022-10-11`) permanently excluded. |
| **Inherited `RT-P2-01` & `RT-P2-02` Fixes** | **CLEAN** | `2022-03-01` has `30/30` `top30` symbols incl. `SOL, XRP, LTC, LUNA, FTM` (`RT-P2-01` fixed). `can_hold_next_top30[t] == False` while tradable at `t`: `106` cases, **`0` excluding month-end `23:00Z`** (`RT-P2-02` fixed). |
| **Feature Parity (`features_14_fast` vs `features.py`)** | **EXACT** | In-slice `max|diff| = 1.00e-13`; full-panel warmup slice `[15200:16500]` `max|diff| = 1.163e-12`, `nan_xor = 0`. Zero OI features. |
| **Funding / Target / Sign / Scaling Checks** | **CLEAN** | `y_{t,h} = ln(P_bar_{t+h}/P_bar_t)/(sigma_1h*sqrt(h))` with `contract_epoch` mask. `mu_hat_24` and `F_24` both decimal (`sigma_1h` mean `91.94 bps/h`, `F_24` mean `-0.61 bps` / median `+3.00 bps`). `funding_drag = qty * mark * f_rate` subtracted cleanly (`+` = long pays). |
| **LightGBM Activity & Determinism** | **CLEAN** | `M4_lgbm_18` refit 0 (`h=24`): `200` trees, `leaves min/med/max = 4/7.0/7`, `253,327` unique train preds, `pred_tr std = 0.11252`, `pred_sel std = 0.10164`, **`max|pred(n_jobs=12) - pred(n_jobs=1)| = 0.000e+00`**. |
| **`M2_ridge_18` Full Walk-Forward Replay** | **BIT-FOR-BIT EXACT** | Independent replay matched **`62/62`** weekly `alpha` selections (`0` mismatches), `net = -$1,198.60`, `LogG = -0.108133`, `NSR = -0.7213`, `GSR = -0.1148`, `turn = 33.1×/yr`. |
| **`trials.parquet` Audit** | **EXACT (`2,511` rows)** | `2,511` data rows (`2,512` lines incl. header), `0` dup IDs, exact sanitized Selection `K_nominal = 162` (`63 + 36 + 18 + 45 = 162` configs, `1,458` rows). Sampled `10k 1x` CSV-vs-JSON `max|diff| = 0.00e+00`. Status counts: `81 BENCHMARK_UNCOND`, `36 FAIL_GATE_3A`, `288 FAIL_GATE_3A_ALT_TRACK`. |
| **Gate 3A Boolean Arithmetic** | **EXACT** | All `4` eligible models (`M1–M4`) independently verified `C1=False, C2=False, C3=False → FAIL`. |
| **Equity Conservation & Trade-Time Cap** | **CLEAN** | `max |conservation_err| = 8.82e-11` USDT across all `60` sims; `0` breaker trips; `max fill_fallback_pct = 1.8159%`. Trade-time gross strictly `<= 1.0 + 1e-12` (passive drift noted in `RT-P3-03`). |
| **`E6` Replay Anchor Parity** | **Verified (`+$1.93` delta)** | Replayed `E6_tsmom_volnorm_12` (`10k 1x`): `+$1,971.38` / `LogG = +0.152395` / `NSR = +1.1591` vs R2 JSON anchor `+$1,969.45` / `LogG = +0.152258` / `NSR = +1.1586` (`Δ = +$1.93`, `+0.000137` LogG, `+0.0005` NSR; see `RT-P3-03` item 4). |

---

## 2. Answering the Mystery: Why Did `M0_unconditional` Lose `-$1,421.11` with `+$638.28` Funding Income & `12.0×/yr` Turnover?

**No bug.** Direct decomposition (`measured`):
- **Pre-training `y_{24}` (`2021-01 → 2022-10`, includes 2022 bear market):** `mean = -0.031234`, `std = 1.080756`.
- **Selection `y_{24}` (`2022-10 → 2023-12`, recovery/bull market):** `mean = +0.004888`, `std = 1.131161`; equal-weight `top30` cumulative log return = **`+0.2995`** (`+34.92%` arithmetic!).
- **Expanding `M0` `mu0` across all `62` refits:** range **`[-0.03773, -0.01599]`** (`q0_pt ∈ [-0.03955, -0.01617]`).
- **Resulting Selection signal for `M0` (initial refit):** `mean(mu_hat_24) = -14.98 bps`, `mean(F_24) = -0.61 bps` (`median = +3.00 bps`, `p10 = -4.16 bps`, `p90 = +3.00 bps`), `mean(e_net) = -14.36 bps` → **`97.07%` SHORT** (`mean(tanh(z)) = -0.03195`, `std = 0.02787`).
- **Exact ablation (`M0` initial refit, `acct_10k_top30`, `taker_1x`, `measured`):**

| Variant | Net PnL ($) | Price PnL ($) | Funding Inc ($) | Turn/yr | Avg Gross | Net SR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0_init_full (mu - F)` | `-1,241.43` | `-1,584.01` | `+631.19` | `10.1` | `0.233` | `-0.750` |
| `M0_init_mu_only (F = 0)` | `-1,302.73` | `-1,239.37` | `-0.09` | `2.2` | `0.214` | `-0.807` |
| `M0_init_negF_only (mu = 0)` | `-450.41` | `-324.64` | `+1,701.99` | `61.8` | `0.396` | `-0.227` |

**Diagnosis:** `M0_unconditional` is **not** a flat/zero baseline — it is a **permanent short-beta trade** driven by the negative trailing 2022 bear-market intercept (`-$1,239` pure price loss with `F=0` and only `2.2×/yr` turnover). Subtracting `F_24` tilts that short bias toward positive-funding coins (`median +3.00 bps`), generating `+$638.28` funding income and raising turnover to `12.0×/yr` (`M0` walk-forward: `actual_px = -$1,724.35`, `fund_inc = +$638.28`, `tx = $335.04`, `net = -$1,421.11`).

---

## 3. Red Team Findings (`RT-P3-01` .. `RT-P3-05`, ALL `NON-BLOCKING`)

### `RT-P3-01` — `NON-BLOCKING`: Bear-Market Trailing Intercept Poisoned `M0–M4` into Short-Beta Bias (Does NOT Reverse `Gate 3A: FAIL`)
- **Evidence (`measured`):** Because `y_train` mean is **`-0.0377` to `-0.0160`** across all `62` refits while `M2_ridge_18` refit 0 `norm(beta) = 0.0215 < |intercept| = 0.0282` and `M4_lgbm_18` refit 0 predicts **`73.05%` negative** (`mean = -0.04616`), ALL models inherited a persistent short bias during the `+34.92%` Selection recovery.
- **Counterfactual Ablations (`acct_10k_top30`, `taker_1x`, `measured`):**

| Counterfactual | Net PnL ($) | Ann LogG | Gross SR | Net SR | Turn/yr | `taker_2x` Net ($) | Beats `E6` (`+$1,971 / +1.159`)? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M2_ridge_18` WF **as-is** | `-1,198.60` | `-0.108133` | `-0.1148` | `-0.7213` | `33.1` | `-2,030.65` | **NO** |
| `M2_ridge_18` WF **`int = 0`** | `+1,332.17` | `+0.105920` | `+1.6739` | `+0.7925` | `51.6` | **`-277.27`** | **NO** (fails `2x` & `E6`!) |
| `M2_refit0` **as-is (`int+F`)** | `+296.11` | — | `+0.742` | `+0.252` | `25.9` | — | **NO** |
| `M2_refit0` **`int=0, F on`** | `+2,049.06` | — | `+2.011` | `+1.147` | `50.4` | — | **NO** (`NSR 1.147 < 1.159`) |
| `M2_refit0` **`int=0, F=0`** | `+1,047.24` | — | `+1.429` | `+0.656` | `44.5` | — | **NO** |
| `M2_refit0` **`TSMOM_ONLY, F=0`** | **`+2,751.13`** | — | **`+2.083`** | **`+1.482`** | `34.9` | — | *(shows `14` base feats hurt!)* |
| `TSMOM4 * 0.05, F=0` *(rule only)* | **`+2,695.45`** | — | **`+2.071`** | **`+1.454`** | `35.8` | — | *(simple rule beats ML!)* |
| `M4_lgbm_18` refit 0 **as-is** | `-811.94` | — | `+0.529` | `-0.476` | `52.7` | — | **NO** |
| `M4_lgbm_18` refit 0 **`-mean(y_tr), F on`** | `-372.14` | — | `+0.962` | `-0.171` | `60.5` | — | **NO** (still negative!) |
| `M4_lgbm_18` refit 0 **`-mean(y_tr), F=0`** | `-521.95` | — | `+0.896` | `-0.273` | `62.2` | — | **NO** |

- **Takeaway:** Removing the intercept **does NOT rescue ML**: `M2_wf int=0` loses `-$277.27` at `taker_2x` and trails `E6` by `-$639.21` / `-0.0465` LogG / `-0.3666` NSR; the `14` base features actively dilute the `4` TSMOM features (`+$1,047` vs `+$2,751`), and `M4_lgbm_18` remains negative even with `-mean(y_tr)`. **Action for any future ML prereg:** decenter / cross-sectionally neutralize `y_train` or explicitly evaluate zero-intercept / demeaned signals rather than leaking trailing bear/bull drift through `intercept`.

### `RT-P3-02` — `NON-BLOCKING`: Gate 3A Criterion 1 Cross-Sectional `IC` Suffers Simpson's Paradox (Would Reject `E6` / `TSMOM4` Itself)
- **Evidence (`measured`, `h=24`):**

| Feature / Model | Pooled Corr (Pre) | Pooled Corr (Sel) | Cross-Sectional Spearman IC (Pre) | Cross-Sectional Spearman IC (Sel) |
| --- | ---: | ---: | ---: | ---: |
| `r_72h` | `+0.03341` | `+0.04400` | `-0.02247` | `-0.02536` |
| `r_168h` | `+0.03372` | `+0.03898` | `-0.00011` | `-0.01446` |
| `r_336h` | `+0.03270` | `+0.02983` | `-0.00242` | `-0.00625` |
| `r_720h` | `+0.04835` | `+0.01659` | `+0.00013` | `+0.00320` |
| `vol_ratio` | `+0.01844` | `+0.02811` | `-0.03731` | `-0.02256` |
| `funding_per_h` | `+0.03496` | `-0.00244` | `-0.02387` | `-0.00238` |
| `TSMOM4` (equal-wt) | — | — | `-0.00789` | **`-0.01321`** *(raw `-0.02498`)* |
| `M2_refit0` | — | **`+0.03887`** | — | **`-0.01127`** *(raw `-0.01793`)* |
| `M4_refit0` | — | **`+0.04188`** | — | **`+0.00721`** *(`00:00Z`: `+0.00296`)* |

- **Impact:** Crypto TSMOM profits from **time-series market timing** (positive pooled corr), while cross-sectionally altcoins mean-revert (negative `CS-IC`). Thus Criterion 1 (`CS-IC > 0`) rejects `TSMOM4` (`+$2,695.45`) and `M2_refit0` alike! Does **NOT** overturn `Gate 3A: FAIL` because `M1–M4` also fail `ΔPinball`, C2 (`taker_2x`), and C3 (`E6`) independently. **Action for future prereg:** report **both** pooled/time-series IC and cross-sectional IC, and always run the benchmark anchor (`E6`) through C1.

### `RT-P3-03` — `NON-BLOCKING`: Minor Report/Prereg Discrepancies & Code Hygiene (`6` items)
1. **Misleading passive-drift wording (`phase3_stage1_report.md` L168):** writes `"Max gross ratio across all 60 sims <= 1.027668 (<= 1.0 + 1e-12)"`. Actual: `6/60` sims exceed `1.0` passively between daily rebalances (`M3_lgbm_14` / `M4_lgbm_18` on `acct_10k_top30`, range `1.023108–1.027668`; matches `RT-P2-05`); trade-time cap is asserted `<= 1.0 + 1e-12` at `run_phase3_models.py` L1217.
2. **`q90_coverage` misnomer (prereg Sec 3.2 & report Sec 2):** checks `[q_10, q_90]`, which has nominal coverage **`80.0%`**, NOT `90%`. Empirical `80.55%–80.96%` (`h=24`) is well calibrated against `80.0%` (likewise `[q_02, q_98]` is `96.0%` nominal vs `95.60%–95.74%` empirical).
3. **`M1_ridge_14` sparse IC denominator & `NaN`:** `h=4` reports `mean_ic = NaN` (`n_ic_bars = 0`, `62/62` refits `alpha=inf`); `h=24` `mean_ic = +0.00481` is computed over only **`1,344 / 10,343` (`13.0%`)** of Selection bars (`8/62` refits picked `1e6`).
4. **Symbol count `136` vs `137` & `E6` `+$1.93` delta:** `phase3_preregistration.md` Sec 1.1 cites `137` (`103` live-spec + `34` delisted-proxy) from R2/R3 JSON, whereas rebuilt `data/unsealed_panel/` contains `136` (`102` live-spec + `34` delisted-proxy) after `RT-P2-01` fix. Replayed `E6` (`+$1,971.38 / LogG=+0.152395 / NSR=+1.1591`) differs from R2 anchor (`+$1,969.45 / LogG=+0.152258 / NSR=+1.1586`) by **`+$1.93` (`+0.000137` LogG, `+0.0005` NSR)**; zero effect on any Gate 3A boolean.
5. **Discarded parity assertion (`run_phase3_models.py` L365):** `verify_features_exactness` computes the full-panel slice diff into `_ = float(...)` without asserting. Independently verified clean (`max|diff| = 1.163e-12`, `nan_xor = 0`).
6. **`trials.parquet` schema drift vs prereg Sec 6.2:** prereg Sec 6.2 listed `be_sr_log` as a `trials.parquet` metric, whereas Phase 2 actually stores `net_pnl_usdt` as the 4th of 9 metrics. `phase3_stage1` correctly matched Phase 2's actual `trials.parquet` schema and disclosed this cleanly in the report header (`be_sr_log` kept in `notes`/JSON).

### `RT-P3-04` — `NON-BLOCKING`: Unnormalized Ridge `alpha` Grid Leaves Large Cliff Between `1e6` (`31%–41%` Shrinkage) and `inf` (`0%`)
- **Evidence (`measured`):** In `_ridge_in_fold_cv` (`run_phase3_models.py` L573), `xtx` is **not** divided by `n_tr` (`~450k` at refit 0, `~700k` by refit 61). Because standardized features have unit variance, `diag(xtx) ≈ n_tr`, so **`alpha = 1e6` retains `n_tr / (n_tr + 1e6) = 31%–41%` of OLS slope**, NOT ~0%!
- **Consequence:** `M2_ridge_18` (`h=24`) oscillates discontinuously between `alpha = 1e6` (`56/62` refits, `norm(beta) ≈ 0.022`) and `alpha = inf` (`6/62` refits, `beta = 0`: `2022-12-12`, `2023-06-26`, `2023-07-24`, `2023-09-04`, `2023-09-11`, `2023-09-18`), causing unnecessary regime whipsaws. Future Ridge grids should scale penalty by `n_tr` (e.g., `lambda_n * n_tr`) or extend past `1e6` (`3e6, 1e7, 3e7, 1e8`).

### `RT-P3-05` — `NON-BLOCKING`: Consistent Negative Short-Horizon `CS-IC` (`h=1, 4`) & Fragile `M4` `maker_70` Sensitivity
- **Evidence (`measured`):** At `h=1`, ALL `4` models (`M1–M4`) exhibit statistically significant **negative** cross-sectional IC (`-0.01769` to `-0.01186`, `p(IC > 0) = 0.000`, `95%` CIs strictly `< 0`), driven by short-horizon mean reversion (`r_1h` `CS-IC = -0.05357` Pre, `-0.03946` Sel) and `vol_ratio`/`funding_per_h`. This confirms real out-of-sample mis-signing rather than dead/buggy code. Meanwhile, `M4_lgbm_18` `maker_70` (`+$270.68`, `NSR = +0.23`, informational sensitivity only) relies on assumed `70%` fill / `2.0 bps` adverse selection (`assumed`), fails `ΔPinball` (`-0.000614`), overfits (`OOS−Train = +0.002752`), and loses `-$731.07` (`1×`) / `-$2,233.34` (`2×`) on taker execution — zero grounds to override `Gate 3A: FAIL`.

---

## 4. Conclusion

1. **No bugs** caused `M0–M4` to fail; `M0–M4` genuinely failed to beat `E6_tsmom_volnorm_12` or `taker_2x` on both forecast skill (`ΔPinball`, `OOS−Train` gap) and post-cost returns — **even under intercept-removed ablations** (`RT-P3-01`).
2. **Phase 3 Close Verdict: `PASS — STOP before Transformer`.** Do **not** train Stage 3.2 Transformer. Do **not** open the sealed Final slice (`>= 2023-12-18 00:00Z`) for any `M0–M4` model.
3. Carry `RT-P3-01..04` forward as design constraints for any future ML research round, and keep `E6_tsmom_volnorm_12` strictly labeled **unvalidated low-DSR candidate (`RT-P2-04`)**.
