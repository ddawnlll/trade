# Phase 3 Pre-Registration — Stage 3.1 Tabular ML Benchmarks (`M0`–`M4`) & Stop-at-First-"No" Gate 3A

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 3 ML model trains or runs  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase3/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Verified ML literature notes (`10` arXiv papers): [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)
- Phase 2 Round 2 report & raw JSON (`E6_tsmom_volnorm_12` anchor): [phase2_round2_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_report.md), [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json)
- Phase 2 Round 3 report & raw JSON (final Phase 2 ledger state): [phase2_round3_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_report.md), [phase2_round3_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_results.json)
- Monograph design specification (Sec 4, 5, 6, 10): [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)
- Existing pipeline primitives: [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py), [models.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/models.py), [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py), [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)

**Zero-Tuning / Hard-Stop Mandate:** Stage 3.1 runs **zero** hyperparameter sweeps, **zero** OI features, and **zero** Final-slice reads. If **no** Stage 3.1 model (`M1`–`M4`) clears **all 3 criteria** of **Gate 3A** (Sec 5), **Phase 3 STOPS immediately** — **Stage 3.2 (Transformer) is NOT trained**, and the simpler validated Phase 2 anchor (**`E6_tsmom_volnorm_12`**) is retained.  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url/ref>)`**, or **`assumed`**.

---

## 1. Immutable Splits, `25h` Purge Buffer, Sealed Slice & Seeds

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Phase 3 Stage 3.1 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Approx. Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Warmup** | Causal rolling history only (no train labels, no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | Initial model fit, in-fold purged CV & diagnostics (non-gating) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | **`15,527`** | **`1.772 yr`** | **`92.4`** (`15,527 / 168`) |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **Walk-forward OOS evaluation & Gate 3A decision** | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | **`10,343`** | **`1.181 yr`** | **`61.6`** (`10,343 / 168`) |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final** | **STRICTLY SEALED** (zero reads, zero stats, zero plots, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `2.953 yr` | — |

- Unsealed warehouse panel dimensions (`measured` [phase2_round3_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_results.json)): `26,688` hours (incl. warmup) × `137` symbols (`103` live-spec, `34` delisted-proxy), `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** sealed cutoff `1702857600000` (`2023-12-18 00:00:00 UTC`).
- Any non-metadata access requesting `timestamp >= 2023-12-18 00:00:00 UTC` (`1702857600000` ms) **MUST** raise `SealedSliceError`.
- **Effective cross-sectional block count** (disclosed alongside nominal `(T, N)` row counts): under `ρ = 0.7` (`assumed`), `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic), giving **`~914`** effective `24h` cross-sectional blocks in Pre-training (`15,527 / 24 × 1.41`, `measured` arithmetic) and **`~608`** in Selection (`10,343 / 24 × 1.41`, `measured` arithmetic); temporally across `168h` weekly blocks: **`92.4`** (Pre-training) vs **`61.6`** (Selection) (`measured`).
- **Inherited data hygiene:** `RT-P0-04` (epoch splits + `1,440h` burn-in + forced taker close), `RT-P0-05` (`25h` open-time purge buffer; `h + 2` strict `P_bar` buffer), `RT-P0-09` (`±1,000 ms` snapped funding + `Δcalc_time` interval + explicit `NaN` mask), `RT-P0-10` (daily klines patch + causal `k <= 3d` recency + hard frozen-bar mask), `RT-P1-01` (`contract_epoch` passed to `compute_pbar_targets`), `RT-P1-06` (schedule-aware `exp_fund`, explicit `slippage_usdt`, `frozen_mask` passed to `compute_features`, in-fold scaler, extended Ridge alpha grid), and upstream `ARBUSDT 2023-09-19T15:00:00+00:00` `p_bar_5m` patch (`corrupt_pbar_replaced_count = 0`, `measured`).
- **Zero Open Interest (`OI`):** Excluded globally (`assumed` owner decision; `11/12` early-2021 majors lack OI prior to `2021-12-01`, `measured` [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)).

### 1.2 Immutable Seeds (`assumed` locked constants)

```text
SEED_P3_LGBM  = 20260301
SEED_P3_BOOT  = 20260302
SEED_P3_MC_DD = 20260303
```

All stochastic sub-streams derive deterministically via `numpy.random.SeedSequence(SEED_P3_*)`. Wall-clock time, OS entropy, and hash randomization are prohibited.

---

## 2. Exact Feature Sets, Targets & Causality Guards (`ZERO OI`)

All features are **strictly causal**, **`contract_epoch`-safe** (zero cross-epoch windows), **frozen-masked** (`is_frozen` passed explicitly to `compute_features(..., frozen_mask=...)`, `RT-P1-06`), and **clipped to `[-5.0, +5.0]`** (`sourced`: [MONOGRAPH.md Sec 4](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md), [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py#L18-L35)).

### 2.1 Base Set — Exact `14` Monograph Features (`M1_ridge_14`, `M3_lgbm_14`)

Uses `compute_features` volatility `sigma_1h = sigma_168` (`SIGMA_LONG_WINDOW = 168`, `min_periods = 24`, masked `NaN` on frozen bars; `sourced`: [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py)):

1. `r_1h` — `ln(C_t / C_{t-1}) / sigma_1h`
2. `r_4h` — `ln(C_t / C_{t-4}) / (sigma_1h * sqrt(4))`
3. `r_24h` — `ln(C_t / C_{t-24}) / (sigma_1h * sqrt(24))`
4. `body` — `(C_t - O_t) / (O_t * sigma_1h)`
5. `upper_wick` — `(H_t - max(O_t, C_t)) / (O_t * sigma_1h)`
6. `lower_wick` — `(min(O_t, C_t) - L_t) / (O_t * sigma_1h)`
7. `vol_ratio` — `log(sigma_24 / sigma_168)`
8. `volume_ratio` — `log(v_t / mean_168(v))`
9. `funding_per_h` — `event_rate / interval_h * 1e4` (bps/h, `RT-P0-09`)
10. `time_to_next_funding` — hours until next settlement `/ 8.0`
11. `btc_r_1h` — `BTCUSDT` `r_1h`
12. `btc_r_24h` — `BTCUSDT` `r_24h`
13. `tod_sin` — `sin(2π * hour_utc / 24)`
14. `tod_cos` — `cos(2π * hour_utc / 24)`

### 2.2 Augmented Ablation Set — `14 + 4 = 18` Features (`M2_ridge_18`, `M4_lgbm_18`)

Appends **`4` causal multi-horizon TSMOM features** matching `E6_tsmom_volnorm_12` verbatim (`R_{i,t}(L)` valid iff same `contract_epoch` at `t` and `t-L` and `>= 80%` active non-frozen bars in `(t-L, t]`; normalized by **`sigma_{i,t}(720) * sqrt(L)`**, where `sigma_{i,t}(720)` is causal rolling std `ddof=1` over `[t-719..t]`, `min_periods = 168`; clipped to `[-5.0, +5.0]`):

15. `r_72h` — `R_{i,t}(72) / (sigma_{i,t}(720) * sqrt(72))`
16. `r_168h` — `R_{i,t}(168) / (sigma_{i,t}(720) * sqrt(168))`
17. `r_336h` — `R_{i,t}(336) / (sigma_{i,t}(720) * sqrt(336))`
18. `r_720h` — `R_{i,t}(720) / (sigma_{i,t}(720) * sqrt(720))`

*Purpose:* Clean single-group ablation testing whether Ridge / LightGBM add out-of-sample predictive & post-cost value *on top of* the exact low-turnover trend features powering `E6_tsmom_volnorm_12`.

### 2.3 Target Definition (`compute_pbar_targets`, `RT-P1-01`)

- Horizons: primary gating horizon **`h = 24` hours**; informational diagnostic horizons **`h ∈ {1, 4}` hours** (`sourced`: [MONOGRAPH.md Sec 6.1](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md), [models.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/models.py#L26)).
- Formula: `y_{i,t,h} = ln(P_bar_{i,t+h} / P_bar_{i,t}) / (sigma_1h_{i,t} * sqrt(h))`, passing `contract_epoch` explicitly so any `[t, t + h]` window crossing an epoch boundary is masked `NaN`.
- Quantile grid (`Q = 7`): `QUANTILES = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)` with fixed mean weights `QUANTILE_WEIGHTS = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)` (`sum = 1.000`, `sourced`: [MONOGRAPH.md Sec 5.2](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md), [models.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/models.py#L27-L28)).
- **Non-crossing quantiles:** Empirical train-only residual quantiles (`quantile_method="residual"`, aligned with QRS in [`arXiv:2508.15922`](https://arxiv.org/abs/2508.15922)): `q_hat^{tau_k}_{i,t,h} = y_hat_{i,t,h} + quantile(y_train - y_hat_train, tau_k)`, strictly sorted along the last axis so `q_02 <= q_10 <= ... <= q_98`.
- **Training eligibility pool:** Active, non-frozen, valid-feature (all finite across the model's `14` or `18` features), finite-target `(t, i)` rows belonging to the point-in-time `top30_pit` universe at timestamp `t` (no delisted lookahead, no future coins).

---

## 3. Stage 3.1 Models & Weekly Walk-Forward Protocol (`M0`–`M4`)

### 3.1 Expanding Weekly Walk-Forward Refit Rule (Strict `h + 2` Purge Gap)

- **Initial fit (covers Selection partial week `2022-10-12 00:00` → `2022-10-16 23:00 UTC`):** Trained strictly on Pre-training bars `t ∈ [2021-01-01 00:00, 2022-10-10 23:00]` satisfying `t <= 2022-10-10 23:00 - (h + 1)` (i.e. for `h = 24`, latest valid `open_time = 2022-10-09 22:00 UTC`, because `P_bar_{t+24}` reads minutes `+1..+5` inside bar `2022-10-10 23:00 UTC`; **never** touches Purge Gap 1 `2022-10-11`!).
- **Subsequent weekly refits:** Every **Monday `00:00 UTC`** inside Selection (`t_refit`), refit using an **expanding** window starting `2021-01-01 00:00 UTC` through **`t <= t_refit - (h + 2)`** (strict `h + 2` purge gap so `P_bar_{t+h}` finishes strictly before `t_refit`; zero overlap with `t_refit` or future bars), **always excluding Purge Gap 1 (`2022-10-11 00:00..23:00 UTC`)** and strictly **`< 2023-12-18 00:00 UTC`**.
- **In-fold standardization (`RT-P1-06`):** For Ridge models (`M1`, `M2`), feature `(mean, std)` are fit **strictly inside each chronological CV training fold** during `alpha` selection, and refit once on the refit's full causal training pool `[2021-01-01 .. t_refit - (h + 2)]` for OOS inference.

### 3.2 Exact Model Specifications (`5` Models — Fixed Priors, Zero Selection Tuning)

| Model ID | Features | Specification (Fixed A Priori — Zero Selection Tuning) | Source / Rationale |
| --- | :---: | --- | --- |
| **`M0_unconditional`** | `0` (null) | Zero-slope baseline: `y_hat_{i,t,h} = mean(y_train)`, residual quantiles = empirical `quantile(y_train - mean(y_train), Q)`. | Null benchmark required by [`arXiv:2608.23761`](https://arxiv.org/abs/2608.23761). |
| **`M1_ridge_14`** | `14` base | High-shrinkage Ridge linear regression; `CV_N_FOLDS = 4` contiguous chronological folds with symmetric **`h + 2`** purge gap around every validation fold; **in-fold scaling**; **`CV_ALPHA_GRID = (10, 100, 1e3, 1e4, 5e4, 1e5, 5e5, 1e6, inf)`** where `inf` = zero-slope intercept-only fallback (`y_hat = mean(y_train)`); empirical residual quantiles (`Q = 7`). | [`arXiv:2205.13504`](https://arxiv.org/abs/2205.13504), [`arXiv:2608.23761`](https://arxiv.org/abs/2608.23761), [`arXiv:2610.27255`](https://arxiv.org/abs/2610.27255), [`arXiv:2508.15922`](https://arxiv.org/abs/2508.15922). |
| **`M2_ridge_18`** | `14 + 4` | Identical Ridge specification, CV geometry, in-fold scaling, `CV_ALPHA_GRID` (incl. `inf`), and residual quantiles (`Q = 7`) on the `18`-feature set. | Tests linear value added over `14`-feature base + `E6` trend signals. |
| **`M3_lgbm_14`** | `14` base | Shallow regularized **LightGBM** (`objective="regression"`, **`max_depth=3`**, **`num_leaves=7`**, **`min_child_samples=3000`**, **`max_bin=63`**, **`colsample_bytree=0.7`**, **`subsample=0.7`**, `subsample_freq=1`, **`reg_lambda=100.0`**, **`learning_rate=0.03`**, **`n_estimators=200`**, `random_state=SEED_P3_LGBM=20260301`, `deterministic=True`, `force_col_wise=True`); empirical residual quantiles (`Q = 7`). Zero early stopping / validation peeking. | [`arXiv:2207.08815`](https://arxiv.org/abs/2207.08815), [`arXiv:2612.23048`](https://arxiv.org/abs/2612.23048), [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md) (`assumed` anti-overfitting priors). |
| **`M4_lgbm_18`** | `14 + 4` | Identical shallow LightGBM specification and empirical residual quantiles (`Q = 7`) on the `18`-feature set. | Tests tree nonlinearities *on top of* `E6` trend features. |

- **Diagnostics logged per model:** Selected `alpha` per weekly refit (specifically counting how often `M1`/`M2` hit `1e6` or `inf`), LightGBM train vs OOS `pinball_loss` gap, `mean_IC(h=24)` (and informational `h=1, 4`), `pinball_M0 - pinball_M`, `90%` (`[q_10, q_90]`) & `96%` (`[q_02, q_98]`) coverage, and feature-importance summary (Pre-training / Selection descriptive only, zero pruning).

---

## 4. Apples-to-Apples Trading Conversion, Costs & Account Tracks

Every model (`M0`–`M4`) is converted to portfolio weights using the **exact same risk, cadence, buffer, rounding, breaker, and cost machinery** as `E6_tsmom_volnorm_12` ([phase2_round2_prereg.md Sec 3 & 4.1](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md)) — isolating **forecast quality** from execution mechanics:

1. **Expected `h=24` raw return from `Q=7` quantile forecast** (`sourced`: [MONOGRAPH.md Sec 5.2](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)):
   $$\hat{\mu}_{i,t,24} = \sigma_{1\text{h},i,t}\sqrt{24}\sum_{k=1}^{7}\omega_k\,\hat{q}^{\tau_k}_{i,t,24}$$
   *(using the exact `sigma_1h = sigma_168` denominator that scaled `y_{i,t,24}`).*
2. **Schedule-aware expected funding subtraction (`RT-P1-06a`):**
   $$e^{\text{net}}_{i,t} = \hat{\mu}_{i,t,24} - F_{i,t,24}$$
   where `F_{i,t,24}` is computed via `schedule_aware_expected_funding(funding_per_h, time_to_next_funding, horizons=(24.0,), funding_interval_h=funding_interval_h)`.
3. **Bounded signal & `E6` `VolNorm(0.12, λ_cov=0.10, ≤ 1.0×)` mapping:**
   $$z^{\text{ML}}_{i,t} = \frac{e^{\text{net}}_{i,t}}{\sigma_{i,t}(720)\sqrt{24}}, \qquad s_{i,t} = \tanh\!\left(z^{\text{ML}}_{i,t}\right), \qquad w^{\text{raw}}_{i,t} = \frac{s_{i,t}}{\sigma^{\text{ann}}_{i,t}}$$
   $$w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
   - `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`; `Sigma_t^{(0.10)}` uses `lambda_cov = 0.10` (`assumed`) over trailing `720h`, min eigenvalue floored at `1e-12`; gross exposure strictly **`<= 1.0 + 1e-12`** at trade time.
4. **Rebalance cadence & buffer:** Daily **`00:00 UTC`** rebalance (mandatory forced closes on delistings, `*SETTLED` epoch exits, halts `>= 24h`, monthly universe exits checked **hourly**). Apply `E6`'s scale-invariant `1204.6488` hysteresis buffer with **`κ_b = 4.0`** (`assumed`):
   $$\delta_{i,t} = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}}\cdot \text{clip}\!\left(4.0\cdot c_{\text{RT},i,t}^{1/3}\cdot 0.12^{2/3},\; 0.10,\; 0.40\right)$$
5. **Execution, rounding, breaker & costs:** Post-close `5m` VWAP `P_bar` (`ohlc4_fallback` counted); `decimal.Decimal` `ROUND_FLOOR` step-size quantization; external intraday UTC daily-loss breaker **`<= -25.0%`** (`assumed`); cost regimes (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule) VIP 0 `5.0 bps/side` taker, `2.0 bps/side` maker; `k_vol = 0.05`, tier fallback spreads/slippage `assumed`):
   - **`taker_1x`** (PRIMARY gating regime)
   - **`taker_2x`** (mandatory stress: `2.0 × c_one_way(taker_1x)`)
   - **`maker_70`** (informational sensitivity only: `fill_prob=0.70, adverse_sel_bps=2.0`)
   - Fixed infra scenarios reported per track (`assumed`): `$0/$2/$5/$10/$20/mo`.
6. **Account Tracks (`3` primary tracks logged in `trials.parquet` + `1` informational continuity check):**
   - **`acct_10k_top30`** (`10,000 USDT`, `assumed`; `top30_pit` — **PRIMARY Gate 3A track**)
   - **`acct_1k_top30`** (`1,000 USDT`, `assumed`; `top30_pit`)
   - **`acct_100_alt5_nosurv`** (`100 USDT`, `assumed`; `in_alt5_pit_nosurv` per `RT-P2-03` — strictly point-in-time zero-2026-survivorship top-5 non-BTC/non-ETH by trailing-30d quote volume)
   - **Informational continuity comparison (`alt5_pit`):** Also report legacy `acct_100_alt5` (`in_alt5_pit`) side-by-side in the Stage 3.1 report & JSON for direct comparison against Phase 2 reports (flagged **informational only**, NOT counted as extra Selection trials in `K_nominal`).

---

## 5. Immutable Phase 2 Anchor Metrics & Exact Stop-at-First-"No" Gate 3A

### 5.1 Frozen Benchmark Anchors (`Selection`, `acct_10k_top30`, `taker_1x`, `$0/mo` Infra, `measured`)

All values below are **`measured`** from [phase2_round3_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_results.json) (untouched, read-only):

| Anchor | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | `95%` Boot CI | Max DD | `P(DD>=30%)` | Turn/yr | Cost bps RT | DSR (at lock) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`E0_no_trade`** (R1) | `+0.00` | `+0.00%` | **`+0.000000`** | `0.00%` | `+0.0000` | **`+0.0000`** | `[+0.00, +0.00]` | `0.00%` | `0.00%` | `0.0` | `0.00` | `0.0000` *(K=63)* |
| **`E5_mom_plus_funding`** (R1) | `+198.34` | `+1.98%` | **`+0.016634`** | `3.35%` | `+0.7089` | **`+0.5136`** | `[-1.39, +2.03]` | `2.76%` | `0.00%` | `2.7` | `24.38` | `0.0449` *(K=63)* |
| **`E6_tsmom_volnorm_12`** (R2, `taker_1x`) | `+1,969.45` | `+19.69%` | **`+0.152258`** | `13.98%` | `+1.8635` | **`+1.1586`** | `[-0.58, +2.80]` | `10.04%` | `0.07%` | `39.1` | `25.13` | `0.1068` *(K=99)* |
| *`E6_tsmom_volnorm_12` (R2, `taker_2x`)* | `+681.92` | `+6.82%` | `+0.055871` | `14.04%` | `+1.8764` | `+0.4679` | `[-1.53, +2.28]` | `14.01%` | `0.67%` | `39.1` | `50.29` | `0.0232` *(K=99)* |

### 5.2 Exact Gate 3A — ALL `3` Criteria Required (`Selection`, `acct_10k_top30`, `taker_1x`)

A Stage 3.1 ML model **`M ∈ {M1_ridge_14, M2_ridge_18, M3_lgbm_14, M4_lgbm_18}`** passes **Gate 3A** **ONLY IF ALL 3** conditions hold simultaneously (`B = 1,000` circular block-bootstrap draws over bar index `t`, **`block_len = 168h`**, **`SEED_P3_BOOT = 20260302`**, jointly resampling all cross-sectional coins per hour; `T = 10,343` valid `h=24` bars / **`~61.6` independent `168h` blocks**, `measured`):

1. **Criterion 1 — Out-of-Sample Forecast Skill (`h = 24`, `Q = 7`):**
   - One-sided `95%` block-bootstrap lower bound (5th percentile of bootstrap distribution) of `(pinball_M0 - pinball_M)` **`> 0.0`**, **AND**
   - `mean_IC(h=24) > 0.0` **AND** one-sided `95%` block-bootstrap lower bound **`L95_1sided(IC) > 0.0`**, where bar-`t` IC is cross-sectional Spearman rank correlation between `h=24` point forecast (`sum_k omega_k * q_hat^{tau_k}_{i,t,24}`) and realized `y_{i,t,24}` across eligible non-frozen `top30_pit` coins with `n_t >= 5`.
   - *(Diagnostic only, non-gating: also report `h=1, 4` pinball skill and IC.)*
2. **Criterion 2 — Beats `E0_no_trade`, Beats `E5_mom_plus_funding` & Survives `taker_2x`:**
   - `net_log_growth_ann(taker_1x) > 0.0` (beats `E0_no_trade = 0.0`), **AND**
   - `net_log_growth_ann(taker_1x) > +0.016634` (strictly beats `E5_mom_plus_funding`, `measured`), **AND**
   - `net_log_growth_ann(taker_2x) > 0.0` (positive net log growth at `2×` stressed taker costs).
3. **Criterion 3 — Beats Best Simple Phase 2 Edge (`E6_tsmom_volnorm_12`):**
   - `net_log_growth_ann(taker_1x) > +0.152258` (`E6_net_log_growth_ann`, `measured`), **AND**
   - `net_sharpe(taker_1x) > +1.1586` (`E6_net_sharpe`, `measured`).
   - **Mandatory companion uncertainty reporting (paired `168h` circular block bootstrap, `B = 1,000`, `SEED_P3_BOOT`):** report `Δ net_log_growth_ann`, `Δ net_sharpe`, two-sided `95%` CIs, **`P(M > E6)`** (both `P(ΔLogG > 0)` and `P(ΔNSR > 0)`), and `DSR(K_nominal)` + `DSR(K_eff)`.

- `M0_unconditional` is the zero-slope forecast baseline (`BENCHMARK_UNCOND`) and is **not** eligible to pass Gate 3A.
- **Note on statistical power (`measured` / `assumed`):** On `1.181 yr` (`61.6` `168h` blocks), even a strong strategy has Sharpe `1-SE ≈ 0.91` (`measured` [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)); Criterion 1 tests the higher-power forecast layer (`h=24` pinball & IC), while Criteria 2–3 guard against predictive-rank illusions that fail post-cost ([`arXiv:2612.23048`](https://arxiv.org/abs/2612.23048)).

### 5.3 Hard Stop-at-First-"No" Decision Rule

- **IF `0` of `{M1_ridge_14, M2_ridge_18, M3_lgbm_14, M4_lgbm_18}` pass Gate 3A:**  
  **HARD STOP Phase 3 immediately.** **Stage 3.2 (Transformer) is NOT trained or run.** Report the honest negative result ("No ML model beat simple `E6_tsmom_volnorm_12` under Gate 3A") and retain the simpler validated Phase 2 anchor (`E6_tsmom_volnorm_12`).
- **IF `>= 1` of `{M1_ridge_14, M2_ridge_18, M3_lgbm_14, M4_lgbm_18}` pass Gate 3A:**  
  Proceed to **Stage 3.2** under a **separate locked & SHA-256-hashed Stage 3.2 pre-registration** BEFORE any Transformer trains: **Frozen** → **Weekly From-Scratch** → **Hourly Continual Learning**, stopping at the first "no" ([MONOGRAPH.md Sec 10.2](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md), [`arXiv:2306.13812`](https://arxiv.org/abs/2306.13812)).

---

## 6. Multiple-Testing Ledger (`research/trials.parquet`) & Mandatory Reporting

### 6.1 Current Measured State Entering Phase 3 (`research/trials.parquet`)

- **Total data rows (`measured`):** **`2,106`** (`2,107` lines incl. header):
  - `phase2_round1, selection`: `567` raw audit rows (preserved intact, **excluded** from sanitized `K_nominal`).
  - `phase2_round1_sanitized, selection`: `567` rows (`63` configs × `9` metrics).
  - `phase2_round2, pretrain`: `324` rows (`36` configs × `9` metrics; **excluded** from Selection `K_nominal`).
  - `phase2_round2, selection`: `324` rows (`36` configs × `9` metrics).
  - `phase2_round3, pretrain`: `162` rows (`18` configs × `9` metrics; **excluded** from Selection `K_nominal`).
  - `phase2_round3, selection`: `162` rows (`18` configs × `9` metrics).
- **Cumulative sanitized Selection `K_nominal` entering Phase 3 (`measured`):** **`63 + 36 + 18 = 117`** configs (`1` `E0` null + `12` non-null strategies × `3` tracks × `3` cost regimes).
- **Round 3 empirical `K_eff` (`measured`):** `3.8272` (`acct_10k_top30 taker_1x`), `6.0520` (all `108` non-flat Selection).

### 6.2 Stage 3.1 Appending & DSR Rules (NEVER Reset `K`)

- **Selection rows appended (`phase=phase3_stage31`, `slice=selection`):**
  - Primary locked count: **`5` models (`M0`–`M4`) × `3` primary tracks (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5_nosurv`) × `3` cost regimes (`taker_1x`, `taker_2x`, `maker_70`) = `45` configs × `9` metrics/config = `405` rows**.
  - Cumulative `trials.parquet` data rows: **`2,106 + 405 = 2,511`**.
  - Cumulative sanitized Selection **`K_nominal`**: **`117 + 45 = 162`** configs.
  - *(Note: if `M0_unconditional` is executed strictly forecast-only without trading configs, log `4 × 3 × 3 = 36` configs = `324` rows → `K_nominal = 153`, `2,430` data rows, and explicitly document the exact count in the Stage 3.1 report header. Default locked path = all `45` configs / `405` rows, marking `M0` status `BENCHMARK_UNCOND`.)*
- **Mandatory `DSR` reporting:** Deflated Sharpe Ratio (Bailey & López de Prado 2014, hourly units matched consistently, adjusting for skewness `γ_3` and excess kurtosis `γ_4`) computed using **`K_nominal`** (conservative primary) **AND** disclosed alongside empirical **`K_eff`** (eigenvalue participation ratio `(Σλ)^2 / Σλ^2` over all sanitized Phase 2 + Stage 3.1 Selection hourly return streams, both on `acct_10k_top30 taker_1x` and across all non-flat Selection configs).
- **Mandatory metrics per config:** Exact `9` `trials.parquet` metrics matching Phase 2 schema (`net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m`, `be_sr_log`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running`) plus JSON/report extras: `net_pnl_usdt` (conservation error `< 1e-9` USDT, `RT-P0-08`), `realized_vol_ann`, `avg_gross_exposure`, `max_gross_exposure`, `pct_time_active`, `fees_usdt`, `spread_usdt`, `slippage_usdt`, `funding_income_usdt`, `rounding_drag_usdt`, `n_trades`, `n_forced_close`, `n_breaker_trips`, `n_rejected_min_notional`, `fill_fallback_pct`, `p_dd30_12m` (`10,000`-path `168h` circular block-bootstrap MC, `SEED_P3_MC_DD = 20260303`, `8,760h` horizon, `25%` daily-loss breaker), fixed infra scenarios (`$0/$2/$5/$10/$20/mo`), forecast-skill metrics (`pinball_loss`, `Δpinball`, `L95_1sided`, `mean_IC`, `L95_1sided(IC)`, `q90_coverage`, `q96_coverage`), and Ridge `alpha` selection counts (`%` hitting `1e6` or `inf`).

---

## 7. Independent Verification & Governance

1. **Author ≠ Verifier:** Whoever runs Stage 3.1 does **not** certify their own outputs. The Statistician independently reruns the Stage 3.1 script and writes spot-check verification tests against raw unsealed `data/unsealed_panel/` data, verifying causality (`t <= t_refit - (h+2)`), `SealedSliceError`, non-crossing quantiles, `trials.parquet` integrity, and Gate 3A arithmetic.
2. **No Final-Slice Touches:** Gap 2 + Final (`>= 2023-12-18 00:00:00 UTC`) remain **strictly sealed**.
3. **Immutability:** Once hashed in [phase3_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.sha256), this file is immutable; any byte mismatch invalidates Stage 3.1 results until audited.

---

## 8. Lock Integrity Check (SHA-256 Verification)

The canonical SHA-256 digest of this file is stored externally in [phase3_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_preregistration.sha256) and verified via:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase3\phase3_preregistration.md"
```
