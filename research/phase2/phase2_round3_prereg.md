# Phase 2 Round 3 Pre-Registration (FINAL Phase 2 Round) — Low-Turnover Variants of `E6_tsmom_volnorm_12`

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 2 Round 3 backtest executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase2/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Round 1 locked pre-registration: [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md) (SHA-256 lock: [phase2_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.sha256))
- Round 2 locked pre-registration: [phase2_round2_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md) (SHA-256 lock: [phase2_round2_prereg.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.sha256))
- Round 2 report & raw JSON: [phase2_round2_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_report.md), [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json)
- Round 2 arXiv blueprint: [phase2_round2_arxiv.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_arxiv.md)
- Cost & accounting implementation: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py)
- Unsealed warehouse builder: [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)

**Final Phase 2 Round Notice:** **Phase 2 ENDS after Round 3 regardless of outcome.** No Round 4 or Round 5 will be opened. Immediately after Round 3 completes, Phase 2 proceeds directly to independent Statistician verification and Red Team review, then Phase 3.  
**Multiple-Testing Discipline:** **ONLY `2` clean, a priori low-turnover variants** of `E6_tsmom_volnorm_12` are authorized — **zero tuning on Selection**, **zero grid search**, **zero OI**.  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url/ref>)`**, or **`assumed`**.

---

## 1. Inherited Immutable Splits, Sealed Slice, Seeds, Costs & Account Tracks

All governance, split boundaries, purge buffers, seeds, execution rules, cost regimes, fixed infrastructure scenarios, and account tracks are **inherited verbatim** from [phase2_preregistration.md Sec 1–3](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L18-L108) and [phase2_round2_prereg.md Sec 1](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md#L18-L55) (**zero changes**):

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Round 3 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Approx. Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | Calibration & diagnostics (non-gating) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | **`15,527`** | **`1.772 yr`** | **`92.4`** (`15,527 / 168`) |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **OOS Phase 2 Round 3 evaluation & kill decisions** | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | **`10,343`** | **`1.181 yr`** | **`61.6`** (`10,343 / 168`) |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final** | **STRICTLY SEALED** (zero reads, zero stats, zero plots, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `2.953 yr` | — |

- Total unsealed panel rows with warmup: `26,688` hours × `137` symbols (`103` live-spec, `34` delisted-proxy; `measured` from [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json)).
- Any non-metadata access requesting `timestamp >= 2023-12-18 00:00:00 UTC` (`1702857600000` ms) **MUST** raise `SealedSliceError`.
- **Zero Open Interest (`OI`)** (`assumed` owner decision, triggered by `51.54%` missing Pre-training OI coverage, `measured` [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md#L62)).
- Upstream data hygiene inherited intact: `RT-P0-04` (epoch splits + `1,440h` burn-in + forced taker close), `RT-P0-09` (`±1,000 ms` snapped funding + `Δcalc_time` interval + explicit `NaN` mask), `RT-P0-10` (daily klines patch + causal `k <= 3d` recency + hard frozen-bar mask), and `p_bar_5m` physical-range guard (`corrupt_pbar_replaced_count = 0` in Round 2 after upstream `ARBUSDT 2023-09-19T15:00:00+00:00` patch, `measured`).

### 1.2 Immutable Seeds (`assumed` locked constants)
```text
SEED_P2_BOOT  = 20260201
SEED_P2_MC_DD = 20260202
```
Sub-streams derived deterministically via `numpy.random.SeedSequence(SEED_P2_*)`. Wall-clock time, OS entropy, and hash randomization are prohibited.

### 1.3 Execution, Cost Regimes, Fixed Infra & Account Tracks
- **Fill & Risk Rules:** Post-close `5m` VWAP `P_bar` (with physical-range guard & `ohlc4_fallback` flagged/counted); forced taker close on halts (`>= 24h`), delistings, `*SETTLED` epoch exits, or monthly universe exits (checked **hourly** and executed immediately regardless of rebalance cadence); `decimal.Decimal` `ROUND_FLOOR` step-size quantization; post-rounding trade-time gross leverage **`<= 1.0 + 1e-12`** (`assumed` hard zero-leverage rule); external intraday UTC daily-loss breaker **`<= -25.0%`** (`assumed` hard rule).
- **Cost Regimes** (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule), [Binance Futures FAQ](https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231) — VIP 0 `5.0 bps/side` taker, `2.0 bps/side` maker; `k_vol = 0.05` `assumed`; tier fallback RT spread `0.5 / 2.0 / 4.0 bps` & 1-way base slip `1.0 / 2.0 / 2.0 bps` `assumed`):
  1. **`taker_1x` (PRIMARY gating regime):** `taker_fee + (half_spread_bps + base_slip_bps) * 1e-4 + 0.05 * sigma_1h`.
  2. **`taker_2x` (mandatory stress regime):** `2.0 * c_one_way(taker_1x)` (doubles ALL fees, spread, base slip, vol slip).
  3. **`maker_70` (informational sensitivity ONLY):** `compute_maker_effective_cost(..., fill_prob=0.70, adverse_sel_bps=2.0)` (`9.95 / 10.40 / 11.00 bps` RT across tiers, `measured` arithmetic; `assumed` fill/adverse-selection model).
- **Fixed Infrastructure Scenarios (`assumed`; Binance API fee = `$0/mo`, `sourced`: [Binance USDS-M Futures API docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)):** **`$0/mo`**, **`$2/mo`**, **`$5/mo`**, **`$10/mo`**, **`$20/mo`** (all reported per track).
- **Account Tracks (ALL `3` simulated independently; zero cross-track reuse):**
  - **`acct_10k_top30`** (`10,000 USDT`, `assumed`; `top30_pit` — PRIMARY gating track)
  - **`acct_1k_top30`** (`1,000 USDT`, `assumed`; `top30_pit`)
  - **`acct_100_alt5`** (`100 USDT`, `assumed`; `alt5_pit` — excludes `BTCUSDT`/`ETHUSDT`, `smallest_valid_order_usdt <= $6.00`, `lot_step_usdt <= $1.00`, top `5` trailing-30d `quote_volume`)

---

## 2. Immutable Round 2 Anchor (`E6_tsmom_volnorm_12`) & Scientific Motivation

All values below are **`measured`** directly from [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json) (Round 1 & Round 2 results JSONs, reports, and `trials.parquet` rows MUST remain **completely untouched**; Round 3 MUST NOT re-run or alter `E6`):

| Slice | Track | Cost Regime | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | `95%` Boot CI | Max DD | `P(DD>=30%, 12m)` | Turn/yr | Cost bps RT | Tx Cost ($) | Fund Inc ($) | DSR (`K=99`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pre-training** | `acct_10k_top30` | `taker_1x` | **`+2,746.08`** | `+27.46%` | `+0.1369` (`0.136892`) | `12.59%` | `+1.64` (`1.6386`) | **`+1.15`** (`1.1506`) | `[-0.37, +2.59]` | `10.77%` | `0.06%` | **`20.2`** (`20.2175`) | `30.14` | `$1,326.63` | `-$511.40` | — |
| **Selection** | `acct_10k_top30` | **`taker_1x`** | **`+1,969.45`** | **`+19.69%`** | **`+0.1523`** (`0.152258`) | `13.98%` | **`+1.86`** (`1.8635`) | **`+1.16`** (`1.1586`) | `[-0.58, +2.80]` | **`10.04%`** | **`0.07%`** | **`39.1`** (`39.1277`) | `25.13` | **`$1,247.04`** | `+$102.93` | `0.1068` |
| **Selection** | `acct_10k_top30` | `taker_2x` | **`+681.92`** | `+6.82%` | `+0.0559` (`0.055871`) | `14.04%` | `+1.88` (`1.8764`) | `+0.47` (`0.4679`) | `[-1.53, +2.28]` | `14.01%` | `0.67%` | `39.1` (`39.1371`) | `50.29` | `$2,359.10` | `+$98.76` | `0.0232` |
| **Selection** | `acct_10k_top30` | `maker_70` *(info)* | `+2,805.75` | `+28.06%` | `+0.2095` (`0.209459`) | `13.99%` | `+1.86` (`1.8646`) | `+1.57` (`1.5673`) | `[-0.21, +3.33]` | `9.45%` | `0.01%` | `39.1` (`39.1203`) | `10.62` | `$546.66` | `+$108.45` | `0.2123` |
| **Selection** | `acct_1k_top30` | `taker_1x` | `+204.18` | `+20.42%` | `+0.1574` (`0.157359`) | `11.47%` | `+2.23` (`2.2279`) | `+1.43` (`1.4293`) | `[-0.50, +3.22]` | `8.37%` | `0.00%` | `36.0` (`36.0437`) | `25.28` | `$118.10` | `+$12.93` | `0.1708` |
| **Pre-training** | `acct_100_alt5` | `taker_1x` | **`+17.11`** | `+17.11%` | `+0.0891` (`0.089106`) | `6.13%` | `+1.82` (`1.8246`) | **`+1.48`** (`1.4839`) | `[-0.26, +3.12]` | `8.37%` | `0.00%` | `7.2` (`7.2240`) | `28.74` | `$4.21` | `-$0.35` | — |
| **Selection** | `acct_100_alt5` | `taker_1x` | **`+13.02`** | `+13.02%` | `+0.1036` (`0.103639`) | `9.40%` | `+1.61` (`1.6149`) | **`+1.15`** (`1.1499`) | `[-0.42, +2.74]` | `7.18%` | `0.00%` | `17.6` (`17.6343`) | `24.76` | `$5.33` | `+$0.37` | `0.1056` |

- **Exact bottleneck diagnosing Round 3 (`measured`):** On Selection `acct_10k_top30`, `E6_tsmom_volnorm_12` suffered a **`Gross SR +1.8635 → Net SR +1.1586` drag of `0.7049`** (`~0.70`) from **`39.1×/yr` RT turnover = `$1,247.04` total transaction costs** (`$496.32` fees + `$135.91` spread + `$614.82` slippage; `measured` [phase2_round2_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_report.md)), cutting `taker_2x` down to `+$681.92` (`LogG = +0.0559`, `NSR = +0.47`).
- **Live-verified arXiv motivation ([phase2_round2_arxiv.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_arxiv.md)):**
  - [`2603.01298v3`](https://arxiv.org/abs/2603.01298) (`sourced`): tighter target-vol feedback raises median annual turnover `78.9% → 530.0%` — confirming high-frequency target-vol chasing creates severe turnover drag.
  - [`2607.19497v1`](https://arxiv.org/abs/2607.19497) (`sourced`): derives cost-optimal trend filter span balancing excess low-frequency spectral mass (and squared drift) against trading costs.
  - [`1404.3274v1`](https://arxiv.org/abs/1404.3274) (`sourced`): empirical two-century trend study shows **long trends remain intact while shorter trends significantly withered**.
  - [`1204.6488`](https://arxiv.org/abs/1204.6488) (`sourced`): asymptotic optimal no-trade buffer scaling with `c_RT^(1/3)`.

---

## 3. Shared Causal Engine (Identical to Round 2 `E6_tsmom_volnorm_12`)

Reused verbatim from [phase2_round2_prereg.md Sec 3](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md#L73-L94) and [run_phase2_round2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round2.py#L435-L490):
- `r_{i,t} = ln(C_{i,t} / C_{i,t-1})` (masked `NaN` on frozen / cross-epoch / missing bars).
- `R_{i,t}(L) = ln(C_{i,t} / C_{i,t-L})` valid iff same `contract_epoch` at `t` and `t-L`, `>= 80%` active non-frozen bars in `(t-L, t]`.
- `sigma_{i,t}(720)` = causal rolling std (`ddof=1`) of non-frozen `r_{i,·}` over `[t-719 .. t]` (`min_periods = 168`); `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`.
- **Covariance `Sigma_t^{(0.10)}` (`lambda_cov = 0.10`, `assumed`):** pairwise-safe sample covariance over `[t-719 .. t]` (`min_periods = 24`, NaN off-diag → `0`, NaN diag → median valid var or `0.10^2 / 8760`), shrunk `8760 * (0.90 * S + 0.10 * diag(S))`, symmetrized, min eigenvalue floored at `1e-12`.
- **Portfolio Vol-Normalization `VolNorm(w_raw, Sigma_t^{(0.10)}, 0.12)`:** scales UP or DOWN to target `12%/yr` vol, strictly capped at **`sum_i |w_tgt_i| <= 1.0`** at trade time.
- **Scale-invariant buffer rule ([1204.6488](https://arxiv.org/abs/1204.6488)):**
  $$\delta_{i,t}(\kappa_b) = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(\kappa_b \cdot c_{\text{RT},i,t}^{1/3} \cdot 0.12^{2/3},\; 0.10,\; 0.40\right)$$
  where `G_t = sum_i |w_tgt_{i,t}|` and `c_RT_{i,t} = 2 * c_one_way_taker_1x_{i,t}` (decimal fraction). Execute coin `i` (`w_exec = w_tgt`) **iff** `|w_tgt_i - w_cur_i| > delta_{i,t}` **OR** `w_tgt_i == 0` **OR** (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > delta_{i,t}`). Exit any held coin not in `e_idxs`.
- Signal timestamps use strictly information available at bar `t` close; execution fills at post-close `5m` VWAP `P_bar` of bar `t+1`.

---

## 4. Locked Round 3 Candidate Variants (EXACTLY `2` — Zero Tuning, Zero OI, Strictly Causal)

### 4.1 `E9_e6_weekly_rebal` *(Weekly Rebalance `E6` — Single-Lever Cadence Ablation)*
*Exact isolation of rebalance cadence (`daily 00:00 UTC → weekly Monday 00:00 UTC`).*

- **Single change vs `E6_tsmom_volnorm_12`:** Rebalance schedule changes from daily `00:00 UTC` → **weekly Monday `00:00 UTC`** (`weekday() == 0` AND `hour == 0` UTC).
- **Everything else IDENTICAL verbatim to `E6_tsmom_volnorm_12`:**
  - Horizons: `{72, 168, 336, 720}h` (ALL `4` required valid in `e_idxs`, identical to `E6`).
  - Volatility denominator: `sigma_{i,t}(720)` and `sigma_ann_{i,t}`.
  - Covariance shrinkage: **`lambda_cov = 0.10`**.
  - Portfolio operator: **`VolNorm(w_raw, Sigma_t^{(0.10)}, 0.12)`**, strictly `<= 1.0×` gross equity at trade time.
  - Buffer multiplier: **`kappa_b = 4.0`** (`0.132077` at `c_RT = 0.0025`, `measured` arithmetic).
- **Mandatory hourly safety rules (unchanged!):** Forced taker closes at delistings, `*SETTLED` epoch exits, halts (`>= 24h`), or monthly universe exits, plus the `-25.0%` UTC daily-loss breaker, still run **immediately on the hourly loop** (never deferred to Monday!).
- **Falsification / comparison test:** Standard survival gate (Sec 5.3) AND paired `168h` circular block bootstrap vs `E6_tsmom_volnorm_12` on `LogG`, `NSR`, turnover reduction, transaction cost savings, `taker_2x` resilience, and Max DD / `P(DD>=30%, 12m)`.

### 4.2 `E9b_e6_slow_horizons` *(Slow-Horizon `E6` — `{7d, 14d, 30d, 60d}` + Wider `kappa_b = 6.0` Buffer)*
*Clean low-turnover structural variant motivated by `2607.19497v1`, `1404.3274v1`, and `1204.6488`.*

- **Rebalance cadence:** Daily at **`00:00 UTC`** (identical to `E6`; forced closes / breaker checked hourly).
- **Changes vs `E6_tsmom_volnorm_12` (ONLY these two locked levers):**
  1. Lookback horizons: `{72, 168, 336, 720}h` → **`{168, 336, 720, 1440}h`** (`7d, 14d, 30d, 60d`).
  2. Buffer multiplier: `kappa_b = 4.0` → **`kappa_b = 6.0`** (`6.0 × 0.0025^(1/3) × 0.12^(2/3) = 0.198116`, i.e., `19.8%` of average active slot weight at `c_RT = 0.0025`, inside `[0.10, 0.40]` clip; `measured` arithmetic).
- **Everything else IDENTICAL verbatim to `E6_tsmom_volnorm_12`:**
  - Volatility denominator: **`sigma_{i,t}(720)`** and **`sigma_ann_{i,t}`** (kept identical to `E6` for direct comparability!).
  - Covariance shrinkage: **`lambda_cov = 0.10`**.
  - Portfolio operator: **`VolNorm(w_raw, Sigma_t^{(0.10)}, 0.12)`**, strictly `<= 1.0×` gross equity at trade time.
- **Exact warmup-compatible causal formula (`warmup_2020_12` = `744h`, `measured`):**
  Because the unsealed warehouse begins `2020-12-01 00:00Z` (`744h` prior to `2021-01-01 00:00Z`), `R_{i,t}(1440)` requires `1,440h` of same-epoch history (unavailable during the first `~29` days of Pre-training, fully populated for `100%` of eligible coins across Selection). Define eligibility `e_idxs` identically to `E6` **except** requiring `R_{i,t}(L)` valid for **all** `L ∈ {168, 336, 720}` (minimum history floor matching `E6`'s `720h` floor), and define the valid-horizon subset `H_{i,t} = {L ∈ {168, 336, 720, 1440} : R_{i,t}(L) valid}` (`|H_{i,t}| ∈ {3, 4}`):
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{|H_{i,t}|}\sum_{L \in H_{i,t}} \tanh\!\left(z^{(L)}_{i,t}\right)$$
  $$w^{\text{raw}}_{i,t} = \frac{s_{i,t}}{\sigma^{\text{ann}}_{i,t}}, \qquad w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
  *(For every bar where `R_{i,t}(1440)` is valid — including `100%` of mature coins throughout Selection — `|H_{i,t}| = 4`, an exact equal-weight average over `{168, 336, 720, 1440}h`! Report the fraction of active coin-days using `|H| = 4` vs `|H| = 3` in the Round 3 report.)*
- **Falsification / comparison test:** Standard survival gate (Sec 5.3) AND paired `168h` circular block bootstrap vs `E6_tsmom_volnorm_12` AND vs `E9_e6_weekly_rebal` on `LogG`, `NSR`, turnover reduction, transaction cost savings, `taker_2x` resilience, and Max DD / `P(DD>=30%, 12m)`.

---

## 5. Mandatory Metrics, Multiple-Testing Ledger (`trials.parquet`) & Decision / Ending Rules

### 5.1 Mandatory Round 3 Metrics & Diagnostics
All Round 1 & Round 2 mandatory metrics remain required: `net_log_growth_ann`, `net_return_pct`, `net_pnl_usdt` (conservation error `< 1e-9` USDT, `RT-P0-08`), `gross_sharpe`, `net_sharpe` (`168h` circular block bootstrap `B = 1,000`, `SEED_P2_BOOT = 20260201`, `95%` CI + `L95`), `realized_vol_ann`, `avg_gross_exposure`, `max_gross_exposure`, `pct_time_active`, `max_drawdown_pct`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `total_tx_cost_usdt` (`fees_usdt`, `spread_usdt`, `slippage_usdt`), `funding_usdt_drag` & `funding_income_usdt`, `price_actual_usdt`, `price_ideal_usdt`, `rounding_drag_usdt`, `p_dd30_12m` (`10,000`-path `168h` circular block-bootstrap MC, `SEED_P2_MC_DD = 20260202`, `8,760h` horizon, `25%` daily-loss breaker active inside every UTC day), `be_sr_log`, `dsr_running`, `n_trades`, `n_forced_close`, `n_breaker_trips`, `n_rejected_min_notional`, `fill_fallback_pct`, `fixed_cost_scenarios` (`$0/$2/$5/$10/$20/mo`), and nominal vs effective sample size (`T = 10,343h` vs `~61.6` independent `168h` blocks on Selection, `measured`).

**Additional Mandatory Round 3 Diagnostics:**
- `gross_minus_net_sr_gap` (`gross_sharpe - net_sharpe`) compared side-by-side against `E6`'s `0.7049` gap (`measured`).
- `pct_active_coin_days_4h` (for `E9b`: share of active coin-days using all `4` horizons `{168,336,720,1440}h` vs `3` horizons).
- **Paired `168h` circular block-bootstrap diffs** (`B = 1,000`, `SEED_P2_BOOT`, reporting `Δ net_log_growth_ann`, `Δ net_sharpe`, `95% CI`, `P(Δ > 0)`): **`(E9 - E6)`**, **`(E9b - E6)`**, and **`(E9b - E9)`** on Selection `acct_10k_top30`, `taker_1x` (and `taker_2x` point diffs!).
- Exact side-by-side table of `E6` (frozen R2 anchor), `E9`, and `E9b` across `taker_1x`, `taker_2x`, `maker_70` (info only), all `3` tracks (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5`), and Pre-training diagnostics (non-gating).

### 5.2 Cumulative Multiple-Testing Accounting (`research/trials.parquet`)
Current measured state of [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) prior to Round 3 (`measured`):
- **Total data rows:** **`1,782`** (`1,783` lines incl. header):
  - `phase2_round1, selection`: `567` raw unguarded audit rows (permanently preserved, **excluded** from sanitized DSR `K_nominal`).
  - `phase2_round1_sanitized, selection`: `567` rows (`63` Selection configs × `9` metrics).
  - `phase2_round2, pretrain`: `324` rows (`36` Pre-training configs × `9` metrics; **excluded** from Selection `K_nominal`).
  - `phase2_round2, selection`: `324` rows (`36` Selection configs × `9` metrics).
- **Cumulative sanitized Selection `K_nominal` entering Round 3:** **`63 + 36 = 99`** configs (`10` distinct non-null strategies, `90` non-null configs, `9` `E0` null configs; `measured`).
- **Round 2 empirical `K_eff` (`measured`):** `3.97` (`acct_10k_top30 taker_1x`), `6.32` (all `90` non-flat Selection).

**Round 3 Appending & DSR Rules (STRICT — NEVER reset `K`):**
- Append every Round 3 Selection config (**`+18` Selection configs** = `2 variants × 3 tracks × 3 cost regimes`; **`+162` rows**, `phase=phase2_round3`, `slice=selection`) **PLUS** Pre-training diagnostic configs (**`+18` Pre-training configs**; **`+162` rows**, `phase=phase2_round3`, `slice=pretrain`; excluded from Selection `K_nominal`).
- **Total appended rows:** **`+324`** → cumulative `trials.parquet` data rows = **`2,106`**.
- **Cumulative sanitized Selection `K_nominal`:** **`99 + 18 = 117`** configs (`12` distinct non-null strategies, `108` non-null configs, `9` `E0` null configs).
- **Primary `dsr_running`:** Deflated Sharpe Ratio (Bailey & López de Prado 2014, hourly units matched consistently, adjusting for sample skewness `γ_3` and excess kurtosis `γ_4`) computed over **ALL sanitized Selection configs** using **`K_nominal = 117`** (conservative primary).
- **Explicitly disclose alongside `K_nominal = 117`:** empirical **`K_eff`** (eigenvalue participation ratio `(Σλ)^2 / Σλ^2` of the sanitized Round 1 + Round 2 + Round 3 Selection hourly return correlation matrix) both for `acct_10k_top30 taker_1x` and across all `108` non-flat sanitized Selection configs!

### 5.3 Survival / Kill Gate (Selection, `acct_10k_top30`, `taker_1x`, `$0/mo` Infra)
Unchanged verbatim:
1. **`net_log_growth_ann > 0.0` AND `net_sharpe > 0.0`**, AND
2. **`p_dd30_12m < 0.05`** (or flagged **`PASS_NEEDS_VOL_CAL`** iff `gross_sharpe > 0.50` AND `net_log_growth_ann > 0.0`), AND
3. **Strictly NOT dominated by `E0_no_trade`**.
- Any variant with `net_log_growth_ann <= 0.0` on Selection (`acct_10k_top30`, `taker_1x`) is permanently marked **`KILLED`** in `trials.parquet`.

### 5.4 Material Improvement Bar vs Round 2 Anchor `E6` & Hard End of Phase 2
- **Round 2 anchor (`E6_tsmom_volnorm_12`, Selection, `acct_10k_top30`, `taker_1x`, `measured`):**
  - `NSR = +1.1586` → **`+0.15` bar: `NSR >= +1.3086`** (`1.1586 + 0.15`)
  - `LogG = +0.152258` (`+0.1523`) → **`+0.02` bar: `LogG >= +0.172258` (`+0.1723`)** (`0.152258 + 0.02`)
- **Strict material improvement:** **`pass_nsr_bar (NSR >= +1.3086) AND pass_logg_bar (LogG >= +0.1723)`**. Report **both** individual bars (`pass_nsr_bar`, `pass_logg_bar`) AND the strict `AND` flag transparently!
- **Phase 2 Termination Rule (UNCONDITIONAL):** **Phase 2 ENDS immediately after Round 3 regardless of outcome** — whether a Round 3 variant beats `E6`, ties it, or both fall short. Proceed straight to independent Phase 2 verification + Red Team review, then Phase 3.
- **"No improvement over `E6`" / "No tradable edge surviving multiple testing"** are both **valid, successful scientific results**. Never weaken a test.

---

## 6. Independent Verification & Governance

1. **Author ≠ Verifier:** Whoever runs Round 3 does **not** certify their own outputs. The Statistician independently reruns `run_phase2_round3.py` (or equivalent) and spot-checks raw unsealed OHLCV/funding/PnL calculations against `data/unsealed_panel/` and `research/trials.parquet`.
2. **No Final-Slice Touches:** Gap 2 + Final (`>= 2023-12-18 00:00:00 UTC`) remain **strictly sealed**.
3. **Immutability:** Once hashed in `phase2_round3_prereg.sha256`, this document is immutable; any mismatch invalidates Round 3 results until audited.

---

## 7. Lock Integrity Check (SHA-256 Verification)

The canonical SHA-256 digest of this file is stored externally in [phase2_round3_prereg.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_prereg.sha256) and verified via:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase2\phase2_round3_prereg.md"
```
