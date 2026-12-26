# Phase 1 Pre-Registration — Red-Team Loader Closure & Synthetic Pipeline Proofs

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 1 pipeline, loader, or synthetic test code executes  
**Lock Timestamp (UTC):** `2026-12-25` (`measured` orchestrator dispatch timestamp `2026-12-25T06:39:31Z`)  
**Target Workspace Artifacts:** `research/phase1/` (plus read-only references to `research/phase0/` and unsealed cached archives)  
**Canonical Split Reference:** [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) Sec 2 (**amended by `RT-P0-05` `25h` open-time purge buffer below**)  
**Red-Team Queue Reference:** [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md) (`RT-P0-04`–`RT-P0-10`)  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`** (exact arithmetic, calendar computation, or previously verified Phase 0 snapshot/audit cited verbatim), **`sourced (<link/ref>)`**, or **`assumed`** (owner decision, planning parameter, simulation parameter, or cost scenario).

> **Multiple-Testing Log Exclusion (`research/trials.parquet`):** Phase 1 Red-Team loader closure tests (`RT-P0-04`–`RT-P0-10`) and the `4` synthetic pipeline proofs (`no-signal`, `planted-signal`, `deliberate-leak`, `position-rule`) are **deliberately NOT logged in [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)**. `trials.parquet` is strictly reserved for real-data edge, feature, model, and execution variants evaluated in Phase 2+ (DSR / `K_nominal` / `K_eff` accounting). Polluting `trials.parquet` with zero-alpha engineering/synthetic validation tests would distort real multiple-testing penalties.

---

## 1. Standing Owner Decisions (Locked for Phase 1+)

1. **Open Interest (`OI`) Exclusion (`assumed` owner scope decision, triggered by `measured` Phase 0 gap):** Exclude `OI` (`daily/metrics/`) from global v1 features because `11 / 12` (`91.7%`, `measured` [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md)) early-2021 majors start `2021-12-01` (missing `51.54%` of Pre-training, `measured` [census_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/census_report.md#L184)). OI is isolated to a separate `2021-12+` experimental branch (out of scope for Phase 1).
2. **Account Sizing, Leverage, Fee Tier, Universe & Infrastructure (`assumed` owner constraints; fees `sourced`):**
   - Primary account: **`ACCOUNT_SIZE_USDT = 100`** (`assumed` owner input).
   - Comparison accounts (always reported alongside primary): **`1,000` USDT** and **`10,000` USDT** (`assumed` owner inputs).
   - Leverage cap: **`<= 1.0×` equity** total post-rounding gross exposure (hard rule; zero leverage allowed to force minimum orders to fit).
   - Fee base case (`sourced`: [Binance fee schedule](https://www.binance.com/en/fee/feeSchedule), [Binance Futures FAQ](https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231)): VIP 0, no BNB discount, **all fills taker at `0.0500%/side` (`5.0 bps/side` = `10.0 bps` round-trip)** plus spread and slippage.
   - Universe tracks: alt-only **`N = 3–5`** live-feasible subset with quantized minimum order **`<= $6.00`** (`|a| >= 0.30` at `$20` slot; `492 / 510` pure-crypto coins pass, `measured` [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md)), reported alongside the **`N = 30`** research universe.
   - Fixed infrastructure scenarios (`assumed` cost scenarios; API = `$0/mo` `sourced`: [Binance USDS-M Futures API docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)): **`$0/mo` local PC baseline**, **`$5/mo`**, **`$10/mo`**, and **`$20/mo` VPS scenarios**, plus **`$2/mo` local PC always-on electricity sensitivity**.
3. **Extended `25h` Open-Time Purge Gap (`RT-P0-05`, `measured` UTC arithmetic):** Extend the effective purge buffer from `24h` to **`25h` of `open_time`** prior to each inter-slice boundary so that `P_bar_{t+24}` (averaged over minutes `+1..+5` after candle close `t + 25h`) terminates strictly before the next slice or gap boundary.

---

## 2. Canonical Split Boundaries & `25h` Purge Enforcement (`RT-P0-05`)

Inherited from [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md#L33-L45) (`71` complete months `2021-01`–`2026-11`, `2,160` days, `51,840` hourly bars, `measured`) with the **locked `RT-P0-05` `25h` open-time buffer**:

| Slice | Status | Start `open_time` (UTC, inclusive) | Raw Slice End `open_time` (UTC, inclusive) | Last Valid `h=24` `open_time` (UTC, inclusive) | Latest `P_bar_{t+24}` Timestamp Used | Hours (`measured` raw) |
| --- | --- | --- | --- | --- | --- | ---: |
| **Pre-training** | Unsealed | `2021-01-01 00:00` | `2022-10-10 23:00` | **`2022-10-09 22:00`** | `2022-10-10 23:05 UTC` (strictly `<` Gap 1 `2022-10-11 00:00`) | `15,552` (`648 d`) |
| **Purge Gap 1** | **Excluded** | `2022-10-11 00:00` | `2022-10-11 23:00` | — | — | `24` (`1 d`) |
| **Selection** | Unsealed (post-prereg) | `2022-10-12 00:00` | `2023-12-17 23:00` | **`2023-12-16 22:00`** | `2023-12-17 23:05 UTC` (strictly `<` Gap 2 `2023-12-18 00:00`) | `10,368` (`432 d`) |
| **Purge Gap 2** | **Excluded + Sealed** | `2023-12-18 00:00` | `2023-12-18 23:00` | — | — | `24` (`1 d`) |
| **Final** | **SEALED** | `2023-12-19 00:00` | `2026-11-30 23:00` | — | — | `25,872` (`1,078 d`) |

**Strict boundary arithmetic (`measured`):**
- Effective buffer between last valid `h = 24` `open_time` and next purge-gap start = **`26h`** of bar opens (`22:00` → next day `00:00` is `26` hours later; `25` excluded bar opens: `23:00` of day `D-1` through `23:00` of day `D` = **`25` hourly bars** buffered before the gap, matching `RT-P0-05` verbatim: `2022-10-09 22:00 UTC` and `2023-12-16 22:00 UTC`).
- For `h ∈ {1, 4, 24}`, any bar with `open_time` where `open_time + (h + 1)h + 5m >= gap_start_utc` is masked out from targets, losses, and replay memory.
- **Sealed boundary cutoff (runtime hard block):** Any non-metadata read/query touching `timestamp >= 2023-12-18 00:00:00 UTC` (Gap 2 + Final) **MUST** raise `SealedSliceError`.
- **Phase 1 rule:** Zero real-data return, Sharpe, alpha, or strategy backtest runs on Pre-training, Selection, or Final. Real archive reads in Phase 1 are strictly restricted to unsealed (`< 2023-12-18 00:00 UTC`) loader/integrity verification tests (`RT-P0-04`, `RT-P0-09`, `RT-P0-10`). **Note on sealed-date `RT-P0` examples:** Counterexamples originally observed on sealed dates (`PUMPUSDT 2025-06..07`, `AERGOUSDT 2025-03..04`, `2024-10-28 20:00 UTC`, `AIAUSDT 2025-12`, `ALPACAUSDT 2025-05`, `BANKUSDT`/`BSBUSDT`/`COTIUSDT`/`DEXEUSDT 2026`) are **NOT** read from raw price data in Phase 1; they are reproduced via **deterministic synthetic fixtures** matching the exact Phase 0 metadata specs, while real-archive tests execute exclusively on **unsealed** cached zips.

---

## 3. Immutable Random Seeds

All Phase 1 synthetic generators, block bootstraps, leakage injectors, fuzz tests, and loader tests MUST use these exact, immutable seeds (`assumed` locked constants):

```text
SEED_NULL       = 20260101
SEED_PLANTED    = 20260102
SEED_LEAK       = 20260103
SEED_POSRULE    = 20260104
SEED_RT_LOADERS = 20260105
```

Sub-streams (e.g., bootstrap resamples, coin-level noise, fixture ordering) must be derived deterministically via `numpy.random.SeedSequence(SEED_*)` (or equivalent documented deterministic split), never from wall-clock time, OS entropy, or hash randomization.

---

## 4. Exact Automated Closure Criteria for `RT-P0-04` through `RT-P0-10`

Each finding in [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md) closes **only** when its automated test passes **`100%`** (`0` failures) in the Phase 1 test suite and is independently rerun and verified by the Statistician against raw unsealed caches / deterministic synthetic fixtures (`SEED_RT_LOADERS = 20260105`).

### `RT-P0-04` — Contract Epoch Splitting (`(symbol, contract_epoch)`)
- **Rule:** Split tickers into distinct `(symbol, contract_epoch)` entities (integer epoch `0, 1, 2, ...`) at **every**:
  1. active-trading halt **`>= 24h`** (`volume == 0` or missing bar span `>= 24` consecutive hourly timestamps inside `[first_active, last_active]`), OR
  2. `*SETTLED` archive boundary / `exchangeInfo.onboardDate` migration boundary.
- **Required behavior:**
  - Force-close any open position at the last active bar prior to the halt/migration boundary paying VIP 0 taker fee (`5.0 bps/side` + spread/slippage).
  - Enforce a fresh **`60`-day (`1,440h`)** burn-in for each new `contract_epoch` before eligibility.
  - Guarantee **zero** cross-epoch returns, rolling volatility windows, features, targets, or replay-memory sequences.
- **Required automated tests (`0` failures):**
  - **Cached unsealed archives (`< 2023-12-18 00:00 UTC`):** `BNXUSDT` (`21d` gap `2023-01-31..02-22`, `measured` [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/red_team_review.md#L64)), `CVCUSDT` (`2022-11-29+`, `measured`), `TLMUSDT` (`293d` gap, `measured`), `ICPUSDT` (`108d` gap, `measured`). Confirm epoch increment, forced close with taker fee, `1,440h` burn-in mask, and `0` cross-epoch rows.
  - **Synthetic halt fixtures (`SEED_RT_LOADERS`):** exact **`19d`** (mirroring `AERGOUSDT`), **`26d`** (mirroring `PUMPUSDT`), and exact **`24h`** halt (vs **`23h`** negative control that MUST NOT split the epoch).

### `RT-P0-05` — `25h` Open-Time Purge Buffer & Runtime `SealedSliceError`
- **Rule:**
  - Pre-training last valid `h = 24` `open_time`: **`2022-10-09 22:00:00 UTC`** (so `2022-10-09 23:00:00 UTC` and later are masked for `h = 24`).
  - Selection last valid `h = 24` `open_time`: **`2023-12-16 22:00:00 UTC`** (so `2023-12-16 23:00:00 UTC` and later are masked for `h = 24`).
  - `h = 1` and `h = 4` targets obey the same strict `P_bar_{t+h}` (`+1..+5m`) end-time `< gap_start_utc` predicate.
- **Required automated tests (`0` failures):**
  - Boundary unit test verifying `open_time = 2022-10-09 22:00 UTC` and `2023-12-16 22:00 UTC` are **accepted**, while `2022-10-09 23:00 UTC`, `2022-10-10 23:00 UTC`, `2023-12-16 23:00 UTC`, and `2023-12-17 23:00 UTC` are **rejected/masked** for `h = 24`.
  - Runtime seal guard raises **`SealedSliceError`** on any non-metadata access requesting `timestamp >= 2023-12-18 00:00:00 UTC` (including `1m` sub-bar lookups at `2023-12-18 00:01 UTC`, `2023-12-19 00:01 UTC`, and `2026-11-30 23:00 UTC`), while allowing strictly schema/metadata-only flag checks where explicitly permitted.

### `RT-P0-06` — Quote Staleness Gate, L2 Depth Sweep & Regime-Dependent Spread/Slippage
- **Rule:**
  - Quote staleness gate: reject any quote with `abs(quote_time - ref_time) > 5.0 s` (`5,000 ms`, `assumed` safety limit) by raising **`StaleQuoteError`**.
  - L2 depth sweep check: whenever order notional exceeds **`25%`** of L1 touch notional (`bid_qty * bid` or `ask_qty * ask`), compute exact multi-level VWAP sweep slippage across L2 depth levels (fail closed if L2 depth is absent or insufficient to fill the order).
  - Cost model: apply VIP 0 taker fee **`5.0 bps/side`** (`sourced`) **plus** half-spread and slippage with configurable regime multipliers **`1×` / `3×` / `5×`** on spread/slippage **plus** volatility-scaled slippage term (`k_vol * σ_1h_or_ann * sqrt(notional / depth)` or documented linear-in-vol baseline).
- **Required automated tests (`0` failures):**
  - Replaying the Dec 24 snapshot staleness lags (`measured` [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/red_team_review.md#L76-L78): `8.30h` `exchangeInfo`, `71 min` `ticker_prices`, `12.5 min` `bookTicker`) **MUST** raise `StaleQuoteError` (`3 / 3` rejected); fresh quote at `<= 5,000 ms` passes (`5,001 ms` raises).
  - `ZEC` counterexample (`$57` L1 bid, `$20` sell = **`35.09%`** of L1 touch `> 25%`, `measured`): triggers L2 sweep branch and yields strictly worse execution price than L1 touch (whereas `$10` sell = `17.54% <= 25%` stays at L1).
  - Monotonicity check: all-in RT cost strictly increases across `1× < 3× < 5×` multipliers and increases with volatility stress.

### `RT-P0-07` — Exact `Decimal` Floor-to-Step Rounding & Rolling Shrinkage `Σ_t`
- **Rule:**
  - Use exact **`decimal.Decimal`** arithmetic (`ROUND_FLOOR`) for quantity quantization: `qty_exec = floor(target_qty / step_size) * step_size`, respecting `effective_step = max(lot_step, mkt_lot_step)` and `effective_min_qty = max(lot_min_qty, mkt_lot_min_qty)`.
  - Reject (return `qty_exec = 0`) whenever `qty_exec * price < min_notional` OR `qty_exec < effective_min_qty`.
  - Compute portfolio risk scaling multiplier `m_t` using a causal rolling diagonal-shrinkage covariance estimator `Σ_t` (no look-ahead; strictly positive definite).
  - Enforce post-rounding no-leverage cap: `sum(|qty_i| * price_i) / equity <= 1.0 + 1e-12`.
- **Required automated tests (`0` failures, exact to `1e-4` USD / `0.01` pct-pt unless stated):**
  - Reproduces **`ZEC @ $7.60` exact floor error = `7.84%`** (`full_step = 10.24%` vs `half_step = 5.12%`, `measured` [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md)) and **`HYPE` exact floor error = `8.55%`** (`measured`).
  - Reproduces **`BTCUSDT` min valid quantized order = `$99.31`** (`$99.3107` exact Phase 0 snapshot value, `2` steps, `measured`).
  - Reproduces **`0 / 5` tradable** on `100 USDT` at `σ_i = 100%, ρ = 0.70, N = 5` (`|a| = 0.229`, `$4.59`/slot, `measured` arithmetic / `assumed` vol-corr).
  - `100%` of simulated orders respect `min_notional`, `effective_min_qty`, exact `step_size` divisibility, and `<= 1.0×` gross exposure.

### `RT-P0-08` — Turnover- & Quantization-Adjusted Break-Even SR + Full Net Reporting
- **Rule:**
  - Compute closed-form annualized log-growth break-even Sharpe ratio:
    $$\text{BE\_SR}_{\log} = \frac{\text{fixed\_drag}_{\text{yr}} + \text{turnover\_drag}_{\text{yr}} + \text{rounding\_drag}_{\text{yr}} + \text{funding\_drag}_{\text{yr}}}{\sigma} + \frac{1}{2}\sigma$$
    (all drags expressed as annual fractional equity loss; `σ` = annualized portfolio volatility fraction).
  - Report **both** `USDT` and `%` net PnL after subtracting: VIP 0 taker fees, spread, slippage, floor-to-step rounding drag, funding payments, and fixed infrastructure costs (`$0`, `$5`, `$10`, `$20`/mo VPS + `$2/mo` local PC electricity sensitivity).
- **Required automated tests (`0` failures, tolerance `±0.01` SR):**
  - Reproduces exact **`RT-P0-08`** arithmetic (`measured` arithmetic, `assumed` `σ = 0.20`, `top5_prereg_100`):
    - **`52×/yr` RT** (`11.3–25.0 bp`): **`BE_SR_log = 0.39–0.75`** (`$0/mo`), **`3.50`** (`$5/mo`, `15.3 bp`).
    - **`104×/yr` RT** (`11.3–25.0 bp`): **`BE_SR_log = 0.69–1.40`** (`$0/mo`), **`3.90`** (`$5/mo`, `15.3 bp`).
    - **`260×/yr` RT** (`11.3–25.0 bp`): **`BE_SR_log = 1.57–3.35`** (`$0/mo`), **`5.09`** (`$5/mo`, `15.3 bp`).
    - **`$2/mo` PC electricity** on `$100` (`24%/yr`): adds exactly **`+1.20` SR** (`0.24 / 0.20`).
  - Accounting conservation test: `gross_pnl_usdt - (fees + spread + slippage + rounding_drag + funding + fixed_cost) == net_pnl_usdt` within `1e-9` USDT.

### `RT-P0-09` — Funding Timestamp Snapping, `Δcalc_time` Interval & Explicit Missing-Data Masking
- **Rule:**
  - Snap every `calc_time` within **`±1,000 ms`** to the exact nearest UTC hour (`HH:00:00.000 UTC`). Flag any timestamp deviating **`> 1,000 ms`** (raise or quarantine to anomaly log; never silently drop or mis-join).
  - Derive funding interval **`interval_h` strictly from `Δcalc_time`** between consecutive snapped unique timestamps — **NEVER** from the CSV `funding_interval_hours` column. Hourly funding rate accrual = `last_funding_rate / interval_h`.
  - Explicitly mask missing `fundingRate`, `markPriceKlines/1h`, or `premiumIndexKlines/1h` symbol-months as **`NaN` / `tradable = False`** — **NEVER** zero-fill.
- **Required automated tests (`0` failures):**
  - Synthetic jitter & mismatch fixtures (`SEED_RT_LOADERS`): `±47 ms` snaps cleanly; `±1,001 ms` flagged; `Δ=3h` vs CSV `4h`, `Δ=8h` vs CSV `4h`, `Δ=1h` vs CSV `4h`, `Δ=2h` vs CSV `4h`, and `6h` interval all derive exact `interval_h` from `Δcalc_time` (`0` reliance on CSV column).
  - Cached unsealed archives (`< 2023-12-18 00:00 UTC`): **`FTTUSDT 2022-11-14`** (`6h` interval detected), **`SOLUSDT 2022-11`** (`2h` crisis interval detected — `98` payments, `measured` [census_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/census_report.md#L168)), `<= 47 ms` jitter snapping verified across unsealed zips (`0` dropped payments).
  - Missing-month mask: **`ICPUSDT 2021-08..11`** (unsealed, `measured` `404` on daily fallback) explicitly produces `NaN` funding and `tradable = False` (`0` zero-fills). *(Note: Phase 0 noted `8 / 2,130` missing top-30 funding symbol-months pre-`k=30d`, `9 / 2,130` including post-delisting `LUNAUSDT 2022-06` which `RT-P0-10`'s `k <= 3d` filter excludes; both documented.)*

### `RT-P0-10` — `daily/klines/` Patch, Causal `k <= 3d` Recency Filter & Hard Frozen-Bar Masking
- **Rule:**
  - Patch missing Pre-training `1h` bars for **`2022-02-26..28`** (`72h`, `12` top-30 syms, `measured`) and **`2022-04-01..02`** (`48h`, `15` top-30 syms, `measured`) from `data.binance.vision/data/futures/um/daily/klines/` cached locally under **`data/cache/1h_daily_patch/`** (unsealed Pre-training only).
  - After patching, enforce a strictly causal **`k <= 3d` (`72h`)** active-trading (`volume > 0`) recency filter at month start `M_start` (`last_active_vol_gt_0 >= M_start - 72h`).
  - Hard-mask every frozen bar (`volume == 0` OR `O == H == L == C` with `trades == 0`) from returns, volatility estimation, target labels, and replay memory (never emit fake `0.0` returns).
  - Force-close any open position on halt onset (paying VIP 0 taker fee + spread/slippage).
- **Required automated tests (`0` failures):**
  - Unsealed Pre-training patch test: `data/cache/1h_daily_patch/` fills the `2022-02-26..28` and `2022-04-01..02` gaps (`1,584` missing bars recovered or explicitly accounted if symbol absent on S3, `measured` Phase 0 count).
  - Unsealed causal `k <= 3d` filter test: excludes **`2022-06 LUNAUSDT`** (delisted `2022-05-12`, `measured`) and **`2022-12 FTTUSDT`** (delisted `2022-11-14`, `measured`) while retaining actively traded coins.
  - Synthetic frozen-bar fixtures (`SEED_RT_LOADERS`): single exchange-wide `vol == 0, trades == 0, O==H==L==C` bar (mirroring `2024-10-28 20:00 UTC` pattern without touching sealed data) and sustained mid-life freeze (`491 / 744` bars, mirroring `AIAUSDT 2025-12` pattern) assert `0` fake zero returns in return/vol arrays, `0` frozen entries in replay memory, and forced position close on halt onset.

---

## 5. Locked Numeric Pass/Fail Thresholds — 4 Synthetic Pipeline Proofs

### 5.1 Shared Synthetic Environment Specification (`assumed` testbed parameters)
- **Universe:** **`N = 10`** correlated perpetual contracts (all-coin portfolio metrics use `N = 10`; `100 USDT` feasibility/reporting additionally runs a fixed **`3–5` coin** alt subset using realistic `exchangeInfo`-style filters).
- **Length & Split:** **`T = 4,320`** hourly bars (`180` calendar days = `6` months), split **`2,160` train (`90 d`) / `2,160` OOS (`90 d`)** with causal target masking so no train target reads past bar `2,159` (`h`-bar boundary mask matching `RT-P0-05` convention).
- **Statistical Inference:** **Circular block bootstrap** with block length **`L = 168h` (`7` days)** and **`B = 1,000`** resamples (jointly resampling cross-coin vectors at each drawn hour index to preserve cross-coin correlation `ρ` and weekly temporal dependence).
- **Significance Level:** `α = 0.05` (`95%` confidence intervals / bounds as specified per test below).
- **Target Horizons & Quantiles (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) Sec 5.2, 6.1):**
  - `H = {1, 4, 24}` hours
  - `Q = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)` (`|Q| = 7`)
  - Weights `ω = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)` (`sum = 1.000`)
- **Annualization:** `8,760` hourly bars/year (`365 × 24`; `assumed` 24/7 crypto convention).
- **Cost & Account Reporting:** Primary `100 USDT` (`3–5` coin subset) + `1,000 USDT` + `10,000 USDT` (`N = 10`); VIP 0 taker `5.0 bps/side` (`10.0 bps` RT, `sourced`) + spread/slippage + `Decimal` floor-to-step rounding + fixed-cost scenarios (`$0/$5/$10/$20/mo` + `$2/mo` electricity).
- **Unconditional Quantile Baseline:** Empirical training-slice quantiles of `y_{t,h}` (`t` strictly in train `0..2,159`), held constant across OOS.

---

### 5.2 Test 1 — No-Signal Proof (Null World, `SEED_NULL = 20260101`)
**Data Generating Process (`assumed`):** Pure null world — zero conditional predictability across all `N = 10` coins and all horizons `h ∈ H`; realistic crypto nuisance structure (GARCH-like vol clustering, fat tails, cross-coin correlation, `1m` `P_bar` sub-bars with bid-ask bounce noise). Features and model pipeline run identically to Test 2 (fit strictly on train `0..2,159`, evaluated strictly on OOS `2,160..4,319`).

**Locked Pass Thresholds (ALL `4` must pass; `0` tolerance):**

| # | Metric (OOS, `h = 4h` primary) | Locked Pass Condition | Bootstrap Spec |
| --- | --- | --- | --- |
| `1a` | Directional hit rate | **`∈ [0.485, 0.515]`** | Point estimate |
| `1b` | Mean cross-sectional / pooled IC | **`|mean_IC| < 0.015`** **AND** two-sided `95%` CI contains **`0.0`** | `168h` block, `B = 1,000` |
| `1c` | Pinball skill vs unconditional baseline (`pinball_base - pinball_model`) | One-sided `95%` lower bound **`<= 0.0`** | `168h` block, `B = 1,000` |
| `1d` | Net-of-cost annualized Sharpe (`10,000 USDT`, VIP 0 taker `0.10%` RT + spread) | One-sided `95%` lower bound **`<= 0.0`** **AND** point net Sharpe **`<= 0.50`** | `168h` block, `B = 1,000` |

*(Also report `100 USDT` [`3–5` coin] and `1,000 USDT` net USDT & % PnL across `$0/$5/$10/$20/mo` + `$2/mo` electricity as mandatory diagnostics.)*

---

### 5.3 Test 2 — Planted Weak Signal Proof (`SEED_PLANTED = 20260102`)
**Data Generating Process (`assumed`):** Strictly causal linear-in-features weak signal planted onto `h = 4h` normalized return with **`target_IC ≈ 0.07`** (`~53–54%` directional hit rate), layered over:
- GARCH volatility clustering
- Student-*t* innovations with **`df = 5`**
- Cross-coin correlation **`ρ ≈ 0.65`**
- Synthetic flash crashes
- Synthetic `1m` **`P_bar`** sub-bars (`+1..+5m` post-close execution proxy)

**Locked Pass Thresholds (ALL `5` must pass; `0` tolerance):**

| # | Metric (OOS, `h = 4h` primary) | Locked Pass Condition | Bootstrap Spec |
| --- | --- | --- | --- |
| `2a` | `mean_IC` | **`> 0.030`** **AND** one-sided `95%` lower bound **`> 0.0`** | `168h` block, `B = 1,000` |
| `2b` | Directional hit rate | **`> 0.515`** **AND** one-sided `95%` lower bound **`> 0.500`** | `168h` block, `B = 1,000` |
| `2c` | Pinball skill (`pinball_base - pinball_model`) | One-sided `95%` lower bound **`> 0.0`** | `168h` block, `B = 1,000` |
| `2d` | Gross annualized Sharpe (before costs) | **`> 1.00`** **AND** one-sided `95%` lower bound **`> 0.0`** | `168h` block, `B = 1,000` |
| `2e` | Net-of-cost annualized log growth (`10,000 USDT`, base VIP 0 taker + spread) | **`> 0.0`** at **`$0/mo`** **AND** **`> 0.0`** at **`$5/mo` VPS** | Point net log growth |

**Mandatory secondary reporting (informational, NOT altered to pass/fail):** Exact USDT and `%` net returns, rounding drag, turnover, and `BE_SR_log` for **`100 USDT` (`3–5` coin subset)** and **`1,000 USDT`** across `$0/$5/$10/$20/mo` VPS + `$2/mo` electricity.

---

### 5.4 Test 3 — Deliberate-Leak Canary (`SEED_LEAK = 20260103` on `SEED_NULL` Data)
**Setup:** Run against the exact `SEED_NULL` dataset from Test 1 (`SEED_LEAK` governs any canary-injection RNG). Inject `3` canonical look-ahead bugs independently:
- **(a) Feature-shift leak:** 1-bar future return leaked into feature `r_1h`.
- **(b) Execution-fill leak:** Candle-close fill (`P_t`) substituted for delayed `1m` proxy (`P_bar_t`, capturing synthetic bid-ask bounce).
- **(c) Scaler leak:** Full-sample (train + OOS) future standard deviation scaling instead of strictly causal / train-only scaling.

**Locked Pass Thresholds (ALL `3` must pass; `0` tolerance):**

| # | Check | Locked Pass Condition |
| --- | --- | --- |
| `3a` | Automated causality / leakage detector | Raises **`LeakageDetectedError`** on **all `3 / 3`** leaked pipelines (`a`, `b`, and `c`) |
| `3b` | Empirical canary magnitude on leaked feature run `(a)` | Produces inflated OOS **`mean_IC > 0.20`** **AND** OOS directional hit rate **`> 0.60`** |
| `3c` | Clean pipeline control on identical `SEED_NULL` data | Passes causality detector (**`0` alerts**) **AND** reproduces Test 1 null metrics **identically** (tolerance `1e-12` for floats) |

---

### 5.5 Test 4 — Position-Rule & Risk-Breaker Invariants (`SEED_POSRULE = 20260104`)
**Setup:** Fuzz **`10,000` random states** plus deterministic stress cases (flash crashes, extreme vol spikes, tight/binding `LOT_SIZE`/`MIN_NOTIONAL` rounding across `100`, `1,000`, and `10,000 USDT`, and extreme model signals `e_t = ±100`).

**Locked Pass Threshold: `100.0%` pass rate (`0` violations out of `10,000` random states + all stress cases) on ALL `8` invariants:**

| # | Invariant | Exact Mathematical / Algorithmic Predicate |
| --- | --- | --- |
| `4.1` | Flat entry gate | `a_{t-1} == 0` and `|e_t| * H <= c_t` ⇒ **`a_t == 0`** |
| `4.2` | Flat sign discipline | `a_{t-1} == 0` and `a_t != 0` ⇒ **`sign(a_t) == sign(e_t)`** |
| `4.3` | Monotonic band movement | `a_t` moves monotonically toward `m_t`-scaled target `\tilde{a}_t(m_t)` inside no-trade band `b_t`: never overshoots `\tilde{a}_t(m_t)` and never moves away from `\tilde{a}_t(m_t)` (pre-rounding, before external breaker) |
| `4.4` | Portfolio risk cap | **`(1 / N) * sqrt(a_t^T Σ_t a_t) <= σ_target + 1e-9`** whenever feasible (`m_t >= 1` per [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) Sec 5.3) |
| `4.5` | Hard bounds & no-leverage cap | **`|a_{i,t}| <= 1.0`** for every coin `i`, **AND** post-rounding **`sum(|qty_i| * price_i) / equity <= 1.0 + 1e-12`** across **`100`**, **`1,000`**, and **`10,000` USDT** |
| `4.6` | Quantile non-crossing | **`q_02 <= q_10 <= q_25 <= q_50 <= q_75 <= q_90 <= q_98`** at every `(t, i, h)` state |
| `4.7` | Exact `Decimal` rounding & min-order compliance | Every non-zero `qty_i` satisfies `Decimal` floor-to-step divisibility (`qty_i % effective_step == 0`), `qty_i * price_i >= min_notional`, and `qty_i >= effective_min_qty` (i.e., `>= smallest_valid_order_usdt`) |
| `4.8` | External `25%` daily-loss breaker (outside model) | Hitting **`-25.0%`** intraday UTC equity drawdown forces immediate **`0`** exposure across all coins and blocks **all** new orders for the remainder of the UTC day regardless of extreme model signals (**`e_t = ±100`**) |

*(Note on `4.3` vs `4.4`/`4.5`/`4.7`: check `4.3` on the exact `m_t`-scaled continuous rule output `a_t` before `Decimal` floor quantization and external breaker override; check `4.5`/`4.7` post-rounding; check `4.8` at the outer risk-wrapper layer.)*

---

## 6. Governance, Bug-Fix Cap & Phase Boundaries

1. **Immutability After Locking:** All seeds (`Sec 3`), split/purge boundaries (`Sec 2`), `RT-P0-04`–`RT-P0-10` closure predicates (`Sec 4`), and numeric pass/fail thresholds (`Sec 5`) are **immutable** once this file is written and hashed. Changing any threshold, seed, or test definition to turn a `FAIL` into a `PASS` is **strictly prohibited**.
2. **Bug-Fix Attempt Cap (`3` max):** Each test (`RT-P0-04`..`RT-P0-10` and Tests `1`–`4`) is permitted at most **`3` bug-fix attempts** (`assumed` governance rule). Every attempt **must** be appended to `research/phase1/attempt_log.md` with: timestamp (UTC), test ID, attempt number (`1/3`, `2/3`, `3/3`), exact root cause, diff/file modified, and rerun outcome.
3. **`FAIL` Is a Valid Outcome:** If a test fails after `3` documented bug-fix attempts, Phase 1 reports **`FAIL`** and halts for council/owner review — never weaken a threshold or mask a failure.
4. **Independent Verification Rule:** Authors of Phase 1 loader/pipeline scripts do **not** verify their own outputs. The Statistician independently reruns all Phase 1 tests from a clean start and spot-checks outputs against raw unsealed caches and deterministic fixtures.
5. **Sealed Final Slice Prohibition:** Gap 2 + Final (`>= 2023-12-18 00:00 UTC`) remains **strictly sealed** (zero returns, zero prices, zero plots, zero debugging). Any inadvertent breach triggers an immediate stop and escalation.
6. **Phase 2 Prohibition:** Phase 2 (real-data feature/edge/baseline exploration on Pre-training + Selection) is **strictly prohibited** until Phase 1 closes with verified `PASS` across `RT-P0-04`–`RT-P0-10` and Tests `1`–`4` (and explicit Red Team closure + owner go-ahead).

---

## 7. Lock Integrity Check (SHA-256 Verification)

Because a document cannot contain its own SHA-256 digest without modifying itself, the canonical lock hash is computed **externally** immediately after creation and recorded in `research/phase1/phase1_preregistration.sha256` (or verified directly during clean-start reproduction) using PowerShell:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase1\phase1_preregistration.md"
```

Any discrepancy between the recorded lock hash and the file on disk invalidates Phase 1 results until audited and reconciled.
