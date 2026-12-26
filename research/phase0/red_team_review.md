# Phase 0 Independent Red Team Review

**Reviewer:** Red Teamer (strict isolation — Phase 0 artifacts & code only; did NOT read `research/round1/*` or `docs/DECISIONS.md`)  
**Date (UTC):** `2026-12-24` (`measured`)  
**Seal Compliance:** **CLEAN** — zero prices, returns, volatility, Sharpe, correlations, `last_funding_rate` values, or OI values read or computed on Purge Gap 2 + Final (`2023-12-18 00:00 UTC` – `2026-11-30 23:00 UTC`).  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<link>)`**, or **`assumed`**.

---

## Executive Verdict & Exit Readiness

> **CLOSURE CHECK UPDATE (`2026-12-24`, post-fix independent verification):**
> - **Phase 0 Close Blockers (`RT-P0-01`, `RT-P0-02`, `RT-P0-03`): ALL `3 / 3` CLOSED** (`verify_phase0.py`: `26 PASS / 0 FAIL / 1 INFO`, plus independent `rt_closure_check.py`).
> - **Cleanups (`RT-P0-11`, `RT-P0-12`, `RT-P0-13`, `RT-P0-15`): ALL `4 / 4` CLOSED.**
> - **Phase 0 Close Verdict:** **`PASS — Ready to close Phase 0 & present to owner`** (all Phase 0 census/feasibility numbers verified exact and seal-clean; `0` open Phase 0 Close blockers).
> - **Before Phase 1/2 Verdict:** **`HOLD`** — **`7 BLOCKING`** loader/split/execution items remain **OPEN** (`RT-P0-04` through `RT-P0-10`, plus `RT-P0-02`'s disclosed `k = 30d` trade-off requiring a causal **`k <= 3d`** recency filter after patching `2022-02-26..28` from `daily/klines/`).

- **Current Status Totals (`16` total):** **`7 CLOSED`** (`3` Phase 0 Close blockers + `4` non-blocking cleanups) / **`9 OPEN`** (`7 BLOCKING — Before Phase 1/2`, `2 NON-BLOCKING`).
- **Note on `RT-P0-02` `k = 30d` trade-off (`measured`):** Replacing global `last_active_1d >= M_start` with causal trailing-30d `vol > 0` eliminated all `87` halted phantoms (`41` mos), while admitting **`170`** recently-delisted `(symbol, month)` pairs (`3` Top-30 changes: `2022-06` `LUNAUSDT/-LTCUSDT` [missing `1h`/`funding` zip], `2022-12` `FTTUSDT/-ATOMUSDT` [`+744` `post_delist_frozen_1h`], `2025-05` `ALPACAUSDT/-DOTUSDT` [`+744` `post_delist_frozen_1h`; month total `745` incl. `EOSUSDT` `1` bar]). Properly disclosed in `census_report.md` & `EVIDENCE.md`; strictly **causal** (not look-ahead) and tracked for Phase 1+ loader (`k <= 3d` recency rule).
- **Note:** **Zero** evidence of sealed-slice data mining or alpha leakage was found in Phase 0. The core conclusion (*`100 USDT` `<=1×` cannot run `N=30`, `BTC`/`ETH`, `|a|>=0.25` quantized, fine rebalances, or paid VPS*) holds cleanly.

---

## 1. Phase 0 Close — `BLOCKING` Findings (`3`)

### `RT-P0-01` — `BLOCKING` (Phase 0 Close) — **STATUS: `CLOSED` (`2026-12-24`)** — `3` pre-2026 crypto perpetuals silently dropped via live `TRADIFI_PERPETUAL` ticker collision (`ANTUSDT`, `MDTUSDT`, `NUUSDT`)
- **Target:** [run_census.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_census.py) (`buckets["EXCLUDED_TRADIFI_PERPETUAL"]`), [census_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/census_report.md), [s3_manifest.json](file:///c:/Users/lgtm/Documents/trade/research/phase0/s3_manifest.json), [delisted_frozen_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/delisted_frozen_audit.parquet)
- **Attack / Counterexample (`measured`, metadata & unsealed qv only):** `run_census.py` classifies S3 prefixes purely against `2026-12-24` live `exchangeInfo.contractType`. Scanning all `248` `EXCLUDED_TRADIFI_PERPETUAL` prefixes against S3 `klines/1d` earliest month vs `exchangeInfo.onboardDate` reveals **`3` distinct crypto-to-TradFi ticker collisions** (report named only `ANTUSDT`):
  - **`ANTUSDT`**: `ei_onboard = 2026-11-17 06:00 UTC`; S3 pre-2026 = **`30` mos (`2021-12`–`2024-05`)**, `first_act = 2021-12-27`, `2022-01 qv = $3,173.5M`, `2023-11 qv = $273.8M`.
  - **`MDTUSDT`**: `ei_onboard = 2026-10-21 09:20 UTC`; S3 pre-2026 = **`31` mos (`2023-06`–`2025-12`)**, `first_act = 2023-06-30`, `2023-11 qv = $2,125.6M` (`MDTUSDTSETTLED` also sits in `EXCLUDED_NON_USDT`).
  - **`NUUSDT`**: `ei_onboard = 2026-11-12 09:30 UTC`; S3 pre-2026 = **`5` mos (`2021-10`–`2022-02`)**, `first_act = 2021-10-21`, `last_act_pre26 = 2022-02-15`, `2022-01 qv = $714.0M`.
  *(Top-30 spot-check unsealed: `2022-01` #30 = `EOSUSDT $5,414.6M`, `2023-11` #30 = `NEARUSDT $5,642.0M`; none entered Top-30 in those 2 months, but `candidate_perps` is **`690`**, not `687`, and full-span Top-30 impact is unverified.)*
- **Required Fix:** Partition S3 prefixes by `ei.onboardDate` (pre-onboard = historical crypto perp, post-onboard = TradFi perp); update `s3_manifest.json` (`687` → `690`), `monthly_census.parquet`, `delisted_frozen_audit.parquet`, and `census_report.md`.
- **Closure Verification (`CLOSED`, `measured`):** `run_census.py` partitions `d1`, `h1`, `fundingRate`, `mark`, `premium`, and `daily/metrics` strictly by `ym < ei_onboard_ym`; `candidate_usdt_perps_total = 690` (`22,791` `1d` zips); **`0` 4th collision** across all `248` entries in `tradifi_1d_objects.json`; `ANTUSDT` in `delisted_frozen_audit.parquet` (`1,367` post-delist frozen bars); `sum(delistings_in_month) = 167` (`141+29+3-5-1`); pre-seal best ranks (`ANT #46`, `MDT #66`, `NU #111`) confirm `0` Top-30 hits.

### `RT-P0-02` — `BLOCKING` (Phase 0 Close) — **STATUS: `CLOSED` (`2026-12-24`; `k <= 3d` recency rule carried to Phase 1/2)** — Global `last_active_1d >= M_start` look-ahead overcounts `eligible_ge_60d_active` by `87` symbol-months across `41 / 71` months
- **Target:** [run_census.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_census.py#L808), [monthly_census.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/monthly_census.parquet), [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/verification_report.md)
- **Attack / Counterexample (`measured`):** `verify_phase0.py` only tested `3` months and reported a single `+1` error (`CVCUSDT` in `2023-12`). Auditing all `71` months across the `9` symbols with `>= 30d` halts reveals **`87` bogus `(symbol, month)` eligibility entries across `41 / 71` months**:
  - `2022-08`, `2022-09`: **`+2`** (`ICPUSDT`, `TLMUSDT`)
  - `2023-01..2023-03`: **`+2`** (`CVCUSDT`, `TLMUSDT`)
  - `2023-12`: **`+1`** (`CVCUSDT`)
  - `2024-07..2025-01`: **`+4`** (`CTKUSDT`, `CVCUSDT`, `CVXUSDT`, `SLPUSDT`)
  - `2025-02..2025-03`: **`+5`** (`CTKUSDT`, `CVCUSDT`, `CVXUSDT`, `MAVIAUSDT`, `SLPUSDT`)
  - `2025-04`: **`+5`** (`CTKUSDT`, `CVCUSDT`, `CVXUSDT`, `LITUSDT`, `SLPUSDT`)
  - `2025-05`: **`+4`**, `2025-06..07`: **`+3`**, `2025-10`: **`+1`** (`LITUSDT`).
- **Required Fix:** Replace global `la >= m_start_ms` with a strictly causal check (at least `1` active `vol > 0` day in `[M_start - 30d, M_start)`), regenerate `monthly_census.parquet`, and assert zero discrepancy across all `71` months.
- **Closure Verification (`CLOSED`, `measured`):** Independently recomputed all `71 / 71` months from raw `22,791` `1d` zips (`0` mismatches); all `87` halted phantoms across `41` months removed. Disclosed `k = 30d` trade-off (`170` recently-delisted pairs; `3` Top-30 swaps: `2022-06` `LUNAUSDT/-LTCUSDT`, `2022-12` `FTTUSDT/-ATOMUSDT` [`+744` frozen], `2025-05` `ALPACAUSDT/-DOTUSDT` [`+744` frozen]) is strictly causal and tracked as a **Phase 1/2 loader requirement** (`vol > 0` in trailing `k <= 3d` after patching `2022-02-26..28` via `daily/klines/`).

### `RT-P0-03` — `BLOCKING` (Phase 0 Close) — **STATUS: `CLOSED` (`2026-12-24`)** — `passes_prereg_100` rejects `$5.00` (`|a|=0.25`) on `494 / 494` passing coins; `min_slot_usdt_*` understates `BTCUSDT` by `1.986×`
- **Target:** [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py#L251-L256), [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py#L336-L341), [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py#L382-L385), [symbol_feasibility.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/symbol_feasibility.parquet), [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) Sec 5.3
- **Attack / Counterexample (`measured`):**
  1. `passes_prereg_100` checks unquantized `eff_min_order_usdt <= $5.00`, **not** `smallest_valid_order_usdt <= $5.00`. Consequently **`494 / 494` (`100.0%`)** of symbols flagged `passes_prereg_100 = True` have `smallest_valid_order_usdt > $5.00`: `ZECUSDT = $5.4478`, `SOLUSDT = $5.5103`, `HYPEUSDT = $5.5600`, `SKYAIUSDT = $5.0481`, `XRPUSDT = $5.0322`. The preregistration claim *"fits full slot and `|a| >= 0.25` target"* (`$5.00` on `$20` slot) is **false on `100%` of passing coins**.
  2. `symbol_feasibility.parquet` columns `min_slot_usdt_full`, `min_slot_usdt_vol20`, and `min_slot_usdt_rebal10` use **unquantized** `eff_min_order_usdt`: `BTCUSDT` shows **`$50.00` / `$131.58` / `$500.00`** instead of quantized **`$99.3107` / `$261.34` / `$993.11`** (**`1.986×` understatement!**); `ETHUSDT` shows `$20.00` instead of `$20.5215`.
  3. `binding_constraint` labels `BTCUSDT` as `"MIN_NOTIONAL"` despite `LOT_STEP` forcing `2×` `$49.66 = $99.31`.
- **Required Fix:** Switch `min_slot_usdt_*` to `smallest_valid_order_usdt`, add `"MIN_NOTIONAL+LOT_STEP_QUANT"` label, and amend `passes_prereg_100` spec/code to reflect quantized minimum (`|a| >= 0.30` / `$6.00`, NOT `$5.00` / `|a| = 0.25`).
- **Closure Verification (`CLOSED`, `measured`):** Byte-identical rerun (`symbol_feasibility.parquet = 461,715 B`, `account_comparison.parquet = 40,545 B`); `0 / 517` `min_slot_usdt_full != smallest_valid_order_usdt` (`BTCUSDT = $99.3107` / `vol20 = $261.34` / `rebal10 = $993.11`; `ETHUSDT = $20.5215`); `binding_constraint` = `513` `MIN_NOTIONAL+STEP_SIZE` + `4` `LOT_STEP`; quantized gates exposed (`q<=5.00: 0/510`, `q<=5.60: 491/510`, `q<=6.00: 492/510`, `strict: 426/510`); `account_100_feasibility.md` updated accordingly (including `RT-P0-06/07/08` caveats).

---

## 2. Before Phase 1/2 — `BLOCKING` Findings (`7`)

### `RT-P0-04` — `BLOCKING` (Before Phase 1/2) — `12` halted/relisted/migrated contracts merge distinct contracts under one ticker (`3` missed by `verify_phase0.py` `>= 30d` filter)
- **Target:** Phase 1+ data loader spec, [census_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/census_report.md), [verify_phase0.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/verify_phase0.py) (`3g`)
- **Attack / Counterexample (`measured`):** Beyond the `9` `>= 30d`-gap symbols (`AIA 39d`, `CTK 393d`, `CVC 898d`, `CVX 434d`, `ICP 108d`, `LIT 325d`, `MAVIA 99d`, `SLP 433d`, `TLM 293d`), **`3` additional contracts** experienced `19–26d` halt-and-relaunch migrations with `*SETTLED` archives — all missed by `verify_phase0.py` (`>= 30d`):
  - **`PUMPUSDT`**: **`26d` gap** (`2025-06-13`..`2025-07-10`, `ei_ob = 2025-07-10`; `PUMPUSDTSETTLED` in S3).
  - **`BNXUSDT`**: **`21d` gap** (`2023-01-31`..`2023-02-22`, `ei_ob = 2023-02-22`; `BNXUSDTSETTLED` in S3; **inside `Selection` Top-30 `2023-01`**, matching missing `fundingRate`).
  - **`AERGOUSDT`**: **`19d` gap** (`2025-03-27`..`2025-04-16`; both `AERGOUSDTSETTLED` and `AERGOUSDTSETTLEDSETTLED` in S3).
  Furthermore, **`4 / 9`** (`AIAUSDT`, `ICPUSDT`, `LITUSDT`, `TLMUSDT`) entered `top30_syms_union`. Treating pre- and post-halt bars as one ticker concatenates distinct contract tokenomics/redenominations.
- **Required Fix:** Phase 1+ loader must split tickers into distinct `(symbol, contract_epoch)` entities at every `>= 24h` active-trading halt or `onboardDate`/`SETTLED` migration boundary, force-closing positions and enforcing a fresh `60d` burn-in.

### `RT-P0-05` — `BLOCKING` (Before Phase 1/2) — `24h` purge gap is `5 minutes` TOO SHORT for `P_bar_{t+24}` (cross-boundary seal leak)
- **Target:** [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md) Sec 2, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) Sec 6.1
- **Attack / Calculation (`measured` exact UTC arithmetic):** `P_bar_t` averages minutes `1–5` after candle close (`t + 1h + 1..5m`). For the last `Selection` bar (`open_time = 2023-12-17 23:00 UTC`), `P_bar_t` uses `2023-12-18 00:01–00:05 UTC` and `h = 24` target `P_bar_{t+24}` uses **`2023-12-19 00:01–00:05 UTC` — `5 minutes` inside sealed Final (`>= 2023-12-19 00:00`)!** Same leak at Gap 1 (`2022-10-11`).
- **Required Fix:** Hard-code causal label masking so last valid `open_time` for `h = 24` is **`2023-12-16 22:00 UTC`** (Selection) and **`2022-10-09 22:00 UTC`** (Pre-training) — a `25h` open-time buffer before each purge gap.

### `RT-P0-06` — `BLOCKING` (Before Phase 1/2) — Stale live snapshots (`8.30h` `exchangeInfo`, `71m` `ticker_prices`, `12.5m` `bookTicker`) & paper-thin L1 depth (`$57` bid on `ZEC`)
- **Target:** [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py), [account_100_feasibility.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_100_feasibility.md)
- **Attack / Counterexample (`measured`):**
  - `exchangeInfo.serverTime = 2026-12-24T09:11:55Z` vs `_fetched_utc = 17:30:09Z` (**`8.30h` lag**).
  - `ticker_prices.time`: `16:18:45`–`17:30:08` (**`71 min` staleness**); `bookTicker.time`: `17:17:42`–`17:30:09` (**`12.5 min` staleness**).
  - L1 touch depth (`bid_qty × mid` / `ask_qty × mid`) in `top5_prereg_100`: `ZECUSDT = $57 / $867`, `SKYAIUSDT = $78 / $293`, `HYPEUSDT = $2,325 / $140`. A single `$20` sell sweeps **`35%`** of `ZECUSDT` L1 bid (`26%` of `SKYAIUSDT`).
  - Spread stress (`assumed` `3×` and `5×` spread on `top5_prereg_100`, `measured` arithmetic): mean RT jumps from `11.29 bps` (calm floor) / `15.29 bps` (base stress) to **`17.88 bps`** (`3×` + `4 bp` slip) and **`26.46 bps`** (`5×` + `10 bp` slip; `SKYAIUSDT = 36.64 bps`).
- **Required Fix:** Phase 2+ execution/feasibility code must enforce quote freshness (`<= 5s`), check L2 depth (not L1 touch), and apply regime-dependent spread/slippage multipliers.

### `RT-P0-07` — `BLOCKING` (Before Phase 1/2) — `20%` vol-target slot math (`scale = 0.38`) fails `0 / 5` on `100 USDT` at `>= 100%` altcoin vol; floor-only error is `~2×` `half_step_pct`
- **Target:** [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py), [account_100_feasibility.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_100_feasibility.md)
- **Attack / Calculation (`measured` arithmetic, `assumed` `σ_i` & `ρ = 0.70`, `N = 5`, `top5_prereg_100`):**
  - `σ_i = 60%` → `|a| = 0.382` (`$7.65`/slot) → `5/5` fit; `ZECUSDT` exact floor error **`8.41%`** (at `$7.60`: reported `half_step = 5.12%`, `full_step = 10.24%`, exact floor = **`7.84%`**; `HYPEUSDT` exact floor = **`8.55%`**!).
  - `σ_i = 80%` → `|a| = 0.287` (`$5.74`/slot) → `5/5` fit.
  - **`σ_i = 100%` → `|a| = 0.229` (`$4.59`/slot) → `0 / 5` fit.**
  - **`σ_i = 120%` → `|a| = 0.191` (`$3.82`/slot) → `0 / 5` fit.**
- **Required Fix:** Phase 1+ simulator must enforce **floor-to-step** integer rounding under actual rolling `Σ_t` (not nearest-half-step or fixed `0.38` scalar).

### `RT-P0-08` — `BLOCKING` (Before Phase 1/2) — Break-even Sharpe omits turnover drag (`local_pc_0` `BE_SR_log = 0.10` is unrealistic)
- **Target:** [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py#L462-L466), [account_100_feasibility.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/account_100_feasibility.md) Sec 4
- **Attack / Calculation (`measured` arithmetic, `assumed` `σ = 20%`, `top5_prereg_100` RT):**
  - `52×/yr` RT (`1×/wk`): turnover drag = `5.88%–13.00%/yr` (`11.3–25.0 bp`) → **`BE_SR_log = 0.39–0.75`** (`$0/mo`) or **`3.50`** (`$5/mo`, `15.3 bp`).
  - `104×/yr` RT (`2×/wk`): turnover drag = `11.75%–26.00%/yr` → **`BE_SR_log = 0.69–1.40`** (`$0/mo`) or **`3.90`** (`$5/mo`, `15.3 bp`).
  - `260×/yr` RT (`5×/wk`): turnover drag = `29.38%–65.00%/yr` → **`BE_SR_log = 1.57–3.35`** (`$0/mo`) or **`5.09`** (`$5/mo`, `15.3 bp`).
  - Even `$2/mo` unpriced always-on PC electricity (`assumed`) adds **`24%/yr`** drag (`+1.20` SR) on `$100`.
- **Required Fix:** Report turnover-adjusted and quantization-adjusted break-even SR before any live small-account deployment.

### `RT-P0-09` — `BLOCKING` (Before Phase 1/2) — `fundingRate` `45.18%` jitter, `48` `csv_col_mismatch` transitions (`10` `other` intervals), and `8` missing symbol-months
- **Target:** Phase 1+ funding loader, [funding_interval_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/funding_interval_audit.parquet)
- **Attack / Counterexample (`measured`, timestamps & interval col only):**
  - `144,844 / 320,596` (`45.18%`) `calc_time` values are off exact hour (`max = 47 ms`). Exact-modulo joins drop nearly half of funding payments.
  - **`48` transitions across `39` symbols** have `csv_interval != Δcalc_time`: e.g., `BANKUSDT 2026-08-05 08:00` (`Δ=3h`, CSV=`4h`), `BSBUSDT 2026-06-24 08:00` (`Δ=8h`, CSV=`4h`), `COTIUSDT 2026-08-31 20:00` (`Δ=1h`, CSV=`4h`), `DEXEUSDT 2026-08-07 08:00` (`Δ=2h`, CSV=`4h`). Plus **`10` `other` intervals** (`3h`/`6h`, e.g., `FTTUSDT 2022-11-14 08:00: 6h`, `OMGUSDT 2021-11-11 14:00: 6h`). Dividing `last_funding_rate` by the CSV column mis-scales hourly carry by **`1.33×–4.0×`**.
  - `8 / 2,130` top-30 symbol-months lack `fundingRate` (`ICP 2021-08..11, 2022-02..03`; `TLM 2021-12`; `BNX 2023-01`; `ICP 2021-08-01` daily = `404`); `币安人生USDT` lacks `markPriceKlines/1h` & `premiumIndexKlines/1h` in `2026-02` & `2026-05` (`2 / 2,130`).
- **Required Fix:** Round `calc_time` to nearest UTC hour (`±1s`), derive interval strictly from `Δcalc_time` (NOT CSV column), and mask missing funding/mark/premium symbol-months explicitly (never zero-fill).

### `RT-P0-10` — `BLOCKING` (Before Phase 1/2) — `1,584` missing `1h` bars (`2022-02`/`2022-04`), `2024-10-28 20:00 UTC` exchange-wide zero-vol bar, and `AIAUSDT 2025-12` (`491` frozen bars in Top-30)
- **Target:** Phase 1+ kline loader, [monthly_census.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/monthly_census.parquet)
- **Attack / Counterexample (`measured`, metadata only):**
  - `2022-02-26..28` (`72h`, `12` top-30 syms) and `2022-04-01..02` (`48h`, `15` top-30 syms) miss **`1,584` bars (`0.3404%` of Pre-training)**, causing `top_n_incomplete_30d_days = 10` (`2022-03`) and `11` (`2022-05`).
  - **`2024-10-28 20:00 UTC`**: active trading at `19:00` (`BTC trades=367,250`) and `21:00` (`BTC trades=61,306`), but `vol=0, trades=0, O==H==L==C` at `20:00` across **`42 / 42`** cached zips (`30 / 30` top-30). Leaving it unmasked injects fake `0`-returns, depresses `σ_t`, and corrupts fills at `20:00–20:05 UTC`.
  - **`AIAUSDT 2025-12`**: `491 / 744` (`66.0%`) frozen bars after `2025-12-11 12:00 UTC` while in Top-30.
  - **Disclosed `RT-P0-02` `k = 30d` trade-off (`measured`):** Admits `LUNAUSDT 2022-06` (no `1h`/`funding` zip), `FTTUSDT 2022-12` (`+744` post-delist frozen), and `ALPACAUSDT 2025-05` (`+744` post-delist frozen).
- **Required Fix:** Patch `2022-02`/`2022-04` from `daily/klines/` (`HTTP 200`), then apply a causal **`k <= 3d`** recency filter (`vol > 0`); hard-mask `vol == 0` bars from returns/vol/targets/replay memory, and force position close at halt (`AIAUSDT 2025-12-11`).

---

## 3. `NON-BLOCKING` Findings (`6`)

| ID | Status | Target | Concrete Finding (`measured`) | Required Fix |
| --- | :---: | --- | --- | --- |
| **`RT-P0-11`** | **`CLOSED`** | `run_feasibility.py` L233 | `("Crypto" in underlying_subtypes or len(underlying_subtypes) > 0)` matched any non-empty subtype (`CTUSDT`, `PREDICTUSDT`). | Fixed: explicit `"Crypto" in underlying_subtypes` (`510/517` pure crypto; `CTUSDT` & `PREDICTUSDT` excluded, `measured`). |
| **`RT-P0-12`** | **`CLOSED`** | `census_report.md` Sec 2 | Claimed `17` `*SETTLED`-suffixed S3 renames; actual count **`18`**, incl. `AERGOUSDTSETTLEDSETTLED`. | Fixed: `s3_manifest.json` & `census_report.md` updated to `18` (`0` stray `"17"` refs, `measured`). |
| **`RT-P0-13`** | **`CLOSED`** *(Phase 0 scope)* | `verify_phase0.py` | Original `5` blind spots (weak `4e` regex, `>=30d` `3g`, `3/71` `3a`, collision check, `min_slot_usdt_*`). | Fixed: `4e` tightened & synthetic leak caught (`True`, `0` unallowlisted hits), `3g` includes `15–29d`, `3a` checks all `71/71` mos, `5` checks collisions, `2` checks `min_slot_usdt_*`/`binding_constraint` (quote staleness tracked under `RT-P0-06`, `measured`). |
| **`RT-P0-14`** | `OPEN` | `phase0_preregistration.md` Sec 2, `oi_coverage.parquet` | `Final = 25,872 / 51,840 = 49.9074%` (`49.9537%` usable after `48h` gaps). `oi_coverage.parquet` `recent_2026_11_top30` uses sealed-period volume ranking (metadata/dates only; zero OI values). | Documented; never let `2026-11` top-30 inform Phase 1/2 design. |
| **`RT-P0-15`** | **`CLOSED`** | `delisted_frozen_audit.parquet` | `klines_1m_last_month = NOT_LISTED` conflated `NOT_QUERIED` with `ABSENT`. | Fixed: `16/20` `NOT_QUERIED`, `0` `NOT_LISTED`, `1` `2024-05`, `3` `2026-11` (`measured`). |
| **`RT-P0-16`** | `OPEN` | `run_census.py` `1m` & `GAIBUSDT` | `klines/1m` (needed for `P_bar` fill proxy) checked on only **`13 / 279`** `top30` union symbols (`266` unverified). `GAIBUSDT` (`PENDING_TRADING`, `2025-11-20`) is the sole USDT perp in `fundingRate`/`markPriceKlines` missing from `monthly/klines`. | Verify `1m` coverage for all unsealed `top30` `(sym, month)` pairs before Phase 1 backtests. |

---

## 4. What Passed Red Team Scrutiny (Disproved / Verified Clean)
- **`delistings_in_month` sum (`164`)**: Exactly reconciles to `PERP_SETTLING (141) + ABSENT (29) = 170` minus `5` active `2026-11-30` (`GUA`, `HEI`, `LYN`, `MOVR`, `PNUT`) minus `1` pre-2021 (`LENDUSDT`, last active `2020-10-09`) = **`164`** (`measured`).
- **Float vs `Decimal` `min_valid_steps`**: **`0 / 517`** mismatches (`measured`).
- **`2021-01-01` `1d` vs `1h` 60-day boundary**: **`0`** symbols had `first_active_1d == 2020-11-02 00:00 UTC` without prior `2020-10` zip (`measured`).
- **`run_census.py` sealed-slice parser**: Independently read line-by-line; OHLC discarded (`del _o, _h, _l, _c`), `row[2]` (`last_funding_rate`) never read, OI columns never read (`measured`).
