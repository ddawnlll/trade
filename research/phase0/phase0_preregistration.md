# Phase 0 Pre-Registration — Data Integrity Census & Account Feasibility

**Document Owner:** Statistician  
**Status:** LOCKED **before** any Phase 0 census or feasibility scripts execute  
**Timestamp (UTC):** `2026-12-24` (`measured` system date)  
**Target Workspace Artifacts:** `research/phase0/`  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`** (exact arithmetic/calendar computation or previously verified local/API snapshot cited verbatim), **`sourced (<link/ref>)`**, or **`assumed`** (owner constraint, planning parameter, or cost scenario).

> **Multiple-Testing Log Exclusion (`research/trials.parquet`):** Phase 0 pre-registration, archive census metadata, and live contract-filter feasibility checks are **deliberately NOT logged in [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)**. `trials.parquet` is strictly reserved for model, feature, signal, and execution variants evaluated for return/forecast skill (DSR / `K_nominal` / `K_eff` accounting). Polluting it with zero-alpha metadata audits would distort trial counts.

---

## 1. Exact Census Window

- **Window start (inclusive):** `2021-01-01 00:00:00 UTC` (`assumed` design window; confirms full 2021+ futures archive era).
- **Window end (inclusive):** `2026-11-30 23:00:00 UTC` (hourly bar `open_time`; exclusive end `2026-12-01 00:00:00 UTC`). Latest complete calendar month as of `2026-12-24` (`measured` calendar date). Census scripts **must confirm** availability of `2026-11` via `data.binance.vision` S3 listing.
- **Excluded partial month:** `2026-12` (December 2026, incomplete as of `2026-12-24`) is **excluded** from the monthly census, eligible-coin counts, and split boundaries.
- **Exact span:** **`71` complete calendar months** (`2021-01` through `2026-11`), **`2,160` calendar days**, **`51,840` hourly UTC timestamps** (`measured` exact calendar arithmetic):

| Calendar Year | Days (`measured`) | Hours (`measured`) | Notes |
| --- | ---: | ---: | --- |
| `2021` | `365` | `8,760` | Non-leap year |
| `2022` | `365` | `8,760` | Non-leap year |
| `2023` | `365` | `8,760` | Non-leap year |
| `2024` | `366` | `8,784` | Leap year (`2024-02-29` included) |
| `2025` | `365` | `8,760` | Non-leap year |
| `2026` (`Jan–Nov`) | `334` | `8,016` | Excludes partial `2026-12` |
| **Total** | **`2,160`** | **`51,840`** | **`71` complete months (`5.9138` Julian years, `365.25 d/yr`)** |

---

## 2. Exact 30% / 20% / 50% Time Split & 24-Hour Purge Gaps

Split policy (`sourced`: [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md), [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) Sec 10.1): **30% pre-training / 20% selection / 50% final (`SEALED`)** with **24-hour purge gaps** separating adjacent slices.

Because `2,160` days (`51,840` hours) is **exact-divisible by 10**, anchoring Pre-training = `0.30 × 51,840 = 15,552 h` (`648 d`) and Selection = `0.20 × 51,840 = 10,368 h` (`432 d`), inserting two exact `24 h` (`1 d`) purge gaps, and assigning the remainder (`25,872 h` = `1,078 d`) to Final yields **zero fractional hours** and clean `00:00 UTC` midnight boundaries:

| Slice | Status | Start (UTC, inclusive) | End `open_time` (UTC, inclusive) | Hours (`measured`) | Days (`measured`) | % of Total `51,840h` | % of Usable `51,792h` | Approx. Years (`365.25d`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Pre-training** | Unsealed | `2021-01-01 00:00` | `2022-10-10 23:00` | `15,552` | `648` | `30.0000%` | `30.0278%` | `1.774` |
| **Purge Gap 1** | **Excluded** | `2022-10-11 00:00` | `2022-10-11 23:00` | `24` | `1` | `0.0463%` | — | `0.003` |
| **Selection** | Unsealed (post-prereg) | `2022-10-12 00:00` | `2023-12-17 23:00` | `10,368` | `432` | `20.0000%` | `20.0185%` | `1.183` |
| **Purge Gap 2** | **Excluded** | `2023-12-18 00:00` | `2023-12-18 23:00` | `24` | `1` | `0.0463%` | — | `0.003` |
| **Final** | **SEALED** | `2023-12-19 00:00` | `2026-11-30 23:00` | `25,872` | `1,078` | `49.9074%` | `49.9537%` | `2.951` |
| **Checksum** | — | `2021-01-01 00:00` | `2026-11-30 23:00` | **`51,840`** | **`2,160`** | `100.0000%` | `100.0000%` | `5.914` |

**Alternative rounding note (documented for transparency, NOT used):** Splitting *usable* hours (`51,792 h = 51,840 - 48`) rounded to whole UTC days would yield `647 | 1 | 432 | 1 | 1,079` days (shifting boundaries by `1` day). The canonical locked boundaries for all phases of this project are **`648 | 1 | 432 | 1 | 1,078`** days per the table above.

**Forward-label / rolling-window purge rule (for Phase 1+):** Any observation whose longest forward target horizon (e.g., `24h`) ends inside a purge gap or next slice must be excluded from the earlier slice; no feature scaler or imputation parameter may fit across a boundary.

---

## 3. Strict Phase 0 Seal Rule

Applies to **Final (`2023-12-19 00:00 UTC` through `2026-11-30 23:00 UTC`)** and **Purge Gap 2 (`2023-12-18 00:00 UTC` through `2023-12-18 23:00 UTC`)**.

### 3.1 Explicitly ALLOWED on the Full Window (Metadata & Data Integrity Only)
1. S3 object enumeration (`data.binance.vision`): key names, file existence, monthly/daily date ranges, compressed byte sizes, HTTP status codes.
2. Listing / first-active (`volume > 0`) and delisting / last-active (`volume > 0`) UTC timestamps and calendar dates.
3. Row counts, candle counts, missing-hour gap counts/lengths, duplicate/non-monotonic timestamp counts, CSV header presence (`has_header`), timestamp unit detection (`ms` vs `µs`), column-count/malformed-row checks.
4. Boolean integrity flags for frozen candles (`volume == 0` OR `open == high == low == close` with `trades == 0`) — counted only; **zero** OHLC price values exported, summarized, or plotted.
5. Trailing 30-day `quote_volume` ranking strictly for point-in-time eligible-coin universe membership counts (`monthly_census.parquet`).
6. `fundingRate` timestamp integrity & interval schedule audit (`calc_time`, `funding_interval_hours`, `Δcalc_time`, `±1 ms` jitter) — **ignoring/dropping `last_funding_rate` values** on the sealed slice.
7. `markPriceKlines`, `premiumIndexKlines`, and `daily/metrics` (OI) file existence, earliest/latest dates, byte sizes, and row/duplicate timestamp counts.
8. Live public REST metadata snapshots outside the historical window (`2026-12-24`): `fapi/v1/exchangeInfo`, `fapi/v1/fundingInfo`, and single-instant `ticker/price`, `bookTicker`, and `ticker/24hr` `quoteVolume` strictly for order-size/filter feasibility math.

### 3.2 Explicitly PROHIBITED on Final 50% (and Purge Gap 2)
- **ZERO** return calculations (simple, log, raw, normalized, forward, intraday, cross-sectional).
- **ZERO** price summaries (mean, median, min, max, range, high/low ratios, basis `mark - last`, premium index values).
- **ZERO** volatility, skewness, kurtosis, Sharpe, drawdown, or tail-risk statistics.
- **ZERO** `last_funding_rate` magnitude/sign/mean/distribution statistics (only timestamps and `funding_interval_hours` allowed).
- **ZERO** OI value/change distributions (only file existence, dates, byte sizes, and duplicate timestamp counts allowed).
- **ZERO** cross-coin or serial correlations, PCA, or feature distributions.
- **ZERO** plots containing price, return, volatility, funding-rate, OI-value, or feature data from the sealed slice.
- **ZERO** strategy/backtest/debugging runs on the sealed slice.

**Enforcement:** Any script reading CSVs covering `>= 2023-12-18 00:00 UTC` must restrict parsing to the exact metadata columns/predicates above and must emit **zero** price/return/funding-rate/OI-value outputs for sealed rows. **Any inadvertent breach triggers an immediate stop and escalation to the owner.**

---

## 4. Operational Definitions

### 4.1 USDT-M Perpetual Symbol Filter
Applied across `data.binance.vision/data/futures/um/` and live `GET /fapi/v1/exchangeInfo`:
1. **Quote currency:** Symbol ends with `"USDT"` (excludes `BUSD`, `USDC`, coin-margined contracts).
2. **Exclude delivery / quarterly contracts:** Exclude any symbol matching regex `_[0-9]{6}$` (e.g., `BTCUSDT_210326`).
3. **Cross-reference `exchangeInfo`:** Where present in live `fapi/v1/exchangeInfo`, require `contractType == "PERPETUAL"`, `quoteAsset == "USDT"`, and `marginAsset == "USDT"`. Include all lifecycle statuses (`TRADING`, `SETTLING`, `PENDING_TRADING`, `CLOSE`, etc.) — **never** restrict historical universe to `TRADING` only (Round 1 documented `141 / 659 = 21.4%` `SETTLING`, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L73)).
4. **Archived / vanished S3 symbols:** Any S3 prefix ending in `USDT` (without `_[0-9]{6}$`) that is **absent** from current `exchangeInfo` must be **retained in a separate audit bucket** (`status = "ABSENT_FROM_EXCHANGEINFO"`), verified against S3 dataset type, and flagged as a likely delisted/migrated perpetual (never silently dropped).
5. **Special / composite contracts:** Explicitly flag non-standard indices (e.g., `BTCDOMUSDT`, `DEFIUSDT`, `FOOTBALLUSDT` if `contractType != "PERPETUAL"`) and redenomination/migration pairs (e.g., `1000*` multipliers, `LUNAUSDT` vs `LUNA2USDT`).

### 4.2 Eligible Coin in Month `M` (`M ∈ [2021-01, 2026-11]`)
For `M_start = YYYY-MM-01 00:00:00 UTC`:
1. Passes **USDT-M Perpetual Symbol Filter** (Sec 4.1).
2. **Minimum history (`>= 60` calendar days):** Has at least `60` calendar days of prior history from its first active (`volume > 0`) 1h UTC candle before `M_start` (`first_active_1h <= M_start - 60 days`).
   - *Boundary rule for `2021-01` and `2021-02`:* S3 existence/activity metadata **prior to `2021-01-01`** (back to Binance USDT-M launch in `2019-09` where available) **must** be checked strictly for `first_active_1h` and trailing 30d `quote_volume` so established early-2021 leaders (e.g., `BTCUSDT`, `ETHUSDT`) are not artificially excluded.
3. **Not yet past last active day:** `last_active_1h >= M_start` (its last `volume > 0` UTC candle occurs at or after `M_start`).
   - Coins that halt/delist *mid-month* `M` **remain eligible** for month `M` (point-in-time rule; prevents survivorship bias) and their halt timestamp inside `M` must be logged.
4. **Liquidity ranking:** Rank eligible coins descending by trailing 30-day cumulative `quote_volume` over `[M_start - 30d, M_start - 1h]` (`720` expected 1h UTC bars). Tie-break deterministically ascending by `symbol`. Record `n_valid_trailing_hours` (`< 720` flagged).
5. **Universe size rule:**
   - If `eligible_count >= 10`: select top **`N = min(30, eligible_count)`** coins.
   - If `eligible_count < 10`: flag month `M` as **`SKIPPED (eligible_count < 10)`**.

### 4.3 Missing Candle / Gap
- **Active span:** `[first_active_1h, last_active_1h]` inclusive, where `first_active_1h` and `last_active_1h` are the earliest and latest 1h UTC candles with `volume > 0`.
- **Missing candle / Gap:** Any expected 1h UTC grid timestamp (`HH:00:00 UTC`, step `3,600 s`) absent inside `[first_active_1h, last_active_1h]`.
- **Required metrics:** `expected_bars`, `present_bars`, `missing_bars`, `missing_pct`, `max_contiguous_gap_hours`, broken down by split slice (`Pre-training`, `Selection`, `Final`) strictly by timestamp count. (If `1m` klines are spot-checked on unsealed data, expected count = `60` rows per active 1h bar / `1,440` per day.)

### 4.4 Frozen Candle
A 1h candle is classified as **frozen** if:
$$\text{volume} == 0 \quad \text{OR} \quad (\text{open} == \text{high} == \text{low} == \text{close} \;\land\; \text{trades} == 0)$$
Every frozen candle is strictly partitioned by position relative to `[first_active_1h, last_active_1h]`:
1. **Pre-launch flat head:** timestamp `< first_active_1h`.
2. **Mid-life halt / zero-volume candle:** `first_active_1h < timestamp < last_active_1h` (e.g., maintenance halts, temporary suspensions, wind-down pauses).
3. **Post-delisting frozen tail:** timestamp `> last_active_1h` (exchange continues emitting flat zero-volume archive zips past trading halt — e.g., `SRMUSDT` emitted `44,640` zero-volume 1m rows in `2022-12`, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L60)).

### 4.5 Duplicate / Malformed Rows
Every inspected archive file is checked and flagged for:
1. **Duplicate timestamps:** Repeated `open_time` (`klines`, `markPriceKlines`, `premiumIndexKlines`), `calc_time` (`fundingRate`), or `create_time` (`metrics`) — e.g., Round 1 measured `576` rows for `288` unique timestamps in `BTCUSDT-metrics-2021-01-01.csv` (`measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L82)).
2. **Non-monotonic timestamps:** Out-of-order rows (`ts[i] < ts[i-1]`).
3. **Mixed CSV headers:** Files with vs without a header row (e.g., headerless `2021` vs headered `2022+` klines, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L87-L88)); parser must sniff dynamically (`not first_cell.strip().isdigit()`).
4. **Timestamp units (`ms` vs `µs`):** `13`-digit milliseconds (`ts < 1e14`) vs `16`-digit microseconds (`ts >= 1e14`), guarding against Binance's `2025-01-01` public-data transition (`sourced`: https://github.com/binance/binance-public-data).
5. **Off-boundary funding timestamps:** `calc_time % 3_600_000 != 0` (e.g., `±1 ms` jitter such as `1669852800001`, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L53)).
6. **Malformed rows:** Wrong column count, unparseable numeric fields, `NaN`/`inf`, or negative `volume`/`quote_volume`/`trades` (metadata flags only; zero price values exported from sealed slice).

### 4.6 Funding Interval & Mark Price / Premium Index Coverage
- **Dataset existence per eligible `(symbol, month)`:** Check `data.binance.vision/data/futures/um/monthly/` (and fallback `daily/` where monthly absent) for:
  - `fundingRate`
  - `markPriceKlines/1h`
  - `premiumIndexKlines/1h`
- **Cross-dataset end-date desync:** Compare archive end month of `fundingRate` and `markPriceKlines/1h` against `last_active_1h` month (Round 1 measured `SRMUSDT` `markPriceKlines` continuing `+14` months past `klines/1m`, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L64-L66)).
- **Inter-payment funding interval audit (TIMESTAMPS ONLY — permitted under seal):**
  - Compute `Δcalc_time` between consecutive sorted unique `calc_time` timestamps (rounded to nearest integer hour; flag any deviation `> 1,000 ms` from exact hour boundary).
  - Cross-check against CSV `funding_interval_hours` column (where present) and report mismatch counts.
  - Classify intervals into `{1h, 2h, 4h, 8h, other}` across both the unsealed and full-window timestamp metadata (strictly **zero** `last_funding_rate` values read or summarized on the sealed slice).
  - Note: REST `/fapi/v1/fundingInfo` snapshot provides current live schedule baseline (`409` at `4h`, `103` at `8h`, `5` at `1h` across `517` live `TRADING` perps on `2026-12-24`, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L47-L50)).

### 4.7 Open Interest Coverage (`data/futures/um/daily/metrics/`)
Audit earliest available date, latest available date, zip file count, missing-day count within `[earliest, min(latest, 2026-11-30)]`, byte-size anomalies, and duplicate `create_time` counts (unsealed or schema-only spot checks) for a **pre-registered representative cohort**:
1. **Anchors:** `BTCUSDT`, `ETHUSDT` (`BTC` observed `2020-09-01`, `ETH` observed `2021-12-01` in Round 1, `measured` [data_microstructure.md](file:///c:/Users/lgtm/Documents/trade/research/round1/data_microstructure.md#L78-L80)).
2. **Early-2021 majors:** `BNBUSDT`, `XRPUSDT`, `ADAUSDT`, `DOGEUSDT`, `SOLUSDT`, `LINKUSDT`, `DOTUSDT`, `LTCUSDT`, `AVAXUSDT`, `UNIUSDT` (fixed list regardless of future performance).
3. **Delisted / settled perpetuals:** `SRMUSDT` plus at least `5` additional `SETTLING` / `ABSENT_FROM_EXCHANGEINFO` USDT-M perpetuals chosen deterministically by earliest listing date / peak historical quote volume from S3 census (zero return peeking).
4. **Recent liquid coins:** Top `5` newly-listed `TRADING` perpetuals in the `2026-11` top-30 by trailing 30d `quote_volume` (not already in groups 1–2).

Report explicitly the calendar gap (in days and % of Pre-training slice) between `2021-01-01` and each cohort symbol's earliest `metrics` date.

---

## 5. Feasibility Analysis Pre-Registration (`100` / `1,000` / `10,000` USDT)

**Account Sizes Evaluated (`sourced`: owner / [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md)):**
- Primary: **`ACCOUNT_SIZE_USDT = 100`**
- Comparisons: **`1,000`** USDT and **`10,000`** USDT
- Gross leverage cap: **`<= 1.0x` equity** (hard rule; no leverage allowed to force minimum orders to fit).
- Fee base case (`sourced`: [Binance fee schedule](https://www.binance.com/en/fee/feeSchedule), [Binance Futures FAQ](https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231)): VIP 0, no BNB discount — **maker `0.0200%` / taker `0.0500%`** (`0.1000%` = `10.0 bps` all-taker round-trip base case, plus spread and slippage).

### 5.1 Live `exchangeInfo` Filter Parsing Rules
For each symbol in `GET /fapi/v1/exchangeInfo` passing Sec 4.1 (`TRADING` status for live feasibility; log all statuses):
- **Notional filter (`MIN_NOTIONAL` / `NOTIONAL`):** Parse `notional` if `filterType == "MIN_NOTIONAL"` (or `"NOTIONAL"` fallback `minNotional`). Fail loudly if a `TRADING` symbol has neither filter.
- **`LOT_SIZE`:** Parse `minQty`, `maxQty`, `stepSize`.
- **`MARKET_LOT_SIZE`:** Parse `minQty`, `maxQty`, `stepSize` (if absent on a symbol, default to `LOT_SIZE` and flag `mkt_lot_missing = True`).
- **`PRICE_FILTER`:** Parse `minPrice`, `maxPrice`, `tickSize` (also record `tickSize / price` in bps for limit-order granularity diagnostics).
- **Reference price (`price`):** Live mid-price `(bid + ask) / 2` from `bookTicker` (fallback `lastPrice` from `ticker/price` if `bookTicker` missing; record timestamp and flag stale/zero bid/ask).

### 5.2 Exact Effective Minimum Order Formula
For every symbol:
$$\text{lot\_step\_usdt} = \max(\text{lot\_step},\; \text{mkt\_lot\_step}) \times \text{price}$$
$$\text{lot\_min\_qty\_usdt} = \max(\text{lot\_min\_qty},\; \text{mkt\_lot\_min\_qty}) \times \text{price}$$
$$\text{effective\_min\_order\_usdt} = \max(\text{min\_notional},\; \text{lot\_step\_usdt},\; \text{lot\_min\_qty\_usdt})$$
Report all four components alongside:
- `slot_usdt = ACCOUNT_SIZE_USDT / N` for `N ∈ {3, 5, 30}`
- `step_pct_of_slot = lot_step_usdt / slot_usdt`
- Worst-case half-step rounding error relative to target order (`0.5 * lot_step_usdt / target_order_usdt`) at `|a| ∈ {1.00, 0.38, 0.29}` and rebalance deltas `|Δa| ∈ {0.25, 0.10}` (note: `|a| ≈ 0.38` represents `assumed` `20%` vol target, `|a| ≈ 0.29` represents `assumed` `15%` vol target under illustrative `60%` crypto vol and `ρ = 0.70`, per [portfolio_execution.md](file:///c:/Users/lgtm/Documents/trade/research/round1/portfolio_execution.md#L76-L80)).

### 5.3 Fixed Pre-Registered 3–5 Coin Selection Rule for `100 USDT`
Strictly **liquidity + exchange filter feasibility + rounding error** — **NEVER** past profit, return, Sharpe, win rate, or realized PnL:
1. Universe: live `TRADING` `USDT-M PERPETUAL` contracts (`contractType == "PERPETUAL"`, `quoteAsset == "USDT"`, `marginAsset == "USDT"`) with `>= 60` calendar days prior active history (`first_active_1h` check).
2. Hard `100 USDT` `N = 5` (`slot_usdt = 20.00` USDT) feasibility gates:
   - `effective_min_order_usdt <= 5.00` USDT (fits full slot and `|a| >= 0.25` target).
   - `lot_step_usdt <= 1.00` USDT (`<= 5.0%` of `$20` slot; worst-case half-step rounding error `<= 2.5%` of full slot). Also report a stricter sensitivity tier `lot_step_usdt <= 0.15` USDT (`<= 0.75%` of `$20` slot).
3. **Ranking:** Sort passing symbols descending by live `24h quoteVolume` (aligned to trailing 30d `quote_volume` in Phase 1+). Break ties alphabetically ascending by `symbol`.
4. **Selection:** Top **`5`** symbols for the 5-coin basket; top **`3`** symbols for the 3-coin basket.
5. **Diagnostics (NOT used to tune the filter):** Report `spread_bps`, estimated all-in RT cost (`10.0 bps` taker fee `sourced` + live `spread_bps` + `assumed` `4.0 bps` RT slippage stress), and explicitly document whether `BTCUSDT` and `ETHUSDT` are excluded by `effective_min_order_usdt <= 5.00`.
6. **Secondary comparison (unfiltered baseline):** Also evaluate pure top-3 / top-5 / top-30 by `quoteVolume` ignoring `effective_min_order_usdt` to quantify exact order-rejection rates on `100 USDT`.

### 5.4 Fixed Infrastructure Cost Scenarios
API access cost = **`$0/mo`** (`sourced`: [Binance USDS-M Futures API docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info) — public/trading REST & WS carry zero subscription fee).

| Scenario | Monthly Cost | Annual Cost | Drag on `100` | Drag on `1,000` | Drag on `10,000` | Label / Operational Caveats |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Local PC baseline** | `$0` | `$0` | `0.0%` | `0.0%` | `0.0%` | `assumed` zero cash host fee; **caveats:** residential power/ISP uptime risk, dynamic IP/rate-limit risk, OS updates/sleep, missed exits, unpriced electricity/hardware |
| **Entry VPS** | `$5` | `$60` | `60.0%` | `6.0%` | `0.6%` | `assumed` low-tier cloud VPS |
| **Standard VPS** | `$10` | `$120` | `120.0%` | `12.0%` | `1.2%` | `assumed` standard single-region VPS |
| **Higher-tier VPS** | `$20` | `$240` | `240.0%` | `24.0%` | `2.4%` | `assumed` higher-uptime / low-latency VPS |

*(Drag percentages = `measured` arithmetic `annual_cost / account_size_usdt`.)*

### 5.5 Smallest Viable Account Definition
Report all three distinct minimum-account thresholds (for each portfolio structure: 30-coin top-30, 30-coin `$5`-minN alt-only, 5-coin top-5, 5-coin pre-registered `$5`-minN, 3-coin pre-registered `$5`-minN):
1. **Execution-feasible minimum (ignoring fixed costs):** Smallest `E` such that **100%** of basket coins satisfy `effective_min_order_usdt <= (E / N) * scale` AND `lot_step_usdt <= 0.05 * (E / N) * scale`, evaluated at `scale ∈ {1.00 [full slot], 0.38 [20% vol target], 0.29 [15% vol target], 0.10 [small rebalance]}`.
2. **Economic fixed-cost cap minimum:** Smallest `E` keeping annual fixed hosting cost `<= 5.0%/yr` (and stricter `<= 2.0%/yr`) of equity: `E = (12 × C_mo) / cap`. (At `5%/yr`: `$1,200` for `$5/mo`, `$2,400` for `$10/mo`, `$4,800` for `$20/mo`; at `2%/yr`: `$3,000` / `$6,000` / `$12,000` — `measured` arithmetic.)
3. **Break-even Sharpe drag minimum:** Smallest `E` keeping fixed-cost annualized Sharpe drag `(12 × C_mo / E) / σ_target <= 0.25` (for `σ_target ∈ {15%, 20%}`, `assumed`).

---

## 6. Phase 0 Pass / Report Criteria & Escalation Triggers

### 6.1 Required Deliverables (Must Be Reported to Close Phase 0)
1. **Census (`census_report.md`, `monthly_census.parquet`, `delisted_frozen_audit.parquet`, `oi_coverage.parquet`, `s3_manifest.json`):**
   - Confirmed exact S3 window covering `2021-01` through `2026-11` (`71` months) and confirmation `2026-12` excluded.
   - Total USDT-M perpetual symbols (split by `TRADING`, `SETTLING`, `PENDING_TRADING`, `ABSENT_FROM_EXCHANGEINFO`, excluded quarterly `_YYMMDD`, excluded non-USDT).
   - Monthly eligible-coin count & top-`N` table for all `71` months (identifying any month `< 30` or `< 10` eligible).
   - Missing-candle/gap statistics, frozen-candle breakdown (pre-launch vs mid-life halt vs post-delisting tail), duplicate/non-monotonic/mixed-header/`ms`-vs-`µs`/malformed row counts across inspected files.
   - `fundingRate`, `markPriceKlines/1h`, `premiumIndexKlines/1h` coverage rates, end-date desync counts, `±1 ms` jitter counts, and interval distribution (`1h`/`2h`/`4h`/`8h`/`other`) from timestamps only.
   - OI (`daily/metrics/`) coverage table for the pre-registered cohort, quantifying `2021` Pre-training truncation.
2. **Feasibility (`account_100_feasibility.md`, `symbol_feasibility.parquet`, `account_comparison.parquet`, `exchange_info.json`, `ticker_prices.json`):**
   - Parsed filter table + `effective_min_order_usdt` + `lot_step_usdt` + rounding error for active top-30 and pre-registered 3–5 coin baskets.
   - Exact comparison across `100`, `1,000`, and `10,000` USDT + all four fixed-cost scenarios (`$0`, `$5`, `$10`, `$20`/mo) + smallest viable account across all three definitions (Sec 5.5).
3. **Independent Verification (`verify_phase0.py`, `verification_report.md`):**
   - Statistician independently reruns/spot-checks raw S3 metadata and live JSON snapshots, verifies exact split-boundary enforcement and **zero** sealed-slice leakage (no price/return/funding-rate/OI-value leaks in any output file or report).

### 6.2 Escalation Triggers (Require Owner Decision Before Phase 1)
- **CRITICAL — Immediate Halt:** Any confirmed sealed-slice leakage (returns, prices, volatility, `last_funding_rate` stats, OI values, or plots computed on `2023-12-18`–`2026-11-30`).
- **Universe scarcity:** Any month in `[2021-01, 2026-11]` with `eligible_count < 30` (informational / cap adjustment) or `< 10` (month skipped; escalate if `>= 1` month skipped).
- **Archive integrity:** `> 5%` missing 1h candles or mid-life frozen candles inside active spans of top-30 eligible coins, OR `> 5%` missing `fundingRate` / `markPriceKlines/1h` coverage for eligible `(symbol, month)` pairs, OR unresolvable schema/timestamp-unit parser failures.
- **Unresolved vanished perpetuals:** Any major delisted USDT-M perpetual absent from both `exchangeInfo` and S3 `klines/1h` (potential irreversible survivorship gap).
- **OI exclusion decision:** Confirming `daily/metrics/` starts after `2021-01-01` for `>= 20%` of early-2021 majors (confirm exclusion of OI from global v1 features or restricted-sample OI branch).
- **Capital viability decision:** Confirming `100 USDT` fails execution (`N=30` or `BTC`/`ETH` live) and/or fixed-cost viability (`$5–$20/mo`), requiring owner confirmation on **paper trading / zero-cost local execution / alt-only 3–5 coin subset / higher minimum live capital** before building Phase 2+ execution logic.

---

## 7. What Phase 0 Data Cannot Support

Phase 0 is strictly a **metadata, integrity, and contract-constraint audit**. It **cannot** support:
1. **Any alpha, edge, return, Sharpe, volatility, or profitability claim** (zero returns or price paths analyzed).
2. **Historical bid-ask spread, orderbook depth, queue position, or crisis slippage estimation** — only a single-instant `2026-12-24` `bookTicker` snapshot is inspected (`measured` calm-state snapshot, not stress conditions).
3. **Historical `exchangeInfo` filter reconstruction** — Binance REST exposes current (`2026-12-24`) `MIN_NOTIONAL` and `LOT_SIZE` specs only; past lot steps/min notionals may have differed substantially (e.g., during 2021–2023 price regimes).
4. **Fill-proxy ($\bar{P}$) vs instantaneous taker (`1m_open[t+1]`) execution bias** — deferred to Phase 1 unsealed-only microstructure check.
5. **Global Open Interest (OI) features starting `2021-01-01`** if `daily/metrics/` begins late (e.g., `2021-12` for `ETH`/`SOL`).
6. **Direct empirical confirmation of rare exchange outages, API latency spikes, or liquidation cascades** beyond missing/frozen candle signatures.
7. **Statistical power claims for live `100 USDT` trading** — short live runs on `3–5` coins cannot distinguish `SR = 0.0` from `SR = 1.0`.
8. **Verification of `2025–2026` funding rate or mark-price *values*** (timestamps & file existence only while Final 50% remains sealed).
