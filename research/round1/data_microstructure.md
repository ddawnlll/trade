# Round 1 Memo — Data and Microstructure Engineer

**Role:** Data & Microstructure Engineer  
**Scope:** Independent Round 1 risk assessment for the Binance USDT-M perpetuals system (`docs/MONOGRAPH.md`)  
**Sealed-slice compliance:** Zero returns, volatility, Sharpe, correlations, or alpha were computed anywhere. All `measured` archive checks used **metadata/schema/zero-volume counts only** on pre-2024 files (inside the unsealed first 50% window) plus current single-instant public API metadata snapshots (`fapi.binance.com`, 2026-12-24).

**Number-labeling convention:** Every numeric value is tagged **`measured`** (directly queried 2026-12-24 via `.venv\Scripts\python.exe`), **`sourced (<URL>)`**, or **`assumed`** (unverified hypothesis / design parameter / planning input).

---

## 1. Headline Answer

**#1 most likely failure mode:** **Understated execution drag + funding/timestamp mis-accounting creating phantom backtest edge that turns negative live.**  
Specifically, the monograph's baseline round-trip cost of `0.10%` (`assumed`, Monograph Sec 2.1/6.3) is **100% consumed** by Binance USDS-M VIP 0 taker fees alone (`0.0500%` per side = `0.1000%` = `10.0 bps` round-trip, `sourced: https://www.binance.com/en/fee/feeSchedule`), leaving **`0.0 bps` (`measured` arithmetic)** for bid-ask spread, orderbook impact, and `HH:00` boundary adverse selection. Compounded by off-by-`1 ms` funding timestamps (`calc_time = 1669852800001`, `measured`), dynamic funding intervals (`414 / 517 = 80.1%` of live `TRADING` USDT-M perps are **not** on 8h intervals, `measured`), and a 5-minute mean-price fill proxy ($\bar{P}$) that diverges from instantaneous taker fills, even a small `2–5 bps`/side (`assumed` sensitivity) cost understatement wipes out a realistic `0.5` (`sourced: Borrageiro et al. 2021, via Monograph Sec 3`) net Sharpe/IR strategy on `1h`–`24h` (`assumed` horizons, Monograph Sec 1) bars.

**Cheapest test that would show it (< 15 min, zero ML training, unsealed data only):**
1. **Archive Integrity & Tolerant-Join Audit:** Verify (a) funding `calc_time` joined with `±1000 ms` tolerance vs exact match (quantify silently dropped settlements), (b) headerless `2021` vs headered `2022+` kline CSV parsing, (c) `ms` vs `µs` timestamp scaling, (d) `metrics` duplicate-row stripping, and (e) truncation at the last `volume > 0` candle per contract.
2. **Fill-Proxy & Cost-Floor Check (unsealed 50% only):** Compare `mean(1m_close[t+1..t+5])` ($\bar{P}$) against worst-case instantaneous taker entry (`1m_open[t+1]` + live/tier half-spread + `1–5 bps` slippage, `assumed` tier stress) on hourly timestamps. Measure whether $\bar{P}$ grants systematic mean-reversion savings, and compute the exact all-in break-even edge per trade (including the `2×` cost gate in Monograph Sec 10.3 = `≥ 20.0 bps` fee floor alone before spread/slippage).
3. **100 USDT Quantization Gate:** Map continuous targets `a_t ∈ [-1, 1]` onto live `MIN_NOTIONAL` and `LOT_SIZE` filters at `100` USDT (`assumed` primary account, `<= 1x` equity). If orders cannot execute without violating `<= 1x` or rounding away the deadzone band, kill live deployment for those symbols before training.

---

## 2. Ranked `data.binance.vision` USDT-M Microstructure Risks

### Risk 1 — Zero Spread/Slippage Budget & 1–5 min Fill Proxy ($\bar{P}$) vs Orderbook Reality (`CRITICAL`)
- **VIP 0 fee consumes the entire budget:** Maker `0.0200%` / taker `0.0500%` (`sourced: https://www.binance.com/en/fee/feeSchedule`). Base case all-taker round-trip = `0.1000%` (`10.0 bps`), vs monograph's `0.10%` (`assumed`, Sec 2.1). **Residual budget for spread + slippage = `0.0 bps`.** Monograph's `2×` cost gate (Sec 10.3) requires surviving at least `20.0 bps` RT in fees alone before spread/slippage.
- **Measured single-instant top-of-book spreads** (`GET /fapi/v1/ticker/bookTicker`, `2026-12-24`, `measured` — quiet-state snapshot, **not** volatility stress):

| Symbol | Snapshot Spread (bps) | `MIN_NOTIONAL` (USDT) | `stepSize` | Min Step Notional (USDT, snapshot) |
| --- | ---: | ---: | ---: | ---: |
| `BTCUSDT` | `0.020` | `50.0` | `0.001` | `49.79` |
| `ETHUSDT` | `0.063` | `20.0` | `0.001` | `1.58` |
| `BNBUSDT` | `0.213` | `5.0` | `0.01` | `4.69` |
| `XRPUSDT` | `1.229` | `5.0` | `0.1` | `0.08` |
| `SOLUSDT` | `1.631` | `5.0` | `0.01` | `0.61` |
| `AVAXUSDT` | `1.659` | `5.0` | `1.0` | `6.03` |
| `DOGEUSDT` | `1.970` | `5.0` | `1.0` | `0.05` |
| `ADAUSDT` | `7.573` | `5.0` | `1.0` | `0.13` |

*(All values in table: `measured` 2026-12-24 from `fapi.binance.com/fapi/v1/{exchangeInfo,ticker/price,ticker/bookTicker}`.)*

- **Typical regime spreads widen dramatically (`assumed` heuristics pending historical L1/`aggTrades` measurement):** BTC `0.1–0.5 bps`, ETH `0.2–0.8 bps`, major L1s `0.5–2.0 bps`, mid/low-cap altcoins `5.0–25.0+ bps`, expanding `2×–5×` during liquidations and funding resets. (The live snapshot above reflects calm conditions; stress testing must widen spreads dynamically.)
- **Proxy bias ($\bar{P}$):** Monograph Sec 6.1/6.3 fills at the unweighted mean of minutes `+1` to `+5` after `HH:00`. A single market-taker order executes instantaneously at `HH:00:xx` (paying the live ask/bid + impact), not a 5-min TWAP. On volatile hour turns, $\bar{P}$ can smooth out adverse spikes (understating taker entry cost) or introduce synthetic mean-reversion fills unavailable to a single order.
- **Account-size & lot-size quantization (`100` USDT):** Of `517` `TRADING` USDT-M perps, `511` have `MIN_NOTIONAL = 5.0` USDT, `5` (`ETHUSDT`, `BCHUSDT`, `LTCUSDT`, `ETCUSDT`, `LINKUSDT`) have `20.0` USDT, and `1` (`BTCUSDT`) has `50.0` USDT (`measured`). Equal-weight across `30` coins = `3.33` USDT/coin (`measured` arithmetic), **below `5.0` USDT on 100% of Binance USDT-M perps**. Even with `3–5` coins (`assumed` owner constraint), `BTCUSDT` consumes `50%` of equity per single minimum trade (`49.79` USDT step, `measured`), destroying the continuous deadzone rule `a_t` (Sec 5.2).
- **Fixed cost drag:** Any VPS/server cost of e.g. `$5–$20`/month (`assumed`) equals `60%–240%`/year on a `100` USDT account — a fatal drag independent of alpha.

### Risk 2 — Funding Interval Changes, Off-by-1ms Joins & Mark-vs-Last Mismatch (`CRITICAL`)
- **Non-8h intervals now dominate:** Live `GET /fapi/v1/fundingInfo` intersected with `TRADING` USDT-M perps (`517` total, `measured` 2026-12-24):
  - **`4h` interval:** `409` contracts (`79.1%`, `measured`)
  - **`8h` interval:** `103` contracts (`19.9%`, `measured`)
  - **`1h` interval:** `5` contracts (`1.0%`, `measured`)
  - Binance dynamically shortens intervals (Rule 8.1) to `4h` or `1h` when funding hits caps/floors during volatility (`sourced: Binance Futures Rule 8.1 announcements / GET /fapi/v1/fundingInfo`). Note: the `data.binance.vision` monthly `fundingRate` CSV **does** include `funding_interval_hours` (`calc_time,funding_interval_hours,last_funding_rate`, `measured`), whereas the REST API `/fapi/v1/fundingRate` does **not** (`sourced: Binance USDS-M Futures REST API docs`). Mixing archive and live REST feeds without deriving intervals from `ΔfundingTime` corrupts hourly funding normalization by `2×` to `8×`.
- **Off-by-1ms timestamp bug (silent funding drop):** In `SRMUSDT-fundingRate-2022-12.csv`, the first settlement timestamp is `calc_time = 1669852800001` (`measured`) — **`1 ms` after** the exact UTC hour boundary (`1669852800000`). Exact-equality joins (`timestamp == HH:00:00.000`) silently drop funding payments, biasing backtests toward phantom carry/lower drag.
- **Dead-contract phantom funding:** `SRMUSDT-fundingRate-2022-12.csv` contains `93` rows (`31 days × 3/day`), ALL stamped `funding_interval_hours = 8` and **constant `last_funding_rate = 0.00010000`** (`measured`), even though the contract had `100.0%` zero volume all month.
- **Mark price vs last price mismatch:** Funding settles on **mark price**, while PnL settles on **last trade price** (`sourced: Binance Futures mechanics`, reflected in Monograph Sec 6.3). Computing funding cash flows against $\bar{P}$ (last price) instead of `markPriceKlines` introduces systematic basis error during squeezes and flash crashes — precisely when funding peaks and liquidations occur.

### Risk 3 — Frozen Candles After Delisting & Cross-Archive End-Date Desync (`HIGH`)
- **Measured `SRMUSDT` autopsy (unsealed pre-2024 files, zero returns inspected):**
  - `SRMUSDT-1m-2022-11.csv`: `43,200` rows, `22,769` (`52.7%`) `volume == 0`, `22,769` `num_trades == 0`, `22,777` flat OHLC (`measured`).
  - `SRMUSDT-1m-2022-12.csv`: `44,640` rows, **`44,640` (`100.0%`) `volume == 0`**, `44,640` `num_trades == 0`, `44,640` flat OHLC (`measured`).
  - Archive file sizes collapse from `1,221,368` B (`2022-10`) → `828,882` B (`2022-11`) → `237,711` B (`2022-12`) (`measured`) and keep emitting dead monthly zips through `SRMUSDT-1m-2024-05.zip` (`45` total zips, `measured`).
- **Severe cross-dataset end-date desync (`SRMUSDT`, `measured` S3 pagination):**
  - `klines/1m`: `45` monthly zips, `2020-09` → **`2024-05`**
  - `fundingRate`: `47` monthly zips, `2020-09` → **`2024-07`** (`+2` months past 1m klines)
  - `markPriceKlines/1h`: `59` monthly zips, `2020-09` → **`2025-07`** (`+14` months past 1m klines; `~32` months past the `2022-11` trading halt!)
- **Impact if unhandled:** Frozen zero-volatility candles corrupt rolling $\sigma_t$ (near-zero denominator blows up normalized returns `y_{t,h}` and clips inputs to `±5`), distort covariance shrinkage $\Sigma_t$, inflate apparent fillability, and inject fake `0.0001` funding carry into replay memory. Monograph's "last `volume > 0` candle" rule (Sec 4.1) is mandatory — and must **not** rely on archive end dates or `markPriceKlines` existence. Note: also enforce a minimum trailing-activity rule (halt detection when e.g. `100%` of bars in a rolling `24h` window are `volume == 0`, `assumed` safety threshold) so partially dead delisting windows close before liquidity vanishes.

### Risk 4 — Survivorship Bias (`HIGH`)
- Current `GET /fapi/v1/exchangeInfo` lists `659` total USDT-M perpetual contracts (`measured` 2026-12-24):
  - `TRADING`: `517` (`78.5%`, `measured`)
  - `SETTLING` (delisted/settled): `141` (`21.4%`, `measured`)
  - `PENDING_TRADING`: `1` (`0.2%`, `measured`)
- **21.4% of historical USDT-M perpetuals are already dead/settling.** Any universe built from today's `TRADING` symbols omits major historical volume leaders (e.g., `SRMUSDT`, `LUNAUSDT`/`FTTUSDT`-style collapses) and systematically biases long-side returns and tail-risk estimates upward. Point-in-time reconstruction **must** enumerate all prefixes on `data.binance.vision` S3 (`s3-ap-northeast-1.amazonaws.com/data.binance.vision`), not only `exchangeInfo` `TRADING` symbols.

### Risk 5 — Open Interest (`metrics`) Start Dates & 2× Duplicate Rows (`MEDIUM–HIGH`)
- **Staggered coverage start dates (`measured` S3 listings):**
  - `BTCUSDT-metrics`: starts `2020-09-01` (zip `12,191` B)
  - `ETHUSDT-metrics`: starts **`2021-12-01`** (zip `14,930` B)
  - `SOLUSDT-metrics`: starts **`2021-12-01`** (zip `14,146` B)
  - Adding OI globally truncates ~`11` months (`2021-01` to `2021-11`, `measured` date gap) of the `30%` pre-training slice (`~1.8` yr, `assumed` split, Monograph Sec 10.1), confirming Monograph Sec 4.2's decision to exclude OI from v1.
- **Hidden `2×` duplicate-row bug (`measured`):**
  - `BTCUSDT-metrics-2021-01-01.csv` contains **`576` rows** for only **`288` unique `create_time` timestamps** (`2021-01-01 00:00:00`, `00:05:00`, `00:10:00` each appear **twice**!). Naive ingestion silently doubles OI sums/deltas and halves effective lookback windows.

### Risk 6 — Timestamp & CSV Schema Inconsistencies (`MEDIUM–HIGH`)
- **Mixed CSV header presence across months (`measured`):**
  - `BTCUSDT-1m-2021-01.csv`: **NO header** (`has_hdr = False`, `44,640` rows)
  - `BTCUSDT-1m-2022-03.csv`, `2022-04.csv`, `2023-01.csv`, `SRMUSDT-1m-2022-11/12.csv`: **header present** (`open_time,open,high,low,close,volume,...`, `has_hdr = True`)
  - Calling `pd.read_csv(..., header=None)` breaks on `2022+` files; calling `pd.read_csv(...)` silently eats candle #1 of every `2021` file (inducing 1-minute shift bugs).
- **Timestamp unit transition (ms vs µs):** Pre-`2025` futures klines are `13`-digit **milliseconds** (`measured` on `2021-01` and `2023-01`). Binance transitioned multiple `data.binance.vision` feeds to `16`-digit **microseconds** starting `2025-01-01` (`sourced: https://github.com/binance/binance-public-data` release/issue notes — unverified directly on `2025` futures klines here to respect the sealed slice). Any parser must branch dynamically on `ts > 1e14` (`us` vs `ms`) and fail loudly on non-monotonic or duplicate `open_time`.
- **Causal publication alignment:** Every feature at bar `t` close (`HH:00:00.000` UTC, i.e., `close_time = HH:59:59.999` vs `HH:00` convention — keep `open_time` strictly canonical) must use only information available *before* the live decision timestamp. Note that `fundingRate` published at `HH:00:00` is strictly realized at settlement; using realized funding as a feature for the bar closing at `HH:00:00` risks millisecond lookahead vs Binance API broadcast latency.
- **Unresolved historical gaps & maintenance halts:** `data.binance.vision` klines occasionally contain missing minutes or duplicate rows during exchange outages. Every hourly bar must record `n_1m_valid` (expected `60`) and `sum(volume)` so Monograph Sec 8's corrupt-data gate skips updates and prevents pushing malformed windows into replay memory.

---

## 3. Summary Checklist Before Phase 1 Backtesting

1. **Enumerate S3 directly** (include `SETTLING` + vanished symbols) for true point-in-time universe construction.
2. **Parse defensively:** dynamic header sniffing (`row[0][0].isdigit()`), dynamic `ms`/`µs` unit check, deduplicate on `(symbol, open_time)` and `(symbol, create_time)` (`metrics`), assert exact `1440`/day (`1m`) or record explicit gap flags.
3. **Stop dead contracts cleanly:** truncate at last `volume > 0` candle; ignore post-halt `markPriceKlines` and constant `0.0001` `fundingRate` rows.
4. **Join funding with `±1000 ms` tolerance** onto UTC hour boundaries; read `funding_interval_hours` from the CSV (cross-check against `Δcalc_time`); compute funding cash flows on **`markPriceKlines`**, not last-trade price.
5. **Model realistic all-in cost per coin:** `5.0 bps`/side VIP 0 taker fee (`10.0 bps` RT floor) **+** half-spread **+** volatility-scaled slippage **+** `MIN_NOTIONAL` / `LOT_SIZE` rounding at `100` USDT (`<= 1x` equity) **+** fixed infrastructure costs. Keep $\bar{P}$ **only** if validated against `1m_open[t+1]` + spread on the unsealed 50% slice.
6. **Keep final 50% slice sealed** until Phase 0 integrity census and Phase 1–2 pre-registration lock.

---

## 4. Verification Status & Provenance
- Official fee schedule: `https://www.binance.com/en/fee/feeSchedule` (`sourced`).
- Binance public API metadata endpoints (`exchangeInfo`, `fundingInfo`, `ticker/price`, `ticker/bookTicker`): `measured` 2026-12-24.
- `data.binance.vision` S3 listings & pre-2024 CSV structural headers/counts (`SRMUSDT`, `BTCUSDT`, `ETHUSDT`, `SOLUSDT`): `measured` 2026-12-24.
- Historical `2025` µs transition note: `sourced` (`github.com/binance/binance-public-data` — not opened on 2025+ files due to sealed-slice rule).
- Monograph parameters (`0.10%`, `100` USDT, `30` coins, `30/20/50` split, `1h/4h/24h` horizons, `1–5 min` $\bar{P}$): `assumed` design inputs (`docs/MONOGRAPH.md`).
