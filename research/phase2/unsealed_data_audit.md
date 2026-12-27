# Unsealed Real-Data Warehouse Audit (Step 1A)

- **Generated (UTC):** `2026-12-26T18:37:57.912431+00:00`
- **Script:** [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)
- **Window:** `2021-01-01 00:00:00Z` → `2023-12-17 23:00:00Z` (`36` months; `2020-11..12` used ONLY for causal warmup)
- **Seal Verification:** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `SEALED_CUTOFF_MS = 1702857600000` (`2023-12-18 00:00:00+00:00`). Zero non-metadata reads on `>= 2023-12-18 00:00:00Z`.
- **Last-Bar Execution Guard:** `2023-12-17 23:00Z` has **`p_bar_5m = NaN`** and **`open_next_1h = NaN`** (verified `100%` NaN across all symbols; never peeks at sealed `2023-12-18 00:00Z`).

---

## 1. Point-in-Time Universe (`monthly_universe.parquet`, `measured`)

| Metric | Value |
| --- | ---: |
| Candidate `1d` cached symbols scanned | `202` (`202` with unsealed `<= 2023-12` bars) |
| Months (`2021-01`..`2023-12`) | `36` |
| `top30_pit` unique symbols / `(sym, month)` pairs | `133` / `1080` |
| `alt5_pit` (legacy live-filter proxy) unique symbols / pairs | `41` / `180` |
| `alt5_pit_nosurv` (zero-2026-survivorship) unique symbols / pairs | `41` / `180` |
| Union (`top30_pit ∪ alt5_pit ∪ alt5_pit_nosurv`) unique symbols / pairs | `133` / `1080` |
| Daily `1d` patch files / rows merged (`RT-P2-01`, `2022-02` & `2022-04`) | `691` / `691` |
| `RT-P2-01` check: `2022-03` retains all `10` core coins | **PASS** (`FILUSDT, FTMUSDT, LRCUSDT, LTCUSDT, LUNAUSDT, MANAUSDT, NEARUSDT, SANDUSDT, SOLUSDT, XRPUSDT`) |
| `RT-P0-10` check: `LUNAUSDT 2022-06` excluded | **PASS** (`causal_recency_eligible == False`, `in_top30_pit == False`, `in_alt5_pit == False`, `in_alt5_pit_nosurv == False`) |
| `RT-P0-10` check: `FTTUSDT 2022-12` excluded | **PASS** (`causal_recency_eligible == False`, `in_top30_pit == False`, `in_alt5_pit == False`, `in_alt5_pit_nosurv == False`) |

### `RT-P2-01` & `RT-P2-03` Fix Verification (`measured`)

- **`RT-P2-01` (`2022-03` universe restoration):** `build_monthly_universe()` now downloads & merges `data/cache/1d_daily_patch/` for `2022-02-26..28` and `2022-04-01..02` (`691` files, `691` rows; stats: `{'cached': 242, 'cached_404': 10, 'http_404': 1}`) **before** evaluating `k <= 3d` recency and trailing-30d `quote_volume`.
  - **`2022-03` `top30_pit` (`30` coins):** `BTCUSDT`, `ETHUSDT`, `GALAUSDT`, `LUNAUSDT`, `SOLUSDT`, `1000SHIBUSDT`, `XRPUSDT`, `AVAXUSDT`, `SANDUSDT`, `MANAUSDT`, `ADAUSDT`, `FTMUSDT`, `PEOPLEUSDT`, `BNBUSDT`, `ATOMUSDT`, `MATICUSDT`, `DOTUSDT`, `NEARUSDT`, `DOGEUSDT`, `LINKUSDT`, `AXSUSDT`, `LTCUSDT`, `ALICEUSDT`, `ETCUSDT`, `THETAUSDT`, `ONEUSDT`, `XTZUSDT`, `LRCUSDT`, `FILUSDT`, `CRVUSDT`
  - **`2022-03` `alt5_pit` (`5` coins):** `GALAUSDT`, `LUNAUSDT`, `SOLUSDT`, `1000SHIBUSDT`, `XRPUSDT`
  - **`2022-03` `alt5_pit_nosurv` (`5` coins):** `GALAUSDT`, `LUNAUSDT`, `SOLUSDT`, `1000SHIBUSDT`, `XRPUSDT`
- **`RT-P2-03` (zero-survivorship `alt5_pit_nosurv` alongside legacy `alt5_pit`):**
  - `in_alt5_pit` (legacy `2026-12-24` live-filter proxy: `smallest_valid_order_usdt <= $6.00`, `lot_step_usdt <= $1.00`, delisted defaulted to `delisted_proxy_5usdt`) is retained for continuity, with **`180/180`** slots using `delisted_proxy_5usdt`.
  - `in_alt5_pit_nosurv` (strictly PIT pure-crypto non-`BTCUSDT`, non-`ETHUSDT`, ranked purely by trailing-30d `quote_volume`, zero Dec 2026 `exchangeInfo` look-ahead) has **`180/180`** slots using delisted symbols.
  - Slot overlap (`in_alt5_pit & in_alt5_pit_nosurv`): **`180/180`** (`0` slots differ due to Dec 2026 live-filter exclusions).
  - Delisted proxy symbols appearing in `top30_pit`: `1000FLOKIUSDT, 1000LUNCUSDT, 1000PEPEUSDT, 1000SHIBUSDT, 1INCHUSDT, AAVEUSDT, ADAUSDT, AGIXUSDT, ALGOUSDT, ALICEUSDT, ALPHAUSDT, ANKRUSDT, APEUSDT, API3USDT, APTUSDT, ARBUSDT, ARPAUSDT, ATOMUSDT, AVAXUSDT, AXSUSDT, BAKEUSDT, BANDUSDT, BCHUSDT, BELUSDT, BLURUSDT, BLZUSDT, BNBUSDT, BNXUSDT, BTCUSDT, C98USDT, CELRUSDT, CFXUSDT, CHRUSDT, CHZUSDT, COCOSUSDT, COMPUSDT, COTIUSDT, CRVUSDT, CTSIUSDT, DASHUSDT, DENTUSDT, DOGEUSDT, DOTUSDT, DYDXUSDT, EGLDUSDT, ENJUSDT, ENSUSDT, EOSUSDT, ETCUSDT, ETHUSDT, FILUSDT, FLMUSDT, FLOWUSDT, FTMUSDT, GALAUSDT, GMTUSDT, GRTUSDT, HBARUSDT, HNTUSDT, ICPUSDT, ICXUSDT, IDUSDT, INJUSDT, IOSTUSDT, IOTXUSDT, KAVAUSDT, KEEPUSDT, KLAYUSDT, KNCUSDT, KSMUSDT, LDOUSDT, LEVERUSDT, LINAUSDT, LINKUSDT, LITUSDT, LPTUSDT, LQTYUSDT, LRCUSDT, LTCUSDT, LUNAUSDT, MAGICUSDT, MANAUSDT, MASKUSDT, MATICUSDT, MINAUSDT, MKRUSDT, MTLUSDT, NEARUSDT, NEOUSDT, NMRUSDT, OCEANUSDT, OGNUSDT, OMGUSDT, ONEUSDT, OPUSDT, PEOPLEUSDT, PERPUSDT, QTUMUSDT, REEFUSDT, RENUSDT, RLCUSDT, RNDRUSDT, RSRUSDT, RUNEUSDT, RVNUSDT, SANDUSDT, SFPUSDT, SNXUSDT, SOLUSDT, SRMUSDT, STMXUSDT, STORJUSDT, STXUSDT, SUIUSDT, SUSHIUSDT, SXPUSDT, THETAUSDT, TLMUSDT, TOMOUSDT, TRBUSDT, TRXUSDT, UNFIUSDT, UNIUSDT, VETUSDT, WAVESUSDT, XLMUSDT, XMRUSDT, XRPUSDT, XTZUSDT, YFIIUSDT, YFIUSDT, ZECUSDT, ZILUSDT`
  - Delisted proxy symbols appearing in `alt5_pit`: `1000SHIBUSDT, ADAUSDT, APEUSDT, APTUSDT, ARBUSDT, ARPAUSDT, ATOMUSDT, AVAXUSDT, AXSUSDT, BCHUSDT, BLZUSDT, BNBUSDT, CFXUSDT, CHZUSDT, DOGEUSDT, DOTUSDT, EOSUSDT, ETCUSDT, FILUSDT, FTMUSDT, GALAUSDT, GMTUSDT, LINAUSDT, LINKUSDT, LPTUSDT, LTCUSDT, LUNAUSDT, MANAUSDT, MASKUSDT, MATICUSDT, NEARUSDT, OPUSDT, PERPUSDT, SANDUSDT, SOLUSDT, SXPUSDT, TRBUSDT, WAVESUSDT, XRPUSDT, YFIUSDT, ZILUSDT`
  - Delisted proxy symbols appearing in `alt5_pit_nosurv`: `1000SHIBUSDT, ADAUSDT, APEUSDT, APTUSDT, ARBUSDT, ARPAUSDT, ATOMUSDT, AVAXUSDT, AXSUSDT, BCHUSDT, BLZUSDT, BNBUSDT, CFXUSDT, CHZUSDT, DOGEUSDT, DOTUSDT, EOSUSDT, ETCUSDT, FILUSDT, FTMUSDT, GALAUSDT, GMTUSDT, LINAUSDT, LINKUSDT, LPTUSDT, LTCUSDT, LUNAUSDT, MANAUSDT, MASKUSDT, MATICUSDT, NEARUSDT, OPUSDT, PERPUSDT, SANDUSDT, SOLUSDT, SXPUSDT, TRBUSDT, WAVESUSDT, XRPUSDT, YFIUSDT, ZILUSDT`

### Sample `alt5_pit` vs `alt5_pit_nosurv` Monthly Composition (ranked strictly by trailing 30d `quote_volume`)

| Month | `alt5_pit` (legacy live-filter proxy) | `alt5_pit_nosurv` (zero-2026-survivorship) |
| --- | --- | --- |
| `2021-01` | `XRPUSDT`, `LTCUSDT`, `LINKUSDT`, `BCHUSDT`, `YFIUSDT` | `XRPUSDT`, `LTCUSDT`, `LINKUSDT`, `BCHUSDT`, `YFIUSDT` |
| `2021-06` | `DOGEUSDT`, `XRPUSDT`, `ETCUSDT`, `BNBUSDT`, `ADAUSDT` | `DOGEUSDT`, `XRPUSDT`, `ETCUSDT`, `BNBUSDT`, `ADAUSDT` |
| `2022-01` | `LUNAUSDT`, `MATICUSDT`, `SANDUSDT`, `SOLUSDT`, `GALAUSDT` | `LUNAUSDT`, `MATICUSDT`, `SANDUSDT`, `SOLUSDT`, `GALAUSDT` |
| `2022-03` | `GALAUSDT`, `LUNAUSDT`, `SOLUSDT`, `1000SHIBUSDT`, `XRPUSDT` | `GALAUSDT`, `LUNAUSDT`, `SOLUSDT`, `1000SHIBUSDT`, `XRPUSDT` |
| `2022-06` | `GMTUSDT`, `APEUSDT`, `SOLUSDT`, `NEARUSDT`, `AVAXUSDT` | `GMTUSDT`, `APEUSDT`, `SOLUSDT`, `NEARUSDT`, `AVAXUSDT` |
| `2022-12` | `DOGEUSDT`, `SOLUSDT`, `MATICUSDT`, `BNBUSDT`, `MASKUSDT` | `DOGEUSDT`, `SOLUSDT`, `MATICUSDT`, `BNBUSDT`, `MASKUSDT` |
| `2023-06` | `XRPUSDT`, `LINAUSDT`, `ARPAUSDT`, `ARBUSDT`, `LTCUSDT` | `XRPUSDT`, `LINAUSDT`, `ARPAUSDT`, `ARBUSDT`, `LTCUSDT` |
| `2023-12` | `SOLUSDT`, `XRPUSDT`, `DOGEUSDT`, `LINKUSDT`, `AVAXUSDT` | `SOLUSDT`, `XRPUSDT`, `DOGEUSDT`, `LINKUSDT`, `AVAXUSDT` |

---

## 2. Hourly Panel Dimensions & Integrity (`hourly_panel.parquet`, `measured`)

| Metric | Value |
| --- | ---: |
| Total rows (`2021-01-01 00:00Z` → `2023-12-17 23:00Z`, incl. `M-1` warmup & `BTCUSDT`) | `945,343` |
| Member rows (`in_top30_pit ∨ in_alt5_pit ∨ in_alt5_pit_nosurv`) | `777,871` |
| `top30_pit` / `alt5_pit` / `alt5_pit_nosurv` rows | `777,871` / `129,271` / `129,271` |
| `streams_complete` rows (`fundingRate` + `mark` + `premium`) | `937,303` |
| `tradable` rows (`streams_complete ∧ ¬is_frozen ∧ burn_in_ok ∧ is_member_month`) | `772,610` |
| Separate `2020-12` warmup rows (`warmup_2020_12.parquet`) | `22,320` |
| Unique symbols / Unique hourly timestamps | `133` / `25,944` |
| Member `p_bar_5m` coverage (excl. final `2023-12-17 23:00Z` bar) | `99.9706%` |
| `p_bar_5m` fallback bars (`vol == 0` → `(O+H+L+C)/4`) | `203` |
| `p_bar_5m` physical-range anomaly patched (`pbar_anomaly_patched`) | `1` (incl. warmup: `1`) |
| Multi-epoch symbols (`>= 24h` halt split) | `0` (none) |
| `force_close_flag` events | `4` |
| Frozen bars total / inside member months | `173` / `173` |
| Daily `1h` patch rows merged (`2022-02` & `2022-04`) | `4,152` |
| Daily `5m` patch rows merged (`2022-02` & `2022-04`) | `3,600` |
| Quarantined funding rows (`|jitter_ms| > 1,000 ms`) | `0` |
| CSV `funding_interval_hours != Δcalc_time` mismatches caught | `98` |

### Missing Stream Symbol-Months (explicitly masked to `NaN` via `mask_missing_months`, never zero-filled)

| Stream | Missing `(sym, month)` Count | Examples |
| --- | ---: | --- |
| `klines_1h` | 0 |  |
| `fundingRate` | 11 | `BNXUSDT:2022-12`, `BNXUSDT:2023-01`, `ICPUSDT:2021-07`, `ICPUSDT:2021-08`, `ICPUSDT:2021-09`, `ICPUSDT:2021-10`, `ICPUSDT:2021-11`, `ICPUSDT:2022-01`, `ICPUSDT:2022-02`, `TLMUSDT:2021-11`, `TLMUSDT:2021-12` |
| `markPriceKlines_1h` | 0 |  |
| `premiumIndexKlines_1h` | 0 |  |
| `klines_5m` | 0 |  |

### Funding Settlement Interval Distribution (`Δcalc_time`, strictly never CSV column)

| Interval | Settlement Count |
| --- | ---: |
| `2.0h` | 195 |
| `4.0h` | 1,488 |
| `6.0h` | 1 |
| `8.0h` | 116,149 |

### Pre-Training Gap Patch Audit (`2022-02-26..28`, `2022-04-01..02`)

| Date (UTC) | Symbols Present | Bars Present / Expected |
| --- | ---: | ---: |
| `2022-02-26` | 35 | 840 / 840 |
| `2022-02-27` | 35 | 840 / 840 |
| `2022-02-28` | 35 | 840 / 840 |
| `2022-04-01` | 34 | 816 / 816 |
| `2022-04-02` | 34 | 816 / 816 |

---

## 2b. Physical-Range Anomaly Patch & Top-10 Hourly Spike Audit (`measured`)

### `p_bar_5m` Physical-Range Anomaly Patch (`pbar_anomaly_patched`)

Rule: any row with finite `p_bar_5m` violating `[0.999 * low_next_1h, 1.001 * high_next_1h]` OR its own `5m` bar bounds `[0.999 * low_5m, 1.001 * high_5m]` falls back to `open_next_1h` (when finite & `> 0`), else `p_bar_ohlc4`, and sets `pbar_anomaly_patched = True`.

- **Patched count (`hourly_panel.parquet`):** **`1`** (`post-patch assertion: 0 violations across all non-terminal rows`)

| Symbol | Candle `open_time` (UTC) | Raw `p_bar_5m` | Patched `p_bar_5m` (Source) | Next-1h `[low, high]` | Raw 5m `vol` / `qv` |
| --- | --- | ---: | ---: | --- | --- |
| `ARBUSDT` | `2023-09-19T15:00:00+00:00` | `4.421188` | `0.845100` (`open_next_1h`) | [0.838800, 0.845900] | vol=`181162.3`, qv=`800952.51` |

*(Note: on the raw Binance `5m` CSV row `ARBUSDT 2023-09-19 16:00:00Z`, `volume = 181,162.3` was corrupted to less than `taker_buy_volume = 264,158.9`, while `quote_volume = 800,952.507` remained intact — causing raw `qv / vol = 4.421188` vs `open_next_1h = 0.8451`. Four other exact-bound breaches at `2022-05-28 16:00:00Z` — `ZRXUSDT`, `RUNEUSDT`, `ATOMUSDT`, `MTLUSDT` — were `pbar_fallback = True` flat zero-volume bars within `<= 0.0525%` of `low_next_1h`/`high_next_1h`, well inside the `0.1%` tolerance.)*

### Single-Hour `> 50%` Jump Audit (Post-Patch, Unsealed `hourly_panel.parquet`)

- **`close` (`|Δclose| > 50%`):** **`14`** rows total (top 10 below — all legitimate `LUNA 2022-05`, `UNFI/BEL 2022-06`, `SUSHI/XLM 2021-05`, `DOGE 2021-01` events; `2023` has `0` rows).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
| `LUNAUSDT` | `2022-05-11 13:00Z` | 0.503 → 2.4263 | +382.37% | [0.503, 2.777] | `True` | `False` |
| `UNFIUSDT` | `2022-06-07 20:00Z` | 5.028 → 19.771 | +293.22% | [4.992, 37.99] | `False` | `False` |
| `LUNAUSDT` | `2022-05-12 10:00Z` | 0.0198 → 0.0627 | +216.67% | [0.0157, 0.0995] | `True` | `False` |
| `SUSHIUSDT` | `2021-05-19 13:00Z` | 7.281 → 14.839 | +103.80% | [6.092, 23.147] | `True` | `False` |
| `LUNAUSDT` | `2022-05-12 09:00Z` | 0.0654 → 0.0198 | -69.72% | [0.0194, 0.0686] | `True` | `False` |
| `DOGEUSDT` | `2021-01-29 03:00Z` | 0.048744 → 0.081865 | +67.95% | [0.048747, 0.0887] | `False` | `False` |
| `LUNAUSDT` | `2022-05-11 12:00Z` | 1.365 → 0.503 | -63.15% | [0.4761, 1.449] | `True` | `False` |
| `UNFIUSDT` | `2022-06-13 20:00Z` | 4.487 → 7.243 | +61.42% | [4.485, 7.686] | `False` | `False` |
| `BELUSDT` | `2022-06-07 20:00Z` | 1.0108 → 1.61 | +59.28% | [1.0051, 1.995] | `True` | `False` |
| `SUSHIUSDT` | `2021-05-19 12:00Z` | 17.54 → 7.281 | -58.49% | [5.829, 17.9] | `True` | `False` |

- **`p_bar_5m` (`|Δp_bar_5m| > 50%`):** **`5`** rows total (post-patch; previously `7` incl. `ARBUSDT 2023-09-19 15:00Z` & `16:00Z`).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
| `LUNAUSDT` | `2022-05-11 13:00Z` | 0.560655 → 2.97774 | +431.12% | [0.503, 2.777] | `True` | `False` |
| `LUNAUSDT` | `2022-05-12 10:00Z` | 0.0183109 → 0.0566708 | +209.49% | [0.0157, 0.0995] | `True` | `False` |
| `LUNAUSDT` | `2022-05-12 09:00Z` | 0.0606885 → 0.0183109 | -69.83% | [0.0194, 0.0686] | `True` | `False` |
| `XLMUSDT` | `2021-05-19 13:00Z` | 0.257481 → 0.403392 | +56.67% | [0.214, 0.49111] | `True` | `False` |
| `LUNAUSDT` | `2022-05-11 12:00Z` | 1.29087 → 0.560655 | -56.57% | [0.4761, 1.449] | `True` | `False` |

- **`mark_close` (`|Δmark_close| > 50%`):** **`18`** rows total (top 10 below — `LUNA 2022-05` post-halt `is_frozen = True` rows are masked from trading, all other rows match `close` moves).

| Symbol | Candle `open_time` (UTC) | `prev → cur` | Jump | Bar `[low, high]` | `tradable` | `is_frozen` |
| --- | --- | ---: | ---: | --- | :---: | :---: |
| `LUNAUSDT` | `2022-05-11 13:00Z` | 0.55858 → 2.4386 | +336.57% | [0.503, 2.777] | `True` | `False` |
| `UNFIUSDT` | `2022-06-07 20:00Z` | 5.03517 → 19.66 | +290.45% | [4.992, 37.99] | `False` | `False` |
| `LUNAUSDT` | `2022-05-12 10:00Z` | 0.0215372 → 0.0696565 | +223.42% | [0.0157, 0.0995] | `True` | `False` |
| `LUNAUSDT` | `2022-05-12 23:00Z` | 0.00238851 → 0.00032 | -86.60% | [0.008, 0.008] | `False` | `True` |
| `LUNAUSDT` | `2022-05-12 21:00Z` | 0.027159 → 0.00400499 | -85.25% | [0.008, 0.008] | `False` | `True` |
| `LUNAUSDT` | `2022-05-13 00:00Z` | 0.00032 → 5e-05 | -84.38% | [0.008, 0.008] | `False` | `True` |
| `SUSHIUSDT` | `2021-05-19 13:00Z` | 8.35071 → 14.805 | +77.29% | [6.092, 23.147] | `True` | `False` |
| `LUNAUSDT` | `2022-05-12 19:00Z` | 0.0222303 → 0.038294 | +72.26% | [0.008, 0.008] | `False` | `True` |
| `DOGEUSDT` | `2021-01-29 03:00Z` | 0.0487383 → 0.081674 | +67.58% | [0.048747, 0.0887] | `False` | `False` |
| `LUNAUSDT` | `2022-05-12 09:00Z` | 0.0655 → 0.0215372 | -67.12% | [0.0194, 0.0686] | `True` | `False` |

- **Top 10 `|funding_per_h|`:** all consistent with Binance `2h` dynamic funding interval compression during extreme short squeezes/crashes (`STMX 2023-07`, `OMG 2021-11`, capped at `-2.5%` per settlement).

| Symbol | Candle `open_time` (UTC) | `last_funding_rate` | Interval | `funding_per_h` | `settles_at_close` | `tradable` |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| `STMXUSDT` | `2023-07-23 10:00Z` | -2.5000% | 2h | -1.2500%/h | `False` | `False` |
| `STMXUSDT` | `2023-07-23 09:00Z` | -2.5000% | 2h | -1.2500%/h | `True` | `False` |
| `OMGUSDT` | `2021-11-12 01:00Z` | -2.4000% | 2h | -1.2000%/h | `False` | `True` |
| `OMGUSDT` | `2021-11-12 02:00Z` | -2.4000% | 2h | -1.2000%/h | `False` | `True` |
| `OMGUSDT` | `2021-11-12 00:00Z` | -2.4000% | 2h | -1.2000%/h | `False` | `True` |
| `OMGUSDT` | `2021-11-11 23:00Z` | -2.4000% | 2h | -1.2000%/h | `True` | `True` |
| `OMGUSDT` | `2021-11-11 22:00Z` | -2.4000% | 2h | -1.2000%/h | `False` | `True` |
| `OMGUSDT` | `2021-11-11 21:00Z` | -2.4000% | 2h | -1.2000%/h | `True` | `True` |
| `OMGUSDT` | `2021-11-11 20:00Z` | -2.4000% | 2h | -1.2000%/h | `False` | `True` |
| `OMGUSDT` | `2021-11-11 19:00Z` | -2.4000% | 2h | -1.2000%/h | `True` | `True` |

### Additional Upstream Observation: `1h` Bar `quote_volume / volume` Self-Consistency (Unpatched, Report Only)

Across all `961,831` rows, **`9`** `1h` bars (all in Sep–Nov `2023`) have `1h` `quote_volume / volume` outside `[0.999 * low, 1.001 * high]` due to upstream Binance archive `volume` corruption (including `ARBUSDT 2023-09-19 16:00Z`; `0` rows have `1h` `taker_buy_volume > 1.001 * volume`). The other `7` did not affect `p_bar_5m` (their `HH:00..HH:05` `5m` bars were clean or mid-hour). Left unpatched here because downstream strategies should decide whether to filter `1h` `volume`/`quote_volume`-derived features on these timestamps.

| Symbol | Candle `open_time` (UTC) | `vwap_1h` | Bar `[low, high]` | `tradable` |
| --- | --- | ---: | --- | :---: |
| `ARBUSDT` | `2023-09-19 16:00Z` | `0.956634` | [0.8388, 0.8459] | `True` |
| `CRVUSDT` | `2023-09-20 13:00Z` | `0.463447` | [0.434, 0.439] | `True` |
| `DOTUSDT` | `2023-11-14 11:00Z` | `7.3456` | [5.281, 5.407] | `True` |
| `NMRUSDT` | `2023-09-19 16:00Z` | `13.5993` | [12.49, 12.6] | `False` |
| `SUIUSDT` | `2023-09-20 13:00Z` | `0.628945` | [0.439, 0.4434] | `True` |
| `SUIUSDT` | `2023-11-30 12:00Z` | `1.27913` | [0.6019, 0.6093] | `True` |
| `TRBUSDT` | `2023-09-21 07:00Z` | `40.8885` | [33.547, 34.187] | `False` |
| `UNFIUSDT` | `2023-09-21 07:00Z` | `8.85343` | [7.65, 7.698] | `True` |
| `XRPUSDT` | `2023-11-14 11:00Z` | `0.827506` | [0.6474, 0.6556] | `True` |

---

## 3. `RT-P0-16`: Unsealed `1m` vs `5m` Post-Close VWAP Spot Check (`measured`)

Comparison of `p_bar_5m = quote_volume / volume` (5m bar `HH:00..HH:04:59`) against `mean(1m_close[t+1..t+5])` across **`12` representative unsealed `(symbol, month)` archives (`8,732` hours)**:

- **Overall (`5m VWAP` vs `mean(1m close)`):**
  - Mean signed: **`+0.027 bps`** (`median signed: +0.067 bps`)
  - Mean abs: **`3.911 bps`**
  - Median abs: **`2.245 bps`**
  - 95th pct abs: **`13.434 bps`**
  - Max abs: **`103.894 bps`**
- **Sensitivity (`5m VWAP` vs `mean(1m OHLC4)`):**
  - Mean signed: `-0.096 bps`, Mean abs: `3.334 bps`, Median abs: `1.650 bps`, 95th pct: `11.945 bps`, Max abs: `94.987 bps`

| Symbol | Month | Hours | Mean Signed (bps) | Mean Abs (bps) | Median Abs (bps) | p95 Abs (bps) | Max Abs (bps) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BTCUSDT` | `2021-06` | 720 | +0.652 | 4.143 | 2.551 | 13.946 | 59.424 |
| `BTCUSDT` | `2022-05` | 743 | +0.142 | 2.417 | 1.490 | 8.009 | 26.896 |
| `BTCUSDT` | `2023-06` | 720 | -0.129 | 1.718 | 0.818 | 5.140 | 62.472 |
| `ETHUSDT` | `2021-06` | 720 | +0.281 | 4.953 | 3.622 | 14.395 | 30.941 |
| `ETHUSDT` | `2022-05` | 743 | +0.196 | 3.257 | 2.316 | 9.582 | 28.773 |
| `ETHUSDT` | `2023-06` | 720 | -0.183 | 1.936 | 0.967 | 6.355 | 43.695 |
| `SOLUSDT` | `2021-06` | 720 | -0.185 | 6.641 | 4.443 | 18.852 | 53.283 |
| `SOLUSDT` | `2022-05` | 743 | +0.007 | 5.383 | 3.689 | 14.707 | 81.985 |
| `SOLUSDT` | `2023-06` | 720 | -0.328 | 3.497 | 2.191 | 10.737 | 55.189 |
| `DOGEUSDT` | `2021-06` | 720 | +0.820 | 6.297 | 3.967 | 21.398 | 75.765 |
| `DOGEUSDT` | `2022-05` | 743 | -0.436 | 4.245 | 2.645 | 12.567 | 103.894 |
| `DOGEUSDT` | `2023-06` | 720 | -0.508 | 2.452 | 1.540 | 7.041 | 48.818 |

---

## 4. Download Summary (`measured`)

```json
{
  "fundingRate": {
    "http_404": 11,
    "s3_cached": 1328
  },
  "klines_1h": {
    "s3_cached": 1339
  },
  "klines_1h_daily_patch": {
    "cached": 173
  },
  "klines_1m": {
    "cached": 12
  },
  "klines_5m": {
    "cached": 1080
  },
  "klines_5m_daily_patch": {
    "cached": 150
  },
  "markPriceKlines_1h": {
    "cached": 1339
  },
  "premiumIndexKlines_1h": {
    "cached": 1339
  }
}
```

## 5. Output Files

- [hourly_panel.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/hourly_panel.parquet)
- [warmup_2020_12.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/warmup_2020_12.parquet)
- [monthly_universe.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/monthly_universe.parquet)
- [dataset_manifest.json](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/dataset_manifest.json)
- [unsealed_data_audit.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/unsealed_data_audit.md)
