# Phase 0 Independent Re-Verification Report

**Verifier:** Statistician (independent; did NOT author [run_census.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_census.py) or [run_feasibility.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_feasibility.py))  
**Date (UTC):** `2026-12-24` (`measured`)  
**Scope:** Independent re-verification of Phase 0 fixes for `RT-P0-01`, `RT-P0-02`, `RT-P0-03`, `RT-P0-11`, `RT-P0-12`, `RT-P0-15`, plus `RT-P0-13` Check `4e` regex hardening and full `71`-month / `22,791`-zip raw audit.  
**Verifier Script:** [verify_phase0.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/verify_phase0.py)  
**Exact Rerun Command:** `.venv\Scripts\python.exe research/phase0/verify_phase0.py`  
**Overall Result:** **`26 PASS` / `0 FAIL` / `1 INFO` / `27 TOTAL`** (exit code `0`, `10 s`, `measured`).  
**Sealed-Slice Compliance:** **PASS (`0` leaks detected)** on Purge Gap 2 + Final (`2023-12-18 00:00 UTC` – `2026-11-30 23:00 UTC`).  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<link/ref>)`**, or **`assumed`**.

---

## 1. Fix Verification Matrix (`RT-P0-*`)

| Red Team ID | Status | Independently Verified Result (`measured`) |
| --- | :---: | --- |
| **`RT-P0-01`** | **PASS** | `690` candidate USDT-M perpetuals (`517` `TRADING` + `141` `SETTLING` + `29` `ABSENT` + **`3` recovered pre-TradFi collisions**: `ANTUSDT` `2021-12..2024-05` `30m`, `MDTUSDT` `2023-06..2026-09` `40m`, `NUUSDT` `2021-10..2022-02` `5m`); **`22,791`** monthly `1d` zips (`<=2026-11`, exact match to `s3_manifest.json`); **`0` 4th collision** across all `248` live `TRADIFI_PERPETUAL` S3 prefixes (`245` pure + `3` collisions); `ANTUSDT` audited in `delisted_frozen_audit.parquet`; **`sum(delistings_in_month) = 167`** (`141 + 29 + 3 - 5 active 2026-11-29/30 - 1 pre-2021 LENDUSDT = 167`). Pre-seal best trailing-30d `qv` ranks match `census_report.md` verbatim (`ANT` `#46` `2022-03` `$2,535.1M`; `MDT` `#66` `2023-12` `$2,125.6M` vs `#30` `FIL` `$5,503.9M`; `NU` `#111` `2022-02` `$700.7M`; `0` top-30 appearances). |
| **`RT-P0-02`** | **PASS** | Recomputed causal trailing-30d `volume > 0` eligibility & Top-30 across **all `71/71` months** from raw `22,791` `1d` zips (`0` mismatches; 5-month spot check: `2021-01 = 70`, `2022-10 = 139`, `2023-12 = 204`, `2025-03 = 338`, `2026-11 = 525`). All **`87`** halted phantom overcounts across **`41` months** eliminated (`CTK: 11`, `CVC: 29`, `CVX: 13`, `ICP: 2`, `LIT: 9`, `MAVIA: 2`, `SLP: 13`, `TLM: 8`). Confirmed **`170`** recently-delisted `(symbol, month)` pairs (`la < M_start`, active in trailing `30d`) and exact **`3` Top-30 membership changes** vs old `la >= M_start`: `2022-06` (`+LUNAUSDT / -LTCUSDT`), `2022-12` (`+FTTUSDT / -ATOMUSDT`), `2025-05` (`+ALPACAUSDT / -DOTUSDT`). |
| **`RT-P0-03`** | **PASS** | Isolated temp-dir rerun of `run_feasibility.py` byte-identical (`symbol_feasibility.parquet = 461,715 B`, `account_comparison.parquet = 40,545 B`). Independently verified across all `517` `TRADING` USDT-M perpetuals: quantized `smallest_valid_order_usdt` gives **`0/510` `<= $5.00`** (`517/517` `> $5.00`), **`491/510` `<= $5.60`**, **`492/510` `<= $6.00`** (`426/510` strict `step <= $0.15`; `492/510` unquantized `<= $5.00`); `BTCUSDT` = **`$99.3107`** in `smallest_valid_order_usdt`, `min_slot_usdt_full`, `single_btc` (`top5_unfiltered = $496.554`, `top30_unfiltered = $2,979.32`; `0` diffs across all `517` symbols on `min_slot_usdt_*`); `binding_constraint` = **`513` `MIN_NOTIONAL+STEP_SIZE` + `4` `LOT_STEP` + `0` `MIN_NOTIONAL` + `0` `MIN_QTY`** (`0` diffs). |
| **`RT-P0-11`** | **PASS** | `is_crypto_coin` requires explicit `"Crypto" in underlyingSubType`, excluding `CTUSDT` (`COIN:['Alpha']`) and `PREDICTUSDT` (`COIN:['DeFi']`) along with `BTCDOMUSDT`, `ALLUSDT`, `USDCUSDT`, `PAXGUSDT`, `XAUTUSDT`: **`510/517`** pure crypto eligible (`0` mismatches). |
| **`RT-P0-12`** | **PASS** | `18` `*SETTLED`-containing S3 renames confirmed in `s3_manifest.json` (`symbol_buckets.EXCLUDED_NON_USDT` & `excluded_non_usdt_settled_renames.count == 18`, incl. double-suffixed `AERGOUSDTSETTLEDSETTLED`) and `census_report.md` (`18`, zero `17` occurrences). |
| **`RT-P0-13` (4e)** | **PASS** | Check `4e` regex hardened to catch dollar amounts, `bps`/`bp`, returns, drawdowns, annualized vol, `SR`/Sharpe, funding rates, and OI values. Synthetic leak self-test (`"BTC mean daily return 0.0024, max drawdown 34%, ann vol 62%, SR 1.42"`) caught (`True`); `0` unallowlisted hits in `census_report.md` (3 allowlisted lines = pre-seal `2022-02`/`2022-03`/`2023-12` trailing-30d `qv` metadata for `ANT`/`MDT`/`NU`). Check `3g` also expanded to `15–29d` (`AERGO`, `BNX`, `PUMP` surfaced alongside the `9` `>=30d` symbols = `12` total). |
| **`RT-P0-15`** | **PASS** | `delisted_frozen_audit.parquet` `klines_1m_last_month`: **`16/20` `NOT_QUERIED`**, `0` `NOT_LISTED`, `1` `2024-05` (`SRMUSDT`), `3` `2026-11` (`FTTUSDT`, `OMGUSDT`, `WAVESUSDT`), exact match to `s3_manifest.json` `klines_1m_sample_availability`. |

---

## 2. Check-by-Check Summary (`verify_phase0.py`)

| Check ID | Status | Key Measured Result |
| --- | :---: | --- |
| `1.byte_eq_symbol_feasibility.parquet` | **PASS** | Exact byte-for-byte match (`461,715` bytes) |
| `1.byte_eq_account_comparison.parquet` | **PASS** | Exact byte-for-byte match (`40,545` bytes) |
| `2.btc_price_provenance` | **PASS** | Raw `ticker=49,655.80`, `mid=49,655.3500`, `serverTime=2026-12-24 09:11:55 UTC`, `_fetched_utc=2026-12-24T17:30:09.405409+00:00` |
| `2.ei_counts` | **PASS** | `total=983`, `PERP(T/S/P)=517/141/1`, `TRADIFI(T/S)=259/1`, `QTR=4`, `nonUSDT=60` |
| `2.spot_9_symbols` | **PASS** | `9/9` symbols match raw JSONs incl. quantized `min_slot_usdt_*` (`0` mismatches) |
| `2.rt_p0_11_is_crypto_coin` | **PASS** | `510/517` pure crypto; `CTUSDT` & `PREDICTUSDT` excluded (`0` mismatches) |
| `2.rt_p0_03_quantized_rules` | **PASS** | `q<=5.00: 0/510`, `q<=5.60: 491/510`, `q<=6.00: 492/510` (`strict: 426`); `BTC=$99.3107`; `bind=513/4/0/0`; `slot_diff=0`, `bind_diff=0` |
| `2.vps_drag_sr_math` | **PASS** | `12/12` (`equity × VPS`) drag & break-even SR tiers match (`0` mismatches) |
| `3a.s3_window_end` | **PASS** | `2026-11`: `661` `1d` zips; partial `2026-12`: `0` |
| `3a.rt_p0_01_collisions_and_22791` | **PASS** | `cand=690`, `1d_zips=22,791`, `tradifi_s3=248`, collisions=`[ANT, MDT, NU]` (`0` 4th collision), `ANT` in `delisted_frozen_audit.parquet` |
| `3a.rt_p0_02_causal_all71_months` | **PASS** | `71/71` exact raw `1d` match (`0` mismatches); `spot5=[70, 139, 204, 338, 525]`; `87` phantoms removed across `41` mo; `170` recently-delisted; `3` Top-30 changes (`2022-06`, `2022-12`, `2025-05`); `sum_delistings=167` |
| `3a.monthly_census_totals` | **PASS** | `71` mo, `top_n=2,130`, `h1=2,129/2,130`, `funding=2,121/2,130`, `mark1h=2,128/2,130`, `prem1h=2,128/2,130`, `missing_1h=1,584`, `mid_frozen_1h=521` |
| `3b.SRMUSDT_frozen_tail` | **PASS** | `last_active=2022-11-15 04:00:00`, `post_delist_frozen=13,443`; `2022-10=28,624B -> 2022-12=4,946B (-82.7%)`, `744/744` & `656/656` frozen |
| `3b.FTTUSDT_frozen_tail` | **PASS** | `last_active=2022-11-14 04:00:00`, `post_delist_frozen=35,467` |
| `3b.RAYUSDT_frozen_tail` | **PASS** | `last_active=2022-11-15 04:00:00`, `post_delist_frozen=35,443` |
| `3c.fil_2022_gaps` | **PASS** | `2022-02`: `600/672` (`72h` miss); `2022-04`: `48h` miss |
| `3d.2024_10_28_and_aia_frozen` | **PASS** | `2024-10-28 20:00 UTC`: `42/42` zips `vol==0, O==H==L==C, trades==0`; `AIA 2025-12=491` frozen |
| `3e.funding_jitter_and_sol_2h` | **PASS** | Exact raw match: `2,940` files, `319,257` unique ts, `144,210` off-boundary (`45.17%`), `max_jit=47ms`, `0` `>1,000ms`, `SOL 2022-11`: `98` `2h` intervals |
| `3f.oi_btc_dups_and_eth_start` | **PASS** | `BTC 2020-09-01`: `576/288` (`288` dups); `BTC 2026-11-30`: `288/288`; `11/11` `ETH`+majors start `2021-12-01` |
| `3g.halted_relisted_diagnostic` | **INFO** | `>=30d` (`9`): `AIA (39d)`, `CTK (393d)`, `CVC (898d)`, `CVX (434d)`, `ICP (108d)`, `LIT (325d)`, `MAVIA (99d)`, `SLP (433d)`, `TLM (293d)`; `15–29d` (`3`): `AERGO (19d)`, `BNX (21d)`, `PUMP (26d)` |
| `3h.rt_p0_12_and_rt_p0_15` | **PASS** | `18` `*SETTLED` renames (`AERGOUSDTSETTLEDSETTLED` incl., `census_report.md` updated); `delisted_frozen_audit.parquet` `NOT_QUERIED=16/20`, `NOT_LISTED=0` |
| `4a.census_parquet_columns` | **PASS** | `0` prohibited columns across 4 census Parquet tables (CSV -> Parquet migration) |
| `4b.no_plots_in_phase0` | **PASS** | `0` plot/image/html files in `research/phase0/` |
| `4c.run_census_parser_seal` | **PASS** | `del_OHLC=True`, `funding_skips_row[2]=True`, `metrics_skips_OI_cols=True` |
| `4d.feasibility_live_label_seal` | **PASS** | `no_hist_access=True`, live snapshot disclaimer present |
| `4e.census_report_text_scan` | **PASS** | Tightened regex catches synthetic leak (`True`); `0` unallowlisted hits in `census_report.md` (`3` allowlisted pre-seal `qv` lines) |
| `5.tradifi_reconciliation` | **PASS** | USDT `TRADIFI`: `ei=260` (`259 TRADING + 1 SETTLING`) vs `S3=248` (`245` pure + `3` collisions `[ANT, MDT, NU]`); delta=`12` Dec-2026 `TRADING` (no S3 zip yet); non-USDT `TRADIFI=14` (`SPCXUSD1` in S3) |

---

## 3. Spot-Check Table — Live Contract Specs (`2026-12-24` Snapshot)

*(Live contract specs only — NOT historical Final-slice data; `measured` from `exchange_info.json` & `book_tickers.json`; taker fee `5.0 bps`/side `sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule).)*

| Symbol | Mid Price | `minNotional` | `stepSize` | `step$` | `qMin` (`steps`) | `binding_constraint` | Match |
| --- | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `BTCUSDT` | `$49,655.3500` | `$50.00` | `0.001` | `$49.6554` | **`$99.3107`** (`2×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |
| `ETHUSDT` | `$1,578.5750` | `$20.00` | `0.001` | `$1.5786` | **`$20.5215`** (`13×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |
| `LINKUSDT` | `$7.9945` | `$20.00` | `0.01` | `$0.0799` | **`$20.0662`** (`251×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |
| `AVAXUSDT` | `$6.0145` | `$5.00` | `1` | `$6.0145` | `$6.0145` (`1×`) | `LOT_STEP` | OK |
| `AAVEUSDT` | `$95.0350` | `$5.00` | `0.1` | `$9.5035` | `$9.5035` (`1×`) | `LOT_STEP` | OK |
| `QNTUSDT` | `$119.6250` | `$5.00` | `0.1` | `$11.9625` | `$11.9625` (`1×`) | `LOT_STEP` | OK |
| `ZECUSDT` | `$778.2550` | `$5.00` | `0.001` | `$0.7783` | `$5.4478` (`7×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |
| `SOLUSDT` | `$61.2250` | `$5.00` | `0.01` | `$0.6122` | `$5.5102` (`9×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |
| `XRPUSDT` | `$0.8116` | `$5.00` | `0.1` | `$0.0812` | `$5.0322` (`62×`) | `MIN_NOTIONAL+STEP_SIZE` | OK |

---

## 4. Remaining Open Items (Non-Phase-0-Close-Blocking)

- **All `3` Phase 0 Close blockers (`RT-P0-01`, `RT-P0-02`, `RT-P0-03`) and `RT-P0-11`, `RT-P0-12`, `RT-P0-15`, plus `RT-P0-13` `4e`/`3g` hardening are independently verified `PASS`.**
- **Disclosed causal `k = 30d` trade-off (`RT-P0-02`):** `170` recently-delisted `(symbol, month)` pairs cause `LUNAUSDT 2022-06` (missing `1h`/`funding` zip), `FTTUSDT 2022-12` (`+744` post-delist frozen), and `ALPACAUSDT 2025-05` (`+744` post-delist frozen). Phase 1+ data loader should use a tight causal recency filter (`vol > 0` in trailing `k <= 3d`) after patching `2022-02-26..28` via `daily/klines/`.
- **Minor housekeeping note:** `data/cache/s3` retains a few legacy `fundingRate` zips from the pre-fix run (e.g., `LTCUSDT`/`ATOMUSDT`/`DOTUSDT`); zero impact on `run_census.py` or `verify_phase0.py` (exact `2,940` files verified).
- **Still open for Phase 1/2 (per Red Team):** `RT-P0-04` (epoch-splitting `12` halted/relisted contracts), `RT-P0-05` (`25h` purge gap for `P_bar_{t+24}`), `RT-P0-06` (live quote staleness / L2 depth), `RT-P0-07` (`σ>=100%` vol-target & floor-only rounding), `RT-P0-08` (turnover-adjusted break-even SR), `RT-P0-09` (`Δcalc_time` funding schedule & missing zips), `RT-P0-10` (`2022-02`/`04` daily patch & `vol==0` mask), `RT-P0-14` (`recent_2026_11_top30` OI cohort disclosure), `RT-P0-16` (`1m` coverage audit across unsealed `top30`).
