# Phase 0 Data Integrity Census Report — Binance USDT-M Perpetuals

**Owner:** Data & Microstructure Engineer  
**Date (UTC):** `2026-12-24` (`measured`)  
**Pre-Registration:** [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md)  
**Reproducible Script:** [run_census.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_census.py)  
**Artifacts:** [s3_manifest.json](file:///c:/Users/lgtm/Documents/trade/research/phase0/s3_manifest.json) · [monthly_census.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/monthly_census.parquet) · [delisted_frozen_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/delisted_frozen_audit.parquet) · [funding_interval_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/funding_interval_audit.parquet) · [oi_coverage.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/oi_coverage.parquet)  
**Labeling Convention:** Every number is labeled **`measured`**, **`sourced (<link/ref>)`**, or **`assumed`**.

---

## 1. Seal Attestation & Window Verification

- **Strict seal rule honored (`measured`):** On **Purge Gap 2 (`2023-12-18 00:00 UTC` – `23:00 UTC`)** and **Final (`2023-12-19 00:00 UTC` – `2026-11-30 23:00 UTC`)**, [run_census.py](file:///c:/Users/lgtm/Documents/trade/research/phase0/run_census.py) inspected **metadata and integrity flags only**:
  - `klines`: `open_time`, `volume > 0`, `quote_volume` (strictly for point-in-time trailing 30d top-30 ranking), `trades`, and boolean `open == high == low == close` evaluated immediately inside the parser with OHLC floats deleted before return.
  - `fundingRate`: `calc_time` and `funding_interval_hours` only (`last_funding_rate` column ignored completely across all slices).
  - `daily/metrics` (OI): S3 object dates, compressed byte sizes, and `create_time` row/duplicate counts only (OI values ignored completely across all slices).
  - **Zero** prices, returns, volatility, Sharpe ratios, correlations, basis/premium values, `last_funding_rate` statistics, OI values, or plots were computed or exported for any slice.
- **Exact window confirmed (`measured` via S3 `ListObjectsV2`):**
  - Window: `2021-01-01 00:00 UTC` to `2026-11-30 23:00 UTC` (`71` complete calendar months, `2,160` days, `51,840` hours).
  - Earliest `klines/1d` archive month seen across USDT-M perpetuals: **`2020-01`** (`measured`).
  - Latest complete calendar month confirmed in `data.binance.vision`: **`2026-11`** (`measured`).
  - Partial month **`2026-12`**: **`False` (`0` symbols present in S3 monthly `klines/1d`)** (`measured`).
- **Locked time split (`sourced`: [phase0_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase0/phase0_preregistration.md)):** `Pre-training` `648 d` (`15,552 h`, `2021-01-01` – `2022-10-10`) | `Gap 1` `1 d` (`24 h`, `2022-10-11`) | `Selection` `432 d` (`10,368 h`, `2022-10-12` – `2023-12-17`) | `Gap 2` `1 d` (`24 h`, `2023-12-18`) | `Final [SEALED]` `1,078 d` (`25,872 h`, `2023-12-19` – `2026-11-30`).

---

## 2. Symbol Universe Enumeration & Classification

Paginated S3 XML listing (`https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?list-type=2&prefix=data/futures/um/monthly/klines/&delimiter=/`, handling `IsTruncated`/`NextContinuationToken`) cross-referenced against live [exchange_info.json](file:///c:/Users/lgtm/Documents/trade/research/phase0/exchange_info.json) (`983` total symbols on `2026-12-24`, `measured`):

| Bucket | Count (`measured`) | Rule / Notes |
| --- | ---: | --- |
| **Total S3 `klines/` prefixes** | **`1,094`** | All `data/futures/um/monthly/klines/*/` prefixes |
| `PERP_TRADING` | `517` | `contractType == "PERPETUAL"`, `USDT`/`USDT`, `status == "TRADING"` |
| `PERP_SETTLING` | `141` | `contractType == "PERPETUAL"`, `USDT`/`USDT`, `status == "SETTLING"` (incl. `PNUTUSDT`, delisted Dec 2026) |
| `PERP_PENDING_TRADING` | `0` | Present in S3; see `EXCHANGEINFO_ONLY` below |
| `ABSENT_FROM_EXCHANGEINFO` | `29` | Ending `USDT`, no `_YYMMDD`, absent from live `exchangeInfo`; **all `29/29` have S3 `1d` archives** (e.g., `SRMUSDT`, `LUNAUSDT`, `MATICUSDT`, `RNDRUSDT`, `EOSUSDT`, `SXPUSDT`, `ANCUSDT`) |
| **Total candidate USDT-M perpetuals** | **`690`** | **`690/690` (`100.0%`) have `>= 1` monthly `1d` zip `<= 2026-11`** (`687` + **`3`** recovered pre-TradFi collisions below) |
| `HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION` | `3` | **Recovered (`RT-P0-01`):** `ANTUSDT`, `MDTUSDT`, `NUUSDT` — live `exchangeInfo.contractType == "TRADIFI_PERPETUAL"`, partitioned strictly by `ym < ei_onboard_ym` to retain historical crypto perpetual archives and exclude 2026 TradFi bars |
| `EXCHANGEINFO_ONLY_NO_S3_KLINES` | `1` | `GAIBUSDT` (`PERPETUAL`, `PENDING_TRADING`, `onboardDate = 2025-11-20 09:00 UTC`, zero S3 klines) |
| `EXCLUDED_TRADIFI_PERPETUAL` | `245` | Pure equity/ETF/FX/commodity USDT-ending perpetuals with **zero** pre-`onboardDate` S3 `1d` history (excluding the `3` collision tickers above; `SPCXUSD1` is counted in `EXCLUDED_NON_USDT`) |
| `EXCLUDED_NON_USDT` | `107` | `BUSD`/`USDC`/`USD1`/`U`/`BTC` pairs **plus `18` `*SETTLED`-suffixed S3 renames** (**`RT-P0-12`**, incl. double-suffixed `AERGOUSDTSETTLEDSETTLED` and `ICPUSDT_SETTLED`, plus `MDTUSDTSETTLED`, `SXPUSDTSETTLED`, etc.) |
| `EXCLUDED_DELIVERY` | `52` | Quarterly/delivery contracts matching `_[0-9]{6}$` (`BTC*`/`ETH*`) |

**Recovered `TRADIFI_PERPETUAL` ticker collisions (`RT-P0-01`, `measured`, metadata only):**

| Symbol | `ei_onboard_date_utc` | Pre-Onboard `1d` Months | First Active (`1d` UTC) | Last Active Pre-TradFi (`1d` UTC) | Best Trailing-30d `qv` Rank | Top-30 Appearances |
| --- | --- | --- | --- | --- | --- | --- |
| `ANTUSDT` | `2026-11-17 06:00:00` | `30` (`2021-12`–`2024-05`) | `2021-12-27 00:00:00` | `2024-04-01 00:00:00` | `#46` (`2022-03`, `$2,535.1M`) | `0` |
| `MDTUSDT` | `2026-10-21 09:20:00` | `40` (`2023-06`–`2026-09`)* | `2023-06-30 00:00:00` | `2024-05-16 00:00:00` | `#66` (`2023-12`, `$2,125.6M` vs `#30` `FILUSDT` `$5,503.9M`) | `0` |
| `NUUSDT` | `2026-11-12 09:30:00` | `5` (`2021-10`–`2022-02`) | `2021-10-21 00:00:00` | `2022-02-15 00:00:00` | `#111` (`2022-02`, `$700.7M`) | `0` |

*\*`MDTUSDT` `2025-11`–`2026-09` monthly `1d` zips contain `vol == 0` post-delisting frozen bars; `2026-10`+ is excluded as TradFi.*

**Notable microstructure quirks discovered (`measured`):**
- **Non-ASCII / CJK USDT-M perpetual tickers (`5` live `PERP_TRADING`):** `哈基米USDT`, `币安人生USDT`, `我踏马来了USDT`, `牛来USDT`, `龙虾USDT`. All data pipelines **must** UTF-8 URL-encode S3/REST keys.
- **Composite indices in `PERP_TRADING` / `PERP_SETTLING`:** `BTCDOMUSDT`, `ALLUSDT` (`TRADING`), `DEFIUSDT` (`SETTLING`), plus `BLUEBIRDUSDT`, `FOOTBALLUSDT` (`ABSENT_FROM_EXCHANGEINFO`).
- **S3 `TRADIFI_PERPETUAL` exclusion + `onboardDate` partitioning is critical:** Restricting only by `symbol.endswith("USDT")` without checking `exchangeInfo.contractType == "PERPETUAL"` contaminates the crypto universe with `245` pure TradFi contracts, while blindly dropping all `TRADIFI_PERPETUAL` tickers loses **`3`** historical crypto perpetuals (`ANTUSDT`, `MDTUSDT`, `NUUSDT`) (`measured`).

---

## 3. Point-in-Time Monthly Census (`2021-01` – `2026-11`)

Full 71-month table saved in [monthly_census.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/monthly_census.parquet). Downloaded and parsed **`22,791 / 22,791`** monthly `1d` zips (`0` errors, `0` failed downloads, `measured`).

- **Causal eligibility fix (`RT-P0-02`, `measured`):** `eligible_ge_60d_active` now checks `first_active <= M_start - 60d` **AND** at least `1` active (`volume > 0`) day in trailing `[M_start - 30d, M_start)` (replacing global `last_active_1d >= M_start`). This eliminates all **`87`** halted phantom `(symbol, month)` overcounts across **`41 / 71`** months (`CTKUSDT: 11`, `CVCUSDT: 29`, `CVXUSDT: 13`, `ICPUSDT: 2`, `LITUSDT: 9`, `MAVIAUSDT: 2`, `SLPUSDT: 13`, `TLMUSDT: 8`).
  - *Disclosed `k = 30d` window trade-off (`measured`):* Because `la >= M_start` is removed, **`170`** recently-delisted `(symbol, month)` pairs (delisted inside `[M_start - 30d, M_start)`) now remain counted as eligible under the `30d` rule alone, producing **`3` Top-30 membership changes** vs old `la >= M_start`: `2022-06` (`LUNAUSDT` delisted `2022-05-12` replaces `LTCUSDT` → `1` missing `1h` zip + `1` missing `fundingRate` zip), `2022-12` (`FTTUSDT` delisted `2022-11-14` replaces `ATOMUSDT` → `+744` `post_delist_frozen_1h`), and `2025-05` (`ALPACAUSDT` delisted `2025-04-30` replaces `DOTUSDT` → `+744` `post_delist_frozen_1h`). **Phase 1+ loader note:** after patching the `2022-02-26..28` monthly-zip outage from `daily/klines/`, apply a short causal recency filter (`vol > 0` in trailing `k <= 3d`) plus contract delisting metadata to exclude dead mid-month contracts cleanly.
- **Does January 2021 have `>= 30` eligible coins?** **YES** — **`70` eligible coins** (`>= 60 d` active history prior to `2021-01-01`, `87` total perps seen) (`measured`).
- **Eligible count range across all `71` months (`measured`):** min **`70`** (`2021-01`), max **`537`** (`2026-04`), final month `2026-11` = **`525`** (`690` total perps seen; `136` symbols emitting post-delisting frozen tails in `2026-11`; `sum(delistings_in_month) = 167`, reconciling exactly to `141 SETTLING + 29 ABSENT + 3 COLLISION - 5 active 2026-11-30 - 1 pre-2021 LENDUSDT = 167`).
- **Universe size rule outcome:** **`71 / 71` months use `top_n_used = 30`; `0` months skipped or capped below 30** (`measured`).
- **Selected milestone rows (`measured`, [monthly_census.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/monthly_census.parquet)):**

| Month | Slice | Total Perps Seen | Eligible `>= 60d` | `top_n_used` | New Listings | Delistings | Frozen-Tail Syms | `gap_count_1h` | `missing_hours_1h` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2021-01` | Pre-training | `87` | `70` | `30` | `6` | `0` | `0` | `0` | `0` |
| `2022-02` | Pre-training | `145` | `133` | `30` | `3` | `2` | `1` | `12` | `864` |
| `2022-04` | Pre-training | `153` | `135` | `30` | `5` | `2` | `1` | `15` | `720` |
| `2022-06` | Pre-training | `155` | `140` | `30` | `1` | `1` | `1` | `0` | `0` |
| `2022-10` | Pre/Gap1/Sel | `165` | `139` | `30` | `2` | `0` | `3` | `0` | `0` |
| `2022-12` | Selection | `166` | `147` | `30` | `0` | `0` | `6` | `0` | `0` |
| `2023-12` | Sel/Gap2/Final | `265` | `204` | `30` | `7` | `0` | `9` | `0` | `0` |
| `2024-10` | Final (SEALED) | `349` | `262` | `30` | `9` | `2` | `15` | `0` | `0` |
| `2025-05` | Final (SEALED) | `492` | `363` | `30` | `23` | `1` | `39` | `0` | `0` |
| `2025-12` | Final (SEALED) | `637` | `505` | `30` | `13` | `8` | `63` | `0` | `0` |
| `2026-04` | Final (SEALED) | `669` | `537` | `30` | `5` | `18` | `95` | `0` | `0` |
| `2026-11` | Final (SEALED) | `690` | `525` | `30` | `0` | `0` | `136` | `0` | `0` |

*Note:* `top_n_incomplete_30d_days` (`< 30` daily bars in trailing ranking window) was `0` in `68/71` months; `2022-03` (`10` symbols) and `2022-05` (`11` symbols) reflect the two 2022 monthly-zip edge gaps documented in Section 5, and `2022-06` (`1` symbol) reflects `LUNAUSDT` (delisted `2022-05-12`) entering under the `30d` causal trailing rule (`measured`).

---

## 4. Delisted Contracts, Frozen Candles & Cross-Dataset Desync

Full audit of **`20`** delisted/`SETTLING`/`ABSENT`/collision contracts (all **`11`** named targets **including recovered pre-TradFi `ANTUSDT`**, plus `9` additional highest historical `quote_volume` delisted contracts) saved in [delisted_frozen_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/delisted_frozen_audit.parquet) (`measured`).

- **Summary across the `20` audited contracts (`measured`):**
  - **`19 / 20`** emit post-delisting frozen `1h` candles (`200,839` total post-delisting frozen hours; only `PNUTUSDT` had `0` because it remained active through `2026-11-30 23:00 UTC` and settled on `2026-12-16 11:30 UTC`).
  - **`12 / 20`** have `fundingRate` monthly archives extending **past** `last_active_month`.
  - **`19 / 20`** have `markPriceKlines/1h` monthly archives extending **past** `last_active_month`.
- **`SRMUSDT` verification of Dec 2022 – May 2024 monograph claim (`measured`, confirms Round 1):**
  - `first_active_1h`: `2020-09-05 02:00:00 UTC`; `last_nonzero_vol_1h`: **`2022-11-15 04:00:00 UTC`** (`status = ABSENT_FROM_EXCHANGEINFO`).
  - `klines/1h` & `klines/1m` both end **`2024-05`** (`+18` months desync; **`13,443` post-delisting frozen `1h` hours**).
  - Zip byte-size cliff: `2022-10` (`1h = 28,624 B`, `1m = 1,221,368 B`) → `2022-12` (`1h = 4,946 B`, **`-82.7%`**; `1m = 237,711 B`, **`-80.5%`**) → `2024-05` (`1h = 4,348 B`; `1m = 211,574 B`).
  - `fundingRate` continues through **`2024-07`** (`+20` mo); `markPriceKlines/1h` continues through **`2025-07`** (`+32` mo); `premiumIndexKlines/1h` ends `2023-07` (`+8` mo).
- **Selected extreme examples (`measured`, [delisted_frozen_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/delisted_frozen_audit.parquet)):**

| Symbol | Status | Last Active (`1h` UTC) | `1h` File End (Desync) | Post-Delist Frozen `1h` | `funding` End (Desync) | `mark1h` End (Desync) | `1m` End |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| `SRMUSDT` | `ABSENT` | `2022-11-15 04:00` | `2024-05` (`+18m`) | `13,443` | `2024-07` (`+20m`) | `2025-07` (`+32m`) | `2024-05` |
| `FTTUSDT` | `SETTLING` | `2022-11-14 04:00` | `2026-11` (`+48m`) | `35,467` | `2025-06` (`+31m`) | `2026-11` (`+48m`) | `2026-11` |
| `RAYUSDT` | `SETTLING` | `2022-11-15 04:00` | `2026-11` (`+48m`) | `35,443` | `2025-06` (`+31m`) | `2026-11` (`+48m`) | `NOT_QUERIED` |
| `ANTUSDT` | `COLLISION` | `2024-04-01 08:00` | `2024-05` (`+1m`) | `1,367` | `2024-07` (`+3m`) | `2025-07` (`+15m`) | `NOT_QUERIED` |
| `WAVESUSDT` | `SETTLING` | `2024-06-11 08:00` | `2026-11` (`+29m`) | `21,663` | `2025-06` (`+12m`) | `2026-11` (`+29m`) | `2026-11` |
| `UNFIUSDT` | `SETTLING` | `2024-10-30 09:00` | `2026-11` (`+25m`) | `18,278` | `2025-06` (`+8m`) | `2026-11` (`+25m`) | `NOT_QUERIED` |
| `FTMUSDT` | `SETTLING` | `2025-01-06 09:00` | `2026-11` (`+22m`) | `16,646` | `2025-06` (`+5m`) | `2026-11` (`+22m`) | `NOT_QUERIED` |
| `OMGUSDT` | `SETTLING` | `2025-01-31 09:00` | `2026-11` (`+22m`) | `16,046` | `2025-06` (`+5m`) | `2026-11` (`+22m`) | `2026-11` |
| `LUNAUSDT` | `ABSENT` | `2022-05-12 15:00` | `2022-05` (`0m`) | `15` | `2022-05` (`0m`) | `2022-07` (`+2m`) | `NOT_QUERIED` |
| `MATICUSDT` | `ABSENT` | `2024-09-04 08:00` | `2024-09` (`0m`) | `169` | `2026-11` (`+26m`) | `2026-11` (`+26m`) | `NOT_QUERIED` |
| `EOSUSDT` | `ABSENT` | `2025-05-21 08:00` | `2025-05` (`0m`) | `1` | `2026-11` (`+18m`) | `2026-11` (`+18m`) | `NOT_QUERIED` |

*(Fixed per **`RT-P0-15`**: `klines_1m_last_month` now explicitly emits **`NOT_QUERIED`** for the `16/20` symbols not in the `13`-symbol `1m` sample query, distinguishing unqueried tickers from genuinely `ABSENT` listings. The `4` queried delisted symbols are `SRMUSDT` (`2024-05`), `FTTUSDT`, `OMGUSDT`, `WAVESUSDT` (`2026-11`); all `9` queried active majors listed `1m` through `2026-11`.)*

---

## 5. Top-30 `1h` Continuity, Frozen Bars & Schema Audit

Full audit of **`2,129 / 2,130` (`99.953%`)** point-in-time Top-30 `(symbol, month)` `klines/1h` zips (`279` unique symbols across `71` months; `1` missing file = `LUNAUSDT 2022-06` after `2022-05-12` delisting under `k = 30d` causal trailing rule; `0` failed downloads, `0` parse errors, `measured`):

| Split Slice | Expected `1h` Bars | Present | Missing (`%`) | Frozen / `vol==0` (`%`) |
| --- | ---: | ---: | ---: | ---: |
| **Pre-training** | `465,376` | `463,792` | **`1,584` (`0.3404%`)** | `0` (`0.0000%`) |
| **Gap 1** | `720` | `720` | `0` (`0.0000%`) | `0` (`0.0000%`) |
| **Selection** | `310,138` | `310,138` | `0` (`0.0000%`) | `0` (`0.0000%`) |
| **Gap 2** | `720` | `720` | `0` (`0.0000%`) | `0` (`0.0000%`) |
| **Final [SEALED]** | `772,483` | `772,483` | `0` (`0.0000%`) | **`521` (`0.0674%`)** |
| **Total** | **`1,549,437`** | **`1,547,853`** | **`1,584` (`0.1022%`)** | **`521` (`0.0336%`)** |

**Root causes identified (`measured`):**
1. **All `1,584` missing `1h` bars** occur in **two localized monthly-zip edge outages** (`Pre-training`):
   - **`2022-02-26 00:00` – `2022-02-28 23:00` (`72 h`)** on `12` top-30 symbols (`18` audited symbols total, e.g., `FILUSDT` has `600` rows in `2022-02` vs `672` expected; `BTCUSDT` unaffected).
   - **`2022-04-01 00:00` – `2022-04-02 23:00` (`48 h`)** on `15` top-30 symbols (`20+` audited symbols total, e.g., `FILUSDT` starts `2022-04-03 00:00`).
   - **Recoverable via daily fallback:** Spot-check HTTP HEAD returned **`200 OK`** for both `FILUSDT-1h-2022-02-26.zip` and `FILUSDT-1h-2022-04-01.zip` under `data/futures/um/daily/klines/` (`measured`).
2. **All `521` mid-life frozen `1h` bars** occur in `Final` (metadata counts/timestamps only; zero prices inspected):
   - **`2024-10-28 20:00 UTC`:** exchange-wide `1 h` zero-volume bar affecting **all `30` active top-30 symbols** (`40+` audited symbols).
   - **`2025-12`:** **`AIAUSDT`** (`491` zero-volume `1h` bars while remaining in `PERP_TRADING`; note `AIAUSDTSETTLED` also exists in S3).
3. **Schema & timestamp-unit checks (`measured`):**
   - `klines/1d` (`22,791` files): `20,815` with header / `1,976` headerless (`header_first_month = 2022-01`), **`22,791` milliseconds / `0` microseconds**, `12` cols, `0` duplicates, `0` non-monotonic, `0` malformed, `0` negative values.
   - `klines/1h` (`2,129` top-30 files present): `1,757` with header / `372` headerless (`header_first_month = 2022-01`), **`2,129` milliseconds / `0` microseconds**, `12` cols, `0` duplicates, `0` non-monotonic, `0` malformed, `0` negative values.
   - *(Note: Binance's `2025-01-01` microsecond transition documented in [binance-public-data](https://github.com/binance/binance-public-data) (`sourced`) affected **Spot** archives, not USDT-M Futures monthly `klines`/`fundingRate`; parsers should nevertheless keep dynamic `ms`/`µs` detection.)*
4. **Cross-dataset archive coverage across `2,130` top-30 `(symbol, month)` pairs (`measured`):**
   - `fundingRate`: **`2,121 / 2,130` (`99.577%`)** — `9` missing (`ICPUSDT` `2021-08..11` & `2022-02..03`, `TLMUSDT` `2021-12`, `LUNAUSDT` `2022-06` [post-delisting under `k = 30d`], `BNXUSDT` `2023-01`; `ICPUSDT-fundingRate-2021-08-01.zip` daily fallback returned `404`).
   - `markPriceKlines/1h`: **`2,128 / 2,130` (`99.906%`)** — `2` missing (`币安人生USDT` `2026-02` & `2026-05`).
   - `premiumIndexKlines/1h`: **`2,128 / 2,130` (`99.906%`)** — `2` missing (`币安人生USDT` `2026-02` & `2026-05`).

---

## 6. Funding Rate Schedule & Timestamp Audit (No Rate Values Read)

Full audit of **`2,940 / 2,940`** `fundingRate` monthly zips (`top30` + `anchors` + `delisted_cohort`; `319,257` unique `calc_time` timestamps; `0` errors, `0` duplicates, `0` non-monotonic, `100%` headered `['calc_time', 'funding_interval_hours', 'last_funding_rate']`, `100%` ms units) saved in [funding_interval_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/funding_interval_audit.parquet) (`measured`):

- **Live `/fapi/v1/fundingInfo` (`854` total entries on `2026-12-24`, `measured`):**
  - `PERP_TRADING` (`517`): **`409` at `4h` (`79.1%`), `103` at `8h` (`19.9%`), `5` at `1h` (`1.0%`)**.
  - `PERP_SETTLING` (`141`): `141` absent from live `fundingInfo`.
  - `EXCLUDED_TRADIFI_PERPETUAL` (`245` pure): `209` at `8h`, `35` at `4h`, `1` absent (`3` collision tickers tracked separately as `COLLISION_LIVE_TRADIFI`).
- **Historical `Δcalc_time` interval distribution (`318,975` transitions, `measured`):**
  - `8h`: **`224,147` (`70.271%`)** · `4h`: **`80,504` (`25.238%`)** · `1h`: **`13,880` (`4.351%`)** · `2h`: **`156` (`0.049%`)** · `gap_gt_24h`: **`278` (`0.087%`)** · `other`: **`10` (`0.003%`)**.
  - **Crisis regime `2h` funding confirmed:** `SOLUSDT` switched to **`2h` funding for `98` payments in `2022-11`** (FTX collapse window), `FTTUSDT` had `47` `2h` payments, and `OMGUSDT` had `5` (`measured`).
  - **Frequent dynamic switches:** `RIVERUSDT` (`10` changes), `PIPPINUSDT` (`7`), `LABUSDT` (`6`), `SIRENUSDT`/`PLAYUSDT`/`STORJUSDT` (`4` each).
  - **`csv_col_mismatch`:** **`48` transitions across `39` symbols** where CSV `funding_interval_hours` differs from observed `Δcalc_time` (typically on the transition boundary).
- **Off-boundary `calc_time` jitter (`measured`):**
  - **`144,210 / 319,257` (`45.17%`)** of timestamps do **not** satisfy `calc_time % 3_600_000 == 0`; **`100%` of these are `<= 47 ms` jitter** (`max_jitter_ms = 47`, `0` exceed `1,000 ms`). Exact-modulo joins will silently drop **`45.17%`** of funding payments; Phase 1+ must round `calc_time` to nearest UTC hour.

---

## 7. Open Interest (`daily/metrics/`) Coverage Audit

Pre-registered **`30`-symbol cohort** audited via S3 listing + `60` sample zip integrity checks (`early` + `late` per symbol; zero OI values read) saved in [oi_coverage.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/oi_coverage.parquet) (`measured`):

| Cohort Group | Symbols (`n`) | Earliest Date | Missing `2021-01-01`→Start | `%` Pre-training Missing | Internal Missing Days | Schema / Duplicate Findings |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **Anchor (`BTCUSDT`)** | `1` | `2020-09-01` | `0 d` | `0.00%` | `0` | **`2020-09-01`: `576` rows / `288` unique ts (`288` dup rows)**; `2026-11-30`: `288/288` (`0` dups) |
| **Anchor (`ETHUSDT`) + Early-2021 Majors** | `11` | **`2021-12-01`** | **`334 d`** | **`51.54%`** | `0` | **`11/11` (`100%`) start `2021-12-01`**; `0` dups on sampled `early`/`late` zips |
| **Delisted / Settled / Collision** | `13` | `2021-12-01`–`2023-02-03` | `334–763 d` | `51.54%–100.0%` | `0–738 d` | Severe internal gaps (`SRM: 186d`, `FTT: 548d`, `RAY: 570d`, `LUNA: 738d`, `EOS: 284d`, `RNDR: 241d`, `MATIC: 111d`; `ANT: 0d` through `2024-06-25` pre-TradFi); partial trailing zips (`1–115` rows, `~339–351 B`) |
| **Recent `2026-11` Top-30** (`BTW`, `IRYS`, `JCT`, `Q`, `HYPE`) | `5` | `2025-05-30`–`2026-06-04` | `1,610–1,980 d` | `100.0%` | `0` | `0` dups on sampled `early`/`late` zips |

---

## 8. Escalation Triggers Summary (Preregistration Sec 6.2)

| Trigger | Status | Measured Result |
| --- | --- | --- |
| Sealed-slice leakage | **CLEAR** | `0` prices/returns/vol/rates/OI values computed or exported |
| Universe scarcity (`< 30` or `< 10` eligible) | **CLEAR** | Min `70` eligible (`2021-01`), `71/71` months use `top_n = 30` |
| `1h` missing / frozen `> 5%` | **CLEAR** | `0.1022%` missing (`daily/` fallback returns HTTP `200`); `0.0336%` frozen |
| `fundingRate` / `mark1h` missing `> 5%` | **CLEAR** | `0.423%` (`9/2,130`) and `0.094%` (`2/2,130`) missing |
| Vanished perpetuals lacking S3 archive | **CLEAR** | `29/29` `ABSENT_FROM_EXCHANGEINFO` + `3/3` pre-TradFi collisions have S3 `1d` archives |
| **OI starts after `2021-01-01` (`>= 20%` of majors)** | **TRIGGERED** | **`11/12` (`91.7%`) of anchors + early-2021 majors start `2021-12-01`, missing `51.54%` of Pre-training.** Owner decision required: exclude OI from global v1 features or create a `2021-12+` secondary OI branch. |

---

## 9. What the Data Cannot Support

1. **Any alpha, return, volatility, Sharpe, or profitability claim** — zero price paths, returns, or funding-rate values were analyzed in Phase 0.
2. **Global Open Interest features starting `2021-01-01`** — `data/futures/um/daily/metrics/` begins `2021-12-01` for `ETHUSDT` and all `10` early-2021 majors (`51.54%` of Pre-training missing), and has severe multi-month gaps across delisted perpetuals.
3. **Constant `8h` funding assumptions or exact-hour timestamp joins** — historical funding switches dynamically across `1h`/`2h`/`4h`/`8h`, live `PERP_TRADING` is now `79.1%` at `4h` (`measured`), and `45.17%` of `calc_time` values carry `1–47 ms` jitter.
4. **Historical bid-ask spread, orderbook depth, queue position, or crisis slippage** — S3 klines/metrics archives contain no L2 orderbook snapshots.
5. **Historical `exchangeInfo` contract filters (`MIN_NOTIONAL`, `LOT_SIZE`)** — Binance exposes current (`2026-12-24`) specs only; past minimums and step sizes cannot be reconstructed from S3 archives.
6. **Complete monthly-zip continuity without `daily/` fallback** — `2022-02-26..28` (`72 h`) and `2022-04-01..02` (`48 h`) are missing from monthly zips for `12–15` top-30 symbols and must be patched from `data/futures/um/daily/klines/`.
7. **Unverified `fundingRate` gap recovery for `ICPUSDT` (`2021-08..11`, `2022-02..03`), `TLMUSDT` (`2021-12`), `LUNAUSDT` (`2022-06`, post-delisting under `k = 30d`), `BNXUSDT` (`2023-01`)** — `ICPUSDT-fundingRate-2021-08-01.zip` returned `404` on daily fallback; those `9` symbol-months may require exclusion or separate REST backfill audit in Phase 1 (unsealed only).
8. **Post-delisting `klines` as tradable history** — `19/20` audited delisted contracts emit flat zero-volume candles for up to `+48` months (`FTTUSDT`, `RAYUSDT`), and `markPriceKlines` / `fundingRate` persist even longer; every loader must truncate strictly at `last_nonzero_vol`, partition `TRADIFI_PERPETUAL` ticker collisions (`ANTUSDT`, `MDTUSDT`, `NUUSDT`) by `onboardDate`, and filter out pure `TRADIFI_PERPETUAL` + `*SETTLED` symbols.
9. **Fill-proxy vs instantaneous taker execution bias** — deferred to Phase 1 unsealed-only `1m` microstructure audit.
