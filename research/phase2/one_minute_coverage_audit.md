# RT-P0-16 — Unsealed Top-30 `1m` Kline Coverage Audit

- **Generated (UTC):** `2026-12-25T10:30:49Z` (`measured`)
- **Status:** **CLOSED** (`2026-12-25`) — full unsealed top-30 `1m` coverage audit completed (`metadata` only).
- **Universe source:** [monthly_universe.parquet](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/monthly_universe.parquet) (`month`, `symbol`, `rank_top30`, `in_top30_pit` columns only; unsealed panel)
- **Coverage source:** Binance public archive S3 XML listing `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?prefix=data/futures/um/monthly/klines/{symbol}/1m/` (`metadata` only: object key names + byte sizes).
- **Parquet detail:** [one_minute_coverage_audit.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase2/one_minute_coverage_audit.parquet) (migrated from CSV, 2026-12-25)

### Seal & Data-Read Compliance

- **ZERO `1m` kline zip files downloaded or opened**; **ZERO timestamp-level / price rows read** (no `>= 2023-12-18 00:00 UTC` data, and no pre-cutoff kline rows either).
- Only S3 listing metadata (object key names such as `SYM-1m-YYYY-MM.zip` and byte sizes) and unsealed `monthly_universe.parquet` metadata columns were read.
- The `2023-12` monthly `1m` object existence is checked from the object key name only (`metadata`); its contents include sealed-period rows and were never fetched.

### Summary

- Unsealed top-30 universe: **`136` symbols**, **`36` months** (`2021-01`..`2023-12`), **`1080` (symbol, month) pairs** (`measured`).
- S3 `1m` listing queries succeeded with >=1 keys for **`136/136` symbols** (`measured`); listing errors: **`0`**.
- **Covered pairs (1m monthly zip present): `1080/1080` = `100.00%` (`measured`)**
- **Missing pairs: `0/1080` (`measured`)**
- Months found in listings outside the unsealed month set (metadata only, not audited): `47` distinct months.

### Coverage by Month (`in_top30_pit`, `30` pairs/month)

| Month | Covered | Total | Coverage |
| --- | ---: | ---: | ---: |
| `2021-01` | 30 | 30 | 100.0% |
| `2021-02` | 30 | 30 | 100.0% |
| `2021-03` | 30 | 30 | 100.0% |
| `2021-04` | 30 | 30 | 100.0% |
| `2021-05` | 30 | 30 | 100.0% |
| `2021-06` | 30 | 30 | 100.0% |
| `2021-07` | 30 | 30 | 100.0% |
| `2021-08` | 30 | 30 | 100.0% |
| `2021-09` | 30 | 30 | 100.0% |
| `2021-10` | 30 | 30 | 100.0% |
| `2021-11` | 30 | 30 | 100.0% |
| `2021-12` | 30 | 30 | 100.0% |
| `2022-01` | 30 | 30 | 100.0% |
| `2022-02` | 30 | 30 | 100.0% |
| `2022-03` | 30 | 30 | 100.0% |
| `2022-04` | 30 | 30 | 100.0% |
| `2022-05` | 30 | 30 | 100.0% |
| `2022-06` | 30 | 30 | 100.0% |
| `2022-07` | 30 | 30 | 100.0% |
| `2022-08` | 30 | 30 | 100.0% |
| `2022-09` | 30 | 30 | 100.0% |
| `2022-10` | 30 | 30 | 100.0% |
| `2022-11` | 30 | 30 | 100.0% |
| `2022-12` | 30 | 30 | 100.0% |
| `2023-01` | 30 | 30 | 100.0% |
| `2023-02` | 30 | 30 | 100.0% |
| `2023-03` | 30 | 30 | 100.0% |
| `2023-04` | 30 | 30 | 100.0% |
| `2023-05` | 30 | 30 | 100.0% |
| `2023-06` | 30 | 30 | 100.0% |
| `2023-07` | 30 | 30 | 100.0% |
| `2023-08` | 30 | 30 | 100.0% |
| `2023-09` | 30 | 30 | 100.0% |
| `2023-10` | 30 | 30 | 100.0% |
| `2023-11` | 30 | 30 | 100.0% |
| `2023-12` | 30 | 30 | 100.0% |

### Missing Pairs (`1m` monthly object absent from S3 listing)

- **None** — all `1,080/1,080` unsealed top-30 (symbol, month) pairs have a monthly `1m` archive object (`measured`).

### Notes

- This audit establishes **existence coverage** of monthly `1m` archive objects for every unsealed top-30 (symbol, month) pair; content-level validation (row counts, gaps) beyond the existing 12-pair `1m` vs `5m` VWAP spot check in [unsealed_data_audit.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/unsealed_data_audit.md) / [dataset_manifest.json](file:///c:/Users/lgtm/Documents/trade/data/unsealed_panel/dataset_manifest.json) is out of scope.
- Phase 2 backtests use the `5m` archive (`p_bar_5m`); this `1m` audit closes the Phase 0 non-blocking coverage gap without touching any research gate.
