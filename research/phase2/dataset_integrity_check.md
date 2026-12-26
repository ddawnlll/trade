# Phase 2 Unsealed Dataset Integrity Audit

- **Auditor:** Statistician (independent verification via `.venv\Scripts\python.exe` against raw parquet files and preregistration file; no sealed data accessed)
- **Date (UTC):** `2026-12-25` (`measured` from system prompt timestamp)
- **Files Audited:**
  - `data/unsealed_panel/hourly_panel.parquet` (`149,248,361` bytes, `961,831` rows × `51` cols, `measured`)
  - `data/unsealed_panel/warmup_2020_12.parquet` (`3,516,842` bytes, `22,320` rows × `51` cols, `measured`)
  - `data/unsealed_panel/monthly_universe.parquet` (`99,610` bytes, `4,757` rows × `19` cols, `measured`)
  - `data/unsealed_panel/dataset_manifest.json` (`12,971` bytes, cross-checked, `measured`)
  - `research/phase2/phase2_preregistration.md` (`30,777` bytes, `measured`) & `phase2_preregistration.sha256` (`93` bytes, `measured`)

## Summary Verdict

| # | Check | Status | Key Result (`measured`) |
|---|-------|--------|-------------------------|
| 1 | Timestamp cutoff `< 2023-12-18T00:00:00Z` & terminal-bar `NaN` | **PASS** | `panel max = 1702854000000` (`2023-12-17T23:00:00Z`), `warmup max = 1609455600000` (`2020-12-31T23:00:00Z`), `0` rows `>= 1702857600000`; `30/30` (`100.0000%`) terminal rows have `NaN` `p_bar_5m` and `open_next_1h`. |
| 2 | Monthly universe coverage & exclusions | **PASS** | `36` months (`2021-01`..`2023-12` exact); `0` rows for `LUNAUSDT 2022-06` and `FTTUSDT 2022-12` in universe/panel; `alt5_pit` has `0` `BTCUSDT`/`ETHUSDT`, `5` coins/month across all `36` months (`180` pairs), strict subset of `top30_pit` (`30`/month, `1,080` pairs). |
| 3 | Duplicate `(symbol, open_time_ms)` keys | **PASS** | `0` duplicates in `hourly_panel.parquet` (`0` full-row duplicates); `0` in `warmup_2020_12.parquet`; `0` in `monthly_universe.parquet` `(month, symbol)`; `0` warmup/panel timestamp overlap. |
| 4 | Exact column names & missingness rates | **PASS (with notes)** | All requested fields cataloged below. Naming differs from shorthand (`last_funding_rate`/`funding_event_rate`/`funding_per_h`, `premium_open..close`). Note `9` `NaN` `last_funding_rate`/`funding_per_h` and `3,552`/`4,752` `NaN` `mark_close`/`premium_close` inside `tradable=True` while `streams_complete=True`. |
| 5 | `phase2_preregistration.md` SHA-256 | **PASS** | Computed `EE2BC90DAD5EA8085E7D9E137354BABD22412E2CD1380B5A40E6C2AFE7CD9E2B` matches `phase2_preregistration.sha256` verbatim (case-sensitive). |

---

## Check 1: Sealed Cutoff & Terminal Bar (`measured`)

- `SEALED_CUTOFF_MS` = `1702857600000` (`2023-12-18T00:00:00Z`, `assumed` from audit specification / manifest agreement).
- `hourly_panel.parquet`: `open_time_ms` (`int64`, `0` NaN, identical to `open_time` with `0` diffs), min = `1609459200000` (`2021-01-01T00:00:00Z`), max = `1702854000000` (`2023-12-17T23:00:00Z`), rows `>= SEALED_CUTOFF_MS` = `0`.
- `warmup_2020_12.parquet`: `open_time_ms` (`int64`, `0` NaN, identical to `open_time` with `0` diffs), min = `1606780800000` (`2020-12-01T00:00:00Z`), max = `1609455600000` (`2020-12-31T23:00:00Z`), rows `>= SEALED_CUTOFF_MS` = `0`.
- Terminal bar `2023-12-17T23:00:00Z` (`1702854000000`): `30` rows total; `p_bar_5m` null = `30` (`100.0000%`), `open_next_1h` null = `30` (`100.0000%`), `pbar_5m_vol` null = `30` (`100.0000%`), `pbar_5m_qv` null = `30` (`100.0000%`).

## Check 2: Monthly Universe (`measured`)

- `monthly_universe.parquet`: `36` unique months matching `2021-01`..`2023-12` exactly; `0` duplicate `(month, symbol)` rows.
- `in_top30_pit`: `36` months present, min/max `30`/`30` unique symbols/month, `1,080` pairs total (`777,871` panel rows).
- `in_alt5_pit`: `36` months present, min/max `5`/`5` unique symbols/month, `180` pairs total (`129,271` panel rows); strict subset of `in_top30_pit` (`True`).
- `BTCUSDT` / `ETHUSDT` in `in_alt5_pit`: `0` rows in `monthly_universe.parquet`, `0` rows in `hourly_panel.parquet`.
- `LUNAUSDT 2022-06`: `0` rows in `monthly_universe.parquet`, `0` in `top30_pit`/`alt5_pit`, `0` rows in `hourly_panel.parquet`.
- `FTTUSDT 2022-12`: `0` rows in `monthly_universe.parquet`, `0` in `top30_pit`/`alt5_pit`, `0` rows in `hourly_panel.parquet`.

## Check 3: Uniqueness & Alignment (`measured`)

- `hourly_panel.parquet`: `0` duplicate `(symbol, open_time_ms)` rows; `0` duplicate `(symbol, open_time)` rows; `0` full-row duplicates; `137` unique symbols; `25,944` unique timestamps.
- `warmup_2020_12.parquet`: `0` duplicate `(symbol, open_time_ms)` rows.
- Warmup vs panel `open_time_ms` overlap: `0` timestamps.
- `close <= 0` or `inf`: `0`; `p_bar_5m <= 0` or `inf` (non-null): `0`.

## Check 4: Exact Column Names & Missingness Rates (`measured`)

Exact panel schema contains no column literally named `funding_rate`, `hourly_funding_rate`, or `premium_index`. Actual column names are `last_funding_rate`, `funding_event_rate`, `funding_per_h`, `funding_interval_h`, `funding_event_interval_h`, `funding_settles_at_close`, `time_to_next_funding`, and `premium_open`, `premium_high`, `premium_low`, `premium_close`.

Missingness (count and `%` of subset) in `hourly_panel.parquet`:

| Column (exact name) | Dtype | ALL (`n=961,831`) | MEMBER (`n=777,871`) | MEMBER excl. last bar (`n=777,841`) | TRADABLE (`n=766,826`) |
|---------------------|-------|-------------------|----------------------|-------------------------------------|------------------------|
| `close` | `float64` | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) |
| `p_bar_5m` | `float64` | `183,990` (`19.1291%`) | `282` (`0.0363%`) | `252` (`0.0324%`) | `275` (`0.0359%`) |
| `open_next_1h` | `float64` | `236` (`0.0245%`) | `236` (`0.0303%`) | `206` (`0.0265%`) | `229` (`0.0299%`) |
| `last_funding_rate` | `float64` | `10,221` (`1.0627%`) | `6,585` (`0.8465%`) | `6,585` (`0.8466%`) | `9` (`0.0012%`) |
| `funding_event_rate` | `float64` | `10,200` (`1.0605%`) | `6,576` (`0.8454%`) | `6,576` (`0.8454%`) | `0` (`0.0000%`) |
| `funding_per_h` | `float64` | `10,942` (`1.1376%`) | `6,585` (`0.8465%`) | `6,585` (`0.8466%`) | `9` (`0.0012%`) |
| `funding_interval_h` | `float64` | `10,921` (`1.1354%`) | `6,576` (`0.8454%`) | `6,576` (`0.8454%`) | `0` (`0.0000%`) |
| `mark_close` | `float64` | `14,592` (`1.5171%`) | `10,128` (`1.3020%`) | `10,128` (`1.3021%`) | `3,552` (`0.4632%`) |
| `premium_open` | `float64` | `15,984` (`1.6618%`) | `11,328` (`1.4563%`) | `11,328` (`1.4563%`) | `4,752` (`0.6197%`) |
| `premium_high` | `float64` | `15,984` (`1.6618%`) | `11,328` (`1.4563%`) | `11,328` (`1.4563%`) | `4,752` (`0.6197%`) |
| `premium_low` | `float64` | `15,984` (`1.6618%`) | `11,328` (`1.4563%`) | `11,328` (`1.4563%`) | `4,752` (`0.6197%`) |
| `premium_close` | `float64` | `15,984` (`1.6618%`) | `11,328` (`1.4563%`) | `11,328` (`1.4563%`) | `4,752` (`0.6197%`) |
| `contract_epoch` | `int64` | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) |
| `burn_in_ok` | `bool` | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) |
| `tradable` | `bool` | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) |
| `is_frozen` | `bool` | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) | `0` (`0.0000%`) |

Flag distributions (`measured`):
- `contract_epoch` (ALL): `{0: 866,455, 1: 53,304, 2: 40,584, 3: 1,488}`; `10` symbols have `>1` distinct epoch within the panel (matches manifest `n_multi_epoch_symbols: 10`), and `26` symbols have `max(contract_epoch) > 0`.
- `burn_in_ok`: `True = 942,024` (`97.9407%` ALL), `773,424` (`99.4283%` MEMBER), `766,826` (`100.0000%` TRADABLE).
- `tradable`: `True = 766,826` (`79.7256%` ALL, `98.5801%` MEMBER).
- `is_frozen`: `True = 173` (`0.0180%` ALL, `0.0222%` MEMBER, `0` / `0.0000%` TRADABLE).
- `streams_complete`: `True = 951,631` (`98.9395%` ALL), `771,295` (`99.1546%` MEMBER), `766,826` (`100.0000%` TRADABLE).
- Non-member rows (`n=183,960`): `p_bar_5m` is `NaN` on `183,708` rows (`99.8630%`), leaving `252` non-null edge rows.
- Tradable anomalies to handle explicitly in feature/backtest code:
  - `last_funding_rate` / `funding_per_h` have `9` `NaN` rows in `tradable=True` (`OMGUSDT 2021-11`: `4`h at `2.0`h interval, `SOLUSDT 2022-11`: `4`h at `2.0`h interval, `BLZUSDT 2023-09`: `1`h at `4.0`h interval) where `funding_event_rate = 0.0` and `streams_complete = True`.
  - `mark_close` (`3,552` `NaN`) and `premium_close` (`4,752` `NaN`) have discrete `24`h/`120`h missing blocks inside `tradable=True` (concentrated in `2021-07`, `2022-07`, `2022-10`, `2023-02`, `2023-04`) even when `streams_complete = True`. Downstream models consuming mark/premium features must mask `NaN` bars explicitly rather than relying on `tradable` alone.
  - `p_bar_5m` has `245` non-terminal `NaN` rows inside `tradable=True` (`10` with `force_close_flag=True`, `199` also missing `open_next_1h`), matching `~0.0324%` missingness on member non-terminal bars (`99.9676%` coverage, agreeing with manifest `0.9996760263344309`).

## Check 5: Preregistration Hash (`measured`)

- File: `research/phase2/phase2_preregistration.md` (`30,777` bytes).
- Computed SHA-256: `EE2BC90DAD5EA8085E7D9E137354BABD22412E2CD1380B5A40E6C2AFE7CD9E2B`
- Stored `research/phase2/phase2_preregistration.sha256`: `EE2BC90DAD5EA8085E7D9E137354BABD22412E2CD1380B5A40E6C2AFE7CD9E2B  phase2_preregistration.md\n`
- Match (case-sensitive, verbatim): **True**.
