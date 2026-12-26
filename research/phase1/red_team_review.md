# Phase 1 Independent Red Team Review (Strict Isolation)

- **Reviewer:** Independent Red Teamer (`research/round1/*` and `docs/DECISIONS.md` NOT read)
- **Review Date (UTC):** `2026-12-25` (initial review + closure verification after `RT-P1-01` / `RT-P1-05` fixes)
- **Target Scope:** `research/pipeline/*`, `research/phase1/*`, `docs/MONOGRAPH.md`, `docs/RED_TEAM.md`, `docs/EVIDENCE.md`, `research/trials.parquet`
- **Independent Verification Run:** `.venv\Scripts\python.exe -m pytest research/phase1/test_rt_data_loaders.py research/phase1/test_rt_execution.py -v -p no:cacheprovider` → **`62 / 62 passed` in `8.96s`** (`measured`, up from `60/60` after `2` `RT-P1-01` regression tests).
- **Preregistration SHA-256:** `DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520` — exact match on disk and `.sha256` (`measured`).
- **Phase 1 Close Verdict:** **`PASS — Ready to close Phase 1 & report to owner.`** All `7/7` Phase 1 Red-Team gates (`RT-P0-04`–`RT-P0-10`), `RT-P1-01` (`BLOCKING`), and `RT-P1-05` (doc sign wording) are **`CLOSED`** (`2026-12-25`). Five `NON-BLOCKING` items (`RT-P1-02..04`, `RT-P1-06`, `RT-P1-07`) remain tracked for Phase 2 hardening.

---

## 1. Per-Item Sign-Off Table (`RT-P0-04` through `RT-P0-10`)

| ID | Status | Key Independent Check / Evidence (`measured` unless labeled) | Linked New Finding |
| --- | :---: | --- | --- |
| **`RT-P0-04`** | **`CLOSED`** (`2026-12-25`) | `split_contract_epochs` splits `19d`/`26d`/`24h` (not `23h`), handles unsorted/zero-vol/migration/`BNXUSDT 1d` (`5` epochs), `compute_force_close_cost(±100)=$0.05` (`5.0 bps`, `sourced` Binance). **Closure verified (`RT-P1-01` Attempt `1/3`, `12/12` `TestRTP004ContractEpochs` passed):** `compute_pbar_targets(..., contract_epoch=...)` masks single jumps (`ep 0→1`) AND blips (`0→1→0`) to `NaN` for both `(T, N)` and `(T,)` while preserving same-epoch values; `split_contract_epochs` `burn_in_ok` requires active-bar count `>= ceil(burn_in_hours/interval_hours)` (`sparse 22h-gap` → `[False]*5`; `dense 61h` → `idx 59=False, 60=True`; `10` frozen bars incl. `vol>0` flat+`trades=0` excluded → `bar 60/69=False, bar 70=True`). | `RT-P1-01` (**CLOSED**) |
| **`RT-P0-05`** | **`CLOSED`** (`2026-12-25`) | `h=24` boundaries exact (`2022-10-09 22:00Z`, `2023-12-16 22:00Z` accepted; `23:00Z+` rejected; `22:54:59Z` allowed, `22:55:00Z` rejected). `assert_unsealed` blocks `float`, `np.int64`, `np.float64`, tz-naive str, tz-offset (`+03:00`, `-05:00`), `Europe/Berlin`, `µs` int/float, `pd.Series`, `dict`, generator. `load_cached_klines` blocks `2023-12-18` and `2023-13`. Edge-case `NaT`/`s`-unit bypass noted for Phase 2 hardening. | `RT-P1-02` (NON-BLOCKING) |
| **`RT-P0-06`** | **`CLOSED`** (`2026-12-25`) | Dec 24 lags rejected (`3/3`), `±5,000 ms` passes / `±5,001 ms` raises `StaleQuoteError`, future/negative/zero/NaN/inf rejected. **L2 sweep math verified conservative:** ZEC `$20` sell on `[(57.0, 1.0), (56.5, 2.0)]` (`mid = 57.01`) fills `25%` L1 (`$14.25@$57`) + `$5.75@$56.5` = VWAP **`$56.8553` (`27.13 bps`)** — strictly more conservative than literal book walk (`$57.00`, `1.75 bps`), less punitive than 100%-L2 (`$56.50`, `89.46 bps`). Missing sort/crossed-book validation logged. | `RT-P1-04` (NON-BLOCKING) |
| **`RT-P0-07`** | **`CLOSED`** (`2026-12-25`) | `round_order_decimal` handles `0.3`, `0.1+0.2`, `0.29999999999999999`, `10.0` @ step `0.3` (`9.9`, `1.0000%`), `min_qty` non-multiple of `step` (`0.5` w/ `step=0.4`: `0.7` rejected, `1.0` → `0.8`), short rounding, and `BTC=$99.3107` / `ZEC=7.84%` / `HYPE=8.55%` / `0/5` at `σ=100%, ρ=0.70` (`assumed`). `solve_portfolio_positions` handles `s_t=0` even when `a_prev=0.5`, converges under extreme cap (`m=9.96e9`, `port_vol=1.00001e-4` vs `1e-4`). Stale `floor_error_pct` on post-cap trim noted. | `RT-P1-07` (NON-BLOCKING) |
| **`RT-P0-08`** | **`CLOSED`** (`2026-12-25`) | `BE_SR_log` exact (`52×/104×/260×`, `+1.20` SR electricity). `summarize_net_pnl` conserves PnL to `0.0` USDT, handles ruin (`equity_end=-32.0`, `ruin=True`, `net_log_growth=-32.24`), and treats negative `funding_usdt` (`-132.55`) as `+$132.55` received (`net_pnl=+132.55`). **Closure verified:** `reproduction_report.md` Sec 3 items 2 & 4 now explicitly state negative `funding_usdt` = funding **RECEIVED** (positive credit). | `RT-P1-05` (**CLOSED** doc fix) |
| **`RT-P0-09`** | **`CLOSED`** (`2026-12-25`) | `±47 ms` snaps cleanly, duplicate `calc_time`/`snapped_ms` deduplicated (`2` rows kept, `0` double-count), CSV `funding_interval_hours` completely ignored, `SOL 2022-11` (`98` `2h`) & `FTT 2022-11-14` (`6h`) exact, `ICP 2021-08..11` & absent dict entries masked to `NaN`/`tradable=False`. Latent gap-interval bug after quarantined row noted (`0` rows `>47 ms` in unsealed cache). | `RT-P1-03` (NON-BLOCKING) |
| **`RT-P0-10`** | **`CLOSED`** (`2026-12-25`) | Direct audit of `data/cache/1h_daily_patch/`: **`94 / 94` zips** covering all `22` cached Pre-training gap symbols (`2,256` bars = `1,296` `2022-02` + `960` `2022-04`; `0` missing, `0` bad row counts, `0` zero-volume bars, `0` sealed dates, `0` extras). `causal_recency_eligible` excludes `LUNA 2022-06` & `FTT 2022-12`. `mask_frozen_bars` + `filter_replay_memory_rows` reject flat+`trades==0` even when `vol>0` (`0` fake `0.0` returns). Standalone `features.py` blind spot noted. | `RT-P1-06` (NON-BLOCKING) |

---

## 2. Detailed Quantitative Findings (`RT-P1-01` through `RT-P1-07`)

### `RT-P1-01` — **`CLOSED` (`2026-12-25`, was `BLOCKING`)** (`RT-P0-04` / `features.py` L260–320 & `data_loader.py` L306–405)
1. **Cross-epoch target leak in `compute_pbar_targets`:** Function signature accepts `(p_bar, sigma_1h, horizons)` with **no `contract_epoch` argument or mask**. Counterexample (`measured`):
   - `ep = [0,0,0,0,0,1,1,1,1,1]`, `p_bar = [100]*5 + [200]*5`, `sigma_1h = [0.01]*10`.
   - `compute_pbar_targets(pb, sig, horizons=(1, 4))` emits **`targets[1][4, 0] = +69.314718`** (`ln(2)/0.01`) and **`targets[4][3, 0] = +34.657359`** (`ln(2)/(0.01*2)`).
   - Directly violates locked [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md) Sec 4 (`RT-P0-04`): *"Guarantee **zero** cross-epoch returns, rolling volatility windows, features, **targets**, or replay-memory sequences."*
2. **Calendar-hour `burn_in_ok` bypass in `split_contract_epochs`:** Line 361 sets `age_h = (curr_ts - cur_epoch_start_ms) // HOUR_MS` instead of counting active bars. Counterexample (`measured`):
   - `5` active bars at `t = 0, 23h, 46h, 69h, 92h` (`22h` gaps, below `min_halt_hours=24`, `burn_in_hours=60`) produce `epoch_bar_age_hours = [0, 23, 46, 69, 92]` and **`burn_in_ok = [False, False, False, True, True]`** — passing burn-in after only **`3` prior active bars**.
- **Closure verification (`2026-12-25`, Attempt `1/3`, `measured`):**
  - `compute_pbar_targets(..., contract_epoch=...)` verified across single jump (`ep 0→1`), single-bar blip (`0→1→0`), `(T, N)` AND `(T,)`: `100%` of cross-epoch targets masked to `NaN` (e.g., blip `h=4`: `t=1..5` all `NaN`; `t=0, 6` finite). *(Callers in Phase 2 MUST pass `contract_epoch` when loading multi-epoch tickers.)*
  - `split_contract_epochs` `burn_in_ok` verified: sparse `5`-bar `22h`-gap fixture (`burn_in_hours=60`) yields `prior_active=[0,1,2,3,4]`, `burn_in_ok=[False]*5`; dense `61h` control yields `idx 59=False, 60=True`; `10` frozen bars inside an epoch (`5` `vol==0` + `5` flat+`trades==0`+`vol>0`) do NOT increment `epoch_prior_active_bars` (`bar 60: age=60, prior=50, ok=False`; `bar 69: prior=59, ok=False`; `bar 70: prior=60, ok=True`; frozen rows marked `prior_active=-1, in_halt=True`); migration resets `prior_active=0`.
  - Regression tests added & passed: `62 / 62` pytest (`8.96s`).

### `RT-P1-02` — `NON-BLOCKING` (`splits.py` L103–150)
- `to_utc_ms(pd.NaT)` and `to_utc_ms(np.datetime64("NaT"))` return `float('nan')`, so `NaN >= SEALED_CUTOFF_MS` is `False` → **`assert_unsealed` returns `ALLOWED`** (`measured`).
- Unix-seconds integer `1_702_857_600` (`2023-12-18 00:00:00Z`) returns **`ALLOWED`** (treated as `1970-01-20` because only `val >= 1e14` µs is rescaled; Binance Vision zips use ms/µs).
- `float("inf")` / `pd.Series([float("inf")])` raises `OverflowError` instead of `SealedSliceError`/`ValueError`.
- **Action (before Phase 2):** Raise `ValueError` on `NaT`/`NaN`/`inf` in `to_utc_ms` and reject or rescale `[1e9, 1e11)` seconds integers.

### `RT-P1-03` — `NON-BLOCKING` (`data_loader.py` L512–525)
- Quarantining a row with `|jitter_ms| > 1,000 ms` silently computes `interval_h` across the skipped payment. Counterexample (`measured`): `[0h, 8h+1001ms, 16h]` gives `clean["interval_h"] = [nan, 16.0]` and `hourly_funding_rate = [nan, 1.875e-5]` (halving the rate).
- `calc_time` in seconds (`1.667e9`) quarantines `2/2` rows (`clean = 0`).
- No impact in Phase 1 (`0` unsealed Phase 0 rows exceed `±47 ms`, `measured`). **Action (before Phase 2):** Set `interval_h = NaN` on the first clean row immediately following any quarantined row.

### `RT-P1-04` — `NON-BLOCKING` (`costs.py` L49–158)
- `compute_l2_sweep_cost` does not validate L2 sort order or crossed book (`measured`):
  - Unsorted `[(56.5, 2.0), (57.0, 1.0)]` (`sell $20`, `mid=57.01`) returns `used_l2_sweep=False, vwap=56.5, slip=89.46 bps`.
  - Inverted `[(57.0, 1.0), (57.5, 2.0)]` returns **negative slippage `-23.30 bps`**.
  - Crossed `[(58.0, 1.0), (57.5, 2.0)]` returns **negative slippage `-149.38 bps`**.
- `check_quote_freshness(True, 1000)` accepts `bool` (`PASS (999.0)`).
- **Action (before Phase 2 L2 execution):** Assert non-increasing bids / non-decreasing asks and reject `bool` timestamps.

### `RT-P1-05` — `NON-BLOCKING` (`reproduction_report.md` Sec 3.4 & `phase1_report.md` + Test 1 Funding Decomposition)
- **Sign error in documentation:** [reproduction_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/reproduction_report.md) Sec 3 item 4 calls `-$132.55` (Test 1) and `-$169.44` (Test 2) *"modest net funding **cost**"*. In `costs.py` `summarize_net_pnl` (`net_pnl = gross - (fees + spread + slip + rnd + funding + fixed)`) and `run_phase1_proofs.py` L257–260 (`+ = long pays`), **`funding_usdt = -132.55` is a `+$132.55` credit RECEIVED (`+5.38%/yr` on `$10k`, `measured`)**, and Test 2's `-$169.44` is **`+$169.44` received (`+6.87%/yr`)**. [phase1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_report.md) labels the column `"Funding Drag (USDT)"` without clarifying `(- = received, + = paid)`.
- **Quantitative decomposition of Test 1 (`SEED_NULL`) `+$132.55` credit (`measured`):**
  - `OOS funding_per_h`: mean `+2.293e-6/h` (`+2.01%/yr`), std `2.103e-5/h` (`18.4%/yr`); OOS EW funding sum `+0.5391%` (`+2.16%/yr`); EW buy-and-hold price return `-42.15%` (`SR = -3.24`).
  - Unrounded `pos × fund_pay` = **`-$133.39`** (`+$133.39` credit): static `mean(a_t) × fund_pay` = **`-$6.80`** (`5.1%`, confirming `fund_mean = 0.0` worked!), while dynamic `(a_t - mean(a_t)) × fund_pay` = **`-$126.59` (`94.9%`)** with **`corr(a_t, fund_pay[t+1]) = -0.2149`**.
  - Mechanism: `synthetic.py` models persistent AR(1) funding (`φ = 0.92`, `σ = 2.2e-5/h`, `assumed`). The position rule (`e_t = (μ - F)/h`) legitimately times dynamic funding carry even with zero price predictability (`pure sign(-funding) carry` earns **`+$326.72` = `+13.07%/yr`** in 90d on `$10k`).
  - Verdict impact: excluding funding credit, Test 1 net PnL worsens from `-$334.21` to **`-$466.76`**; Test 2 net PnL falls from `+$1,471.56` to **`+$1,302.12`** (`ann_net_log_growth ≈ +0.497` vs `+0.557`). Neither Test 1 nor Test 2 pass verdict changes.
- Minor: `summarize_net_pnl` does not validate non-negative `fees/spread/slippage/fixed_cost`.
- **Closure verification (`2026-12-25`, **`CLOSED`** doc fix):** [reproduction_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/reproduction_report.md) Sec 3 items 2 & 4 now explicitly state negative `funding_usdt` (`-$132.55` Test 1 / `-$169.44` Test 2) = funding **RECEIVED** (positive credit). Optional Phase 2 hygiene: add `(- = received, + = paid)` hint to `phase1_report.md` header and non-negative check in `summarize_net_pnl`.

### `RT-P1-06` — `NON-BLOCKING` (`run_phase1_proofs.py` L232, L256 & `features.py` L165–175 & `models.py`)
1. `run_phase1_proofs.py` L232 computes `exp_fund = fund_per_h[t] * [1, 4, 24]`, **ignoring `time_to_next_funding`** contrary to [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) Sec 5.2 (*"Sonraki ödeme 6 saat uzaktaysa 1 saatlik vadede $F$ sıfırdır"*).
2. `run_phase1_proofs.py` leaves `slippage_usdt = 0.0` in both Test 1 and Test 2 (`fees + spread + rounding + funding` only; `compute_l2_sweep_cost` / vol-scaled slippage not applied in the portfolio loop).
3. `features.py` `inferred_frozen` checks `volume <= 0`, NOT `O == H == L == C AND trades == 0`. Counterexample (`measured`): flat bar with `volume = 100.0` and no explicit `frozen_mask` emits `r_1h[30] = 0.0` (safe only when callers pass `mask_frozen_bars`'s `is_frozen`).
4. Minor `models.py` scaler-before-CV coupling (`measured`): refitting scaler inside each of the 4 CV folds yields identical `best_alpha = 50,000.0` on `h=4` (`Test 1` MSE `1.149599` vs `1.149620`; `Test 2` `1.125147` vs `1.124902`); zero OOS leak.

### `RT-P1-07` — `NON-BLOCKING` (`execution.py` `round_portfolio_no_leverage`)
- When the defense-in-depth `while gross > d_equity:` loop trims an active order by one step, `order["floor_error_pct"]` is not recomputed (only updated when zeroed out). Zero effect on `qty_exec`, `notional_exec`, or `gross_exposure_ratio <= 1.0`.

---

## 3. Governance, Attempt Log, Leak & Seal Checks (`measured`)

| Check | Result | Evidence |
| --- | :---: | --- |
| Preregistration SHA-256 lock | **PASS** | `DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520` exact match |
| Independent `pytest` rerun | **PASS** | `62 / 62 passed` in `8.96s` (`36` loader + `26` execution) |
| Attempt `1/3` fairness (`attempt_log.md`) | **PASS** | Attempt 0 FAILs honestly preserved (`RT-P0-10`: `1,296/1,584`; `Test 1`: `FAIL 3/4`; `Test 2`: `FAIL 3/5`; `RT-P0-04`/`RT-P1-01`). Max attempt `1/3` (`<= 3`). Changes fixed genuine DGP/CV/epoch bugs with zero OOS tuning or `kappa_mom`/`kappa_fund` edits. |
| `research/trials.parquet` integrity | **PASS** | At Phase 1 close: `0` data rows (header-only ledger). Post CSV→Parquet migration: `check_4b_trials_ledger` validates canonical schema + `0` Phase 1 rows (later-phase rows out of Phase 1 scope) |
| Sealed slice (`>= 2023-12-18 00:00Z`) | **PASS** | `0` non-metadata reads; `0` Phase 2 real-data alpha runs; `0` stray files in `research/phase1/` or `research/pipeline/` |

---

## 4. Final Verdict

- **Phase 1 Close Verdict:** **`PASS — Ready to close Phase 1 & report to owner.`**
- **`RT-P0-04` through `RT-P0-10`:** **`7 / 7 CLOSED` (`2026-12-25`).**
- **`RT-P1-01` (`BLOCKING`):** **`CLOSED` (`2026-12-25`).**
- **`RT-P1-05` (doc sign fix):** **`CLOSED` (`2026-12-25`).**
- **Tracked `NON-BLOCKING` before Phase 2:** `RT-P1-02`, `RT-P1-03`, `RT-P1-04`, `RT-P1-06`, `RT-P1-07` (plus Phase 0 NB `RT-P0-14`, `RT-P0-16`).
