# Phase 7 Independent Verification Report (`S1`, `M5_lin8`, 3-Seed `M6a`–`M6c` Daily MTF & Step 4 Stress Suite)

- **Verifier:** Statistician (*author ≠ verifier*)
- **Date (UTC):** `2026-12-25` (`measured`)
- **Suite:** [verify_phase7.py](file:///c:/Users/lgtm/Documents/trade/research/phase7/verify_phase7.py) (`exit 0`, `18.5s`, zero writes to `trials.parquet` or locked artifacts)
- **Rerun Command:** `$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase7/verify_phase7.py`
- **Overall Result:** **`26 PASS / 0 FAIL / 2 WARN`** (`28` checks, `measured`)
- **Substantive Scientific Verdict:** Phase 7 artifacts, ledger accounting, causality, and stress replays are **numerically exact**. **Zero blind-OOS models (`M5_lin8`, `M6a`, `M6b`, `M6c`) pass `P7-1X`, `P7-2X`, `P7-5X`, or `BAR-A`** (`S1_e6btc_*` is `POST_HOC_ABLATION_BENCHMARK`, excluded from confirmatory `P7-1X` claims). All `90` Selection configs remain **`LOW_DSR_UNVALIDATED`** (`DSR(K=444)` max = `6.20%` `POST_HOC` / `2.37%` blind-OOS). **No tradable edge improvement over `P1_e6_base` / `N4_btcspill` was found.**

---

## 1. Check-by-Check Verification Matrix (`measured`)

| Check ID | Status | Key Measured Result |
| --- | :---: | --- |
| `1a_prereg_sha256_lock` | **`PASS`** | Exact match across `phase7_preregistration.md`, `.sha256`, `phase7_results.json`, and `phase7_stress_results.json`: `268A440369F8E23C8AC45F7EE35BD835308E5554F769C1AE1E45B29389EA7A3E`. |
| `1b_prereg_sha_filename_note` | **`PASS`** | Lock file is `phase7_preregistration.sha256` (matches Prereg Sec 7 link; `.md.sha256` absent). |
| `2a_hard_seal_timestamps` | **`PASS`** | `hourly_panel=1702854000000`, `npz=1702771200000`, `results=1702854000000`, `stress=1702854000000` — all `< 1702857600000` (`2023-12-18T00:00:00Z`). |
| `2b_zero_oi_columns_and_refs` | **`PASS`** | `0` OI columns in `hourly_panel.parquet`; `0` OI reads/refs in `src/trade/` and `research/phase7/` (`2` negative `assert_zero_oi_panel()` field-name guard lines allowlisted: `run_phase7_models.py:250`, `run_phase7_stress.py:124`). |
| `2c_zero_plots_in_phase7` | **`PASS`** | `0` image/PDF/SVG plot files under `research/phase7/`. |
| `3a_trials_shape_schema_dups` | **`PASS`** | `research/trials.parquet`: `(5049, 15)`, canonical `15` columns, `0` duplicate `trial_id`. |
| `3b_phase7_trials_rows_ids_nans` | **`PASS`** | Exact `810` `phase7_daily_mtf` rows (`P7-4240..P7-5049`), `90` configs (`15 × 3 × 2`), `9` metrics/config, `0` `metric_value` NaNs, `slice={'selection'}`. |
| `3c_k_nominal_audit_and_var_sr` | **`PASS`** | `K_nominal = 444`, `K_audit_grid = 451`; independent `var_sr_hourly = 1.1896959008e-04` vs JSON `1.1896959008e-04` (`\|Δ\| = 0.000e+00`). |
| `3d_trials_dsr_running_exact_k444` | **`PASS`** | **`RT-P6-07` fix verified:** `max\|dsr_running - dsr_k444\| = 0.00e+00`, `max\|sr\| = 0.00e+00`, `max\|logg\| = 0.00e+00`, `0` `dsr_k451` note mismatches across all `810` rows. |
| `3e_stress_suite_trials_untouched` | **`PASS`** | Stress suite left `trials.parquet` untouched (`5,049 → 5,049`). |
| `4a_scaler_m5_pretrain_isolation` | **`PASS`** | `scaler_daily12.json` `fit_slice='pretrain_top30_pit_daily00'`, `fit_end_ms=1665273600000 < GAP1_START_MS=1665446400000`; `m5_lin8.json` `max_label_end_ms=1665360300000 < GAP1_START_MS`, `8` finite weights. |
| `4b_m6c_contiguity_maturity_rt_p6_03` | **`PASS`** | **`RT-P6-03` fix verified:** `61` weekly updates/seed, `max(target-cutoff) = -78,900,000 ms` (`-21h55m <= 0`) on all 3 seeds; `200`-draw fuzz test of `ContiguousChunkSampler`: `0` duplicates, `0` non-`1d` gaps; `26h` cutoff & `val_days` contiguity assert verified in `daily_mtf.py`. |
| `5a_pytorch_checkpoints_params_causality` | **`PASS`** | `torch 2.16.0+cpu`; `9/9` checkpoints loaded (`m6a_seed*.pt`, `m6b_seed*.pt`, `m6c_seed*_final.pt`); exact params `4,739` (`M6a`) / `4,705` (`M6b/M6c`), backbone `4,688`, all finite weights, independent future-perturbation `max\|Δ\| = 0.0e+00`. |
| `5b_m6b_step0_zero_init_parity` | **`PASS`** | Fresh `M6b` zero-init residual head `max\|Δ\| = 0.0e+00`; JSON per-seed `step0` errors all `0.0`. |
| `5c_signals_npz_shape_bounds_seed_mean` | **`PASS`** | `checkpoints/signals_phase7.npz`: `(1112, 136)` & `(3, 1112, 136)`, all finite signals in `[-1, +1]`, `max\|ens - nanmean(seeds)\| = 0.00e+00` (`M6a/M6b/M6c`). |
| `5d_config_default_signals_path` | **`WARN`** | `src/trade/config.py` `DEFAULT_PHASE7_SIGNALS` points to `research/phase7/signals_phase7.npz` (missing); actual artifact is `research/phase7/checkpoints/signals_phase7.npz`. |
| `6a_conservation_return_logg_gmax` | **`PASS`** | Across all `180` rows (`90` Sel + `90` Pre): `max_cons = 6.05e-09 USDT`, `max_pnl_err = 0.00e+00`, `max_logg_err = 0.00e+00`, `max_mocomp_err = 2.49e-14`, `0` `G_max` violations. |
| `6b_fixed_cost_tiers_arithmetic` | **`PASS`** | `$0/$2/$5/$10/$20/mo` deductions exact (`max_err = 0.00e+00` overall and on `$100` `alt5_pit_nosurv`). |
| `6c_preliminary_gates_exact` | **`PASS`** | `15/15` variants verified for `P7-1X_pre_stress`, `P7-2X`, `P7-5X`, `BAR-A` (`0` mismatches; `S1_e6btc_s12 = EXCLUDED_POST_HOC`). |
| `6d_stress_suite_gates_and_parity` | **`PASS`** | Programmatic top-blind selection matches (`1x=M5_lin8_s12`, `2x=M5_lin8_lev2x_s24`, `5x=M5_lin8_lev5x_s60`), `delay=0` parity `max\|Δ\| = $0.00e+00`, `0` final `P7-1X` / concentration gate mismatches. |
| `6e_breaker_00z_rollover_gap` | **`WARN`** | Independently confirmed `src/trade/risk/breaker.py` `DailyLossBreaker.update()` overwrites `day_start_equity = eq` at UTC `00:00Z` **before** checking the `-25%` drawdown threshold (`-40%` gap test at `00:00Z` returned `halted=False`). |
| `7a_s_ofi_z_centering_rt_p6_02` | **`PASS`** | **`RT-P6-02` fix verified:** independent Pre-train `top30_pit` daily `00:00Z` `mean = -0.015499` (`∈ [-0.15, +0.15]`, exact match to JSON & scaler), `%<0 = 51.56%`, `BTC %>0 = 47.91%`, `%\|s\|>0.9 = 8.83%`. |
| `7b_replay_M5_lin8_s12_10000` | **`PASS`** | `BacktestEngine` replay `$+1,943.7340` vs JSON `$+1,943.7340` (`\|Δ\| = $0.0000`), `SR = +1.1500`, `LogG = +0.1504`, indep `DSR(444) = 0.017241` (`\|Δ\| = 0.00e+00`), `DSR(451) = 0.017016` (`\|Δ\| = 0.00e+00`), `skew = +1.47`, `kurt_P = 36.87`. |
| `7b_replay_M5_lin8_s12_100` | **`PASS`** | Replay `$+9.5668` vs JSON `$+9.5668` (`\|Δ\| = $0.0000`), `SR = +1.0277`, `LogG = +0.0774`, indep `DSR(444) = 0.012692` (`\|Δ\| = 0.00e+00`), `DSR(451) = 0.012520` (`\|Δ\| = 0.00e+00`), `skew = +0.57`, `kurt_P = 28.03`. |
| `7b_replay_S1_e6btc_s12_10000` | **`PASS`** | Replay `$+2,659.5528` vs JSON `$+2,659.5528` (`\|Δ\| = $0.0000`), `SR = +1.5200`, `LogG = +0.1997`, indep `DSR(444) = 0.043385` (`\|Δ\| = 0.00e+00`), `DSR(451) = 0.042897` (`\|Δ\| = 0.00e+00`), `skew = +1.45`, `kurt_P = 38.27`. |
| `7b_replay_M6b_dmtf_pt_s12_10000` | **`PASS`** | Replay `$+1,660.1816` vs JSON `$+1,660.1816` (`\|Δ\| = $0.0000`), `SR = +1.0157`, `LogG = +0.1301`, indep `DSR(444) = 0.011869` (`\|Δ\| = 0.00e+00`), `DSR(451) = 0.011706` (`\|Δ\| = 0.00e+00`), `skew = +1.63`, `kurt_P = 38.81`. |
| `7c_indep_skew_kurt_dsr_match` | **`PASS`** | Independent `scipy.stats.norm` Bailey & López de Prado (2014) skew/kurt DSR matches JSON across all `4` replayed series: `max\|ΔDSR444\| = 0.00e+00`, `max\|ΔDSR451\| = 0.00e+00`, `max\|ΔPSR1\| = 0.00e+00`. |
| `7d_m5_raw_weights_end_to_end_replay` | **`PASS`** | End-to-end `M5LinearSignal(weights_path=m5_lin8.json)` (raw weights, no NPZ) `$+1,943.7337` vs JSON `$+1,943.7340` (`\|Δ\| = $0.0003`, float32/float64 rounding only). |

---

## 2. Two Non-Blocking Warnings & Recommended Forward Fixes

1. **`WARN 5d` — Stale `DEFAULT_PHASE7_SIGNALS` path in `src/trade/config.py`:** Line 18 sets `REPO_ROOT / "research" / "phase7" / "signals_phase7.npz"`, which does not exist; update to `research/phase7/checkpoints/signals_phase7.npz` so CLI presets work without an explicit override.
2. **`WARN 6e` — `DailyLossBreaker` `00:00Z` rollover gap in `src/trade/risk/breaker.py`:** Lines 42–49 reset `self.day_start_equity = eq` at the UTC day boundary *before* testing `eq <= self.day_start_equity * (1 - limit_frac)` for the `23:00Z → 00:00Z` bar. Independently reproduced (`-40%` gap at `00:00Z` → `halted=False`). Recommend evaluating the prior-day anchor before resetting at `00:00Z` (and/or adding a rolling 1h/24h loss limit) before any paper/deployment milestone.

---

## 3. Headline Quantitative Summary (Selection OOS, `acct_10k_top30`, `taker_1x`, `measured`)

- **Top blind-OOS (`M5_lin8_s12`, `1×`):** `+$1,943.73`, `LogG = +0.1504`, `NSR = +1.1500` (`DSR(444) = 1.72%`, `DSR(451) = 1.70%`), `Pre-train = +0.1208` (`IN_SAMPLE_PRETRAIN`), `ex-SOLUSDT = +0.1466`, `ex-2023-03 = +0.1951` → **`P7-1X = FAIL`**, **`BAR-A = FAIL`**.
- **Daily MTF Transformer (`M6a/M6b/M6c`, 3-seed mean, `1×`):** `M6a = -$349.75` (`NSR = -0.1661`, `DSR(444) = 0.02%`), `M6b = +$1,660.18` (`NSR = +1.0157`, `DSR(444) = 1.19%`), `M6c = +$1,677.87` (`NSR = +1.0252`, `DSR(444) = 1.22%`, `SBS` swap rate `77.0%–88.5%`) — none beat `M5_lin8_s12` or `P1_e6_base` (`+$1,971.55`, `NSR = +1.1590`).
- **Post-hoc ablation (`S1_e6btc_s12`, `1×`, NOT blind OOS):** `+$2,659.55`, `LogG = +0.1997`, `NSR = +1.5200` (`DSR(444) = 4.34%`, `DSR(451) = 4.29%`) — permanently labeled **`EXCLUDED_POST_HOC`** for confirmatory `P7-1X` claims.
- **Note on effective sample size:** Selection holds `10,343` hourly bars = **`61.6` independent `168h` blocks** (`measured`); under `ρ = 0.7` (`assumed`), cross-coin `N_eff = 1.41`. All paired `95%` bootstrap CIs for blind-OOS models vs `P1`/`L1`/`L3` span zero.
