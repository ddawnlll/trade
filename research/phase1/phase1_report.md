# Phase 1 Synthetic Pipeline Proofs Report

- **Generated (UTC):** `2026-12-25T06:53:42Z` (`measured`)
- **Overall Verdict:** **PASS**
- **Preregistration:** [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md) (locked seeds & thresholds)
- **Data Scope:** 100% deterministic synthetic data (`ZERO` real market data, `ZERO` sealed-slice access)
- **Inference:** Circular block bootstrap (`L = 168h`, `B = 1000`, `alpha = 0.05`)

## 1. Summary Matrix

| Test | Seed | Result | Key Metrics (`measured`) |
| --- | ---: | :---: | --- |
| Test 1 — No-Signal | `20260101` | **PASS** | IC `+0.0053`, hit `0.5092`, skill L95 `-0.000190`, net SR `-0.67` |
| Test 2 — Planted Weak | `20260102` | **PASS** | IC `+0.0584`, hit `0.5310`, gross SR `+5.72`, net log-g `$0/$5` `+0.557` / `+0.552` |
| Test 3 — Leak Canary | `20260103` | **PASS** | 3/3 caught, leaked IC `+0.4718`, hit `0.6567`, repro diff `0.00e+00` |
| Test 4 — Invariants | `20260104` | **PASS** | `10000` random + `6` stress states, total violations `0` |

## Test 1 — No-Signal (`1a–1d`)

| Check | Status | Threshold | Measured Value / CI |
| --- | :---: | --- | --- |
| `1a_hit_rate_in_band` | **PASS** | [0.485, 0.515] | value=+0.50923 |
| `1b_ic_null_and_ci_contains_0` | **PASS** | |mean_IC| < 0.015 AND two-sided 95% CI contains 0.0 | value=+0.00526, ci_95_two_sided=[-0.05140, +0.05336] |
| `1c_pinball_skill_lower_le_0` | **PASS** | one-sided 95% lower bound <= 0.0 | value=+0.00003, lower_95_one_sided=-0.00019 |
| `1d_net_sharpe_null` | **PASS** | one-sided 95% lower bound <= 0.0 AND point net Sharpe <= 0.50 | value=-0.66795, lower_95_one_sided=-4.42681 |

Selected train-only purged CV Ridge `alpha`: `h1=50000, h4=50000, h24=50000`

### Account & Infrastructure Diagnostics (Test 1, `measured`)

| Account | Infra | Net PnL (USDT) | Net Ret (%) | Funding Drag (USDT) | Gross SR | Net SR | TO RT/yr | BE_SR_log | Rounding Drag (USDT) | Max Gross Lev | Conserv Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100_usdt_alt5` | `$0/mo_local` | -1.88 | -1.88% | -1.02 | +1.59 | -0.35 | 273.9 | 2.00 | +2.12 | 0.6453 | 0.0e+00 |
| `100_usdt_alt5` | `$2/mo_elec` | -7.87 | -7.87% | -1.02 | +1.59 | -1.72 | 273.9 | 3.28 | +2.12 | 0.6453 | 0.0e+00 |
| `100_usdt_alt5` | `$5/mo_vps` | -16.87 | -16.87% | -1.02 | +1.59 | -3.79 | 273.9 | 5.20 | +2.12 | 0.6453 | 0.0e+00 |
| `100_usdt_alt5` | `$10/mo_vps` | -31.86 | -31.86% | -1.02 | +1.59 | -7.23 | 273.9 | 8.39 | +2.12 | 0.6453 | 0.0e+00 |
| `100_usdt_alt5` | `$20/mo_vps` | -61.85 | -61.85% | -1.02 | +1.59 | -14.11 | 273.9 | 14.78 | +2.12 | 0.6453 | 0.0e+00 |
| `1000_usdt_n10` | `$0/mo_local` | -28.06 | -2.81% | -12.56 | +1.08 | -0.58 | 315.5 | 1.72 | -3.46 | 0.6630 | 0.0e+00 |
| `1000_usdt_n10` | `$2/mo_elec` | -34.06 | -3.41% | -12.56 | +1.08 | -0.72 | 315.5 | 1.86 | -3.46 | 0.6630 | 0.0e+00 |
| `1000_usdt_n10` | `$5/mo_vps` | -43.05 | -4.31% | -12.56 | +1.08 | -0.94 | 315.5 | 2.06 | -3.46 | 0.6630 | 0.0e+00 |
| `1000_usdt_n10` | `$10/mo_vps` | -58.05 | -5.80% | -12.56 | +1.08 | -1.29 | 315.5 | 2.39 | -3.46 | 0.6630 | 0.0e+00 |
| `1000_usdt_n10` | `$20/mo_vps` | -88.03 | -8.80% | -12.56 | +1.08 | -1.99 | 315.5 | 3.06 | -3.46 | 0.6630 | 0.0e+00 |
| `10000_usdt_n10` | `$0/mo_local` | -334.21 | -3.34% | -132.55 | +1.08 | -0.67 | 325.7 | 1.84 | -2.82 | 0.6696 | 0.0e+00 |
| `10000_usdt_n10` | `$2/mo_elec` | -340.21 | -3.40% | -132.55 | +1.08 | -0.68 | 325.7 | 1.85 | -2.82 | 0.6696 | 0.0e+00 |
| `10000_usdt_n10` | `$5/mo_vps` | -349.20 | -3.49% | -132.55 | +1.08 | -0.70 | 325.7 | 1.87 | -2.82 | 0.6696 | 0.0e+00 |
| `10000_usdt_n10` | `$10/mo_vps` | -364.20 | -3.64% | -132.55 | +1.08 | -0.73 | 325.7 | 1.90 | -2.82 | 0.6696 | 0.0e+00 |
| `10000_usdt_n10` | `$20/mo_vps` | -394.18 | -3.94% | -132.55 | +1.08 | -0.80 | 325.7 | 1.97 | -2.82 | 0.6696 | 0.0e+00 |

## Test 2 — Planted Weak (`2a–2e`)

| Check | Status | Threshold | Measured Value / CI |
| --- | :---: | --- | --- |
| `2a_mean_ic_positive` | **PASS** | mean_IC > 0.030 AND one-sided 95% lower bound > 0.0 | value=+0.05839, lower_95_one_sided=+0.01244 |
| `2b_hit_rate_above_chance` | **PASS** | hit_rate > 0.515 AND one-sided 95% lower bound > 0.500 | value=+0.53104, lower_95_one_sided=+0.51364 |
| `2c_pinball_skill_positive` | **PASS** | one-sided 95% lower bound > 0.0 | value=+0.00044, lower_95_one_sided=+0.00017 |
| `2d_gross_sharpe_positive` | **PASS** | gross_sharpe > 1.00 AND one-sided 95% lower bound > 0.0 | value=+5.72208, lower_95_one_sided=+2.70712 |
| `2e_net_log_growth_10k` | **PASS** | net_log_growth > 0.0 at $0/mo AND > 0.0 at $5/mo (10,000 USDT) | value_0mo=+0.55703, value_5mo=+0.55172 |

Selected train-only purged CV Ridge `alpha`: `h1=50000, h4=50000, h24=50000`

### Account & Infrastructure Diagnostics (Test 2, `measured`)

| Account | Infra | Net PnL (USDT) | Net Ret (%) | Funding Drag (USDT) | Gross SR | Net SR | TO RT/yr | BE_SR_log | Rounding Drag (USDT) | Max Gross Lev | Conserv Err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `100_usdt_alt5` | `$0/mo_local` | +11.05 | +11.05% | -1.37 | +5.07 | +2.26 | 538.8 | 3.19 | +2.10 | 0.7143 | 0.0e+00 |
| `100_usdt_alt5` | `$2/mo_elec` | +5.06 | +5.06% | -1.37 | +5.07 | +1.02 | 538.8 | 4.34 | +2.10 | 0.7143 | 0.0e+00 |
| `100_usdt_alt5` | `$5/mo_vps` | -3.94 | -3.94% | -1.37 | +5.07 | -0.83 | 538.8 | 6.05 | +2.10 | 0.7143 | 0.0e+00 |
| `100_usdt_alt5` | `$10/mo_vps` | -18.93 | -18.93% | -1.37 | +5.07 | -3.93 | 538.8 | 8.91 | +2.10 | 0.7143 | 0.0e+00 |
| `100_usdt_alt5` | `$20/mo_vps` | -48.92 | -48.92% | -1.37 | +5.07 | -10.12 | 538.8 | 14.63 | +2.10 | 0.7143 | 0.0e+00 |
| `1000_usdt_n10` | `$0/mo_local` | +132.44 | +13.24% | -15.94 | +5.72 | +2.54 | 641.8 | 3.59 | +20.97 | 0.7783 | 0.0e+00 |
| `1000_usdt_n10` | `$2/mo_elec` | +126.44 | +12.64% | -15.94 | +5.72 | +2.43 | 641.8 | 3.70 | +20.97 | 0.7783 | 0.0e+00 |
| `1000_usdt_n10` | `$5/mo_vps` | +117.44 | +11.74% | -15.94 | +5.72 | +2.25 | 641.8 | 3.87 | +20.97 | 0.7783 | 0.0e+00 |
| `1000_usdt_n10` | `$10/mo_vps` | +102.45 | +10.25% | -15.94 | +5.72 | +1.96 | 641.8 | 4.14 | +20.97 | 0.7783 | 0.0e+00 |
| `1000_usdt_n10` | `$20/mo_vps` | +72.47 | +7.25% | -15.94 | +5.72 | +1.37 | 641.8 | 4.70 | +20.97 | 0.7783 | 0.0e+00 |
| `10000_usdt_n10` | `$0/mo_local` | +1471.56 | +14.72% | -169.44 | +5.72 | +2.66 | 671.6 | 3.35 | +14.24 | 0.8066 | 0.0e+00 |
| `10000_usdt_n10` | `$2/mo_elec` | +1465.56 | +14.66% | -169.44 | +5.72 | +2.65 | 671.6 | 3.36 | +14.24 | 0.8066 | 0.0e+00 |
| `10000_usdt_n10` | `$5/mo_vps` | +1456.57 | +14.57% | -169.44 | +5.72 | +2.64 | 671.6 | 3.38 | +14.24 | 0.8066 | 0.0e+00 |
| `10000_usdt_n10` | `$10/mo_vps` | +1441.58 | +14.42% | -169.44 | +5.72 | +2.61 | 671.6 | 3.40 | +14.24 | 0.8066 | 0.0e+00 |
| `10000_usdt_n10` | `$20/mo_vps` | +1411.59 | +14.12% | -169.44 | +5.72 | +2.55 | 671.6 | 3.46 | +14.24 | 0.8066 | 0.0e+00 |

## Test 3 — Deliberate-Leak Canary (`3a–3c`)

| Check | Status | Details (`measured`) |
| --- | :---: | --- |
| `3a_all_3_leaks_detected` | **PASS** | shift=`True`, close_fill=`True`, scaler=`True` |
| `3b_canary_magnitude` | **PASS** | leaked mean_IC=`+0.4718`, hit_rate=`0.6567` |
| `3c_clean_control_reproduces_test1` | **PASS** | max_repro_diff=`0.00e+00` (tol `1.00e-12`) |

## Test 4 — Position-Rule & Risk-Breaker Invariants (`4.1–4.8`)

| Invariant | Status | Violations | States | First Violation |
| --- | :---: | ---: | ---: | --- |
| `4.1` | **PASS** | 0 | 10006 | — |
| `4.2` | **PASS** | 0 | 10006 | — |
| `4.3` | **PASS** | 0 | 10006 | — |
| `4.4` | **PASS** | 0 | 10006 | — |
| `4.5` | **PASS** | 0 | 10006 | — |
| `4.6` | **PASS** | 0 | 10006 | — |
| `4.7` | **PASS** | 0 | 10006 | — |
| `4.8` | **PASS** | 0 | 1 | — |
