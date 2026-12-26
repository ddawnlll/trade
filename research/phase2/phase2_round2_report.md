# Phase 2 Round 2 Report — Vol-Normalized Trend, Downside-Asymmetry, Slow Carry & RP Combo

- **Generated (UTC):** `2026-12-25T10:04:01.160229+00:00` (`measured`)
- **Locked Pre-Registration:** [phase2_round2_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md) (`SHA-256: 5DB65C34CC875B7D2F711E5E93AA030C82BC94FDACB34DAA94196276399CAE7F` — verified)
- **Script:** [run_phase2_round2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round2.py)
- **Raw Results JSON:** [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json)
- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `1702857600000` (`2023-12-18 00:00:00Z`) (`measured`)
- **Upstream `ARBUSDT 2023-09-19 15:00Z` Patch Verified:** `corrupt_pbar_replaced_count = 0` (`0` remaining corrupt bars; patched upstream in `hourly_panel.parquet`!) (`measured`)
- **Cumulative Multiple Testing (`research/trials.parquet`):** Sanitized Selection `K_nominal = 99` (`63` R1 + `36` R2; `10` distinct non-null strategies), empirical `K_eff` (`acct_10k_top30 taker_1x` = **`3.97`**, all `90` non-flat Selection = **`6.32`**); rows appended = `648` (`measured`)
- **Independent Sample Size:** Pre-training `T = 15,527h` (`~92.4` `168h` blocks, `1.772 yr`); Selection `T = 10,343h` (`~61.6` `168h` blocks, `1.181 yr`) (`measured`)

---

## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x`, `$0/mo` (Side-by-Side w/ R1 Anchors, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Avg/Max Gr | Gross SR | Net SR | 95% Boot CI | Max DD | P(DD≥30%) | Turn/yr | Cost bps | Fund Inc ($) | DSR (`K=99`) | Verdict |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| *`E0_no_trade` (R1)* | +0.00 | +0.00% | +0.0000 | 0.0% | — / 0% | +0.00 | +0.00 | [+0.00, +0.00] | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | — *(R1 K=63: 0.000)* | **BENCHMARK_NULL** |
| *`E1a_tsmom` (R1)* | +381.34 | +3.81% | +0.0317 | 4.1% | — / 16% | +1.12 | +0.80 | [-0.77, +2.26] | 3.16% | 0.00% | 5.4 | 24.01 | -15.61 | — *(R1 K=63: 0.087)* | **PASS** |
| *`E1b_tsmom_longflat` (R1)* | +318.91 | +3.19% | +0.0266 | 2.9% | — / 16% | +1.13 | +0.92 | [-1.01, +2.60] | 3.68% | 0.00% | 2.6 | 23.92 | -2.18 | — *(R1 K=63: 0.116)* | **PASS** |
| *`E3_funding_carry` (R1)* | -592.71 | -5.93% | -0.0517 | 10.1% | — / 93% | +0.32 | -0.46 | [-2.35, +1.43] | 12.84% | 0.83% | 30.6 | 25.79 | +1,022.79 | — *(R1 K=63: 0.003)* | **KILLED** |
| *`E5_mom_plus_funding` (R1)* | +198.34 | +1.98% | +0.0166 | 3.4% | — / 16% | +0.71 | +0.51 | [-1.39, +2.03] | 2.76% | 0.00% | 2.7 | 24.38 | +77.60 | — *(R1 K=63: 0.045)* | **PASS** |
| **`E6_tsmom_volnorm_12`** | +1,969.45 | +19.69% | +0.1523 | 14.0% | 34.2% / 103% | +1.86 | +1.16 | [-0.58, +2.80] | 10.04% | 0.07% | 39.1 | 25.13 | +102.93 | 0.107 | **PASS** |
| **`E6b_skew_asym_tsmom`** | +1,056.52 | +10.57% | +0.0851 | 12.5% | 30.9% / 99% | +1.49 | +0.74 | [-0.99, +2.42] | 12.59% | 0.06% | 37.0 | 25.22 | +158.50 | 0.045 | **PASS** |
| **`E7_slow_trend_gated_carry`** | -1,216.26 | -12.16% | -0.1098 | 11.0% | 51.4% / 105% | -0.42 | -0.94 | [-2.84, +1.09] | 12.69% | 4.62% | 21.9 | 26.18 | +646.58 | 0.000 | **KILLED** |
| **`E8_trend_carry_riskparity`** | +1,217.10 | +12.17% | +0.0973 | 13.8% | 45.1% / 103% | +1.53 | +0.77 | [-1.00, +2.65] | 10.69% | 0.12% | 41.2 | 25.29 | +359.59 | 0.048 | **PASS** |

### Material Improvement & Stopping-Rule Check (`phase2_round2_prereg.md` Sec 5.4)

- **Best R1 Anchors:** `E1b_tsmom_longflat` `NSR = +0.9211` (bar `>= +1.0711`); `E1a_tsmom` `LogG = +0.031697` (bar `>= +0.051697`).
- **Best R2 `NSR`:** `E6_tsmom_volnorm_12` = **`+1.1586`** (`pass_nsr_bar = True`)
- **Best R2 `LogG`:** `E6_tsmom_volnorm_12` = **`+0.152258`** (`pass_logg_bar = True`)
- **Strict Material Improvement (`pass_nsr_bar AND pass_logg_bar`):** **`True`**
- **Correlation `corr(E6, E7)` hourly net returns:** Pre-training = **`+0.0425`**, Selection = **`+0.0779`** (`measured`)

### Paired `168h` Circular Block-Bootstrap Differences (`acct_10k_top30`, `taker_1x`, Selection)

| Pair | Δ Ann LogG | 95% CI | `P(ΔLogG>0)` | Δ Net SR | 95% CI | `P(ΔSR>0)` |
| --- | ---: | :---: | ---: | ---: | :---: | ---: |
| `E6 - E1a` | +0.1206 | [-0.0682, +0.3243] | 0.883 | +0.36 | [-0.62, +1.43] | 0.791 |
| `E6b - E6` | -0.0672 | [-0.2071, +0.0850] | 0.180 | -0.41 | [-1.40, +0.68] | 0.213 |
| `E7 - E3` | -0.0581 | [-0.2489, +0.1444] | 0.290 | -0.48 | [-2.31, +1.45] | 0.308 |
| `E8 - E6` | -0.0550 | [-0.1401, +0.0306] | 0.107 | -0.38 | [-1.01, +0.24] | 0.113 |
| `E8 - E7` | +0.2071 | [-0.0517, +0.4728] | 0.946 | +1.71 | [-0.33, +3.66] | 0.943 |
| `E8 - E5` | +0.0806 | [-0.1462, +0.3043] | 0.737 | +0.26 | [-1.39, +2.06] | 0.633 |

## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)

| Variant | `taker_1x` Net ($) / SR / LogG | `taker_2x` Net ($) / SR / LogG | `maker_70` Net ($) / SR / LogG *(info only)* |
| --- | ---: | ---: | ---: |
| `E6_tsmom_volnorm_12` | +1,969.45 / +1.16 / +0.1523 | +681.92 / +0.47 / +0.0559 | +2,805.75 / +1.57 / +0.2095 |
| `E6b_skew_asym_tsmom` | +1,056.52 / +0.74 / +0.0851 | -99.33 / -0.01 / -0.0085 | +1,780.28 / +1.17 / +0.1388 |
| `E7_slow_trend_gated_carry` | -1,216.26 / -0.94 / -0.1098 | -1,790.64 / -1.45 / -0.1671 | -859.52 / -0.64 / -0.0761 |
| `E8_trend_carry_riskparity` | +1,217.10 / +0.77 / +0.0973 | -64.47 / +0.03 / -0.0055 | +2,058.01 / +1.22 / +0.1585 |

### PnL Decomposition & Edge Diagnostics — `acct_10k_top30`, `taker_1x` (Selection, `measured`)

| Variant | Price Actual ($) | Price Ideal ($) | Round Drag ($) | Fees ($) | Spread ($) | Slip ($) | Fund Drag ($) | % Active | Trades | Forced | Rejected | Extra Diag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E6_tsmom_volnorm_12` | +3,113.57 | +3,017.08 | -96.49 | 496.32 | 135.91 | 614.82 | -102.93 | 100.0% | 9571 | 105 | 367 |  |
| `E6b_skew_asym_tsmom` | +2,011.84 | +1,949.01 | -62.82 | 441.73 | 119.18 | 552.91 | -158.50 | 100.0% | 10963 | 103 | 527 | stress_trig=41 (46h) |
| `E7_slow_trend_gated_carry` | -1,230.71 | -1,235.12 | -4.41 | 241.42 | 74.36 | 316.35 | -646.58 | 95.6% | 1751 | 52 | 0 | S_blk=1747,L_blk=1840,spr=0.6267,β=-0.0 |
| `E8_trend_carry_riskparity` | +2,139.80 | +2,020.76 | -119.04 | 506.98 | 141.95 | 633.35 | -359.59 | 100.0% | 8669 | 106 | 259 | S_blk=1747,L_blk=1840,spr=0.6267,β=-0.0 |

## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E6_tsmom_volnorm_12` | +204.18 | +20.42% | +0.1574 | 11.5% | +2.23 | +1.43 | 8.37% | 0.00% | 36.0 | +12.93 | +15.00 | 4635 | 6990 | 100.0% |
| `E6b_skew_asym_tsmom` | +99.88 | +9.99% | +0.0806 | 9.9% | +1.72 | +0.87 | 8.31% | 0.00% | 33.2 | +19.04 | +22.51 | 5642 | 7012 | 98.7% |
| `E7_slow_trend_gated_carry` | -123.25 | -12.33% | -0.1114 | 10.9% | -0.44 | -0.97 | 12.95% | 4.08% | 21.8 | +62.69 | -0.42 | 3 | 1706 | 95.6% |
| `E8_trend_carry_riskparity` | +137.99 | +13.80% | +0.1095 | 11.8% | +1.83 | +0.99 | 9.22% | 0.00% | 38.9 | +37.18 | -22.65 | 3558 | 7011 | 100.0% |

## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit`, `taker_1x`, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E6_tsmom_volnorm_12` | +13.02 | +13.02% | +0.1036 | 9.4% | +1.61 | +1.15 | 7.18% | 0.00% | 17.6 | +0.37 | -10.47 | 1313 | 801 | 89.3% |
| `E6b_skew_asym_tsmom` | +5.94 | +5.94% | +0.0488 | 8.2% | +1.12 | +0.64 | 7.81% | 0.00% | 16.0 | +0.79 | -10.38 | 1510 | 661 | 71.2% |
| `E7_slow_trend_gated_carry` | +3.66 | +3.66% | +0.0304 | 5.5% | +0.73 | +0.58 | 5.86% | 0.00% | 3.1 | +0.55 | -1.11 | 2 | 79 | 28.8% |
| `E8_trend_carry_riskparity` | +15.57 | +15.57% | +0.1226 | 10.0% | +1.73 | +1.28 | 8.93% | 0.00% | 17.9 | +0.46 | -11.18 | 1278 | 812 | 91.6% |

## 5. Informational Diagnostic ONLY — `$100` Concentrated `N=3` / `N=2` Liquid-Slot Check (`taker_1x`, NOT in `trials.parquet`)

> **Diagnostic Only:** Per `phase2_round2_arxiv.md`, NOT a pre-registered Selection trial and NOT logged in `trials.parquet`. Tests pure `minNotional` feasibility of `E6` / `E6b` / `E8` on `$100` without leverage.

| Slice | Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Net SR | Max DD | Turn/yr | Rejected | Trades | `% Active` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrain` | `diag_100_alt3` | `E6_tsmom_volnorm_12` | +19.61 | +19.61% | +0.1010 | 8.3% | +1.26 | 8.65% | 7.7 | 1202 | 575 | 68.6% |
| `pretrain` | `diag_100_alt3` | `E6b_skew_asym_tsmom` | +11.38 | +11.38% | +0.0608 | 7.4% | +0.86 | 8.22% | 7.2 | 1329 | 508 | 57.9% |
| `pretrain` | `diag_100_alt3` | `E8_trend_carry_riskparity` | +14.83 | +14.83% | +0.0780 | 8.5% | +0.96 | 8.80% | 7.6 | 1221 | 539 | 69.1% |
| `pretrain` | `diag_100_alt2` | `E6_tsmom_volnorm_12` | -2.50 | -2.50% | -0.0143 | 8.3% | -0.13 | 11.52% | 7.2 | 726 | 438 | 66.1% |
| `pretrain` | `diag_100_alt2` | `E6b_skew_asym_tsmom` | +0.54 | +0.54% | +0.0030 | 7.3% | +0.08 | 8.97% | 7.0 | 775 | 421 | 58.8% |
| `pretrain` | `diag_100_alt2` | `E8_trend_carry_riskparity` | -2.65 | -2.65% | -0.0151 | 8.4% | -0.14 | 10.56% | 7.5 | 706 | 444 | 67.0% |
| `selection` | `diag_100_alt3` | `E6_tsmom_volnorm_12` | +11.06 | +11.06% | +0.0889 | 11.7% | +0.82 | 11.61% | 17.3 | 476 | 714 | 97.0% |
| `selection` | `diag_100_alt3` | `E6b_skew_asym_tsmom` | +3.62 | +3.62% | +0.0301 | 9.6% | +0.36 | 11.06% | 16.2 | 633 | 631 | 87.5% |
| `selection` | `diag_100_alt3` | `E8_trend_carry_riskparity` | +5.82 | +5.82% | +0.0479 | 11.9% | +0.46 | 12.94% | 17.3 | 493 | 700 | 97.9% |
| `selection` | `diag_100_alt2` | `E6_tsmom_volnorm_12` | +3.98 | +3.98% | +0.0331 | 11.8% | +0.34 | 16.24% | 14.4 | 217 | 483 | 98.8% |
| `selection` | `diag_100_alt2` | `E6b_skew_asym_tsmom` | +3.36 | +3.36% | +0.0280 | 10.4% | +0.32 | 13.16% | 14.8 | 268 | 528 | 94.1% |
| `selection` | `diag_100_alt2` | `E8_trend_carry_riskparity` | -1.48 | -1.48% | -0.0126 | 12.7% | -0.04 | 20.18% | 14.6 | 222 | 484 | 98.6% |

## 6. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`)

| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `E6_tsmom_volnorm_12` | +1,969.45 (+19.7%) | +1,941.11 (+19.4%) | +1,898.61 (+19.0%) | +1,827.77 (+18.3%) | +1,686.08 (+16.9%) |
| `acct_10k_top30` | `E6b_skew_asym_tsmom` | +1,056.52 (+10.6%) | +1,028.18 (+10.3%) | +985.68 (+9.9%) | +914.83 (+9.1%) | +773.15 (+7.7%) |
| `acct_10k_top30` | `E7_slow_trend_gated_carry` | -1,216.26 (-12.2%) | -1,244.60 (-12.4%) | -1,287.11 (-12.9%) | -1,357.95 (-13.6%) | -1,499.63 (-15.0%) |
| `acct_10k_top30` | `E8_trend_carry_riskparity` | +1,217.10 (+12.2%) | +1,188.76 (+11.9%) | +1,146.26 (+11.5%) | +1,075.42 (+10.8%) | +933.73 (+9.3%) |
| `acct_1k_top30` | `E6_tsmom_volnorm_12` | +204.18 (+20.4%) | +175.84 (+17.6%) | +133.33 (+13.3%) | +62.49 (+6.2%) | -79.19 (-7.9%) |
| `acct_1k_top30` | `E6b_skew_asym_tsmom` | +99.88 (+10.0%) | +71.54 (+7.2%) | +29.04 (+2.9%) | -41.81 (-4.2%) | -183.49 (-18.3%) |
| `acct_1k_top30` | `E7_slow_trend_gated_carry` | -123.25 (-12.3%) | -151.59 (-15.2%) | -194.09 (-19.4%) | -264.94 (-26.5%) | -406.62 (-40.7%) |
| `acct_1k_top30` | `E8_trend_carry_riskparity` | +137.99 (+13.8%) | +109.66 (+11.0%) | +67.15 (+6.7%) | -3.69 (-0.4%) | -145.38 (-14.5%) |
| `acct_100_alt5` | `E6_tsmom_volnorm_12` | +13.02 (+13.0%) | -15.32 (-15.3%) | -57.83 (-57.8%) | -128.67 (-128.7%) | -270.35 (-270.4%) |
| `acct_100_alt5` | `E6b_skew_asym_tsmom` | +5.94 (+5.9%) | -22.40 (-22.4%) | -64.91 (-64.9%) | -135.75 (-135.7%) | -277.43 (-277.4%) |
| `acct_100_alt5` | `E7_slow_trend_gated_carry` | +3.66 (+3.7%) | -24.68 (-24.7%) | -67.19 (-67.2%) | -138.03 (-138.0%) | -279.71 (-279.7%) |
| `acct_100_alt5` | `E8_trend_carry_riskparity` | +15.57 (+15.6%) | -12.76 (-12.8%) | -55.27 (-55.3%) | -126.11 (-126.1%) | -267.80 (-267.8%) |

## 7. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, Non-Gating)

| Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Trades |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `E6_tsmom_volnorm_12` | +2,746.08 | +27.46% | +0.1369 | 12.6% | +1.64 | +1.15 | 10.77% | 0.06% | 20.2 | -511.40 | 12807 |
| `acct_10k_top30` | `E6b_skew_asym_tsmom` | +1,866.60 | +18.67% | +0.0966 | 11.5% | +1.41 | +0.90 | 11.14% | 0.01% | 19.5 | -486.91 | 14656 |
| `acct_10k_top30` | `E7_slow_trend_gated_carry` | +1,650.03 | +16.50% | +0.0862 | 10.3% | +1.26 | +0.89 | 13.30% | 0.00% | 12.7 | +1,000.87 | 2067 |
| `acct_10k_top30` | `E8_trend_carry_riskparity` | +3,266.00 | +32.66% | +0.1594 | 12.5% | +1.87 | +1.33 | 11.20% | 0.00% | 22.1 | -91.43 | 11494 |
| `acct_1k_top30` | `E6_tsmom_volnorm_12` | +174.71 | +17.47% | +0.0908 | 7.6% | +1.86 | +1.24 | 8.44% | 0.00% | 15.4 | -19.79 | 6448 |
| `acct_1k_top30` | `E6b_skew_asym_tsmom` | +40.51 | +4.05% | +0.0224 | 7.4% | +0.92 | +0.34 | 10.30% | 0.00% | 14.3 | -15.28 | 5969 |
| `acct_1k_top30` | `E7_slow_trend_gated_carry` | +98.85 | +9.89% | +0.0532 | 10.0% | +0.95 | +0.58 | 16.78% | 0.00% | 12.1 | +88.07 | 1859 |
| `acct_1k_top30` | `E8_trend_carry_riskparity` | +216.92 | +21.69% | +0.1108 | 9.0% | +1.89 | +1.28 | 9.48% | 0.00% | 18.0 | +6.84 | 7230 |
| `acct_100_alt5` | `E6_tsmom_volnorm_12` | +17.11 | +17.11% | +0.0891 | 6.1% | +1.82 | +1.48 | 8.37% | 0.00% | 7.2 | -0.35 | 532 |
| `acct_100_alt5` | `E6b_skew_asym_tsmom` | +6.09 | +6.09% | +0.0334 | 5.6% | +0.93 | +0.62 | 7.81% | 0.00% | 5.9 | -0.53 | 394 |
| `acct_100_alt5` | `E7_slow_trend_gated_carry` | +0.29 | +0.29% | +0.0016 | 6.4% | +0.16 | +0.06 | 9.79% | 0.00% | 2.2 | +0.71 | 106 |
| `acct_100_alt5` | `E8_trend_carry_riskparity` | +16.83 | +16.83% | +0.0877 | 6.4% | +1.73 | +1.40 | 6.99% | 0.00% | 7.2 | -0.14 | 535 |
