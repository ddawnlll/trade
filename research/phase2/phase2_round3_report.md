# Phase 2 Round 3 Report (FINAL Phase 2 Round) — Low-Turnover `E6` Variants

- **Generated (UTC):** `2026-12-25T10:20:15.102996+00:00` (`measured`)
- **Locked Pre-Registration:** [phase2_round3_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_prereg.md) (`SHA-256: 1EC5B253C33793C9DF311D8CE1DE122EC869A0363C3761AED201CB8F54806C65` — verified)
- **Script:** [run_phase2_round3.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round3.py)
- **Raw Results JSON:** [phase2_round3_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_results.json)
- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `1702857600000` (`2023-12-18 00:00:00Z`) (`measured`)
- **Cumulative Multiple Testing (`research/trials.parquet`):** Sanitized Selection **`K_nominal = 117`** (`63` R1 + `36` R2 + `18` R3; `12` distinct non-null strategies), empirical `K_eff` (`acct_10k_top30 taker_1x` = **`3.83`**, all `108` non-flat Selection = **`6.05`**); rows appended = `324` (`measured`)
- **Independent Sample Size:** Pre-training `T = 15,527h` (`~92.4` `168h` blocks, `1.772 yr`); Selection `T = 10,343h` (`~61.6` `168h` blocks, `1.181 yr`) (`measured`)
- **Phase 2 Status:** **CLOSED** after Round 3 per locked pre-registration (no Round 4/5).

---

## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x`, `$0/mo` (Side-by-Side w/ R1 & R2 Anchors, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | 95% Boot CI | Max DD | P(DD≥30%) | Turn/yr | Tx Cost ($) | Fund Inc ($) | DSR (`K=117`) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| *`E0_no_trade` (R1)* | +0.00 | +0.00% | +0.0000 | 0.0% | +0.00 | +0.00 | 0.00 | [+0.00, +0.00] | 0.00% | 0.00% | 0.0 | $0 | -0.00 | *(K=63: 0.000)* | **BENCHMARK_NULL** |
| *`E1a_tsmom` (R1)* | +381.34 | +3.81% | +0.0317 | 4.1% | +1.12 | +0.80 | 0.32 | [-0.77, +2.26] | 3.16% | 0.00% | 5.4 | $156 | -15.61 | *(K=63: 0.087)* | **PASS** |
| *`E1b_tsmom_longflat` (R1)* | +318.91 | +3.19% | +0.0266 | 2.9% | +1.13 | +0.92 | 0.21 | [-1.01, +2.60] | 3.68% | 0.00% | 2.6 | $74 | -2.18 | *(K=63: 0.116)* | **PASS** |
| *`E5_mom_plus_funding` (R1)* | +198.34 | +1.98% | +0.0166 | 3.4% | +0.71 | +0.51 | 0.20 | [-1.39, +2.03] | 2.76% | 0.00% | 2.7 | $78 | +77.60 | *(K=63: 0.045)* | **PASS** |
| *`E6_tsmom_volnorm_12` (R2)* | +1,969.45 | +19.69% | +0.1523 | 14.0% | +1.86 | +1.16 | 0.70 | [-0.58, +2.80] | 10.04% | 0.07% | 39.1 | $1247 | +102.93 | *(K=99: 0.107)* | **PASS** |
| **`E9_e6_weekly_rebal`** | +538.56 | +5.39% | +0.0444 | 13.7% | +0.57 | +0.39 | 0.18 | [-1.27, +2.06] | 8.92% | 0.26% | 9.9 | $283 | +66.59 | 0.022 | **PASS** |
| **`E9b_e6_slow_horizons`** | +1,326.19 | +13.26% | +0.1055 | 13.9% | +1.33 | +0.83 | 0.51 | [-1.14, +2.59] | 15.00% | 0.28% | 28.0 | $847 | +109.18 | 0.061 | **PASS** |

### Material Improvement Bar vs Round 2 Anchor `E6_tsmom_volnorm_12` (`phase2_round3_prereg.md` Sec 5.4)

- **Anchor `E6`:** `NSR = +1.1586` (bar `>= +1.3086`); `LogG = +0.152258` (bar `>= +0.172258`); `G−N SR gap = 0.7049`.
- **Best R3 `NSR`:** `E9b_e6_slow_horizons` = **`+0.8287`** (`pass_nsr_bar = False`)
- **Best R3 `LogG`:** `E9b_e6_slow_horizons` = **`+0.105473`** (`pass_logg_bar = False`)
- **Strict Material Improvement (`pass_nsr_bar AND pass_logg_bar`):** **`False`**
- **`E9b` share of active coin-days using all `4` horizons (`{168,336,720,1440}h`):** Selection = **`79.42%`**, Pre-training = **`80.04%`** (`measured`).

### Paired `168h` Circular Block-Bootstrap Differences (`acct_10k_top30`, `taker_1x`, Selection)

| Pair | Δ Ann LogG | 95% CI | `P(ΔLogG>0)` | Δ Net SR | 95% CI | `P(ΔSR>0)` |
| --- | ---: | :---: | ---: | ---: | :---: | ---: |
| `E9 - E6` | -0.1078 | [-0.3126, +0.0566] | 0.113 | -0.77 | [-2.18, +0.44] | 0.116 |
| `E9b - E6` | -0.0468 | [-0.1498, +0.0507] | 0.173 | -0.33 | [-1.08, +0.36] | 0.172 |
| `E9b - E9` | +0.0610 | [-0.0989, +0.2469] | 0.770 | +0.44 | [-0.73, +1.70] | 0.766 |

## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)

| Variant | `taker_1x` Net ($) / SR / LogG | `taker_2x` Net ($) / SR / LogG | `maker_70` Net ($) / SR / LogG *(info only)* |
| --- | ---: | ---: | ---: |
| *`E6_tsmom_volnorm_12` (R2)* | +1,969.45 / +1.16 / +0.1523 | +681.92 / +0.47 / +0.0559 | +2,805.75 / +1.57 / +0.2095 |
| **`E9_e6_weekly_rebal`** | +538.56 / +0.39 / +0.0444 | +251.70 / +0.22 / +0.0211 | +713.35 / +0.49 / +0.0584 |
| **`E9b_e6_slow_horizons`** | +1,326.19 / +0.83 / +0.1055 | +415.03 / +0.32 / +0.0344 | +1,892.82 / +1.13 / +0.1468 |

## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *`E6_tsmom_volnorm_12` (R2)* | +204.18 | +20.42% | +0.1574 | 11.5% | +2.23 | +1.43 | 0.80 | 8.37% | 0.00% | 36.0 | +12.93 | +15.00 | 4635 | 6990 | 100.0% |
| **`E9_e6_weekly_rebal`** | +31.27 | +3.13% | +0.0261 | 10.3% | +0.51 | +0.30 | 0.20 | 6.38% | 0.01% | 8.4 | +5.99 | +39.05 | 761 | 1229 | 98.8% |
| **`E9b_e6_slow_horizons`** | +137.49 | +13.75% | +0.1091 | 11.3% | +1.60 | +1.02 | 0.58 | 10.21% | 0.00% | 25.9 | +12.92 | +6.36 | 4238 | 5240 | 100.0% |

## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit`, `taker_1x`, `measured`)

| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *`E6_tsmom_volnorm_12` (R2)* | +13.02 | +13.02% | +0.1036 | 9.4% | +1.61 | +1.15 | 0.47 | 7.18% | 0.00% | 17.6 | +0.37 | -10.47 | 1313 | 801 | 89.3% |
| **`E9_e6_weekly_rebal`** | -8.27 | -8.27% | -0.0731 | 8.8% | -0.67 | -0.79 | 0.11 | 12.36% | 0.02% | 4.1 | -0.17 | -7.52 | 218 | 118 | 76.3% |
| **`E9b_e6_slow_horizons`** | +3.20 | +3.20% | +0.0267 | 9.6% | +0.67 | +0.33 | 0.34 | 11.78% | 0.00% | 13.2 | -0.04 | -7.28 | 1295 | 579 | 86.5% |

## 5. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`)

| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `E9_e6_weekly_rebal` | +538.56 (+5.4%) | +510.22 (+5.1%) | +467.72 (+4.7%) | +396.88 (+4.0%) | +255.19 (+2.6%) |
| `acct_10k_top30` | `E9b_e6_slow_horizons` | +1,326.19 (+13.3%) | +1,297.85 (+13.0%) | +1,255.35 (+12.6%) | +1,184.51 (+11.8%) | +1,042.82 (+10.4%) |
| `acct_1k_top30` | `E9_e6_weekly_rebal` | +31.27 (+3.1%) | +2.94 (+0.3%) | -39.57 (-4.0%) | -110.41 (-11.0%) | -252.10 (-25.2%) |
| `acct_1k_top30` | `E9b_e6_slow_horizons` | +137.49 (+13.7%) | +109.16 (+10.9%) | +66.65 (+6.7%) | -4.19 (-0.4%) | -145.88 (-14.6%) |
| `acct_100_alt5` | `E9_e6_weekly_rebal` | -8.27 (-8.3%) | -36.61 (-36.6%) | -79.11 (-79.1%) | -149.96 (-150.0%) | -291.64 (-291.6%) |
| `acct_100_alt5` | `E9b_e6_slow_horizons` | +3.20 (+3.2%) | -25.14 (-25.1%) | -67.64 (-67.6%) | -138.48 (-138.5%) | -280.17 (-280.2%) |

## 6. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, Non-Gating)

| Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Trades |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | *`E6` (R2)* | +2,746.08 | +27.46% | +0.1369 | 12.6% | +1.64 | +1.15 | 0.49 | 10.77% | 0.06% | 20.2 | -511.40 | 12807 |
| `acct_10k_top30` | **`E9_e6_weekly_rebal`** | +4,307.18 | +43.07% | +0.2021 | 12.8% | +1.77 | +1.65 | 0.13 | 9.22% | 0.00% | 5.4 | -526.44 | 2458 |
| `acct_10k_top30` | **`E9b_e6_slow_horizons`** | +3,104.59 | +31.05% | +0.1525 | 12.3% | +1.64 | +1.30 | 0.34 | 12.65% | 0.01% | 13.8 | -549.16 | 9107 |
| `acct_1k_top30` | *`E6` (R2)* | +174.71 | +17.47% | +0.0908 | 7.6% | +1.86 | +1.24 | 0.62 | 8.44% | 0.00% | 15.4 | -19.79 | 6448 |
| `acct_1k_top30` | **`E9_e6_weekly_rebal`** | +282.09 | +28.21% | +0.1402 | 7.9% | +1.96 | +1.82 | 0.14 | 6.15% | 0.00% | 3.8 | -25.60 | 1308 |
| `acct_1k_top30` | **`E9b_e6_slow_horizons`** | +168.91 | +16.89% | +0.0881 | 7.4% | +1.67 | +1.22 | 0.45 | 9.79% | 0.00% | 11.0 | -18.24 | 4747 |
| `acct_100_alt5` | *`E6` (R2)* | +17.11 | +17.11% | +0.0891 | 6.1% | +1.82 | +1.48 | 0.34 | 8.37% | 0.00% | 7.2 | -0.35 | 532 |
| `acct_100_alt5` | **`E9_e6_weekly_rebal`** | +23.28 | +23.28% | +0.1181 | 6.5% | +1.94 | +1.86 | 0.08 | 6.46% | 0.00% | 1.8 | -1.40 | 106 |
| `acct_100_alt5` | **`E9b_e6_slow_horizons`** | +6.44 | +6.44% | +0.0352 | 5.3% | +0.93 | +0.68 | 0.25 | 8.32% | 0.00% | 4.7 | +0.05 | 340 |
