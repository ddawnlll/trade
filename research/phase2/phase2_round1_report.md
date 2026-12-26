# Phase 2 Round 1 Report — Real-Data Edge Discovery (Zero-Tuned Baselines)

- **Generated (UTC):** `2026-12-25T09:42:44.595621+00:00` (`measured`)
- **Locked Pre-Registration:** [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md) (SHA-256 external lock verified before execution)
- **Script:** [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py)
- **Raw Results JSON:** [phase2_round1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_results.json)
- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `SEALED_CUTOFF_MS = 1702857600000` (`2023-12-18 00:00:00Z`) (`measured`)
- **Seeds:** `SEED_P2_BOOT = 20260201`, `SEED_P2_MC_DD = 20260202` (`assumed` locked)
- **Filter Specs:** `103` live `2026-12-24` symbols + `34` delisted symbols using `$5` `minNotional` / `0.001` `lot_step` proxy (`assumed` `delisted_proxy_5usdt` fallback; full list in manifest/JSON)
- **Execution Fallbacks:** `fill_fallback_ohlc4` across member rows = `282` missing `p_bar_5m` bars; `pbar_fallback_5m` (`vol==0` inside 5m bar) = `203` bars (`measured`)
- **Data-Integrity Guard (`p_bar_5m` vs next 1h `[low, high]`):** Replaced **`1`** physically impossible `p_bar_5m` row(s) with uncorrupted `open_next_1h` (details in Sec 7; prior raw unguarded `567` rows preserved in `trials.parquet` as `phase2_round1` audit trail, sanitized rerun appended as `phase2_round1_sanitized`).
- **Multiple Testing Accounting (`research/trials.parquet`):** `K_prior = 567`, Round 1 Selection configs = `63` (`7 edges × 3 tracks × 3 cost regimes`), non-null strategies = `6`; empirical `K_eff` (`acct_10k_top30 taker_1x` = **`4.35`**, all non-flat Selection = **`6.61`**); rows appended = `567` (`measured`)
- **Independent Sample Size:** Pre-training `T = 15,527h` (`~92.4` `168h` blocks, `1.772 yr`); Selection `T = 10,343h` (`~61.6` `168h` blocks, `1.181 yr`) (`measured`)

---

## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x` (`$0/mo` Infra, `measured`)

| Edge | Net PnL (USDT) | Net Ret | Ann Log Growth | Gross SR | Net SR | 95% Boot CI | L95 | Max DD | P(DD≥30%, 12m) | Turn/yr | Cost bps RT | Funding Income ($) | Round Drag ($) | DSR (K=63) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | [+0.00, +0.00] | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | +0.00 | 0.000 | **BENCHMARK_NULL** |
| `E1a_tsmom` | +381.34 | +3.81% | +0.0317 | +1.12 | +0.80 | [-0.77, +2.26] | -0.51 | 3.16% | 0.00% | 5.4 | 24.01 | -15.61 | -86.66 | 0.087 | **PASS** |
| `E1b_tsmom_longflat` | +318.91 | +3.19% | +0.0266 | +1.13 | +0.92 | [-1.01, +2.60] | -0.74 | 3.68% | 0.00% | 2.6 | 23.92 | -2.18 | -42.15 | 0.116 | **PASS** |
| `E2_csmom` | -631.16 | -6.31% | -0.0552 | +0.03 | -0.44 | [-2.20, +1.34] | -1.95 | 16.64% | 0.87% | 20.5 | 25.54 | +315.98 | +216.08 | 0.004 | **KILLED** |
| `E3_funding_carry` | -592.71 | -5.93% | -0.0517 | +0.32 | -0.46 | [-2.35, +1.43] | -2.07 | 12.84% | 0.83% | 30.6 | 25.79 | +1,022.79 | +27.88 | 0.003 | **KILLED** |
| `E4_post_liq_reversal` | -5,998.17 | -59.98% | -0.7757 | -0.13 | -1.53 | [-3.33, +0.45] | -3.07 | 67.85% | 98.88% | 235.8 | 26.34 | -185.71 | -84.98 | 0.000 | **KILLED** |
| `E5_mom_plus_funding` | +198.34 | +1.98% | +0.0166 | +0.71 | +0.51 | [-1.39, +2.03] | -1.08 | 2.76% | 0.00% | 2.7 | 24.38 | +77.60 | -63.89 | 0.045 | **PASS** |

*(Note: `Funding Income ($) = -funding_usdt_drag`; positive = net received, negative = net paid. Paired vs `E5_mom_plus_funding` reported below.)*

### Paired `168h` Block-Bootstrap Difference vs `E5_mom_plus_funding` (`acct_10k_top30`, `taker_1x`, Selection)

| Edge | Δ Ann Log Growth (`E - E5`) | 95% CI | `P(Δ > 0)` |
| --- | ---: | :---: | ---: |
| `E0_no_trade` | -0.0166 | [-0.0804, +0.0376] | 0.291 |
| `E1a_tsmom` | +0.0151 | [-0.0424, +0.0736] | 0.671 |
| `E1b_tsmom_longflat` | +0.0100 | [-0.0689, +0.0902] | 0.582 |
| `E2_csmom` | -0.0719 | [-0.2773, +0.1229] | 0.239 |
| `E3_funding_carry` | -0.0684 | [-0.2642, +0.1125] | 0.205 |
| `E4_post_liq_reversal` | -0.7923 | [-1.6702, +0.0653] | 0.035 |
| `E5_mom_plus_funding` | +0.0000 | [+0.0000, +0.0000] | 0.000 |

### PnL Decomposition — `acct_10k_top30`, `taker_1x` (Selection, `measured`)

| Edge | Price Actual ($) | Price Ideal ($) | Round Drag ($) | Fees ($) | Spread ($) | Slip ($) | Funding Drag ($) | Net PnL ($) | BE SR_log | Trades | Forced | Rejected | OHLC4 FB% | Mean β |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_no_trade` | +0.00 | +0.00 | +0.00 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 | 0 | 0 | 0 | 0.00% | — |
| `E1a_tsmom` | +552.99 | +466.34 | -86.66 | 65.00 | 17.75 | 73.30 | +15.61 | +381.34 | +0.20 | 4228 | 72 | 1062 | 1.70% | — |
| `E1b_tsmom_longflat` | +395.04 | +352.90 | -42.15 | 30.91 | 8.24 | 34.80 | +2.18 | +318.91 | +0.11 | 2188 | 20 | 341 | 0.91% | — |
| `E2_csmom` | -318.50 | -102.41 | +216.08 | 246.18 | 72.55 | 309.92 | -315.98 | -631.16 | +0.46 | 1594 | 72 | 0 | 4.45% | +0.000 |
| `E3_funding_carry` | -721.35 | -693.48 | +27.88 | 346.69 | 101.70 | 445.76 | -1022.79 | -592.71 | -0.03 | 5469 | 55 | 0 | 0.99% | +0.000 |
| `E4_post_liq_reversal` | -497.34 | -582.32 | -84.98 | 2018.02 | 570.91 | 2726.18 | +185.71 | -5,998.17 | +1.26 | 2795 | 6 | 0 | 0.21% | — |
| `E5_mom_plus_funding` | +199.19 | +135.31 | -63.89 | 32.18 | 8.89 | 37.39 | -77.60 | +198.34 | -0.14 | 2376 | 97 | 602 | 4.04% | — |

## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)

| Edge | `taker_1x` Net ($) / SR | `taker_2x` Net ($) / SR | `taker_2x` LogG | `maker_70` Net ($) / SR *(info only)* | `maker_70` LogG |
| --- | ---: | ---: | ---: | ---: | ---: |
| `E0_no_trade` | +0.00 / +0.00 | +0.00 / +0.00 | +0.0000 | +0.00 / +0.00 | +0.0000 |
| `E1a_tsmom` | +381.34 / +0.80 | +218.67 / +0.47 | +0.0183 | +453.58 / +0.94 | +0.0376 |
| `E1b_tsmom_longflat` | +318.91 / +0.92 | +232.00 / +0.68 | +0.0194 | +360.15 / +1.04 | +0.0300 |
| `E2_csmom` | -631.16 / -0.44 | -1,194.99 / -0.91 | -0.1078 | -294.68 / -0.17 | -0.0253 |
| `E3_funding_carry` | -592.71 / -0.46 | -1,426.23 / -1.23 | -0.1303 | -66.82 / -0.01 | -0.0057 |
| `E4_post_liq_reversal` | -5,998.17 / -1.53 | -8,072.99 / -2.92 | -1.3946 | -3,821.86 / -0.70 | -0.4079 |
| `E5_mom_plus_funding` | +198.34 / +0.51 | +117.44 / +0.31 | +0.0099 | +246.72 / +0.63 | +0.0206 |

## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)

| Edge | Net PnL ($) | Net Ret | Ann LogG | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Cost bps RT | Funding ($) | Round Drag ($) | Rejected | Trades | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | +0.00 | 0 | 0 | BENCHMARK_NULL |
| `E1a_tsmom` | +13.41 | +1.34% | +0.0113 | +1.21 | +1.01 | 0.65% | 0.00% | 1.0 | 22.72 | -0.56 | +21.69 | 5293 | 416 | VIABLE_0_VPS |
| `E1b_tsmom_longflat` | +6.66 | +0.67% | +0.0056 | +0.91 | +0.76 | 0.76% | 0.00% | 0.5 | 22.61 | -0.30 | +36.98 | 2465 | 211 | VIABLE_0_VPS |
| `E2_csmom` | -67.83 | -6.78% | -0.0595 | -0.02 | -0.49 | 16.94% | 0.70% | 20.2 | 25.51 | +29.55 | +24.62 | 3 | 1561 | NEG_NET |
| `E3_funding_carry` | -31.87 | -3.19% | -0.0274 | +0.55 | -0.22 | 11.76% | 0.46% | 30.2 | 25.82 | +101.10 | -21.74 | 18 | 4884 | NEG_NET |
| `E4_post_liq_reversal` | -598.82 | -59.88% | -0.7736 | -0.14 | -1.54 | 67.71% | 98.96% | 234.0 | 26.37 | -18.52 | -5.32 | 0 | 2795 | NEG_NET |
| `E5_mom_plus_funding` | +16.24 | +1.62% | +0.0136 | +1.47 | +1.35 | 0.60% | 0.00% | 0.5 | 22.84 | +0.50 | -6.89 | 5826 | 229 | VIABLE_0_VPS |

## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit` separately, `taker_1x`, `measured`)

| Edge | Net PnL ($) | Net Ret | Ann LogG | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Cost bps RT | Funding ($) | Round Drag ($) | Rejected | Trades | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | +0.00 | 0 | 0 | BENCHMARK_NULL |
| `E1a_tsmom` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | +0.28 | 873 | 0 | NEG_NET |
| `E1b_tsmom_longflat` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | +2.22 | 396 | 0 | NEG_NET |
| `E2_csmom` | -10.91 | -10.91% | -0.0978 | -0.63 | -0.78 | 15.06% | 2.31% | 6.9 | 25.34 | +0.26 | +4.05 | 19 | 168 | NEG_NET |
| `E3_funding_carry` | -1.27 | -1.27% | -0.0108 | +0.21 | -0.08 | 16.08% | 0.04% | 9.5 | 26.65 | +3.77 | +0.14 | 77 | 645 | NEG_NET |
| `E4_post_liq_reversal` | +9.88 | +9.88% | +0.0798 | +1.23 | +0.48 | 17.17% | 7.82% | 62.7 | 26.50 | -1.02 | +1.85 | 0 | 748 | VIABLE_0_VPS |
| `E5_mom_plus_funding` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | 0.00 | -0.00 | -1.51 | 904 | 0 | NEG_NET |

## 5. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`, `assumed` infra, `measured` net)

| Track | Edge | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `E0_no_trade` | +0.00 (+0.0%) | -28.34 (-0.3%) | -70.84 (-0.7%) | -141.68 (-1.4%) | -283.37 (-2.8%) |
| `acct_10k_top30` | `E1a_tsmom` | +381.34 (+3.8%) | +353.00 (+3.5%) | +310.49 (+3.1%) | +239.65 (+2.4%) | +97.97 (+1.0%) |
| `acct_10k_top30` | `E1b_tsmom_longflat` | +318.91 (+3.2%) | +290.57 (+2.9%) | +248.07 (+2.5%) | +177.23 (+1.8%) | +35.54 (+0.4%) |
| `acct_10k_top30` | `E2_csmom` | -631.16 (-6.3%) | -659.50 (-6.6%) | -702.00 (-7.0%) | -772.85 (-7.7%) | -914.53 (-9.1%) |
| `acct_10k_top30` | `E3_funding_carry` | -592.71 (-5.9%) | -621.05 (-6.2%) | -663.56 (-6.6%) | -734.40 (-7.3%) | -876.08 (-8.8%) |
| `acct_10k_top30` | `E4_post_liq_reversal` | -5,998.17 (-60.0%) | -6,026.51 (-60.3%) | -6,069.01 (-60.7%) | -6,139.86 (-61.4%) | -6,281.54 (-62.8%) |
| `acct_10k_top30` | `E5_mom_plus_funding` | +198.34 (+2.0%) | +170.00 (+1.7%) | +127.49 (+1.3%) | +56.65 (+0.6%) | -85.03 (-0.9%) |
| `acct_1k_top30` | `E0_no_trade` | +0.00 (+0.0%) | -28.34 (-2.8%) | -70.84 (-7.1%) | -141.68 (-14.2%) | -283.37 (-28.3%) |
| `acct_1k_top30` | `E1a_tsmom` | +13.41 (+1.3%) | -14.92 (-1.5%) | -57.43 (-5.7%) | -128.27 (-12.8%) | -269.96 (-27.0%) |
| `acct_1k_top30` | `E1b_tsmom_longflat` | +6.66 (+0.7%) | -21.68 (-2.2%) | -64.19 (-6.4%) | -135.03 (-13.5%) | -276.71 (-27.7%) |
| `acct_1k_top30` | `E2_csmom` | -67.83 (-6.8%) | -96.16 (-9.6%) | -138.67 (-13.9%) | -209.51 (-21.0%) | -351.20 (-35.1%) |
| `acct_1k_top30` | `E3_funding_carry` | -31.87 (-3.2%) | -60.20 (-6.0%) | -102.71 (-10.3%) | -173.55 (-17.4%) | -315.24 (-31.5%) |
| `acct_1k_top30` | `E4_post_liq_reversal` | -598.82 (-59.9%) | -627.16 (-62.7%) | -669.66 (-67.0%) | -740.51 (-74.1%) | -882.19 (-88.2%) |
| `acct_1k_top30` | `E5_mom_plus_funding` | +16.24 (+1.6%) | -12.10 (-1.2%) | -54.60 (-5.5%) | -125.45 (-12.5%) | -267.13 (-26.7%) |
| `acct_100_alt5` | `E0_no_trade` | +0.00 (+0.0%) | -28.34 (-28.3%) | -70.84 (-70.8%) | -141.68 (-141.7%) | -283.37 (-283.4%) |
| `acct_100_alt5` | `E1a_tsmom` | +0.00 (+0.0%) | -28.34 (-28.3%) | -70.84 (-70.8%) | -141.68 (-141.7%) | -283.37 (-283.4%) |
| `acct_100_alt5` | `E1b_tsmom_longflat` | +0.00 (+0.0%) | -28.34 (-28.3%) | -70.84 (-70.8%) | -141.68 (-141.7%) | -283.37 (-283.4%) |
| `acct_100_alt5` | `E2_csmom` | -10.91 (-10.9%) | -39.25 (-39.2%) | -81.75 (-81.8%) | -152.60 (-152.6%) | -294.28 (-294.3%) |
| `acct_100_alt5` | `E3_funding_carry` | -1.27 (-1.3%) | -29.61 (-29.6%) | -72.11 (-72.1%) | -142.95 (-143.0%) | -284.64 (-284.6%) |
| `acct_100_alt5` | `E4_post_liq_reversal` | +9.88 (+9.9%) | -18.46 (-18.5%) | -60.96 (-61.0%) | -131.81 (-131.8%) | -273.49 (-273.5%) |
| `acct_100_alt5` | `E5_mom_plus_funding` | +0.00 (+0.0%) | -28.34 (-28.3%) | -70.84 (-70.8%) | -141.68 (-141.7%) | -283.37 (-283.4%) |

## 6. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, `measured` — NOT Gating)

| Track | Edge | Net PnL ($) | Net Ret | Ann LogG | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Funding ($) | Round Drag ($) | Trades |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | +0.00 | 0 |
| `acct_10k_top30` | `E1a_tsmom` | +328.99 | +3.29% | +0.0183 | +0.73 | +0.55 | 2.98% | 0.00% | 2.3 | -102.05 | -64.06 | 3041 |
| `acct_10k_top30` | `E1b_tsmom_longflat` | +351.28 | +3.51% | +0.0195 | +1.15 | +1.02 | 2.00% | 0.00% | 0.9 | -78.09 | -34.26 | 1402 |
| `acct_10k_top30` | `E2_csmom` | +986.02 | +9.86% | +0.0531 | +0.93 | +0.55 | 12.67% | 0.20% | 13.4 | +53.27 | +430.31 | 2340 |
| `acct_10k_top30` | `E3_funding_carry` | +1,472.51 | +14.73% | +0.0775 | +1.56 | +0.88 | 11.56% | 0.00% | 20.7 | +1,403.29 | +87.82 | 7607 |
| `acct_10k_top30` | `E4_post_liq_reversal` | -8,124.35 | -81.24% | -0.9442 | -0.31 | -1.06 | 83.33% | 99.75% | 161.4 | +987.30 | -936.84 | 2870 |
| `acct_10k_top30` | `E5_mom_plus_funding` | -37.44 | -0.37% | -0.0021 | +0.06 | -0.07 | 3.82% | 0.00% | 1.1 | +95.93 | -162.24 | 1721 |
| `acct_1k_top30` | `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | +0.00 | 0 |
| `acct_1k_top30` | `E1a_tsmom` | -3.50 | -0.35% | -0.0020 | -0.79 | -0.90 | 0.53% | 0.00% | 0.1 | -0.05 | +78.60 | 63 |
| `acct_1k_top30` | `E1b_tsmom_longflat` | -0.23 | -0.02% | -0.0001 | -0.12 | -0.16 | 0.15% | 0.00% | 0.0 | -0.01 | +67.85 | 8 |
| `acct_1k_top30` | `E2_csmom` | +110.30 | +11.03% | +0.0590 | +0.97 | +0.62 | 12.28% | 0.01% | 12.2 | -2.80 | +71.44 | 2079 |
| `acct_1k_top30` | `E3_funding_carry` | +95.91 | +9.59% | +0.0517 | +1.26 | +0.61 | 12.71% | 0.00% | 19.2 | +117.02 | -0.62 | 6260 |
| `acct_1k_top30` | `E4_post_liq_reversal` | -806.10 | -80.61% | -0.9255 | -0.33 | -1.08 | 82.65% | 99.64% | 154.1 | +98.65 | -100.37 | 2782 |
| `acct_1k_top30` | `E5_mom_plus_funding` | +3.26 | +0.33% | +0.0018 | +0.81 | +0.75 | 0.23% | 0.00% | 0.1 | +0.14 | -57.25 | 46 |
| `acct_100_alt5` | `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | +0.00 | 0 |
| `acct_100_alt5` | `E1a_tsmom` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | +19.84 | 0 |
| `acct_100_alt5` | `E1b_tsmom_longflat` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | +3.72 | 0 |
| `acct_100_alt5` | `E2_csmom` | -7.00 | -7.00% | -0.0409 | -0.36 | -0.51 | 11.18% | 0.00% | 3.9 | +0.00 | +14.47 | 196 |
| `acct_100_alt5` | `E3_funding_carry` | +21.37 | +21.37% | +0.1093 | +1.78 | +1.54 | 8.60% | 0.00% | 5.7 | +2.67 | -5.44 | 733 |
| `acct_100_alt5` | `E4_post_liq_reversal` | -0.44 | -0.44% | -0.0025 | +0.65 | +0.15 | 50.09% | 54.49% | 49.2 | +3.06 | -2.41 | 892 |
| `acct_100_alt5` | `E5_mom_plus_funding` | +0.00 | +0.00% | +0.0000 | +0.00 | +0.00 | 0.00% | 0.00% | 0.0 | -0.00 | -6.80 | 0 |

## 7. Edge-Specific Diagnostics & Round 2 Hypotheses

- **`E3_funding_carry` activity:** Pre-training entries = `643` (mean entry spread `0.518` ann); Selection entries = `419` (mean entry spread `0.5458` ann). Price-leg vs Funding-leg (Selection 10k `taker_1x`): Price actual = `-721.35`, Funding income = `+1,022.79`.
- **`E4_post_liq_reversal` activity:** Pre-training entries = `1435` (stops `597`, max-hold `823`); Selection entries = `1398` (stops `483`, max-hold `908`).

### Corrupt `p_bar_5m` Rows Caught & Replaced by Physical-Range Guard (`measured`)

| Timestamp (UTC) | Symbol | Raw `p_bar_5m` | Next 1h `[low, high]` | Replaced With (`open_next_1h`) |
| --- | --- | ---: | :---: | ---: |
| `2023-09-19T15:00:00+00:00` | `ARBUSDT` | `4.421188` | `[0.8388, 0.8459]` | `0.8451` |

*(Audit note: Prior to this guard, `ARBUSDT 2023-09-19 15:00Z` had a corrupted Binance 5m CSV `qv/vol = 4.421188` vs next-1h range `[0.8388, 0.8459]`, producing a fake `-34.92%` hourly drop that tripped `E3`'s 25% daily breaker and gave `E2` `-21.89% / +28.21%` whipsaw and `-$1,575` phantom rounding drag. Flagged to Data Engineer to patch `build_unsealed_dataset.py` upstream.)*

### Honest Verdict Per Edge (Zero Post-Hoc Tuning)

- **`E0_no_trade` — `BENCHMARK_NULL`:** Pretrain `SR=+0.00` (`+0.00%`) → Selection `SR=+0.00`, `LogG=+0.0000`, `GrossSR=+0.00`, `Cost=$0.00`, `Funding=-0.00`, `taker_2x LogG=+0.0000`, `$100 alt5=+0.00` (`+0.00%`, rejected orders `0`).
- **`E1a_tsmom` — `PASS`:** Pretrain `SR=+0.55` (`+3.29%`) → Selection `SR=+0.80`, `LogG=+0.0317`, `GrossSR=+1.12`, `Cost=$156.05`, `Funding=-15.61`, `taker_2x LogG=+0.0183`, `$100 alt5=+0.00` (`+0.00%`, rejected orders `873`).
- **`E1b_tsmom_longflat` — `PASS`:** Pretrain `SR=+1.02` (`+3.51%`) → Selection `SR=+0.92`, `LogG=+0.0266`, `GrossSR=+1.13`, `Cost=$73.95`, `Funding=-2.18`, `taker_2x LogG=+0.0194`, `$100 alt5=+0.00` (`+0.00%`, rejected orders `396`).
- **`E2_csmom` — `KILLED`:** Pretrain `SR=+0.55` (`+9.86%`) → Selection `SR=-0.44`, `LogG=-0.0552`, `GrossSR=+0.03`, `Cost=$628.65`, `Funding=+315.98`, `taker_2x LogG=-0.1078`, `$100 alt5=-10.91` (`-10.91%`, rejected orders `19`).
- **`E3_funding_carry` — `KILLED`:** Pretrain `SR=+0.88` (`+14.73%`) → Selection `SR=-0.46`, `LogG=-0.0517`, `GrossSR=+0.32`, `Cost=$894.15`, `Funding=+1,022.79`, `taker_2x LogG=-0.1303`, `$100 alt5=-1.27` (`-1.27%`, rejected orders `77`).
- **`E4_post_liq_reversal` — `KILLED`:** Pretrain `SR=-1.06` (`-81.24%`) → Selection `SR=-1.53`, `LogG=-0.7757`, `GrossSR=-0.13`, `Cost=$5315.12`, `Funding=-185.71`, `taker_2x LogG=-1.3946`, `$100 alt5=+9.88` (`+9.88%`, rejected orders `0`).
- **`E5_mom_plus_funding` — `PASS`:** Pretrain `SR=-0.07` (`-0.37%`) → Selection `SR=+0.51`, `LogG=+0.0166`, `GrossSR=+0.71`, `Cost=$78.46`, `Funding=+77.60`, `taker_2x LogG=+0.0099`, `$100 alt5=+0.00` (`+0.00%`, rejected orders `904`).

### Pre-Registered Next Hypotheses for Round 2 (Separate `phase2_round2_prereg.md` + SHA-256 Lock Required)

1. **`E6_skew_asym_tsmom`** (reserved in prereg Sec 4.7): asymmetric downside-semivolatility (`sigma^-`) & short-horizon BTC trend-shock stress-gated trend (`arXiv:2611.04533`, `arXiv:2605.09123`).
2. **`E7_basis_mean_rev_filter`** (reserved in prereg Sec 4.7): multi-day `premiumIndex` dislocation mean reversion aligned with funding carry (`arXiv:2212.06888`, `arXiv:2310.11771`).
3. Follow-up diagnostic ideas (ONLY if justified by arXiv Round 2 review & strictly newly pre-registered): lower-turnover / longer-horizon (`720h+`) trend confirmation, funding-drag-aware positioning (avoid paying crowded positive funding on long trend legs), and tighter `3.5σ` wick/premium dislocation filter if testing reversal further.
