# Phase 2 Post-Fix Verification Report (`RT-P2-01` + `RT-P2-02` + `RT-P2-03`)

- **Generated (UTC):** `2026-12-25T10:39:54.761572+00:00` (`measured`)
- **Script:** [run_phase2_postfix_check.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_postfix_check.py)
- **Raw JSON:** [phase2_postfix_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_results.json)
- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `1702857600000`
- **Corrupt `p_bar_5m` Replaced:** `0` (`0` remaining corrupt bars)
- **`RT-P2-02` Perturbation Check (rebuilt panel, `E6`, freeze ALL at `2023-04-30 01:00Z`):** `max_diff[<=00:00Z] = 0.000e+00`, `diff[00:00Z] = 0.000e+00`, `diff[01:00Z] = 0.001249`, `forced_delta = 21` — **`PASS`**
- **Audit Trail Preserved:** `research/trials.parquet` and `phase2_round1/2/3_results.json` were **NOT** modified (zero new `trials.parquet` rows added; these are bug-fix verifications of already-registered variants).

---

## 1. Selection OOS — `acct_10k_top30`, Post-Fix vs Pre-Fix (`taker_1x` / `taker_2x` / `taker_3x`, `measured`)

| Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | P(DD≥30%) | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | `taker_2x` Net / NSR | `taker_3x` Net / NSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.0000 | 0.00% | 0.00% | 0.0 | +0.00 | +0.0000 | +0.00 / +0.00 | +0.00 / +0.00 |
| `E1a_tsmom` | +382.29 | +3.82% | +0.0318 | +0.8009 | 3.14% | 0.00% | 5.4 | +0.95 | +0.0022 | +220.19 / +0.47 | +62.82 / +0.15 |
| `E1b_tsmom_longflat` | +319.96 | +3.20% | +0.0267 | +0.9239 | 3.67% | 0.00% | 2.6 | +1.05 | +0.0028 | +231.01 / +0.68 | +163.38 / +0.48 |
| `E5_mom_plus_funding` | +198.72 | +1.99% | +0.0167 | +0.5144 | 2.76% | 0.00% | 2.7 | +0.38 | +0.0008 | +117.81 / +0.31 | +40.59 / +0.12 |
| `E6_tsmom_volnorm_12` | +1,971.38 | +19.71% | +0.1524 | +1.1591 | 10.04% | 0.08% | 39.1 | +1.93 | +0.0005 | +682.11 / +0.47 | -480.53 / -0.22 |
| `E9_e6_weekly_rebal` | +537.06 | +5.37% | +0.0443 | +0.3912 | 8.98% | 0.25% | 9.9 | -1.50 | -0.0011 | +242.96 / +0.22 | -52.21 / +0.04 |
| `E9b_e6_slow_horizons` | +1,320.40 | +13.20% | +0.1050 | +0.8254 | 14.99% | 0.26% | 28.0 | -5.79 | -0.0033 | +417.56 / +0.32 | -433.99 / -0.20 |

## 2. Pre-Training (`2021-01 → 2022-10`, incl. `2022-03` Fix!) — `acct_10k_top30`, `taker_1x` (`measured`)

| Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | P(DD≥30%) | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | `taker_2x` Net / NSR | `taker_3x` Net / NSR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.0000 | 0.00% | 0.00% | 0.0 | +0.00 | +0.0000 | +0.00 / +0.00 | +0.00 / +0.00 |
| `E1a_tsmom` | +319.79 | +3.20% | +0.0178 | +0.5442 | 2.97% | 0.00% | 2.2 | -9.20 | -0.0059 | +203.15 / +0.35 | +102.45 / +0.19 |
| `E1b_tsmom_longflat` | +311.55 | +3.12% | +0.0173 | +0.9137 | 2.38% | 0.00% | 0.9 | -39.73 | -0.1015 | +263.72 / +0.78 | +225.18 / +0.67 |
| `E5_mom_plus_funding` | -26.26 | -0.26% | -0.0015 | -0.0423 | 3.82% | 0.00% | 1.1 | +11.18 | +0.0239 | -85.48 / -0.17 | -144.77 / -0.30 |
| `E6_tsmom_volnorm_12` | +2,699.99 | +27.00% | +0.1348 | +1.1353 | 10.77% | 0.05% | 20.3 | -46.09 | -0.0153 | +1,404.66 / +0.65 | +284.08 / +0.19 |
| `E9_e6_weekly_rebal` | +4,342.97 | +43.43% | +0.2035 | +1.6547 | 9.22% | 0.00% | 5.3 | +35.78 | +0.0092 | +4,018.18 / +1.55 | +3,630.67 / +1.43 |
| `E9b_e6_slow_horizons` | +3,105.24 | +31.05% | +0.1526 | +1.2932 | 12.69% | 0.01% | 13.7 | +0.65 | -0.0055 | +2,204.61 / +0.97 | +1,342.77 / +0.63 |

## 3. `acct_1k_top30` (`1,000 USDT`, `taker_1x`, Post-Fix vs Pre-Fix, `measured`)

| Slice | Variant | Post Net ($) | Post Ret | Ann LogG | Net SR | Max DD | Turn/yr | Δ Net vs Pre-Fix ($) | Δ NSR vs Pre-Fix | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrain` | `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.0000 | 0.00% | 0.0 | +0.00 | +0.0000 | 0 |
| `pretrain` | `E1a_tsmom` | -2.27 | -0.23% | -0.0013 | -0.8833 | 0.34% | 0.1 | +1.22 | +0.0163 | 4649 |
| `pretrain` | `E1b_tsmom_longflat` | -0.00 | -0.00% | -0.0000 | -0.0020 | 0.05% | 0.0 | +0.23 | +0.1539 | 2128 |
| `pretrain` | `E5_mom_plus_funding` | +0.17 | +0.02% | +0.0001 | +0.0643 | 0.11% | 0.0 | -3.09 | -0.6813 | 5717 |
| `pretrain` | `E6_tsmom_volnorm_12` | +181.28 | +18.13% | +0.0940 | +1.2787 | 8.51% | 15.5 | +6.58 | +0.0428 | 11102 |
| `pretrain` | `E9_e6_weekly_rebal` | +291.33 | +29.13% | +0.1442 | +1.8715 | 6.02% | 3.8 | +9.24 | +0.0520 | 1587 |
| `pretrain` | `E9b_e6_slow_horizons` | +181.01 | +18.10% | +0.0939 | +1.2869 | 9.80% | 10.9 | +12.10 | +0.0636 | 10593 |
| `selection` | `E0_no_trade` | +0.00 | +0.00% | +0.0000 | +0.0000 | 0.00% | 0.0 | +0.00 | +0.0000 | 0 |
| `selection` | `E1a_tsmom` | +13.41 | +1.34% | +0.0113 | +1.0107 | 0.65% | 1.0 | +0.00 | -0.0007 | 5293 |
| `selection` | `E1b_tsmom_longflat` | +6.66 | +0.67% | +0.0056 | +0.7551 | 0.76% | 0.5 | +0.00 | -0.0007 | 2465 |
| `selection` | `E5_mom_plus_funding` | +16.25 | +1.62% | +0.0136 | +1.3474 | 0.60% | 0.5 | +0.01 | +0.0006 | 5826 |
| `selection` | `E6_tsmom_volnorm_12` | +203.07 | +20.31% | +0.1566 | +1.4228 | 8.37% | 36.0 | -1.10 | -0.0065 | 4636 |
| `selection` | `E9_e6_weekly_rebal` | +31.08 | +3.11% | +0.0259 | +0.3026 | 6.38% | 8.4 | -0.20 | -0.0017 | 761 |
| `selection` | `E9b_e6_slow_horizons` | +136.46 | +13.65% | +0.1083 | +1.0111 | 10.22% | 25.9 | -1.03 | -0.0073 | 4239 |

## 4. `$100` Track Comparison — `alt5_pit` vs `alt5_pit_nosurv` (`RT-P2-03`, `taker_1x` / `taker_2x` / `taker_3x`, `measured`)

| Slice | Variant | `alt5_pit` Net ($) / NSR | `alt5_pit_nosurv` Net ($) / NSR | Δ (`nosurv - pit`) ($) / NSR | `nosurv` `taker_2x` ($) | `nosurv` `taker_3x` ($) | `nosurv` DD | `nosurv` Rej |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pretrain` | `E0_no_trade` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 0 |
| `pretrain` | `E1a_tsmom` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 641 |
| `pretrain` | `E1b_tsmom_longflat` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 293 |
| `pretrain` | `E5_mom_plus_funding` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 854 |
| `pretrain` | `E6_tsmom_volnorm_12` | +8.90 / +0.85 | +9.04 / +0.87 | +0.14 / +0.02 | +5.24 | +0.80 | 5.71% | 2682 |
| `pretrain` | `E9_e6_weekly_rebal` | +15.11 / +1.29 | +15.70 / +1.34 | +0.59 / +0.05 | +14.68 | +13.48 | 4.71% | 379 |
| `pretrain` | `E9b_e6_slow_horizons` | +0.86 / +0.12 | -2.12 / -0.23 | -2.98 / -0.35 | -7.47 | -9.47 | 9.21% | 2615 |
| `selection` | `E0_no_trade` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 0 |
| `selection` | `E1a_tsmom` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 874 |
| `selection` | `E1b_tsmom_longflat` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 399 |
| `selection` | `E5_mom_plus_funding` | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 | +0.00 | +0.00 | 0.00% | 921 |
| `selection` | `E6_tsmom_volnorm_12` | +13.06 / +1.15 | +9.41 / +1.00 | -3.65 / -0.15 | +3.42 | -2.70 | 6.74% | 1448 |
| `selection` | `E9_e6_weekly_rebal` | -8.34 / -0.79 | -13.43 / -1.46 | -5.09 / -0.67 | -14.33 | -15.26 | 15.80% | 232 |
| `selection` | `E9b_e6_slow_horizons` | +3.19 / +0.33 | -5.53 / -0.57 | -8.72 / -0.89 | -7.65 | -10.41 | 14.05% | 1409 |

### `2022-03` Monthly Universe Restoration Check (`RT-P2-01`)

- `2022-03` `top30_pit` count: `30`; top-10: `BTCUSDT, ETHUSDT, GALAUSDT, LUNAUSDT, SOLUSDT, 1000SHIBUSDT, XRPUSDT, AVAXUSDT, SANDUSDT, MANAUSDT`.
- `2022-03` `alt5_pit`: `GALAUSDT, LUNAUSDT, SOLUSDT, 1000SHIBUSDT, XRPUSDT`; `alt5_pit_nosurv`: `GALAUSDT, LUNAUSDT, SOLUSDT, 1000SHIBUSDT, XRPUSDT`.
