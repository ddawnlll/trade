# Phase 4 Report — Portfolio Construction, Feasibility Tracks, 5 Stress Tests & Pre-Phase-5 DSR Gate

- **Generated (UTC):** `2026-12-25T11:39:48.852963+00:00` (`measured`, elapsed `1184.3s`)
- **Prereg SHA-256 Verified:** `ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712` (`PASS`, matches `phase4_preregistration.sha256`)
- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = 1702854000000` (`2023-12-17T23:00:00+00:00`) **<** `1702857600000`
- **Inherited Fixes Verified:** `RT-P2-01` `2022-03` `top30_pit` = `30` coins, `alt5_pit_nosurv` = `5` coins; `corrupt_pbar_replaced_count = 0` (`measured`)
- **Seeds (`assumed` locked):** `SEED_P4_STRESS = 20260401`, `SEED_P4_MC_DD = 20260402`
- **Pre-Phase-5 Lead Candidate:** **`P2_e6_volcal_pretrain`** — Honesty Status: **`LOW_DSR_UNVALIDATED`**

> [!CAUTION]
> **`LOW_DSR_UNVALIDATED` — MANDATORY HONESTY WARNING:** Lead candidate `P2_e6_volcal_pretrain` achieves **`DSR(K_nominal=216) = 6.54%`** (`DSR(K=223) = 6.41%`, `PSR(K=1) = 90.06%`) on Selection (`1.181 yr`, `61.6` independent `168h` blocks). This is **BELOW `50%`** confidence of a true positive Sharpe after accounting for `K_nominal = 216` cumulative tests. **Do NOT unlock Final without explicit informed owner acknowledgment.**

---

## 1. Locked `P0–P5` Selection Results — `acct_10k_top30`, `taker_1x` (`measured`)

| Candidate | `σ_tgt` | Net ($) | Net Ret | Ann LogG | Net SR (`95% CI`) | Gross SR | Max DD | `P(DD≥30%)` | Turn/yr | Cost bps RT | `G_avg` / `G_max_t` / `G_max_h` | `DSR(216)` | `DSR(223)` | `PSR(1)` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |
| `P0_no_trade` | 0.00 | +0.00 | +0.00% | +0.0000 | +0.0000 | +0.0000 | 0.00% | 0.00% | 0.0 | 0.00 | 0.00 / 0.00 / 0.00 | 0.00% | 0.00% | 0.00% | `NULL_BASELINE` |
| `P1_e6_base` | 0.12 | +1,971.55 | +19.72% | +0.1524 | +1.1590 (`[-0.55, +2.85]`) | +1.8646 | 10.04% | 0.05% | 39.1 | 25.13 | 0.34 / 1.00 / 1.03 | 6.36% | 6.23% | 89.79% | `LOW_DSR_UNVALIDATED` |
| `P2_e6_volcal_pretrain` | 0.20 | +3,298.25 | +32.98% | +0.2414 | +1.1726 (`[-0.51, +2.87]`) | +1.7832 | 15.43% | 3.15% | 54.9 | 25.28 | 0.53 / 1.00 / 1.09 | 6.54% | 6.41% | 90.06% | `LOW_DSR_UNVALIDATED` |
| `P3_e6_e9b_blend` | 0.12 | +1,654.60 | +16.55% | +0.1297 | +0.9917 (`[-0.85, +2.84]`) | +1.6775 | 13.62% | 0.17% | 38.1 | 25.27 | 0.37 / 1.00 / 1.06 | 4.39% | 4.30% | 86.11% | `LOW_DSR_UNVALIDATED` |
| `P4_e6_e1b_blend` | 0.12 | +639.67 | +6.40% | +0.0525 | +0.4372 (`[-1.61, +2.30]`) | +1.5279 | 18.83% | 2.00% | 62.3 | 25.10 | 0.45 / 1.00 / 1.04 | 1.07% | 1.05% | 68.28% | `LOW_DSR_UNVALIDATED` |
| `P5_e6_e9_blend` | 0.12 | +1,052.43 | +10.52% | +0.0847 | +0.6852 (`[-1.03, +2.53]`) | +1.3298 | 13.81% | 0.31% | 35.1 | 25.22 | 0.41 / 1.00 / 1.03 | 2.08% | 2.03% | 77.27% | `LOW_DSR_UNVALIDATED` |

### Paired `168h` Circular Block-Bootstrap Diffs vs `P1_e6_base` (`acct_10k_top30`, `taker_1x`, `measured`)

| Comparison | `ΔLogG` | `95% CI (ΔLogG)` | `P(ΔLogG > 0)` | `ΔNSR` | `95% CI (ΔNSR)` | `P(ΔNSR > 0)` |
| --- | ---: | :---: | ---: | ---: | :---: | ---: |
| `P2_e6_volcal_pretrain - P1` | +0.0890 | `[-0.0652, +0.2554]` | 85.6% | +0.0136 | `[-0.1763, +0.2004]` | 56.3% |
| `P3_e6_e9b_blend - P1` | -0.0227 | `[-0.0869, +0.0380]` | 23.8% | -0.1672 | `[-0.6328, +0.2628]` | 23.0% |
| `P4_e6_e1b_blend - P1` | -0.0999 | `[-0.2882, +0.0915]` | 16.2% | -0.7218 | `[-2.0315, +0.5829]` | 15.3% |
| `P5_e6_e9_blend - P1` | -0.0677 | `[-0.1650, +0.0276]` | 7.1% | -0.4738 | `[-1.1709, +0.2217]` | 7.9% |

### Portfolio Sleeve Diagnostics, `P5` Weekday Check & `RT-P2-05` Passive Trim (`measured`, informational)

- **`P3_e6_e9b_blend`:** mean daily weight corr = `+0.901`, realized sleeve return corr = `+0.895`.
- **`P4_e6_e1b_blend`:** mean daily weight corr = `+0.733`, realized sleeve return corr = `+0.270`, `E1b==0` days = `6.0%`.
- **`P5_e6_e9_blend`:** mean daily weight corr = `+0.659`, realized sleeve return corr = `+0.633`.
- **`P1` `1.02×` Passive-Drift Trim Check (`RT-P2-05`):** Net `+1,971.75` vs base `+1,971.55`, `NSR +1.1591`, trims fired = `2`, `max_gross_hourly = 1.0179`.
- **`P5` Weekday Sensitivity Sweep (Mon–Sun, non-gating):** min = `Mon` (`+1,052.43`, `NSR +0.685`), max = `Fri` (`+2,755.56`, `NSR +1.540`), spread = **`2.62×`** (`ΔNSR = 0.855`) vs standalone `E9`'s `32.9×` (`ΔNSR = 0.74`). Mon remains locked!

---

## 2. `P2_e6_volcal_pretrain` — Strictly Pre-Training Calibration (`2021-01-01 → 2022-10-09 22:00Z`, `measured`)

- **Selected & Frozen `σ_target*`:** **`0.20`** (`fallback_flag = False`)

| `σ_target` | Pre Net ($) | Pre Ann LogG | Pre Net SR | Real Vol | Max DD | `P(DD≥30%, 12m)` | `G_max_trade` | `G_max_hourly` | Turn/yr | Feasible? |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.08 | +1,663.03 | +0.0868 | +1.1107 | 8.11% | 7.35% | 0.00% | 0.4995 | 0.4995 | 13.5 | YES |
| 0.10 | +2,249.32 | +0.1145 | +1.1570 | 10.36% | 8.99% | 0.00% | 0.6257 | 0.6257 | 16.9 | YES |
| 0.12 | +2,701.31 | +0.1349 | +1.1356 | 12.58% | 10.77% | 0.03% | 0.7512 | 0.7512 | 20.3 | YES |
| 0.14 | +3,258.79 | +0.1591 | +1.1522 | 14.76% | 12.40% | 0.19% | 0.8733 | 0.8733 | 23.6 | YES |
| 0.16 | +3,809.84 | +0.1821 | +1.1593 | 16.95% | 14.15% | 0.86% | 0.9985 | 0.9985 | 26.9 | YES |
| 0.18 | +4,346.10 | +0.2036 | +1.1599 | 19.13% | 15.61% | 1.76% | 1.0000 | 1.0031 | 30.1 | YES |
| 0.20 **`*`** | +4,820.42 | +0.2220 | +1.1474 | 21.33% | 17.10% | 3.47% | 1.0000 | 1.0277 | 33.1 | YES |

---

## 3. All Account Tracks & Cost Regimes — Selection (`measured`)

| Track | Capital | Universe | Candidate | `taker_1x` Net ($) / LogG / NSR / DD / Rej | `taker_2x` Net ($) / NSR | `maker_70` (info) Net ($) / NSR |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P0_no_trade` | +0.00 / +0.0000 / +0.00 / 0.00% / 0 | +0.00 / +0.00 | +0.00 / +0.00 |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P1_e6_base` | +1,971.55 / +0.1524 / +1.16 / 10.04% / 367 | +683.84 / +0.47 | +2,808.06 / +1.57 |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P2_e6_volcal_pretrain` | +3,298.25 / +0.2414 / +1.17 / 15.43% / 199 | +1,290.33 / +0.56 | +4,605.76 / +1.52 |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P3_e6_e9b_blend` | +1,654.60 / +0.1297 / +0.99 / 13.62% / 319 | +394.04 / +0.30 | +2,444.38 / +1.39 |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P4_e6_e1b_blend` | +639.67 / +0.0525 / +0.44 / 18.83% / 388 | -1,169.28 / -0.65 | +1,827.44 / +1.06 |
| `acct_10k_top30` | $10,000 | `top30_pit` | `P5_e6_e9_blend` | +1,052.43 / +0.0847 / +0.69 / 13.81% / 321 | -42.11 / +0.04 | +1,755.32 / +1.07 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P0_no_trade` | +0.00 / +0.0000 / +0.00 / 0.00% / 0 | +0.00 / +0.00 | +0.00 / +0.00 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P1_e6_base` | +204.41 / +0.1575 / +1.43 / 8.37% / 4635 | +81.81 / +0.64 | +290.23 / +1.93 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P2_e6_volcal_pretrain` | +314.26 / +0.2314 / +1.22 / 13.78% / 2530 | +119.91 / +0.57 | +440.63 / +1.59 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P3_e6_e9b_blend` | +158.89 / +0.1249 / +1.14 / 11.01% / 4493 | +38.51 / +0.34 | +239.58 / +1.62 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P4_e6_e1b_blend` | +78.55 / +0.0640 / +0.58 / 15.08% / 4278 | -91.03 / -0.60 | +194.42 / +1.27 |
| `acct_1k_top30` | $1,000 | `top30_pit` | `P5_e6_e9_blend` | +100.36 / +0.0810 / +0.77 / 9.62% / 4217 | -10.57 / -0.02 | +173.67 / +1.25 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P0_no_trade` | +0.00 / +0.0000 / +0.00 / 0.00% / 0 | +0.00 / +0.00 | +0.00 / +0.00 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P1_e6_base` | +9.41 / +0.0762 / +1.00 / 6.74% / 1448 | +3.42 / +0.40 | +12.04 / +1.25 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P2_e6_volcal_pretrain` | +14.68 / +0.1160 / +0.77 / 18.00% / 887 | +6.21 / +0.39 | +21.50 / +1.05 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P3_e6_e9b_blend` | -1.76 / -0.0151 / -0.15 / 12.54% / 1481 | -6.14 / -0.63 | +2.25 / +0.27 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P4_e6_e1b_blend` | +2.93 / +0.0245 / +0.33 / 10.69% / 1442 | -3.68 / -0.34 | +6.50 / +0.67 |
| `acct_100_alt5_nosurv` | $100 | `alt5_pit_nosurv` | `P5_e6_e9_blend` | -9.61 / -0.0856 / -0.93 / 16.01% / 1454 | -12.60 / -1.25 | -7.65 / -0.72 |

### Legacy Continuity Track `acct_100_alt5` (Informational Only — Excluded from `K_nominal`, `measured`)

| Candidate | `alt5_pit` `taker_1x` Net ($) / NSR / DD | `alt5_pit_nosurv` `taker_1x` Net ($) / NSR / DD | `Δ (nosurv - pit)` ($) |
| --- | ---: | ---: | ---: |
| `P0_no_trade` | +0.00 / +0.00 / 0.00% | +0.00 / +0.00 / 0.00% | +0.00 |
| `P1_e6_base` | +13.06 / +1.15 / 7.18% | +9.41 / +1.00 / 6.74% | -3.65 |
| `P2_e6_volcal_pretrain` | +22.49 / +0.96 / 17.39% | +14.68 / +0.77 / 18.00% | -7.81 |
| `P3_e6_e9b_blend` | +5.66 / +0.54 / 11.17% | -1.76 / -0.15 / 12.54% | -7.43 |
| `P4_e6_e1b_blend` | +3.93 / +0.39 / 11.76% | +2.93 / +0.33 / 10.69% | -1.00 |
| `P5_e6_e9_blend` | -1.59 / -0.10 / 14.00% | -9.61 / -0.93 / 16.01% | -8.02 |

### Fixed Infra Cost Impact (`$0/$2/$5/$10/$20/mo`, `assumed`) — Selection `taker_1x` Net PnL (`measured`)

| Track | Candidate | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `acct_10k_top30` | `P1_e6_base` | +1,971.55 (+19.72%) | +1,943.21 (+19.43%) | +1,900.71 (+19.01%) | +1,829.87 (+18.30%) | +1,688.18 (+16.88%) |
| `acct_10k_top30` | `P2_e6_volcal_pretrain` | +3,298.25 (+32.98%) | +3,269.91 (+32.70%) | +3,227.40 (+32.27%) | +3,156.56 (+31.57%) | +3,014.88 (+30.15%) |
| `acct_1k_top30` | `P1_e6_base` | +204.41 (+20.44%) | +176.08 (+17.61%) | +133.57 (+13.36%) | +62.73 (+6.27%) | -78.96 (-7.90%) |
| `acct_1k_top30` | `P2_e6_volcal_pretrain` | +314.26 (+31.43%) | +285.92 (+28.59%) | +243.41 (+24.34%) | +172.57 (+17.26%) | +30.89 (+3.09%) |
| `acct_100_alt5_nosurv` | `P1_e6_base` | +9.41 (+9.41%) | -18.93 (-18.93%) | -61.43 (-61.43%) | -132.27 (-132.27%) | -273.96 (-273.96%) |
| `acct_100_alt5_nosurv` | `P2_e6_volcal_pretrain` | +14.68 (+14.68%) | -13.66 (-13.66%) | -56.16 (-56.16%) | -127.00 (-127.00%) | -268.69 (-268.69%) |

---

## 4. Track 5 — Smallest Viable Account Matrix (`≤ 1.0×` Gross, `measured` on Live `exchangeInfo`)

| Candidate | Univ | `E_order_fit(80%)` | `E_order_fit(100%)` | `E_rebal(med)` | `E_rebal(max)` | `Combined $0/mo` | `Combined $2/mo` | `Combined $5/mo` | `Combined $10/mo` | `Combined $20/mo` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P1_e6_base` | `top30_pit` | $468 | $4,695 | $958 | $101,736 | $958 | $958 | $1,200 | $2,400 | $4,800 |
| `P1_e6_base` | `alt5_pit_nosurv` | $377 | $1,377 | $95 | $11,698 | $377 | $480 | $1,200 | $2,400 | $4,800 |
| `P2_e6_volcal_pretrain` | `top30_pit` | $305 | $3,054 | $525 | $55,790 | $525 | $525 | $1,200 | $2,400 | $4,800 |
| `P2_e6_volcal_pretrain` | `alt5_pit_nosurv` | $156 | $569 | $84 | $10,275 | $156 | $480 | $1,200 | $2,400 | $4,800 |
| `P3_e6_e9b_blend` | `top30_pit` | $437 | $4,381 | $944 | $100,269 | $944 | $944 | $1,200 | $2,400 | $4,800 |
| `P3_e6_e9b_blend` | `alt5_pit_nosurv` | $385 | $1,404 | $93 | $11,368 | $385 | $480 | $1,200 | $2,400 | $4,800 |
| `P4_e6_e1b_blend` | `top30_pit` | $358 | $3,587 | $702 | $74,521 | $702 | $702 | $1,200 | $2,400 | $4,800 |
| `P4_e6_e1b_blend` | `alt5_pit_nosurv` | $333 | $1,216 | $80 | $9,757 | $333 | $480 | $1,200 | $2,400 | $4,800 |
| `P5_e6_e9_blend` | `top30_pit` | $391 | $3,925 | $945 | $100,330 | $945 | $945 | $1,200 | $2,400 | $4,800 |
| `P5_e6_e9_blend` | `alt5_pit_nosurv` | $347 | $1,266 | $86 | $10,593 | $347 | $480 | $1,200 | $2,400 | $4,800 |

### Simulated Equity Sweep (`P1_e6_base`, `top30_pit`, `taker_1x`, Selection, `measured`)

| Equity ($) | Net ($) | Net Ret | Net SR | Trades | Rejected | `% Rejected` | Round Drag ($) | Avg Gross |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| $100 | +4.86 | +4.86% | +1.39 | 252 | 11830 | 97.9% | +19.51 | 0.02 |
| $250 | +18.29 | +7.32% | +1.11 | 1783 | 10745 | 85.8% | +35.77 | 0.10 |
| $500 | +82.01 | +16.40% | +1.60 | 4441 | 8074 | 64.5% | +29.89 | 0.20 |
| $1,000 | +204.41 | +20.44% | +1.43 | 6990 | 4635 | 39.9% | +2.84 | 0.27 |
| $2,500 | +507.02 | +20.28% | +1.24 | 8849 | 1764 | 16.6% | -25.93 | 0.32 |
| $5,000 | +984.90 | +19.70% | +1.17 | 9402 | 759 | 7.5% | -44.31 | 0.34 |
| $10,000 | +1,971.55 | +19.72% | +1.16 | 9571 | 367 | 3.7% | -95.84 | 0.34 |
| $25,000 | +4,948.27 | +19.79% | +1.16 | 9612 | 143 | 1.5% | -273.56 | 0.34 |

---

## 5. ALL `5` Mandatory Selection Stress Tests (`acct_10k_top30`, `measured`)

- **External `25%` Daily-Loss Breaker Unit Test (`0.95×` long, `-30%` 1h shock → `-28.5%`):** **`PASS`** (`fired=True`, `exposure_after=0.0`, `frozen_rest_of_day=True`, `next_day_reset=True`).
- **Peak `σ_EW(24)` bar (`t_vol`):** `2022-11-10T13:00:00+00:00` (`σ_EW(24) = 3.24%`/h).
- **Tail-shock threshold (`|z_mkt| > 2.0`):** `4.81%` of Selection bars (`498` / `10343`).

### Stress 1 & 2 — Cost Multipliers (`2×`, `3×`, Break-Even `m*`) & Delayed Fills (`+1h`)

| Candidate | `1×` Net / LogG / NSR | `2×` Net / LogG / NSR | `3×` Net / LogG / NSR | Break-Even `m*` | `+1h` Delay Net / LogG / NSR | `ΔLogG (+1h)` | `ΔNSR (+1h)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P1_e6_base` | +1,971.55 / +0.1524 / +1.16 | +683.84 / +0.0560 / +0.47 | -481.06 / -0.0418 / -0.22 | **`2.554×`** | +2,169.65 / +0.1663 / +1.26 | +0.0139 | +0.0975 |
| `P2_e6_volcal_pretrain` | +3,298.25 / +0.2414 / +1.17 | +1,290.33 / +0.1028 / +0.56 | -429.43 / -0.0372 / -0.05 | **`2.743×`** | +3,574.99 / +0.2589 / +1.25 | +0.0174 | +0.0749 |
| `P3_e6_e9b_blend` | +1,654.60 / +0.1297 / +0.99 | +394.04 / +0.0327 / +0.30 | -731.28 / -0.0643 / -0.38 | **`2.335×`** | +1,654.79 / +0.1297 / +0.99 | +0.0000 | -0.0000 |
| `P4_e6_e1b_blend` | +639.67 / +0.0525 / +0.44 | -1,169.28 / -0.1053 / -0.65 | -2,673.39 / -0.2635 / -1.73 | **`1.320×`** | +844.11 / +0.0686 / +0.55 | +0.0161 | +0.1122 |
| `P5_e6_e9_blend` | +1,052.43 / +0.0847 / +0.69 | -42.11 / -0.0036 / +0.04 | -1,037.13 / -0.0927 / -0.60 | **`1.957×`** | +1,168.80 / +0.0936 / +0.75 | +0.0089 | +0.0615 |

### Stress 3 — Flash Crash (`-30%` 1h Shock at Peak Long Exposure Bar `t*`)

| Candidate | Shock Bar `t*` (UTC) | `G_long(t*)` | `G_net(t*)` | 1h Shock PnL ($ / %) | Post-Shock DD | Breaker Fired? | Final Net ($) | Recovery (d) |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `P1_e6_base` | `2023-10-17T03:00Z` | 0.577 | +0.182 | -590.34 / -5.52% | 12.12% | NO | +1,258.10 | 7.0 |
| `P2_e6_volcal_pretrain` | `2023-05-30T12:00Z` | 0.697 | +0.389 | -1,302.33 / -11.63% | 24.84% | NO | +1,709.99 | 159.5 |
| `P3_e6_e9b_blend` | `2023-03-14T16:00Z` | 0.576 | +0.103 | -341.49 / -3.17% | 16.04% | NO | +1,335.97 | 87.5 |
| `P4_e6_e1b_blend` | `2023-08-09T13:00Z` | 0.607 | +0.186 | -556.11 / -5.61% | 23.38% | NO | +42.84 | 92.0 |
| `P5_e6_e9_blend` | `2023-06-30T13:00Z` | 0.598 | +0.176 | -574.60 / -5.54% | 18.45% | NO | +451.19 | 135.3 |

### Stress 4 — Correlation → `1.0` (`Σ_t^{(ρ=1)}` + `10,000`-Path Synchronized Tail-Shock MC)

| Candidate | `ρ=1` Cov Net ($) / LogG / NSR / Vol / DD | Base `P(DD≥30%)` | **`ρ=1` Tail `P(DD≥30%)`** | Tail Med / `95p` DD | Tail Breaker Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P1_e6_base` | +1,260.49 / +0.1005 / +0.92 / 11.7% / 9.73% | 0.05% | **2.04%** | 14.8% / 26.8% | 0.00% |
| `P2_e6_volcal_pretrain` | +2,432.08 / +0.1844 / +1.12 / 17.9% / 13.15% | 3.15% | **23.65%** | 23.1% / 40.1% | 0.00% |
| `P3_e6_e9b_blend` | +795.39 / +0.0648 / +0.59 / 12.2% / 15.18% | 0.17% | **4.51%** | 16.2% / 29.6% | 0.00% |
| `P4_e6_e1b_blend` | -1,111.93 / -0.0998 / -0.35 / 21.7% / 30.71% | 2.00% | **26.73%** | 24.3% / 39.4% | 0.00% |
| `P5_e6_e9_blend` | +685.65 / +0.0562 / +0.52 / 12.4% / 12.74% | 0.31% | **9.68%** | 18.9% / 33.1% | 0.00% |

### Stress 5 — Exchange Downtime (`6h` & `24h` Unhedged Freeze)

| Candidate | `t_vol` `6h` PnL ($ / %) | `t_vol` `6h` End Net | `t_vol` `24h` PnL ($ / %) | `t_vol` `24h` End Net | Worst Rolling `24h` Start (UTC) | Worst `24h` Loss ($ / %) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `P1_e6_base` | -94.56 / -0.93% | +1,971.55 | -112.76 / -1.11% | +1,984.46 | `2022-11-07T21:00Z` | -420.70 / -4.02% |
| `P2_e6_volcal_pretrain` | -160.97 / -1.57% | +3,298.25 | -190.12 / -1.85% | +3,318.37 | `2022-11-07T21:00Z` | -715.63 / -6.66% |
| `P3_e6_e9b_blend` | -91.83 / -0.90% | +1,654.60 | -108.45 / -1.06% | +1,662.79 | `2022-11-07T21:00Z` | -428.89 / -4.08% |
| `P4_e6_e1b_blend` | -95.81 / -0.93% | +639.67 | -114.25 / -1.11% | +639.69 | `2022-11-07T21:00Z` | -435.09 / -4.10% |
| `P5_e6_e9_blend` | +122.02 / +1.22% | +1,052.43 | +220.43 / +2.21% | +1,045.38 | `2022-11-07T21:00Z` | -421.47 / -4.08% |

---

## 6. Selection Pass Gate, Cumulative DSR & `trials.parquet` Ledger (`measured`)

| Candidate | `LogG>0 & NSR>0` | `P(DD≥30%)<5%` | `2× LogG>0` | `+1h LogG>0` | Breaker Test | Passes Gate? | Honesty Tag |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `P1_e6_base` | PASS | PASS | PASS | PASS | PASS | **`PASS`** | **`LOW_DSR_UNVALIDATED`** |
| `P2_e6_volcal_pretrain` | PASS | PASS | PASS | PASS | PASS | **`PASS`** | **`LOW_DSR_UNVALIDATED`** |
| `P3_e6_e9b_blend` | PASS | PASS | PASS | PASS | PASS | **`PASS`** | **`LOW_DSR_UNVALIDATED`** |
| `P4_e6_e1b_blend` | PASS | PASS | FAIL | PASS | PASS | **`FAIL`** | **`LOW_DSR_UNVALIDATED`** |
| `P5_e6_e9_blend` | PASS | PASS | FAIL | PASS | PASS | **`FAIL`** | **`LOW_DSR_UNVALIDATED`** |

- **Cumulative `trials.parquet` rows:** `2511` → **`2997`** (`+486` rows: `54` Selection configs × `9` metrics, `phase = phase4_portfolio`, `slice = selection`).
- **Cumulative sanitized Selection `K_nominal`:** **`216`** (`162 + 54`); with `P2`'s `7` Pre-training grid points: **`K_nominal_w_grid = 223`**.
- **Empirical `K_eff`:** Phase 2+4 (`10k_1x`) = **`2.7986`**, Phase 2+4 (all non-null) = **`4.5349`**, Phase 4 only (`10k_1x`) = **`1.2990`** *(entering Phase 3 `K_eff_10k = 5.1225`, `K_eff_all = 8.4415`; Phase 3 ML hourly returns were not persisted to disk)*.
- **`var_sr_hourly` (`K=216`):** `9.542695e-05` → Hurdle **`SR_0_ann(K=216) = +2.5514`** | **`SR_0_ann(K=223) = +2.5609`**.
- **Zero-survivorship note (`K_eff` sensitivity for `P2_e6_volcal_pretrain`):** `DSR(K_eff=5) = 53.59%`, `DSR(K_eff=9) = 40.57%`, `DSR(K=216) = 6.54%`, `DSR(K=223) = 6.41%`.

