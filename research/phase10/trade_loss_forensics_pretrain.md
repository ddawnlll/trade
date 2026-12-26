# Phase 10 Pre-Training Trade-Loss Forensics & Orthogonal Strategy Screening

**Slice Used:** **Strictly Pre-training ONLY (`2021-01-01 00:00Z .. 2022-10-09 22:00Z`)** — **ZERO Selection reads, ZERO Final reads.**  
**Hard Seal:** `assert_unsealed()` enforced (`max <= PRETRAIN_END_MS`). Zero Open Interest (`OI`). All numbers **`measured`**.

---

## 1. Where Existing Trend Models Lose Money (`$10,000 top30_pit` & `$100 alt5_pit_nosurv`, `taker_1x`)

| Strategy | Net PnL | Gross Price | Funding PnL | Fees+Spr+Slip | Episodes | Win Rate | Profit Factor | Orders (Rejected) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E6_1x` (`$10k`) | `+$2,701.31` | `+$4,549.44` | **`-$513.14`** | `-$1,334.99` | `2,701` | `28.2%` | `1.25` | `13,003` (`1,273`) |
| `N4_1x` (`$10k`) | `+$2,725.88` | `+$4,092.32` | **`-$467.02`** | `-$899.41` | `2,447` | `32.6%` | `1.36` | `10,532` (`1,233`) |
| `E6_100_2x` (`$100`) | `+$14.25` | `+$30.13` | `-$4.00` | `-$11.88` | `317` | `33.1%` | `1.11` | `1,070` (**`1,567`**) |

### Four Exact Loss Leaks Identified
1. **`signal_flip` whipsaw (`E6_1x`):** `1,777` direct zero-crossing flips (`65.8%` of episodes) **lost `-$815.09`** (`WR 22.2%`, Gross `+$363.44`, Fund `-$313.18`, Cost `-$865.35`) vs `signal_flat` exits making **`+$2,326.76`** (`WR 33.9%`). On `$100`, flips had **`6.2%` WR (`-$24.79`)**.
2. **Weak-signal churn (`|s| < 0.20`):** `54.8%` of `E6` episodes (`1,481`, `WR 26.5%`, Cost `-$570.54`) and `73.4%` of `N4` episodes (`1,796`, `WR 30.5%`, Cost `-$591.01`) vs strong signals (`|s| >= 0.40`): `E6` `WR 32.6%–41.7%`, `N4` `WR 45.1%–71.4%`.
3. **Structural LONG funding bleed:** `E6_1x` longs paid **`-$517.62`** funding (`WR 23.8%`, Net `+$815.80`) while shorts earned **`+$4.48`** funding (`WR 32.7%`, Net `+$1,885.51`). `N4_1x` longs paid **`-$470.03`** vs shorts **`+$3.01`**. On `$100`, longs **lost `-$11.21`** vs shorts **`+$25.46`**.
4. **Vol-spike exhaustion & `$100` `min_notional` dust rejections:** Entering during `vol_exp = σ_24 / σ_720 > 1.6` lost `-$95.91` on `N4_1x` and `-$11.51` (`WR 16.7%`) on `$100 E6`. On `$100`, **`59.4%` of order attempts (`1,567 / 2,637`)** were rejected below Binance's `$5.05` `min_notional`.

*(Additional leak on `N4_1x`: entering positions that received high negative funding `<-0.5 bps/h` — i.e., catching falling knives / shorting violent squeezes — lost `-$322.00`, `WR 23.2%`.)*

---

## 2. Pre-Training Screening of 5 Orthogonal Strategy Families (`$10,000 top30_pit`, `1×`)

| Candidate | Economic Mechanism | Net PnL | LogG | NSR | Gross SR | Fund `$` | DD (`%`) | Turn (`/yr`) | `Corr(E6)` | `2×` LogG | Decision |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `E6_base` | Time-series trend (benchmark) | `+$2,701.31` | `+0.1349` | `+1.136` | `+1.828` | `-$513.14` | `10.77%` | `20.3` | `+1.000` | `+0.0741` | Anchor |
| `N4_btcspill` | BTC→alt spillover (benchmark) | `+$2,725.88` | `+0.1360` | `+1.171` | `+1.713` | `-$467.02` | `8.44%` | `14.1` | `+0.924` | `+0.0939` | Anchor |
| `F1_xsmom` | CS relative momentum (market-neutral) | `+$653.00` | `+0.0357` | `+0.335` | `+1.342` | — | `23.62%` | `43.5` | `+0.623` | `-0.0958` | **KILLED** |
| `F3_xsrev24h` | 24h CS overreaction reversal | `-$2,715.03` | `-0.1787` | `-1.189` | `-0.151` | — | `33.38%` | `54.3` | `-0.209` | `-0.3469` | **KILLED** |
| `F4_hyst_e6only` | Stateful Schmitt-trigger E6 | `+$2,286.31` | `+0.1162` | `+0.984` | `+1.604` | — | `11.20%` | `19.4` | `+0.974` | `+0.0612` | **KILLED** |
| `F4_hyst_btc` | Stateful Schmitt-trigger BTC-tilt | `+$2,723.59` | `+0.1359` | `+1.159` | `+1.666` | — | `8.66%` | `14.2` | `+0.918` | `+0.0948` | Redundant |
| `F5_idio_mom` | BTC-beta residual momentum | `+$277.15` | `+0.0154` | `+0.182` | `+0.988` | — | `25.37%` | `36.8` | `+0.325` | `-0.0954` | **KILLED** |
| `Carry168_Mix` | 65% CS + 35% abs carry | `-$329.99` | `-0.0189` | `-0.104` | `-0.517` | `+$1,719.66` | `13.13%` | `16.3` | — | `-0.0668` | **KILLED** |
| **`Carry72_CS`** | **72h CS funding + basis + squeeze veto** | **`+$4,374.85`** | **`+0.2047`** | **`+1.784`** | `+1.832` | **`+$1,806.11`** | `12.11%` | `26.6` | **`+0.293`** | **`+0.1255`** | **ADVANCE (`C1`)** |
| **`Carry168_CS`** | **168h CS funding + basis + squeeze veto** | **`+$3,592.38`** | **`+0.1732`** | **`+1.530`** | `+1.352` | **`+$1,665.12`** | `14.27%` | **`16.3`** | **`~+0.29`** | **`+0.1244`** | **ADVANCE (`C2`)** |
| **`Combo_N4_C168CS`** | **`0.50·N4 + 0.50·Carry168_CS`** | **`+$4,261.25`** | **`+0.2003`** | **`+1.676`** | **`+2.036`** | **`+$422.00`** | **`9.47%`** | `19.8` | — | **`+0.1398`** | **ADVANCE (`C3`)** |

### Pre-Training `$100 alt5_pit_nosurv` Top-K Concentration Check (`2×` & `5×`)
| Strategy | `2×` Net / SR / DD / Rejected | `5×` Net / Mo / SR / DD |
| :--- | :---: | :---: |
| `E6_base` | `+$14.25` / `+0.51` / `18.2%` / `1,567` | `+$49.55` / `+1.91%` / `+0.69` / `43.6%` |
| `N4_btcspill` | `+$33.42` / `+1.02` / `20.7%` / `1,569` | `+$107.19` / `+3.48%` / `+1.03` / `44.5%` |
| `Combo_N4_C168CS` (no Top-K) | `+$51.14` / `+1.28` / `19.8%` / `1,191` | `+$120.19` / `+3.78%` / `+1.11` / `43.8%` |
| **`Combo_TopK3` (`Top-K = 3`)** | `+$44.31` / `+1.17` / **`14.6%`** / **`541` (`-65.5%`)** | **`+$154.53` / `+4.49%` / `+1.26` / `35.3%`** |

### Why Cross-Sectional Funding Carry Works Economically (Pre-Selection Hypothesis)
- **Who is on the losing side?** Leveraged retail/speculative longs chasing crowded perpetual rallies who systematically overpay funding & basis premium relative to less-crowded coins.
- **Why does it diversify Trend?** Hourly return correlation with `E6_base` is only **`+0.293`** — converting `E6`/`N4`'s **`-$467..-$513` funding drag** into **`+$422..+$1,806` net funding income**.
- **Critical Selection-slice risk to test blindly:** `2021` had exceptionally high retail bull-market funding rates; **`2022-10 → 2023-12` Selection had compressed/lower funding rates**. Phase 10 MUST test blindly whether `C1/C2/C3/C4` survive lower-funding regimes out-of-sample!
