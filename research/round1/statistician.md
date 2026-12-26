# Round 1 Independent Audit — Statistician Lens

**Scope:** Statistical critique of [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) under confirmed live constraints (`ACCOUNT_SIZE_USDT = 100` primary, also `1,000` and `10,000`; 30-coin training / 3–5 coin live; gross exposure `<= 1x`; VIP 0 taker fees; 30/20/50 split with final 50% **SEALED**). Zero market data and zero final-slice data were touched. Every number below is labeled `measured` (from exact analytical formula or C#/PowerShell Monte Carlo run in this audit), `sourced (<link>)`, or `assumed`.

---

## 1. Executive Answer

**#1 most likely way this system loses money:**
**Multiple-testing false discovery plus negative net expectancy after fees, slippage, and fixed costs.** Given the owner's prior (previous trained models failed without success), the base-rate probability of `H_0` (net edge `<= 0`) is high. The monograph selects a ~170k-parameter (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L168)) Transformer across 20–50 trials (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L422)) on a **1.2-year** selection slice (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L417)) containing far fewer independent observations than nominal bar counts, then gates on `DSR > 50%` (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L424)) — which lets pure noise (`true SR = 0`) pass **~43.8%** (`measured`) of the time across 35 independent trials. On top of that, taker fees (`0.10%` round-trip, `sourced`: [Binance fee schedule](https://www.binance.com/en/fee/feeSchedule)) plus spread/slippage and fixed infra costs (`60%–360%/yr` drag on `100 USDT` at `$5–$30/mo` `assumed`) crush realistic gross edges.

**Cheapest decisive test (hours of CPU, zero Transformer training, final 50% SEALED):**
1. Pre-register a **zero-Transformer kill-gate** on only the **30% pre-train (`1.8y`) + 20% selection (`1.2y`)** slices (`24h` purge gap, `sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L420)).
2. Run (a) a **circularly block-shifted null test** (verifying zero leakage), (b) a **volatility-only baseline** (zero mean, predicted scale), (c) **Ridge/linear + funding + momentum**, and (d) **LightGBM** — scored with **all-taker `0.05%/side` (`0.10%` RT) + spread/slippage** on both the 30-coin pool and feasible 3–5 coin live baskets.
3. **Kill condition:** If none of (c)–(d) achieves (i) `E[gross return | trade] > c_RT` (round-trip cost, `>= 0.14%–0.20%` `assumed` incl. spread/slippage), (ii) block-bootstrapped (7–14d blocks) **mean-only** forecast gain over the volatility-only baseline, and (iii) empirical `N_eff` large enough for `MDE_80% <= 1.5` annualized Sharpe, **halt immediately before training any Transformer.**

---

## 2. Quantitative Audit by Statistical Failure Mode

### 2.1 Effective Sample Size vs 20–50 Trials & Parameter Count
- Nominal 3-year 30-coin bars = `788,940` (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L102); exact `3 * 365.25 * 24 * 30 = 788,940` `measured`).
- Under average cross-coin correlation `rho`, effective cross-sectional breadth `N_eff = N / (1 + (N - 1) * rho)`:
  - `rho = 0.6` (`assumed`): `N_eff(30 coins) = 1.63` (`measured`), `N_eff(5 coins) = 1.47` (`measured`).
  - `rho = 0.8` (`assumed`): `N_eff(30 coins) = 1.24` (`measured`), `N_eff(5 coins) = 1.19` (`measured`).
- Accounting for `24h` horizon overlap (`1` non-overlapping obs/day) plus cross-coin correlation (`rho = 0.6–0.8` `assumed`):

| Slice | Share | Years | Nominal Coin-Days (30c) | Eff. Daily Obs (`rho=0.6–0.8`) | Non-Overlapping 3d Blocks | Non-Overlapping 14d Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-train | 30% (`sourced`) | 1.8y (`sourced`) | 19,724 (`measured`) | 815–1,072 (`measured`) | 219 (`measured`) | 47 (`measured`) |
| Selection | 20% (`sourced`) | 1.2y (`sourced`) | 13,149 (`measured`) | 543–714 (`measured`) | 146 (`measured`) | 31 (`measured`) |
| Final (SEALED) | 50% (`sourced`) | 3.0y (`sourced`) | 32,873 (`measured`) | 1,359–1,786 (`measured`) | 365 (`measured`) | 78 (`measured`) |

- **Implication:** With **20–50** nominal selection trials (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L422)) — noting 3 sizes + 4 windows = 6 configs × 3 seeds = 18 runs (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L191-L206)) alone, before LR, optimizer, `alpha`, half-life, and ablations — **the selection slice has only ~31 non-overlapping 2-week regimes** to rank 20–50 candidates. Training 170k parameters (`sourced`) on `1.8y` (`~815–1,072` effective daily observations) relies heavily on weight sharing and regularization; overfitting is the default expectation unless tested against strong linear/tree priors.
- **Note on effective `K`:** Correlated trials have `K_eff < K`, so we MUST track pairwise trial return correlation in `research/trials.parquet` rather than blindly assuming independent trials — AND still log every single run (including failed seeds and ablations).

### 2.2 DSR Threshold `> 50%` Is Statistically Broken
The monograph ([Sec 10.1](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L424)) states that `DSR < 50%` blocks opening the final slice. By definition (Bailey & López de Prado, 2014, cited in [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L483)), `DSR = Phi((SR_hat - SR_0) / SE(SR_hat))` where `SR_0 = E[max SR under H_0]`.
- Setting `DSR > 50%` merely tests **`SR_hat > E[max SR under H_0]`** — zero statistical confidence!
- Under `H_0` (`true SR = 0` for all `K = 35` independent trials, normal i.i.d. returns), the probability that the **best pure-noise trial** passes `DSR > 50%` is **`43.8%`** (`measured`), vs **`0.27%`** (`measured`) for `DSR > 95%`.
- Required annualized Sharpe ratio to clear `DSR > 50%` vs `DSR > 95%` (normal i.i.d. returns under `H_0`, `SE = 1/sqrt(T)`):

| Trials `K` | `E[max Z]` (`measured`) | 1.2y `DSR > 50%` (`measured`) | 1.2y `DSR > 95%` (`measured`) | 3.0y `DSR > 50%` (`measured`) | 3.0y `DSR > 95%` (`measured`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1.575 | 1.44 | 3.58 | 0.91 | 2.04 |
| 20 | 1.901 | 1.74 | 4.11 | 1.10 | 2.30 |
| 30 | 2.073 | 1.89 | 4.40 | 1.20 | 2.44 |
| 50 | 2.276 | 2.08 | 4.75 | 1.31 | 2.61 |
| 100 | 2.531 | 2.31 | 5.19 | 1.46 | 2.83 |

- **Catch-22:** Raising the gate to `DSR > 95%` on the **1.2-year** selection slice requires `SR_hat >= 4.1–4.8` (`measured`), which is impossible for a realistic crypto strategy. **Recommendation:** Enforce **`DSR > 95%` (or pre-registered Bonferroni/Holm across `K_eff`) as the Gate 2 confirmation standard** on the final slice, and treat the 1.2-year selection slice as **low-power model screening using forecast loss only** (with `K` pre-capped tightly, e.g., `K <= 10–15`).

### 2.3 The 30/20/50 Split Length (`1.2y` Selection Slice Is Severely Underpowered)
On `T = 1.2y` (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L417)), one-sided 95% significance against `SR = 0` requires `SR_hat >= 1.50` (`measured`, null SE) — higher still with autocorrelation (`1.84` at `VIF = 1.5`, `2.12` at `VIF = 2.0`, `measured`).
- **Power on 1.2y selection slice (normal i.i.d., one-sided `alpha = 5%`):**
  - `true SR = 0.5`: `SE = 0.97`, 95% CI `[-1.40, +2.40]`, power = **`15.0%`** (`measured`).
  - `true SR = 1.0`: `SE = 1.12`, 95% CI `[-1.19, +3.19]`, power = **`32.7%`** (`measured`).
  - `true SR = 1.5`: `SE = 1.33`, 95% CI `[-1.11, +4.11]`, power = **`50.0%`** (`measured`).
  - *(Note: even the cited Borrageiro et al. 2021 FX benchmark is `IR = 0.52`, `sourced` [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L112).)*
- **Paired comparison power (continual vs weekly retraining on `1.2y`):**
  - Even if two models have return correlation `rho = 0.90` (`assumed`), `SE(dSR) = 0.408` and 80%-power one-sided `MDE = 1.02` annualized Sharpe (`measured`). Even at `rho = 0.95`, `MDE = 0.72` (`measured`). The 1.2y slice is **nearly blind** to realistic `0.1–0.3` Sharpe differences between hourly and weekly updates.
- **CMA-ES 5-parameter policy rule:** Fitting `(w_1, w_2, w_3, gamma, H)` weekly on a **12-month** rolling stream (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L333)) means optimizing 5 free nonlinear parameters over **`~1.0` year** of noisy returns (`SE(SR) ~ 1.0–1.5`, `measured`). Expect severe in-sample overfitting of `w`, `gamma`, and `H` and high turnover from regime-chasing.
- **Final 3.0y Gate 2 check (auditing monograph Sec 10.3):**
  - Monograph claims `SR_crit ≈ 0.95` and power at `true SR = 1.5` is `~83%` (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L466)).
  - Verified: `1.6449 / sqrt(3) = 0.950` (`measured`), and homoskedastic power `Phi((1.5 - 0.95) * sqrt(3)) = 83.0%` (`measured`).
  - **Correction:** Using the exact non-null normal SE `sqrt((1 + 0.5 * SR^2)/3) = 0.842` (`measured`), power at `true SR = 1.5` drops to **`74.3%`** (`measured`, null crit) or **`60.2%`** (`measured`, plug-in crit `SR_hat >= 1.28`). With daily fat tails (`g3 = -1.5, g4 = 15`, `assumed`), `SR_crit` rises to **`0.99`** (`measured`), and with autocorrelation `VIF = 1.5–2.0` (`assumed`, e.g., trend/vol persistence), `SR_crit` rises to **`1.16–1.34`** (`measured`).

### 2.4 Block Bootstrap Length (`3 Days` Is Too Short)
The monograph specifies a **3-day block bootstrap** (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L381)) to account for 24h target overlap.
- 3 days handles **only** the mechanical `MA(1)` overlap of a 24h label. It **ignores** crypto volatility clustering (weeks to months), funding-rate persistence (days to weeks), position persistence (holding period `H`), and slow-copy/weekly-retraining state dependence (`alpha = 0.01` -> half-life `~69h`, 10% weight remaining at **`9.5 days`**, `sourced` [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L349)).
- Underestimating block length underestimates `SE`, inflates `t`-statistics, and understates tail drawdown probabilities.
- **Recommendation:** Use **stationary/circular block bootstrap with empirical sensitivity sweep over `L in {3, 7, 14, 30}` days** (selecting primary `L` via Politis–White optimal block length on the selection slice, floored at `>= 7–14` days, never `< 3` days) for Gate 1 and Gate 2. For **30-day rolling** checks, a single window only contains `2–4` non-overlapping blocks of 7–14 days — far too few for reliable bootstrap SE estimation!

### 2.5 Gate 1 (Forecast) vs Gate 2 (Money) & Universe Decoupling
Four distinct objectives are mixed across the monograph and system spec:
1. **Pinball loss** (`L_tahmin`, `sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L276)) — averages equally across 3 horizons × 7 quantiles (`21` terms). **Fatal flaw:** A model can beat rivals on pinball loss purely by predicting **volatility / quantile width** (`0.02, 0.10, 0.90, 0.98`) better, with **zero directional alpha (`E[r] = 0`)**. Conversely, a slight tail improvement can worsen net PnL if turnover increases.
2. **Mean-variance position loss** (`L_poz`, `sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L291)).
3. **Sharpe ratio / DSR** (Sec 10.1 & 10.3).
4. **Confirmed objective:** maximize **expected log growth** after fees/spread/slippage/funding subject to **`P(30% DD in 12m) < 5%`**.
- **Universe mismatch (30 coins vs 3–5 live coins):** Both Gate 1 and Gate 2 evaluate on **30 coins**, whereas `$100 USDT` live trading executes **3–5 coins**.
  - Moving from 30 to 3–5 coins reduces cross-sectional diversification, amplifies idiosyncratic crash/delisting variance, and exposes the live basket to **selection bias** if the 3–5 affordable coins (low `minNotional` / step size) behave differently from the median of the 30-coin pool.
  - **Fix:** Gate 1 must decompose pinball loss into **location (median/mean)** vs **scale/calibration**, and Gate 2 must report **both** 30-coin results and the **exact feasible 3–5 coin live-basket** distribution (worst-case and median across feasible subsets, net of fixed costs).

### 2.6 Drift & Calibration Thresholds (`3.6` and `3.8` SE) — Major Estimation-Error Bug
Audit of [MONOGRAPH.md Sec 8.1](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L376-L388) (`20,000` Gaussian paths and `10,000` Student-t paths, `T = 1,095` daily checks, 30-day rolling window, `measured`):
- **Monograph's baseline numbers verified** (assuming **known** variance and **i.i.d. Gaussian** days):
  - `N_eff = 30`, `p = 0.80` outside `[0.75, 0.85]`: `49.4%` exact binomial (`measured`) vs monograph's `~49%` (`sourced`).
  - Two-sided `|z| > 2.58` (99% daily) over 3y: `87.0%` (`measured`) vs `~87%` (`sourced`); 14-day consecutive run: `11.5%` (`measured`) vs `~11%` (`sourced`).
  - One-sided `z > 3.6` (known SE): **`4.75%`** (`measured`); two-sided `|z| > 3.8` (known SE): **`4.86%`** (`measured`) — matches monograph's `~5%` (`sourced`).
- **CRITICAL FLAW #1 — Fat tails double-to-triple the false alarm rate** (even with **known** SE and **i.i.d.** days):
  - Student-t(`df=4`): `1s z > 3.6` rises **`4.8% → 9.6%`** (`measured`); `2s |z| > 3.8` rises **`4.9% → 12.5%`** (`measured`).
- **CRITICAL FLAW #2 — Plug-in rolling SE explodes the false alarm rate (12×–18×!)**:
  - When SE is estimated from the **same 30-day rolling window** using 3-day blocks (`n_blocks = 10`, `df = 9`), dividing by a noisy under-estimate creates Student-t tails (`3,000` paths, `measured`):
    - Near-Gaussian (`df=30, phi=0.0`): `1s > 3.6` = **`66.2%`**, `2s |t| > 3.8` = **`81.4%`** (triggering the 3-rollback-in-12m halt almost surely under `H_0`!).
    - Heavy-tail + AR(1) (`df=4, phi=0.3`): `1s > 3.6` = **`76.9%`**, `2s |t| > 3.8` = **`90.9%`**.
- **Fix:** Estimate the denominator SE from a **long fixed historical window** (e.g., checkpoint baseline `>= 180–365d`, NOT the current 30d window!), and calibrate thresholds via **sequential / block-bootstrapped empirical null** (or **anytime-valid e-values / CUSUM**), NOT fixed `3.6 / 3.8` normal z-scores.

### 2.7 Account Viability, Turnover Drag, Fixed Costs, & Drawdown Risk (`100 / 1,000 / 10,000 USDT`)

- **Fixed costs kill `100 USDT` outright** (`assumed` infra costs `$5–$30/mo`, VIP 0 taker `0.05%/side` `sourced` [Binance](https://www.binance.com/en/fee/feeSchedule)):

| Account (USDT) | `$5/mo` (`$60/yr`) Drag / BE SR (`@20% vol`) | `$15/mo` (`$180/yr`) Drag / BE SR (`@20% vol`) | `$30/mo` (`$360/yr`) Drag / BE SR (`@20% vol`) |
| ---: | ---: | ---: | ---: |
| **100** | `60.0%/yr` / **SR 3.00** (`measured`) | `180.0%/yr` / **SR 9.00** (`measured`) | `360.0%/yr` / **SR 18.00** (`measured`) |
| **1,000** | `6.0%/yr` / **SR 0.30** (`measured`) | `18.0%/yr` / **SR 0.90** (`measured`) | `36.0%/yr` / **SR 1.80** (`measured`) |
| **10,000** | `0.6%/yr` / **SR 0.03** (`measured`) | `1.8%/yr` / **SR 0.09** (`measured`) | `3.6%/yr` / **SR 0.18** (`measured`) |

  *(Even on a **zero-cost home PC** with free public API, `100 USDT` at `20%` vol and net `SR = 1.0` yields only `18 USDT/yr` expected log growth (`measured`), making live trading statistically uninformative relative to electricity/engineering time. Minimum viable account to absorb even `$15/mo` infra at `< 0.2 SR` drag is **`~4,500–9,000 USDT`** `measured`.)*

- **Turnover drag (before fixed costs, `@20%` annual vol target `sourced` [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L254)):**
  - At `0.15%` RT (`0.10%` VIP 0 taker fee `sourced` + `0.05%` spread/slippage `assumed`): `52×/yr` turnover = `7.8%/yr` drag (**BE gross SR 0.39** `measured`); `104×/yr` = `15.6%/yr` (**BE gross SR 0.78**); `250×/yr` = `37.5%/yr` (**BE gross SR 1.88**).
  - At `0.25%` RT (altcoin taker + slippage `assumed`): `104×/yr` = `26.0%/yr` drag (**BE gross SR 1.30** `measured`).
  - Note: Monograph Sec 2.1 (`sourced`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L81-L88)) correctly shows `55.0%` breakeven hit rate at `1%` stop/target and `0.10%` cost; sec 2.2's `785` trades (`sourced`) verified exact (`782.5` unpooled / `784.9` pooled `measured`).

- **Risk constraint violation (`P(30% DD in 12m) < 5%` vs `20%` target vol):**
  - Peak-to-trough 12m drawdown MC (`10,000` paths, `365` daily steps, `measured`):
    - At **`20%` vol** (monograph default): `P(MDD >= 30%)` = **`15.3%`** (`SR=0.0`, Normal), **`7.1%`** (`SR=0.5`, Normal), **`6.6%`** (`SR=0.5`, `t(df=4)`), **`2.8%`** (`SR=1.0`, Normal). **Violates `< 5%` unless net `SR >= 0.7–1.0`!**
    - At **`15%` vol**: `P(MDD >= 30%)` = **`3.4%`** (`SR=0.0`, Normal), **`1.3%`** (`SR=0.5`, Normal), **`1.2%`** (`SR=0.5`, `t(df=4)`).
    - **Recommendation:** Cap annual target volatility at **`<= 15%`** (unless proven out-of-sample `SR` justifies higher under log growth), and note the **25% daily-loss breaker** almost never triggers at `20%` vol (`P <= 0.05%/yr` even under `t(df=4)`, `measured`), so it is purely a catastrophic tail/bug fuse (`P = 6.1%/yr` only at `60%` vol `t(df=4)` `measured`).

---

## 3. Pre-Registered Statistical Protocol Changes Required Before Phase 2

1. **Create `research/trials.parquet` immediately** — log every hypothesis, model, seed, hyperparameter, ablation, and pairwise return correlation before touching the 20% selection slice. Keep **final 50% (3.0y) strictly sealed** (file-hash lock; zero plots, zero stats, zero debugging).
2. **Replace `DSR > 50%`** with **`DSR > 95%`** on Gate 2 confirmation (and explicitly separate `K_nominal` vs `K_eff`).
3. **Decouple & fix Gate 1 / Gate 2:** Gate 1 must test **directional/mean forecast skill** separately from volatility/scale skill; Gate 2 must optimize/report **expected net log growth** and **`P(MDD >= 30% in 12m)`**, evaluated on **both** 30 coins and feasible **3–5 coin** live baskets net of taker fees, spread, slippage, funding, and fixed costs.
4. **Increase block bootstrap length** to empirical sweep `{3, 7, 14, 30}` days (primary `>= 7–14` days via Politis–White) and replace rolling-30d plug-in SE in Sec 8.1 with a **fixed long-baseline SE** (`>= 180–365d`) or anytime-valid CUSUM/e-value monitor.
5. **Lower default vol target** from `20%` to `<= 15%` to satisfy `P(30% DD in 12m) < 5%` without assuming `SR >= 1.0`.
6. **Run the cheap baseline kill-test (Section 1) first.** "No tradable edge found" at zero GPU cost is a successful research outcome.
