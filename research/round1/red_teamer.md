# Round 1 — Red Team Adversarial Report

**Role:** Independent Red Teamer  
**Target:** [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) + confirmed constraints (`ACCOUNT_SIZE_USDT = 100` `[assumed]`, `<= 1x` gross exposure, 3–5 live coins, VIP 0 taker fees, 30/20/50 split with final 50% sealed)  
**Data Integrity Check:** Zero historical return/alpha statistics were computed; the sealed final 50% slice was not touched. Live contract metadata (`MIN_NOTIONAL`, `LOT_SIZE`, 24h volume, price) was queried solely from public Binance USDS-M REST endpoints at `2026-12-24 09:11:55Z` (`measured`).

---

## Executive Verdict

**#1 Most Likely Failure Mode:** **Structural ruin before alpha is even tested** — at `100` USDT (`assumed`), fixed infrastructure costs (`$5–$20/mo` = `60%–240%/yr`, `assumed`) plus taker fees (`0.10%` round-trip base, `sourced: https://www.binance.com/en/fee/feeSchedule`) plus real Binance `MIN_NOTIONAL`/`stepSize` floors (`$5–$50`, `measured: https://fapi.binance.com/fapi/v1/exchangeInfo`) mathematically break the monograph's continuous position rule (`a_t ∈ [-1, 1]`), vol target (`20%/yr`, `sourced: docs/MONOGRAPH.md Sec 5.3`), and log-growth objective. Even at `$1,000–$10,000` USDT, the system's **second** fatal failure mode is **insufficient net edge after realistic altcoin costs + severe multiple-testing overfitting** on a `1.2 yr` selection slice with only `~1.6` effective independent coins (`assumed rho=0.6`, `measured` formula).

**Cheapest Kill-Test:** Run **Test 0** (fixed-cost + `MIN_NOTIONAL` + vol-target feasibility matrix, `5 min`, `$0` — already fails `100` USDT below) followed immediately by **Test 3** (Linear + Momentum/Funding + LightGBM on the `30%` pre-train / `20%` selection slices ONLY, using exact `1–5 min` lagged fills and realistic altcoin costs, `~2 hrs`, `$0`) **before writing a single line of Transformer code**.

---

## Objections

### O1. `[BLOCKING]` Fixed Costs + Taker Fees + `MIN_NOTIONAL`/`stepSize` Make `100` USDT Structurally Unviable

1. **Fixed-cost drag kills `100` USDT outright (and severely hurts `1,000` USDT).**  
   Assuming a minimal live VPS/server cost of `$5`, `$10`, or `$20/mo` (`$60`, `$120`, `$240/yr`, `assumed`) and zero extra API data fees (`assumed`), pure fixed-cost drag before any trading fee is:

   | VPS cost (`assumed`) | Drag @ `$100` | Drag @ `$1,000` | Drag @ `$10,000` |
   | --- | --- | --- | --- |
   | `$5/mo` (`$60/yr`) | `60.0%/yr` (`measured` math) | `6.0%/yr` | `0.6%/yr` |
   | `$10/mo` (`$120/yr`) | `120.0%/yr` | `12.0%/yr` | `1.2%/yr` |
   | `$20/mo` (`$240/yr`) | `240.0%/yr` | `24.0%/yr` | `2.4%/yr` |

   Adding base VIP 0 taker round-trip fees of `0.10%` (`0.05%/side`, `sourced: https://www.binance.com/en/fee/feeSchedule`) with zero spread/slippage yet (`optimistic floor`), required **gross Sharpe** at the monograph's `20%` annual vol target (`sourced: docs/MONOGRAPH.md Sec 5.3`) is:

   | Equity | Full-equity RT/day (`assumed`) | Fee drag/yr | VPS `$10/mo` drag | Total drag/yr | Required gross SR @ `20%` vol |
   | --- | --- | --- | --- | --- | --- |
   | `$100` | `0.25` | `9.1%` | `120.0%` | `129.1%` | **`6.46`** |
   | `$100` | `0.50` | `18.2%` | `120.0%` | `138.2%` | **`6.91`** |
   | `$100` | `1.00` | `36.5%` | `120.0%` | `156.5%` | **`7.82`** |
   | `$1,000` | `0.50` | `18.2%` | `12.0%` | `30.2%` | **`1.51`** |
   | `$1,000` | `1.00` | `36.5%` | `12.0%` | `48.5%` | **`2.42`** |
   | `$10,000` | `0.50` | `18.2%` | `1.2%` | `19.4%` | **`0.97`** |
   | `$10,000` | `1.00` | `36.5%` | `1.2%` | `37.7%` | **`1.89`** |

   For reference, the monograph's own cited benchmark achieves `0.52` IR over 7 years (`sourced: docs/MONOGRAPH.md Sec 3`, Borrageiro et al., 2021).

2. **Binance `MIN_NOTIONAL` and `LOT_SIZE.stepSize` destroy continuous sizing (`a_t`) and `m_t`.**  
   Snapshot from `https://fapi.binance.com/fapi/v1/exchangeInfo` and `/ticker/24hr` (`517` active USDT-M perpetuals, `serverTime: 2026-12-24 09:11:55Z`, all `measured`):
   - In the current top-30 by 24h quote volume: `27` symbols have `MIN_NOTIONAL = 5` USDT, `2` (`ETHUSDT`, `LINKUSDT`) have `20` USDT, and `1` (`BTCUSDT`) has `50` USDT (`measured`).
   - Effective single-step minimums (`stepSize × price`): `BTCUSDT = $49.78` (`stepSize = 0.001`), `AVAXUSDT = $6.03` (`stepSize = 1 > $5 minNotional`!), `BNBUSDT = $4.69` (`stepSize = 0.01`), `UNIUSDT = $4.48` (`stepSize = 1`), `ETHUSDT = $1.58` (`minNotional = $20`), `SOLUSDT = $0.61` (`minNotional = $5`) (`measured`).
   - At `$100` equity with `<= 1x` gross exposure (`$20/coin` max for `N=5`):
     - `BTCUSDT` (`$50 min`) is **100% untradeable**.
     - `ETHUSDT` & `LINKUSDT` (`$20 min`) are **binary `0` or `100%` switches** (cannot partially size or rebalance inside the band).
     - `$5` coins quantize `a_t` to **`0.25` increments** (only 4 levels per side!).
   - **Worse, combine with the `20%` vol target (`sigma_hr = 0.2137%`, `sourced: docs/MONOGRAPH.md Sec 5.3`):** with `N=5`, pairwise correlation `rho = 0.6` (`assumed`), and typical altcoin annual vol of `60%–120%` (`assumed`):

     | Coin ann vol (`assumed`) | Full-invested port vol (`N=5, ρ=0.6`) | Max avg `\|a_i\|` | Max $/coin @ `$100` | Max $/coin @ `$1,000` | Min equity for 10 steps (`$50/coin`) |
     | --- | --- | --- | --- | --- | --- |
     | `60%` | `49.5%` | `0.404` | `$8.08` | `$80.85` | **`$618`** |
     | `80%` | `66.0%` | `0.303` | `$6.06` | `$60.63` | **`$825`** |
     | `100%` | `82.5%` | `0.243` | **`$4.85 < $5!`** | `$48.51` | **`$1,031`** |
     | `120%` | `99.0%` | `0.202` | **`$4.04 < $5!`** | `$40.42` | **`$1,237`** |

     At `N=30` (the monograph's actual backtest formula), max notional/coin at `$100` is **`$0.85–$1.06`** (`assumed 80–100% vol, ρ=0.6`), i.e., **~5× below Binance's lowest `$5` order floor**. For `100%` vol with `N=5`, even `$100` cannot place **a single order** without violating either `MIN_NOTIONAL` or the `20%` vol target.

   - **Counterexample for small-account rounding:** Suppose `a_{t-1} = 0.25` (`$5` long), target `a_t = 0.40` (`$8`), delta = `$3 < $5 minNotional`. Exchange rejects the delta order; forcing a `+$5` rounded order jumps exposure to `$10` (`+67%` overshoot, breaking the no-trade band `b_t` and risking leverage/vol limits) or forces `0` (ignoring the signal).

---

### O2. `[BLOCKING]` Train/Test Universe Mismatch (`30` Coins Trained → `3–5` Live Coins)

- The monograph computes portfolio returns and `m_t` across all `N=30` coins (`sourced: docs/MONOGRAPH.md Sec 5.3, 6.2`), while live execution is constrained to **`3–5` coins fitting `$100`**.
- **Selection/look-ahead leak:** Filtering the 3–5 live coins by today's `MIN_NOTIONAL = $5` list biases history toward altcoins that survived to 2026 and excludes the most liquid/lowest-cost anchors (`BTCUSDT`, `ETHUSDT`, `LINKUSDT` — `measured`). In today's top-30 by volume, ranks #6–#14 include newer/volatile names like `HYPEUSDT`, `SKYAIUSDT`, `BTWUSDT`, `DIAUSDT`, `HOMEUSDT`, `ENAUSDT`, `INITUSDT` (`measured`).
- **6× single-coin blowup concentration:** Dropping from `N=30` to `N=5` multiplies idiosyncratic crash/delisting loss weight from `3.3%` to `20.0%` per slot (`measured` ratio). An `-80%` single-coin wick/delisting gap loses `16.0%` of equity at `N=5` vs `2.7%` at `N=30` (ignoring vol scaling).
- **Mandatory check:** Backtest Gate 2 and DD checks separately on the exact point-in-time `3–5`-coin live selection rule (including `MIN_NOTIONAL` history if reconstructible, or strict conservative caps) — never extrapolate `N=30` Sharpe to `N=5`.

---

### O3. `[BLOCKING]` Cost Optimism & Hidden 5-Minute Execution/Label Timing Risk

- **Base cost assumption (`0.10%` RT) leaves zero room for spread + slippage.**  
  Binance VIP 0 taker fees alone are `0.10%` RT (`0.05%/side`, `sourced: https://www.binance.com/en/fee/feeSchedule`). Adding realistic altcoin half-spread (`1–5 bps/side`, `assumed`) plus volatile-hour slippage on `1–5 min` fills (`2–10 bps/side`, `assumed`) gives **`0.16%–0.30%` RT** all-in for mid-cap alts — meaning the monograph's "2× cost" stress test (`0.20%` RT, `sourced: docs/MONOGRAPH.md Sec 10.3`) is only ~1× realistic altcoin cost! At `0.20%` RT and `0.5 RT/day`, annual fee drag jumps to **`36.5%/yr`** (gross SR **`1.83`** at `20%` vol just to break even *before* VPS).
- **Adverse selection in `1–5 min` TWAP fill (`sourced: docs/MONOGRAPH.md Sec 6.1`).**  
  Averaging minutes `1–5` after candle close assumes uniform passive-like execution. Strong signals fire during volatility bursts/news candles where taker fill prices drift *away* from the signal direction across minutes 1–5; modeling `P̄_t` symmetrically understates live slippage when it matters most.
- **Last-price PnL vs mark-price funding dislocation (`sourced: docs/MONOGRAPH.md Sec 6.3`).**  
  During liquidation cascades, perp last-price diverges sharply from mark price. Unmodeled basis spikes hit realized PnL and liquidation/breaker triggers while backtest `r_{t+1}` uses smoothed `1–5 min` averages.
- **Exact 5-minute look-ahead bug surface (`sourced: docs/MONOGRAPH.md Sec 7.1`).**  
  Target `y_{t,h} = ln(P̄_{t+h} / P̄_t) / (σ_t √h)` requires minutes `1–5` *after* bar `t+h`. If the training loop masks only `now >= t + h` instead of `now >= t + h + 5 min`, every hourly update leaks `5` minutes of future price. Likewise, live inference at `t+00:00` cannot use `P̄_t` to compute the just-closed `1h` residual until `t+00:05`.

---

### O4. `[BLOCKING]` Quantitative Defects in the Monograph's Own Equations & Risk Targets

1. **Heavy-tail variance underestimation in `s_t` (`sourced: docs/MONOGRAPH.md Sec 5.2`).**  
   `s_t = σ_t ∑ w_h (q^{0.90} − q^{0.10}) / 2.56` uses the **Gaussian** interdecile constant (`2.5631`, `measured`). Under a mild Student-`t(df=4)` distribution (`assumed` conservative proxy for crypto returns), `(q^{0.90} − q^{0.10}) / 2.56 = 1.198` vs true `std = 1.414` (`measured` math) — **underestimating `s_t` by `15.3%` and `s_t^2` by `28.3%`**. Because `ã_t = e_t / (m_t γ s_t^2)`, this **oversizes positions by `~39%`** (`1/0.717`) during fat-tailed regimes. In addition, `ω = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)` clamps the entire `[0, 0.02]` crash tail to `q^{0.02}`, blinding `μ_{t,h}` to extreme left-tail severity (the monograph admits this qualitatively in Sec 5.2/11 but provides no tail multiplier).
2. **Entry dead-zone `b_t` freezes short horizons and makes `γ` / `m_t` irrelevant to entry.**  
   From `ã_t = e_t / (m_t γ s_t^2)` and `b_t = c_t / (m_t γ s_t^2 H)` (`sourced: docs/MONOGRAPH.md Sec 5.2`):
   - At `s_hr = 1.0%`, `c = 5 bps`, `H = 1`, `γ = 1` (`assumed`), **`b_t = 5.00`** — `5×` wider than the entire `[-1, 1]` position range! At `H = 4, γ = 1`, `b_t = 1.25` (still permanently frozen). For lower-vol BTC/ETH (`s_hr = 0.5%`), even `H = 4, γ = 5` gives `b_t = 1.00`.
   - From zero inventory, `|ã_t| > b_t` simplifies identically to **`|e_t| > c_t / H`** — completely independent of `γ` and `m_t`! That demands **`5.0 bps/hr` (`H=1`)**, **`1.25 bps/hr` (`H=4`)**, or **`0.21 bps/hr` (`H=24`)** (`measured` from `c=5 bps`, `sourced` fee) before opening a trade (`10.0 / 2.5 / 0.42 bps/hr` round-trip). CMA-ES will almost certainly collapse `w` onto `H=24`, rendering hourly Transformer updates mostly redundant.
3. **Objective mismatch (`L_poz` vs Log-Growth + `P(30% DD in 12m) < 5%`).**  
   Sec 6.2 optimizes `E[(λ/2) R^2 − R]` with arbitrary fixed `λ` (`sourced: docs/MONOGRAPH.md Sec 6.2`), whereas confirmed objective is **expected log growth** (`λ = 1` in quadratic approx, with exact `−E[ln(1+R)]` penalizing crashes far harder). Moreover, Gaussian Monte Carlo (`10,000` daily paths, `365` steps, `measured`) shows the `P(DD ≥ 30% in 12m) < 5%` constraint is **violated unless true net Sharpe is high and vol stays capped**:

   | Annual vol (`assumed`) | True net SR = `0.0` | SR = `0.5` | SR = `1.0` | SR = `1.5` |
   | --- | --- | --- | --- | --- |
   | `20%` | **`15.66%` (FAIL)** | **`6.76%` (FAIL)** | `2.62%` (Gaussian only!) | `1.03%` |
   | `30%` | **`47.75%` (FAIL)** | **`31.41%` (FAIL)** | **`19.18%` (FAIL)** | **`10.31%` (FAIL)** |

   The external `25%` daily-loss breaker does **nothing** against a slow multi-month `-30%` drawdown.
4. **Undisclosed `m_t` non-monotonicity check (`sourced: docs/MONOGRAPH.md Sec 5.3`).**  
   Solving `min { m >= 1 : (1/N)√(a_t(m)^T Σ_t a_t(m)) <= σ_target }` wraps `clip` and dead-band `b_t(m)` inside `a_t(m)`. When `a_{t-1} ≠ 0`, shrinking `b_t(m)` as `m` increases can cause positions to jump across the band edge; uniqueness/monotonicity must be unit-tested, not assumed.
5. **Unverified false-alarm threshold claim (`sourced: docs/MONOGRAPH.md Sec 8.1`).**  
   Monograph states `3.6σ` and `3.8σ` keep 3-year false-alarm probability at `~5%` per alarm. Under independent daily tests (`1,095` days), `1 − (1 − 2(1−Φ(3.6)))^{1095} = 29.4%` (two-sided) or `16.0%` (one-sided), and `3.8σ` two-sided = `14.7%` (`measured` math). It also reports `87%` for `99%` threshold vs `100.0%` independent (`1 − 0.99^{1095}`, `measured`). That gap implies an **undisclosed autocorrelation assumption** from the author's simulation; under fat-tailed crypto residuals, these thresholds will false-trigger repeatedly and lock out learning (`3` rollbacks in `12m` halts the system).

---

### O5. `[BLOCKING]` Severe Overfitting & Multiple-Testing Trap (Why Past Models Failed)

- **Effective sample size collapses under cross-coin correlation.**  
  At pairwise correlation `ρ = 0.4 / 0.5 / 0.6 / 0.7` (`assumed` range for top-30 USDT-M perps), `N = 30` yields **`N_eff_cross = N / (1 + (N−1)ρ) = 2.38 / 1.94 / 1.63 / 1.41`** independent coins (`measured` formula). Over the `1.2 yr` (`438` day) selection slice (`sourced: docs/MONOGRAPH.md Sec 10.1`), that is only **`~714` independent daily market blocks** (at `ρ = 0.6`) — i.e., **`~238` parameters per effective daily block** for the `170k` "Medium" Transformer and **`~1,162`** for the `830k` "Large" option (`measured` ratio).
- **DSR bar on `1.2 yr` is mathematically brutal.**  
  Using Bailey–López de Prado's `E[max Z]` approximation across `M = 20 / 35 / 50` trials (`sourced: docs/MONOGRAPH.md Sec 10.1` estimates `20–50`), required **observed annualized Sharpe** on `T = 1.2 yr` merely to hit `DSR = 50%` is **`1.74 / 1.95 / 2.08`** (`measured` math).
  - Real sustainable edge (`SR = 0.52`, cited in `Sec 3`) has only a **`22.8%`** chance of clearing Gate 2's 3-year `t > 1.645` (`SR_hat > 0.95`) (`measured` Normal math).
  - Conversely, any config achieving `SR > 1.95` on a single `1.2 yr` slice is almost certainly regime luck or a bug.
- **Hidden extra degrees of freedom:** Sec 10.1's `20–50` trial count ignores `~62` weekly CMA-ES refits of `5` parameters inside the selection slice (`1.2 × 52`), `7` competing arms, `2` ablations, `3` seeds, plasticity full-retrains, and the `2021`–`2026` regime choices.
- **Owner prior:** Given previous failed trained models, jumping straight to a `170k`-param online Transformer before a `Linear` + `LightGBM` baseline (which Zeng et al., 2022 — cited in `Sec 3` — showed often beats Transformers!) violates parsimony and maximizes silent-bug risk.

---

### O6. `[NON-BLOCKING]` Unverified Archive Hazards (Frozen/Delisted Candles, Timestamps, Funding Intervals)

- `MONOGRAPH.md Sec 4.2` notes SRM's monthly archive shrunk from `1.2 MB` to `0.23 MB` (`Dec 2022 – May 2024`, `sourced: docs/MONOGRAPH.md Sec 4.2`) **without opening a single file yet**. Unchecked hazards:
  1. Zero-volume frozen candles post-delisting contaminating `σ_t`, covariance `Σ_t`, and replay memory.
  2. Dynamic funding-interval changes (`8h → 4h → 2h → 1h`) breaking naive hourly normalization if parsed with a hardcoded `8`.
  3. Whether `>= 30` (or even `>= 10`) USDT-M perpetuals with `>= 60` days of history actually exist on `2021-01-01` (`Sec 4` leaves this uncounted).
  4. Timestamp unit or gap anomalies between 1m klines, mark-price klines, premium index, and funding CSVs.

---

### O7. `[NON-BLOCKING]` Continual-Learning Complexity vs Weekly Retrain + Replay Inertia

- Verified replay shares (`50%` exp half-life `30d` + `50%` uniform over `2,190d`, `measured` formula matching `Sec 7.2`): `0–7d = 7.6%`, `7–30d = 18.1%`, `30–90d = 20.1%`, **`90–2,190d = 54.2%`**.
- With only `7.6%` weight on the most recent week **plus** EMA `α = 0.01` (`69h` half-life, `sourced: docs/MONOGRAPH.md Sec 7.3`), hourly updates cannot meaningfully outrun weekly retraining in real regime shifts — while adding AdamW plasticity loss, rollback logic, replay-buffer hygiene, non-reproducibility, and `157` full weekly retrains in the rival arm (`sourced: docs/MONOGRAPH.md Sec 10.2`) for testing.

---

### O8. `[NON-BLOCKING]` Unmodeled Operational Tail Risks & Breaker Failure

- Binance API outages, rate-limit `429/418` bans, and websocket disconnects cluster precisely during liquidation cascades — when the **client-side `25%` daily-loss breaker** is most needed. Without exchange-side hard reduce-only stops / isolated-margin caps, a `25%` software breaker can gap past `-50%`.

---

## Cheapest Kill-Tests (Ordered by Cost)

All data tests run **strictly on the 30% pre-train + 20% selection slices** (zero reads of final 50%!).

| # | Test | Time / Cost (`assumed`) | Concrete Kill Criterion |
| --- | --- | --- | --- |
| **0** | Account/Fee/`MIN_NOTIONAL` Feasibility Matrix | `5 min / $0` | **Already FAILS at `$100`:** fixed VPS drag `> 20%/yr` OR max vol-targeted order/coin `< $5` (`minNotional`). Pick smallest viable account (`~$825–$1,500+` for `N=5` with vol target, `measured` math) or drop fixed VPS + accept binary sizing. |
| **1** | Archive File Audit (SRM + 3 delisted + 5 active perps) | `30 min / $0` | Fail if zero-volume frozen candles aren't cleanly detected, funding intervals change without metadata, or `< 10` valid `60d+` coins exist on `2021-01-01`. |
| **2** | Realistic All-In Cost & Turnover Hurdle Audit | `1 hr / $0` | Estimate realized spread + `1–5m` vol-hour slippage on rank `#6–#30` alts. If all-in RT `> 0.25%` or turnover forces required gross SR `> 1.5`, **kill `H=1`/`H=4` immediately** and re-design for multi-day holding. |
| **3** | Non-ML / Simple Baseline Gate (`Momentum+Funding`, `Ridge Linear`, `LightGBM`) on `N=30` AND `N=5` | `2 hrs / $0` | Run with exact `1–5m` lagged fills + `O3` costs on selection slice only. **If neither Linear nor LightGBM beats "always flat" post-cost (or achieves positive net pinball lift & SR `> 0.5`), STOP — do not build the `170k` online Transformer.** |
| **4** | Synthetic Null-World + `5-min` Offset Leakage Test | `30 min / $0` | Pure random walk (`ρ=0.6`, vol clustering) passed through exact feature + `P̄_{t+h}` offset code. **Fail immediately** if hit rate leaves `50% ± 0.3%` or Sharpe is significantly `> 0` (`p < 0.05`). |
| **5** | Position-Rule & Tail-Risk Unit Tests | `30 min / $0` | Sweep `(a_{t-1}, e_t, s_t, c_t, H, γ, m_t)` + `t(df=4)` tails + `$5/$20/$50` rounding. **Fail if** `m_t` is non-monotonic, `b_t >= 1` freezes >50% of realistic states, rounding flips sign/violates `1x` cap, or bootstrapped `P(DD>=30% in 12m) >= 5%`. |
