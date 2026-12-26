# Round 1 ML Engineer Critique: Continual-Learning Transformer

> **Evidence Status & Label Legend**
> Zero market backtests were run and the sealed final `50%` (`3.0 yr`) slice was never accessed. Every number is tagged as:
> - **`measured`**: deterministic output verified by PowerShell script on the monograph equations/architecture (NOT empirical trading performance).
> - **`sourced`**: exact parameter or rate from a cited source — `[MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)` or `[Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)`.
> - **`assumed`**: unmeasured market, cost, or infrastructure assumption used for sizing/sensitivity math.

---

## Executive Answer

**#1 Most Likely Failure Mode: Zero (or sub-cost) true predictive signal masked by overfitting, extreme cross-sectional dependence, and a loss/execution mismatch.**

At taker fees of `0.10%` round-trip (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)) plus spread/slippage (`assumed` `+0.04%–0.10%` RT = `0.14%–0.20%` total RT), a `1h` bar volatility of `0.8%` (`assumed`) gives a fee-only hurdle of **`12.5%` of `1σ`** (`measured` from `0.0010 / 0.0080`), requiring `1h` IC `≥ 0.125` just to break even on single-bar turnover — **`~11.7×`** larger than the `0.0107` `1h` IC implied by an annual Sharpe of `1.0` (`measured`: `1.0 / √8760`). Meanwhile, the `168,789`-parameter Transformer (`measured`, with learned PE) is trained to fit unweighted pinball quantiles across `1.8 yr` of pre-training data (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)) that holds only **`~926` effective `24h` cross-sectional blocks** under `ρ = 0.7` (`assumed`; `measured`: `N_eff = 30/(1+29×0.7) = 1.41`). Fitting `168.8k` parameters to weak, overlapping, heavy-tailed signals almost guarantees the same outcome as the owner's prior failed models: in-sample quantile improvement, out-of-sample cost-adjusted loss.

**Cheapest Killer Test (Day 1, CPU-only, <1 hour, zero deep learning):**
Run a strictly causal **Ridge / quantile linear baseline (`14 → 21`, `315` params)** and **shallow LightGBM** vs **no-trade** and **simple momentum+funding** on the `30%` pre-training + `20%` selection slices ONLY (`50%` final sealed), preceded by a **shuffled-label / random-walk null test**. Evaluate:
1. Out-of-sample **pinball loss skill vs trailing unconditional empirical quantiles** (and **mean-return IC at `h = 1, 4, 24h`**) using **daily/3-day block bootstrap** (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)).
2. **Gross expectancy per unit turnover** vs `0.10%` fee-only RT (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)) and `0.14%–0.20%` stressed RT (`assumed`).
3. **Kill criterion:** If neither linear nor LightGBM achieves a **block-bootstrapped positive IC / pinball skill on `≥ 1` horizon AND gross alpha/turnover `> 0.10%` RT** on the first `50%` of data (before fixed costs), **STOP — do not build the Transformer, replay buffer, plasticity check, or CMA-ES**. A `169k`-param Transformer cannot create predictability absent from linear/tree baselines on `~1.4` effective assets.

---

## Component-by-Component Critique

### 1. ~170k-Parameter Causal Transformer & Sample Size

Exact parameter counts (`14` inputs, `21` outputs, `W = 256` window; `sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)), computed with and without learned positional embeddings (`measured`):

| Variant | Layers / `d_model` / `d_ff` | No Learned PE | With Learned PE (`256 × d`) | Monograph Claim (`sourced`) | Params / `N_eff` (`1h` / `4h` / `24h`, pre-train `1.8y`, `ρ=0.7`) |
| --- | --- | ---: | ---: | ---: | --- |
| Linear (`14 → 21`) | — | `315` (`measured`) | — | — | `0.01` / `0.06` / `0.34` (`measured`) |
| Small Transformer | `2 / 32 / 128` | `26,645` (`measured`) | `34,837` (`measured`) | `~35,000` | `1.57` / `6.27` / `37.6` (`measured`) |
| Medium (default) | `3 / 64 / 256` | `152,405` (`measured`) | `168,789` (`measured`) | `~170,000` | `7.59` / `30.4` / `182.3` (`measured`) |
| Large Transformer | `4 / 128 / 512` | `797,973` (`measured`) | `830,741` (`measured`) | `~830,000` | `37.4` / `149.5` / `897.1` (`measured`) |

- **Effective sample size illusion:** `30` coins at `ρ = 0.7` (`assumed`) equal `N_eff = 1.41` independent assets (`measured`; `1.94` at `ρ = 0.5`, `1.24` at `ρ = 0.8`). Over `1.8 yr` (`15,779h`, `sourced` share), that leaves **`22,224` (`1h`), `5,556` (`4h`), and `926` (`24h`)** effective observations (`measured`). For the extreme `q_0.02` tail, pre-training contains only **`444` (`1h`), `111` (`4h`), and `19` (`24h`)** effective tail events (`measured`).
- **Overparameterization by orders of magnitude:** Default `168,789` params represent **`536×`** the capacity of a `14 → 21` linear model (`measured`). Even the `35k` "Small" model exceeds `1` parameter per effective `1h` observation and carries **`37.6` params per effective `24h` observation** (`measured`).
- **Unnecessary temporal capacity:** Self-attention over `256` hourly bars (`10.7 d`, `sourced`) computes `O(W²)` pairwise token interactions when the 14 features already encode `1h`, `4h`, `24h` returns and `7d` volume ratio (`sourced`). Per Zeng et al. (2022) cited in the monograph, linear projections often beat Transformers on noisy time series.
- **Hidden coin-identity & universe leakage risk:** Removing coin ID prevents explicit memorization (`sourced`), but **`BTC` 1h/24h returns + funding level + hour-of-day** remain shared; a `169k` model can easily memorize macro regime fingerprints (e.g., 2021 bull vs 2022 crash) rather than generalizable alpha.
- **Train-vs-live mismatch:** Training/eval uses `30` coins (`sourced`), live execution on `100 USDT` fits only `3–5` coins (`sourced` constraint: `20.00–33.33 USDT/coin` vs `3.33 USDT/coin` at `30` coins, `measured`). Moving from `N = 30` to `N = 3–5` concentrates single-name variance **`6.0×–10.0×`** (`measured`) and breaks `1/N` portfolio scaling (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)).

### 2. The 14 Inputs

- **Collinearity & redundancy:** Returns (`1h, 4h, 24h`), candle shape (`body, 2 wicks`), and `BTC` (`1h, 24h`) account for `8 / 14` inputs (`57.1%`, `sourced`/`measured`) — all linear/piecewise-linear transforms of recent OHLC. Because `N_eff ≈ 1.4` (`measured` at `ρ = 0.7`), altcoin `1h/24h` returns are heavily collinear with `BTC` `1h/24h` returns.
- **Missing proven perpetual microstructure signals:** No cross-sectional relative-strength rank (alt vs BTC residual), no realized-vs-implied basis/premium-index feature (even though premium index archive exists; `sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)), no funding **change / z-score** (raw rate mixes carry regime with crowding), no volume-price sign interaction (signed volume / taker buy ratio).
- **Hard clipping at `[-5, +5]`** (`sourced`): destroys magnitude precisely during liquidations/crashes (`> 5σ`), where crypto perpetual funding reversals and mean-reversion/momentum regimes concentrate.
- **Scaling & staleness hazard:** If `σ_t` (`sourced`) uses a fast window during crashes, normalized inputs shrink right when vol spikes; if slow, inputs clip at `±5` for days. Neither window length is specified in the monograph.
- **Pre-processing test needed:** Compute variance inflation factor (VIF) and univariate IC of all `14` features + candidate basis/funding-zscore features on the `30%` pre-training slice before feeding any nonlinear model.

### 3. Pinball Quantile Loss + Fixed `ω` Mean Extraction

- **Loss-objective misalignment:** Pinball loss (`L_tahmin`, `sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)) weights **all `3` horizons and `7` quantiles equally** (`1/21` each, `measured`), spending `~85%` of capacity modeling symmetric conditional scale and middle quantiles (`q_0.10–q_0.90`) that are dominated by volatility clustering, while trading PnL depends almost solely on **conditional mean skewness (`μ_{t,h}`)** net of `0.10%+` fees (`sourced`). A model can beat baselines on pinball loss purely by slightly sharper **volatility calibration** with **zero directional edge (`IC = 0`)**.
- **Exact identity of `ω`:** The monograph's `ω = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)` matches the **exact clamped trapezoidal rule** over `τ = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)` on `[0, 1]` (`measured`: `w_0 = 0.02 + 0.04 = 0.060`, `w_1 = 0.115`, `w_2 = 0.200`, `w_3 = 0.250`, etc.; `∑ω = 1.000`). This formally confirms **all probability mass below `q_0.02` and above `q_0.98` is clamped flat**.
- **Catastrophic tail-mean bias under asymmetric jumps:** Test case (`measured` via Acklam inverse-normal): `99% N(0, 1)` + `1%` crash at `-10σ` (`assumed` stylized perp liquidation event):
  - True conditional mean = **`-0.1000σ`** (`measured`).
  - `q_0.02` shifts only from `-2.054σ` to **`-2.323σ`** (`Δ = -0.269σ`, `measured`).
  - Extracted `ω · q` = **`-0.0328σ`** — **missing `67.2%` of the expected crash loss** (`5.4 bps/bar` hidden drag at `σ_1h = 0.8%`, `measured`).
  - Conversely, a `2%` crash at `-6σ` moves `q_0.02` sharply and with `ω_0 = 0.06` can **over-count** the point mass near `2%`.
- **Underestimated risk denominator `s_t`:** `s_t = σ_t ∑ w_h (q^{0.90} - q^{0.10}) / 2.56` (`sourced`) is calibrated to Gaussian tails. Under `t(df = 4)` (`assumed`), `s_t / σ_true = 0.847` (`1.39×` variance understatement, `measured`); under `t(df = 3)` (`assumed`), `s_t / σ_true = 0.739` (`1.83×` variance understatement, `measured`). Because `ã_t = e_t / (m_t γ s_t²)`, tail kurtosis directly **oversizes positions** until `m_t` clamps them.
- **No-crossing parameterization caveat:** Enforcing median + positive softplus increments guarantees monotonicity (`sourced`), but couples gradient variance across all upper/lower quantiles whenever the median prediction jitters.
- **Better alternative (if ML earns its place):** Predict **mean return (Huber/MSE on volatility-scaled excess return `r - f`)** separately from **conditional scale (`log|r|` or GARCH/EWMA `σ_t`)**, or compare pinball+`ω` directly against direct conditional-mean regression and asymmetric/Student-t NLL.

### 4. Continual Learning vs Weekly From-Scratch vs Frozen Twin

| Regime | Update Cadence (`sourced`) | Mean Weight Lag | Strength | Primary Failure Mode |
| --- | --- | --- | --- | --- |
| Frozen Twin | Once before final slice (`1×`) | Grows `0 → 1.5 yr` (`measured` avg) | Zero update noise; zero leakage; simplest | Stales across multi-year regime shifts |
| Weekly From-Scratch | Every `168h` (`~157` fits in `3.0y`, `measured`) | **`84.0h` (`3.50d`)** (`measured`) | Clean reset; zero plasticity loss; deterministic | Re-init seed variance across weeks; `~157×` compute |
| Hourly Continual + EMA `α=0.01` | Every `1h` (`26,298` steps in `3.0y`, `measured`) | **`99.0h` (`4.13d`)** (`measured`) | Smooth trajectory; low per-step compute | **Longer lag than weekly**, optimizer staleness, drift, harder debugging |

- **Mathematical defeat of the core premise:** The monograph states EMA `α = 0.01` (`sourced`) has a `~69h` half-life and `~9.5d` `10%` decay (`measured`: `68.97h` and `229.11h`), claiming weekly retraining (`3.5d` avg lag) is on a "similar timescale." In fact, the **mean lag of EMA `α = 0.01` is `(1 - α) / α = 99.0h` (`4.13d`)** (`measured`) — **longer than weekly retraining's `3.50d` average lag**. Hourly continual learning therefore pays all the complexity cost (stale optimizer moments, replay sampling, rollback logic, non-reproducibility) while reacting **more slowly** on average than weekly from-scratch!
- **AdamW stale second moment:** With default `β₂ = 0.999` (`assumed` standard AdamW default), the second-moment half-life is **`692.8h` (`28.9d`)** (`measured`). Across volatility transitions, stale `v_t` dampens or amplifies hourly steps erratically, confirming why the monograph notes Adam worsens continual-learning instability (Dohare et al., 2024; `sourced`).
- **Missing baseline:** The design tests "hourly online" vs "weekly from-scratch" without testing **warm-started weekly** or **monthly/quarterly refit** (which likely matches or beats both for `24h`-horizon signals at a fraction of the noise).
- **Masked 24h label lag caveat:** Updating `1h` targets while masking `4h/24h` targets (`sourced`) biases hourly gradient magnitudes toward the **`1h` noisy horizon** (where `feeRT/σ_h = 12.5%` is worst, `measured`) unless loss normalization carefully divides by active mask count *per horizon* rather than globally.

### 5. Replay Buffer (`half-life = 30d`, `50%` Recent / `50%` Uniform)

- **Verified shares (`measured`):** At `T = 6.0 yr` (`2,191.5d`), the `50/50` mixture gives `7.63%` (`0–7d`), `18.06%` (`7–30d`), `20.12%` (`30–90d`), `54.20%` (`>90d`) — matching the monograph (`sourced`). Earlier in the run (`T = 1.8 yr` / `T = 3.0 yr`), `0–30d` share is `27.3%` / `26.4%` (`measured`).
- **Recency memorization trap:** Concentrating **`26–27%` of all gradient updates** onto the last `30 days` means repeatedly sampling **`~42` effective `24h` cross-sectional events** (`measured` at `ρ = 0.7`, `assumed`; `~0.85` effective `q_0.02` tail events!). Combined with `169k` parameters, the online model quickly memorizes last month's idiosyncratic pump/dump rather than generalizable structure.
- **Simultaneous staleness:** The other `50%` uniform draw anchors the model to past regimes (including 2021 retail mania during a 2023–2024 low-vol grind). Combined with the `99h` EMA lag, it gets the worst of both worlds: **memorizes recent noise while dragging toward old regimes**.
- **Weekly from-scratch confounder:** Giving weekly retraining the identical biased replay weights (`sourced`) hides whether performance comes from the **sampling distribution** rather than the **update rule**. Ablate uniform vs `30d` vs `90d` half-life on linear/LightGBM *first*.

### 6. Plasticity Check (Effective Rank)

- **Ambiguous signal:** Effective rank of hidden activations on a fixed validation batch (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)) is **neither necessary nor sufficient** for healthy generalization:
  - *False negative:* A network can maintain high effective rank while memorizing noise or collapsing output sensitivity (head weights shrink to zero under L2 while trunk stays full-rank).
  - *False positive:* Effective rank naturally **decreases** when a network compresses collinear features into a low-dimensional true factor — triggering an unnecessary full reset.
- **Unprincipled threshold (`< 50%` of pre-train rank):** No empirical calibration links a `50%` rank drop to out-of-sample pinball loss degradation in Transformer regressors.
- **Evaluation confound:** As the monograph admits (`sourced`), `>1` rank-triggered reset turns "continual learning" into *ad hoc retraining* — polluting the clean hourly-vs-weekly comparison. Track **gradient-to-weight update norm ratio, dead/saturated attention entropy, and rolling OOS pinball loss** instead; use rank only as a passive diagnostic.

### 7. CMA-ES Position-Rule Fitting (`5` params, weekly, rolling `12m`)

- **Objective mismatch vs charter:** `L_poz = E[(λ/2) R² - R]` (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)) is **myopic quadratic utility**, NOT **expected log growth `E[log(1 + R)]`** and does NOT enforce `P(30% DD in 12m) < 5%` (`sourced` constraint). Quadratic loss under-penalizes asymmetric left-tail crashes relative to log growth.
- **Extreme trailing-window estimation noise:** Fitting `5` free parameters (`w_1, w_4, w_24` on simplex, `γ`, `H`) every week on a rolling `12m` window faces a Sharpe **`1-SE = 1.00`** (`measured`: `1/√1.0`). Weekly CMA-ES will chase trailing `12m` realized luck — e.g., collapsing onto `w = (0, 0, 1)` (`24h` only) or sending `H → ∞` to stop trading altogether when fees eat alpha.
- **Stale-prediction non-stationarity:** Running CMA-ES over `12m` of past sequential positions (`sourced`) mixes forecasts produced by **historical weight versions `θ̄_{t-k}`** whose bias, calibration, and kurtosis differ from today's `θ̄_t`. Fitting `γ` and `H` to last year's forecast scale can mis-size today's model.
- **Simpler default:** Start with **fixed analytic rule** (`w` fixed inversely proportional to turnover/cost or equal-weighted, `γ` set by `20%` target vol, `H` fixed from realized average holding horizon) and test whether weekly CMA-ES beats fixed parameters **out-of-sample** — keep CMA-ES only if it clears block-bootstrap significance.

---

## Selection Protocol & Economic Viability Red Flags

- **Selection-slice multiple-testing wall:** On the `1.2 yr` selection slice (`20%`, `sourced`), Sharpe **`1-SE = 0.91`** (`measured`: `1/√1.2`). With `K = 20–50` trials (`sourced`), the expected maximum false Sharpe from pure noise is **`1.56–1.92`** (`measured`: `E[max Z] = 1.71–2.10` divided by `√1.2`). DSR will either reject *everything* (good safeguard, wasted effort) or pass only because of fat-tail luck; note that the monograph's `3.6σ / 3.8σ` drift thresholds and Gate 2's `0.95` Sharpe minimum (`measured`: `1.6449 / √3 = 0.950`) both assume **Gaussian i.i.d. returns**, which fail under crypto kurtosis.
- **100 USDT fixed-cost impossibility (`≤ 1×` gross):**

| Account Size (`sourced` prompt) | VPS / Infra Cost (`assumed`: `$5–$20/mo`) | Annual Fixed Drag (`measured`) | Per-Coin Capital (`3–5` coins, `≤1×` gross, `measured`) |
| ---: | ---: | ---: | ---: |
| `100 USDT` | `$60–$240/yr` | **`60.0%–240.0%/yr`** | `20.00–33.33 USDT` |
| `1,000 USDT` | `$60–$240/yr` | **`6.0%–24.0%/yr`** | `200.00–333.33 USDT` |
| `10,000 USDT` | `$60–$240/yr` | **`0.6%–2.4%/yr`** | `2,000.00–3,333.33 USDT` |

Even at a zero-cost `$0` hobby box, `30` coins on `100 USDT` (`3.33 USDT/coin`, `measured`) violates live sizing constraints; and with any paid server (`$5–$20/mo`, `assumed`), a **`100 USDT` account cannot survive mathematically** at `P(30% DD) < 5%` and `≤ 1×` gross exposure without an unrealistic `> 60%–240%/yr` return.

---

## Required Model-Comparison Ladder & Simplification Gates

Follow this strict order on pre-train (`30%`) + selection (`20%`); unlock the sealed `50%` **once** for a single winner only:

| Stage | Model | Approx. Params | Gate to Advance |
| --- | --- | ---: | --- |
| 0 | **No trade** | `0` | Baseline (`0` return, `0` DD, `0` fee) |
| 1 | **Momentum + funding rule** | `~2–4` (`assumed`) | Beats no-trade after `0.10%` RT fee (`sourced`) + spread/slippage (`assumed`) |
| 2 | **Linear model** (Ridge / Huber / quantile) | `315` (`measured`, `14→21`) | Positive OOS IC + beats unconditional quantiles via block bootstrap; gross alpha/turnover `> 0.10%` RT |
| 3 | **LightGBM** (daily or weekly refit) | Shallow trees | Beats linear on **both** Gate 1 (pinball/mean loss) AND net log growth |
| 4 | **Transformer, frozen** | `~35k` first (`measured`: `34,837`), then `~169k` | Beats LightGBM on Gate 1 across `≥ 2` sub-periods; otherwise **STOP & use LightGBM/linear** |
| 5 | **Transformer, weekly from-scratch** | Same as Stage 4 | Beats frozen twin meaningfully (proves retraining helps) |
| 6 | **Transformer, hourly continual + EMA** | Same as Stage 4 | Beats **weekly from-scratch** (proves hourly updates justify lag + complexity); otherwise drop continual learning |

**Mandatory ablations before keeping any piece:** remove replay bias (vs uniform), remove EMA (vs raw `θ_t`), replace pinball+`ω` with direct mean+scale heads, and replace weekly CMA-ES with fixed `(w, γ, H)`. Drop every component whose removal does not significantly worsen out-of-sample performance.

---

## Cheapest Diagnostic Plan (Ordered by Cost-to-Information)

1. **Leakage & synthetic sanity check (<1h CPU):** Run shuffled-label / Gaussian random walk null test + synthetic `+55%` edge test (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md)) on the **data pipeline and linear baseline** first. Any `IC ≠ 0` on null data stops everything.
2. **Data & cost audit (<2h CPU):** Verify exact Binance archive gaps, frozen delisted candles (like `SRM`, `sourced`), effective `N_eff` (actual pairwise correlation matrix on first `50%` only), actual per-coin `1–5m` post-close execution impact, and minimum order notional constraints on the top `3–5` liquid coins.
3. **Feature IC & baseline screen (<2h CPU):** Compute block-bootstrapped univariate/multivariate ICs and `h = 1, 4, 24h` turnover-adjusted gross edge for the `14` features + candidate basis/funding-change features using **Stage 1 (momentum+funding)**, **Stage 2 (linear)**, and **Stage 3 (LightGBM)** on the first `50%` (`30/20` split).
4. **Tail-mean vs pinball diagnostic (<30m CPU):** Compare `ω · q̂` against direct conditional-mean regression (Huber/Ridge) on the linear/LightGBM outputs; measure crash-window bias directly on `2021–2023` liquidation bars inside the first `50%`.
5. **Conditional decision:** Only if Stage 2 or Stage 3 clears `0.10%` fee-only RT (`sourced`) AND `0.14%–0.20%` stressed RT (`assumed`) with positive bootstrapped IC, spend GPU time training Stages 4–6 (`35k` Transformer first, `169k` only if `35k` beats LightGBM without overfitting).
