# Phase 4B Step 1 — Live arXiv Literature Review: Stop-Loss, Take-Profit, Trailing Stops, Asymmetric R:R, Fat-Tail Kelly Leverage & Exact 7-Variant Specification

**Author:** Edge Researcher  
**Date (UTC):** `2026-12-25` (`measured` session date)  
**Scope:** Research specification only (zero live orders, zero exchange keys, zero real money; **zero reads of sealed Purge Gap 2 / Final `>= 2023-12-18 00:00:00 UTC`**).  
**Number-Labeling Convention:** Every numeric value is explicitly tagged **`measured`**, **`sourced (<link>)`**, or **`assumed`**.  
**Baseline Anchor (`measured`, [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md)):** `P1_e6_base` (`acct_10k_top30`, `taker_1x`, Selection `1.181 yr`) achieved `Net Ret = +19.72%`, `Ann LogG = +0.1524/yr` (`+1.28%/mo`), `Net SR = +1.1590`, `Max DD = 10.04%`, `P(DD>=30%, 12m) = 0.05%` (`2.04%` under `ρ=1` tail shocks), `DSR(K=216) = 6.36%` (`LOW_DSR_UNVALIDATED`).

---

## 1. Live-Verified arXiv Literature Review (`export.arxiv.org/api/query`)

Every arXiv paper below was queried and verified live via `http://export.arxiv.org/api/query` on `2026-12-25` (`measured` retrieval). Exact IDs, authors, dates, and empirical takeaways come strictly from the retrieved abstracts.

### 1.1 Stop-Loss, Take-Profit, Trailing Stops & Optimal Stopping (`5` Live-Verified arXiv Papers + `1` Classic Non-arXiv Reference)

| # | arXiv ID / URL | Authors (Year) | Title | Verified Abstract Findings & Phase 4B Implication |
| :-: | --- | --- | --- | --- |
| 1 | [`1701.03960`](https://arxiv.org/abs/1701.03960) | Tim Leung, Hongzhong Zhang (2017, v2 2019) | *Optimal Trading with a Trailing Stop* | Formulates buy-then-sell with a percentage trailing stop as a double optimal stopping problem under a linear diffusion. Proves combining a **sell limit order (TP)** with a trailing stop is optimal prior to stop-out; demonstrates numerically under exponential Ornstein-Uhlenbeck (mean-reverting) dynamics. **Implication:** TP + trailing stop is mathematically optimal for mean-reverting assets, but *not* automatically optimal for persistent fat-tailed trends (where hard TP truncates the right tail). |
| 2 | [`1609.00869`](https://arxiv.org/abs/1609.00869) | Antoine Emil Zambelli (2016) | *Determining Optimal Stop-Loss Thresholds via Bayesian Analysis of Drawdown Distributions* | Highlights that stop-loss thresholds are typically chosen arbitrarily; derives systematic stop placement from Bayesian maximum-drawdown distributions to maximize expected return on an hourly trading strategy. **Implication:** Justifies volatility-scaled stops (`ATR_24`) over arbitrary fixed-% stops and cautions against ex-post threshold mining. |
| 3 | [`2006.00282`](https://arxiv.org/abs/2006.00282) | Neofytos Rodosthenous, Hongzhong Zhang (2020) | *When to sell an asset amid anxiety about drawdowns* | Models optimal selling under random discounting proportional to cumulative time spent in high drawdowns (continuous or jump paths). Proves stop-loss orders and trailing stops emerge as optimal *because of drawdown anxiety/tolerance*, distinct from pure risk-neutral/log-wealth maximization. **Implication:** Hard stops trade expected log growth for path-drawdown comfort unless strong positive autocorrelation exists. |
| 4 | [`2004.12848`](https://arxiv.org/abs/2004.12848) | Chung-Han Hsieh (2020) | *Generalization of Affine Feedback Stock Trading Results to Include Stop-Loss Orders* | Extends affine feedback trading under geometric Brownian motion (drift random walk) to incorporate stop-loss orders, deriving closed-form PnL CDF, survivability, cash-financing, and expected gain/loss lower bounds. **Implication:** Under pure GBM without positive serial correlation, stops alter payoff skew/tail-capping rather than creating free expected drift. |
| 5 | [`2604.27150`](https://arxiv.org/abs/2604.27150) | Nathan Li, Aikins Laryea, Yigit Ihlamur (2026) | *Optimal Stop-Loss and Take-Profit Parameterization for Autonomous Trading Agent Swarm* | Replays `> 900` historical crypto trades (`sourced`) across alternative SL, TP, and trailing-stop policies. Reports exit design materially affects risk-adjusted performance (favoring tighter loss limits, earlier profit capture, closer trailing protection), while warning that a purely chronological split was distorted by a single unusual regime. **Implication:** Exit rules must be tested strictly out-of-sample / pre-registered against `L1` (`R4` ablation) — never tuned to one crypto episode. |
| *ref* | *Non-arXiv peer-reviewed journal* | Kathryn M. Kaminski, Andrew W. Lo (2014) | *When Do Stop-Loss Rules Stop Losses?* (*J. Financial Markets* 18, 234–254) | (`sourced`: [RePEc](https://ideas.repec.org/a/eee/finmar/v18y2014ip234-254.html) / [HHS working paper](https://www.hhs.se/contentassets/72be8438d0e54f85b8e3e9cb2cc7c43d/klo-stop-loss.pdf); not on arXiv.) Proves simple 0/1 stop-loss rules **strictly reduce** expected return under a pure random walk (plus turnover costs), and add economic value **only** in the presence of positive serial correlation (momentum) or regime-switching flights-to-quality. **Implication:** Direct theoretical justification for testing SL/trail specifically on TSMOM (`E6`), while remaining skeptical of tight stops that whipsaw hourly crypto noise. |

### 1.2 Kelly Criterion, Fat Tails, Parameter Uncertainty & Perpetual Liquidation Cascades (`6` Live-Verified arXiv Papers)

| # | arXiv ID / URL | Authors (Year) | Title | Verified Abstract Findings & Phase 4B Implication |
| :-: | --- | --- | --- | --- |
| 6 | [`2102.04591`](https://arxiv.org/abs/2102.04591) | Zhiyong Cheng, Jun Deng, Tianyi Wang, Mei Yu (2021) | *Liquidation, Leverage and Optimal Margin in Bitcoin Futures Markets* | Applies Generalized Extreme Value (GEV) theory to BitMEX BTC perpetual futures (`sourced`): daily forced liquidations average **`3.51%`** (long) and **`1.89%`** (short) of open futures; liquidated traders used average **`60×`** leverage. To cap daily margin-call probability at **`1%`**, optimal margin is **`33%` (`3×` leverage) for longs** and **`20%` (`5×` leverage) for shorts** vs `1%` exchange minimum. Gaussian assumptions severely underestimate required margins. **Implication:** Hard empirical ceiling for testing `L2` (`3×`) and `L3` (`5×`) in Phase 4B — `> 3×` on longs violates the `1%` daily margin-call threshold under BTC tail risk alone! |
| 7 | [`1603.06183`](https://arxiv.org/abs/1603.06183) | Enzo Busseti, Ernest K. Ryu, Stephen Boyd (2016) | *Risk-Constrained Kelly Gambling* | Formulates Kelly growth maximization with an explicit probabilistic drawdown constraint, deriving a convex upper bound on drawdown probability. Shows risk-constrained sizing outperforms naive fractional Kelly at matched drawdown risk or growth rate. **Implication:** Directly grounds the council's hard objective (`max g` s.t. `P(DD>=30%, 12m) < 5%`) over blind Full/Half Kelly. |
| 8 | [`cond-mat/9808295`](https://arxiv.org/abs/cond-mat/9808295) | Sergei Maslov, Yi-Cheng Zhang (1998) | *Probability distribution of drawdowns in risky investments* | Shows the drawdown distribution from past peak capital follows a power law whose exponent hits the borderline value **`2`** at Full Kelly (`sourced`), where expected drawdown diverges. **Implication:** Full Kelly (`σ = SR`) mathematically guarantees intolerable drawdowns even with zero estimation error and Gaussian returns. |
| 9 | [`1612.07194`](https://arxiv.org/abs/1612.07194) | Mihail Turlakov (2016) | *Leverage and Uncertainty* | Derives fractional Kelly sizing in the presence of fat tails induced by subjective / model uncertainty beyond measurable risk, linking Kelly optimization to fat-tail Risk Parity. **Implication:** With `DSR(K=216) = 6.36%` (`measured`), parameter uncertainty dominates — true optimal Kelly fraction is far below naive sample `SR / σ`. |
| 10 | [`2603.13632`](https://arxiv.org/abs/2603.13632) | Umberto Cherubini (2026) | *Betting Around the Clock: Time Change and Long Term Model Risk* | Proves that under stochastic time-change (volatility-clustering / non-Gaussian) semi-martingales, naive Kelly **over-bets** and fails to maximize time-average growth rate; higher stochastic-clock variance worsens the penalty. **Implication:** Crypto's clustered vol regimes push true optimal leverage strictly *below* the GBM Kelly point `SR/σ`. |
| 11 | [`2302.13979`](https://arxiv.org/abs/2302.13979) | Jonathan Yu-Meng Li (2023) | *Wasserstein-Kelly Portfolios: A Robust Data-Driven Solution to Optimize Portfolio Growth* | Applies Wasserstein distributionally robust optimization (DRO) to Kelly sizing against estimation error, yielding a convex program with superior out-of-sample growth and stability vs plug-in Kelly. **Implication:** Reinforces heavy shrinkage below plug-in `SR = 1.159` when sizing live leverage. |
| 12 | [`2608.03616`](https://arxiv.org/abs/2608.03616) | Ramon Marc Garcia Seuma (2026) | *Measuring the engine of a liquidation cascade: subcritical branching inside a first-order transition* | Studies `7` major crypto-perpetual liquidation cascades (`2022–2025`, `sourced`). At onset, inter-asset coupling jumps **`1.6–4.4`** baseline SDs into a near-fully-ordered phase (`ρ → 1`), **`88%`** of post-onset forced selling lands in **`30 min`**, and OI clears **`25–70%`**. **Implication:** During cascades, cross-coin diversification vanishes *simultaneously* with liquidity withdrawal — leveraged multi-coin stops gap past limit prices and face correlated taker slippage. |

---

## 2. Continuous-Time Kelly Ceiling Proof vs `+10%/month` Target

### 2.1 Exact Proof of `g_max = SR^2 / 2` (Optimistic GBM Upper Bound)

Consider a continuous-time wealth process $W_t$ allocating constant risk exposure (annualized portfolio volatility $\sigma > 0$) to a strategy with annualized excess arithmetic drift $\mu$ and Sharpe ratio $\text{SR} = \mu / \sigma_0$, so $\mu_{\text{port}} = \sigma \cdot \text{SR}$ (ignoring fees, slippage, funding, fat tails, jumps, and estimation error — strictly an **upper bound** on achievable real-world growth):

$$\frac{dW_t}{W_t} = (\sigma \cdot \text{SR})\,dt + \sigma\,dB_t$$

By Itô's lemma applied to $\ln W_t$:

$$d(\ln W_t) = \left(\sigma \cdot \text{SR} - \frac{1}{2}\sigma^2\right)dt + \sigma\,dB_t \implies g(\sigma) \equiv \frac{\mathbb{E}[\ln(W_T / W_0)]}{T} = \sigma \cdot \text{SR} - \frac{1}{2}\sigma^2$$

Maximizing the concave quadratic $g(\sigma)$ over $\sigma \ge 0$:

$$\frac{\partial g}{\partial \sigma} = \text{SR} - \sigma = 0 \implies \sigma^*_{\text{Kelly}} = \text{SR}, \qquad g_{\max} = \text{SR}^2 - \frac{1}{2}\text{SR}^2 = \frac{\text{SR}^2}{2}$$

For any **fractional Kelly** multiplier $k \in (0, 1]$ ($\sigma = k \cdot \text{SR}$):

$$g(k) = \left(k - \frac{k^2}{2}\right)\text{SR}^2 = k(2 - k)\,\frac{\text{SR}^2}{2}$$

- **Full Kelly (`k = 1.00`, `σ = SR`):** $g = 1.00 \times \frac{\text{SR}^2}{2}$.
- **Half Kelly (`k = 0.50`, `σ = 0.5 SR`):** $g = 0.75 \times \frac{\text{SR}^2}{2}$.
- **Quarter Kelly (`k = 0.25`, `σ = 0.25 SR`):** $g = 0.4375 \times \frac{\text{SR}^2}{2}$.

**Exact Drawdown Identity (Optional Stopping Theorem on GBM):**  
For $L_t = \ln(W_t/W_0) = g t + \sigma B_t$ with $g > 0$, the exponential martingale $\exp(-2g L_t / \sigma^2) = (W_t/W_0)^{-\alpha}$ has exponent:

$$\alpha = \frac{2g}{\sigma^2} = \frac{2(k - \frac{1}{2}k^2)\text{SR}^2}{k^2\,\text{SR}^2} = \frac{2}{k} - 1$$

Therefore, the probability that wealth **ever** drops below $(1 - D)W_0$ from initial capital (for $D \in (0,1)$) is:

$$\mathbb{P}\!\left(\inf_{t \ge 0} W_t \le (1-D)W_0\right) = (1 - D)^{\frac{2}{k} - 1}$$

- At Full Kelly (`k = 1`, $\alpha = 1$): $\mathbb{P}(\text{drop} \ge 50\%) = \mathbf{50.0\%}$ and $\mathbb{P}(\text{drop} \ge 30\%) = \mathbf{70.0\%}$ (and the stationary ratio $M_t/W_t$ follows a power law with density exponent $\alpha + 1 = 2$, matching Maslov & Zhang [`cond-mat/9808295`](https://arxiv.org/abs/cond-mat/9808295)).
- Finite-horizon **running max drawdown** $\max_{0 \le s \le 1\text{yr}}(1 - W_s / M_s)$ is *strictly worse* than $(1-D)^{2/k - 1}$ because the peak $M_s$ ratchets upward continuously!

### 2.2 Required Sharpe Ratio vs Owner's `+10%/month` Target (`measured` Arithmetic & GBM MC)

Owner target (`assumed`): **`+10.00%/month`** compounded $\equiv (1.10)^{12} - 1 = \mathbf{+213.84\%/\text{yr}}$ simple $\equiv g_{\text{tgt}} = 12 \ln(1.10) = \mathbf{1.143722/\text{yr}}$ continuous log growth (`measured` arithmetic).  
Finite-horizon `12m` probabilities computed via `100,000`-path daily-step GBM Monte Carlo (`seed = 20260402`, `measured` simulation — **optimistic** lower bound ignoring fat tails, jumps, funding, and slippage scaling!).

| Kelly Regime | `k` | `g / g_max` | **Required `SR`** for `g = 1.1437/yr` | Req `σ` (ann.) | `P(inf W ≤ 0.7 W₀)` | `P(inf W ≤ 0.5 W₀)` | `12m P(DD≥30%)` *(GBM)* | `12m P(DD≥50%)` *(GBM)* | Med / `95p` 12m Max DD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Full Kelly (`σ = SR`)** | `1.00` | `100.0%` | **`1.5124`** | `151.2%` | `70.00%` | **`50.00%`** | **`100.00%`** | **`95.43%`** | `72.1% / 92.2%` |
| **Half Kelly (`0.5 SR`)** | `0.50` | `75.0%` | **`1.7464`** | `87.3%` | `34.30%` | `12.50%` | **`95.68%`** | **`40.81%`** | `46.8% / 70.5%` |
| **Third Kelly (`SR/3`)** | `0.333` | `55.6%` | **`2.0291`** | `67.6%` | `16.81%` | `3.12%` | *~69–75%* | — | — |
| **Quarter Kelly (`0.25 SR`)** | `0.25` | `43.8%` | **`2.2866`** | `57.2%` | `8.24%` | `0.78%` | **`48.00%`** | `3.50%` | `29.6% / 47.8%` |
| **Joint Risk-Safe GBM (`P30 ≤ 5%`)** | **`0.125`** | **`23.4%`** | **`3.1242`** *(50k verify)* | **`39.1%`** | — | — | **`4.84%`** | `~0.0%` | `18.1% / 29.9%` |
| **Fixed `σ = 0.24` (`L1` cap)** | `0.049` | `9.6%` | **`4.886`** | `24.0%` | — | — | `0.00%` | `0.00%` | — |
| **Fixed `σ = 0.20` (`P2` fat-tail safe cap)** | `0.034` | `6.8%` | **`5.819`** | `20.0%` | — | — | `0.00%` | `0.00%` | — |
| **Fixed `σ = 0.12` (`P1` base)** | `0.013` | `2.5%` | **`9.591`** | `12.0%` | — | — | `0.00%` | `0.00%` | — |

*(Note: Row "Third Kelly" omits 12m MC run; exact `P(inf)` values are exact closed-form arithmetic. Joint Risk-Safe GBM row solved by binary search and verified on `50,000` independent daily paths, `measured`.)*

### 2.3 Empirical `P1_e6_base` (`SR = 1.1590`) Under Scaled Volatility (`measured` Arithmetic & GBM MC)

Using Phase 4 Selection `P1_e6_base` **`SR = 1.1590`** (`measured`, [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md); `P2`: `SR = 1.1726` → `g_max = 0.6875/yr`, `+5.90%/mo`):

| Variant / Benchmark | `σ` | `k = σ/SR` | GBM Ceiling `g` (`/yr`) | Implied Monthly / Yearly | `12m P(DD≥30%)` *(GBM)* | `12m P(DD≥50%)` *(GBM)* | Med / `95p` 12m DD | Phase 4 **Actual Fat-Tail** `P(DD≥30%)` |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | --- |
| `P1_e6_base` | `0.12` | `0.10` | `+0.1319` | `+1.11%/mo` / `+14.1%` | `0.02%` | `0.00%` | `8.8% / 16.6%` | `0.05%` base / `2.04%` `ρ=1` (`measured`) |
| `P2_e6_volcal_pretrain` | `0.20` | `0.17` | `+0.2118` | `+1.78%/mo` / `+23.6%` | `2.02%` | `0.00%` | `14.4% / 26.2%` | `3.15%` base / **`23.65%`** `ρ=1` (`measured`) |
| **GBM `P30 = 5%` safe ceiling** | **`0.2334`** | **`0.201`** | **`+0.2433`** | **`+2.05%/mo` / `+27.6%`** | **`5.00%`** | `~0.02%` | — | *violates `<5%` under `ρ=1` fat tails* |
| **`L1_e6_lev2x_s24`** | `0.24` | `0.21` | `+0.2494` | `+2.10%/mo` / `+28.3%` | `5.89%` | `0.03%` | `17.0% / 30.8%` | *to be measured in Step 2* |
| **`L2_e6_lev3x_s36`** | `0.36` | `0.31` | `+0.3524` | `+2.98%/mo` / `+42.3%` | **`29.23%`** | `1.42%` | `24.8% / 43.0%` | *to be measured in Step 2* |
| Half Kelly (`0.5 SR`) | `0.5795` | `0.50` | `+0.5037` | `+4.29%/mo` / `+65.5%` | **`76.97%`** | **`18.13%`** | `37.7% / 60.7%` | *to be measured (~`L3`)* |
| **`L3_e6_lev5x_s60`** | `0.60` | `0.52` | `+0.5154` | `+4.39%/mo` / `+67.4%` | **`80.07%`** | **`20.78%`** | `38.8% / 62.3%` | *to be measured in Step 2* |
| **Full Kelly (`g_max = SR²/2`)** | `1.1590` | `1.00` | **`+0.6716`** | **`+5.76%/mo` / `+95.7%`** | **`99.94%`** | **`84.78%`** | `64.5% / 87.4%` | *catastrophic ruin / liquidation* |

> **Hard Mathematical Verdict:** Even at **infinite-risk Full Kelly (`σ = 115.9%`)** with **zero fat tails, zero liquidation, zero added slippage/funding, and certainty that `SR = 1.159` is real** (in reality `DSR(216) = 6.36%`, `measured`), **`E6` hits a hard ceiling of `+5.76%/mo` (`g_max = 0.6716/yr`) — `41.3%` BELOW the owner's `+10%/mo` (`1.1437/yr`) target!** Reaching `+10%/mo` *while keeping `P(DD>=30%, 12m) < 5%`* requires **`SR ≥ 3.12`** under optimistic GBM, and **`SR ≈ 5.8–9.6`** under real crypto fat-tail `σ = 0.12–0.20` caps — **`2.7×` to `8.3×` higher** than `E6`'s observed `1.16`.

*(Note on `P1` actual vs GBM: `P1` realized `g = +0.1524/yr` vs GBM `+0.1319/yr` at `σ=0.12` because Selection `E6` realized slightly different vol/skew and positive convexity; under leverage, cost drag scales proportionally with gross/turnover, eroding net `SR` as `σ_target` rises.)*

---

## 3. Binance USDS-M Futures Tier 1 Maintenance Margin Rate (`MMR`)

Verified via Binance official documentation (`search_web(domain="binance.com")`):
- **Official FAQ:** [Leverage and Margin of USDS-M Futures (Binance Support FAQ `360033162192`)](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192) (`sourced`)
- **Live Tier Table (dynamic — Binance updates brackets with market volatility):** [Binance Futures Leverage & Margin Table](https://www.binance.com/en/futures/trading-rules/leverage-margin) (`sourced`)
- **Maintenance Margin Formula** (`sourced`, Binance FAQ):
  $$\text{MM} = (\text{Position Notional} \times \text{MMR}) - \text{Maintenance Amount}$$

| Contract Tier | Typical Tier 1 Bracket | Tier 1 `MMR` | Source Status | Phase 4B Backtest Conservative `MMR` (`assumed`) |
| --- | --- | :---: | --- | :---: |
| **`BTCUSDT`** | `0 – 50,000 USDT` *(Tier 2: `0.50%`)* | **`0.40%`** | `sourced` ([binance.com announcements/docs](https://www.binance.com/en/futures/trading-rules/leverage-margin)) | **`0.005` (`0.50%`)** |
| **`ETHUSDT`** | Base Tier 1 | **`0.40% – 0.50%`** | `sourced` ([binance.com FAQ `360033162192`](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192)) | **`0.005` (`0.50%`)** |
| **Liquid Alts (`SOLUSDT`, `DOGEUSDT`, `BNBUSDT`, `XRPUSDT`, top-30)** | Small notional Tier 1 (`≤ 50k–80k USDT` typical) | **`0.50% – 1.00%`** *(`SOLUSDT` `0.50%`, `DOGEUSDT` `0.65%`, mid-cap alts `1.00%+`)* | `sourced` (Binance FAQ + tier guide snippets; verify live before any prod spec) | **`0.010` (`1.00%`)** |

**Exact Phase 4B Hourly Cross-Margin Liquidation Check (conservative, `Maintenance Amount = 0`, `assumed`):**  
On every hourly bar $u$, compute `MM_u = sum_i |Q_{i,u}| * P_{i,u} * MMR_i` (worst-case using bar adverse extremes `L_{i,u}` for longs, `H_{i,u}` for shorts as diagnostic; mark-to-market close `C_{i,u}` for primary check). If `Equity_u <= MM_u`:
- Flag **`liquidated = True`**, force-close ALL open positions at market taker cost (`taker_fee + half_spread + base_slip + k_vol * sigma_1h` + optional `50 bps` liquidation-clearance penalty sensitivity, `assumed`), zero remaining equity floor (`max(0.0, equity)`), and halt trading for the rest of the slice.
- External **`-25.0%` UTC daily-loss breaker** runs **outside** every model before/alongside the liquidation check!

---

## 4. Economic Rationale (Who Is on the Losing Side & Why Edge Persists — or Fails)

- **Underlying `E6` TSMOM alpha (`L1`–`L3`):** Counterparty consists of anchored/slow-reacting discretionary traders, hedging flows, and short-term mean-reversion liquidity providers absorbing directional institutional/retail capital waves over `3d–30d` horizons. Scaling leverage (`2×`, `3×`, `5×`) does **not** create new alpha — it scales both drift **and** quadratic variance drag (`-0.5 σ²`), linear taker/funding drag, and correlated cascade liquidation risk (`2608.03616`).
- **Hard `2R:1R` / `3R:1R` TP/SL (`R1`, `R2`):** Attempts to monetize asymmetric payoff convexity against stop-hunted breakout traders and lagged trend chasers. **Failure mode:** Crypto `1h–4h` returns are fat-tailed and positively skewed *during trends*; a hard TP (`2R` or `3R`) truncates the exact right-tail outliers that drive TSMOM profit, while a tight `1R = 2.0 * ATR_24` stop pays taker spread + slippage during routine whipsaws (`Kaminski & Lo 2014`).
- **Chandelier Trailing Stop (`R3`, `R4`):** Preserves unbounded right-tail upside while cutting reversal giveback when momentum collapses (forced deleveraging cascades). `R4` vs `L1` is a **clean controlled ablation** answering whether hard trailing exits add or destroy net log growth on `E6` at `2×` leverage after taker exit fees.

---

## 5. Exact Unambiguous Causal Mathematical Formulas — ALL `7` Phase 4B Variants

### 5.1 Shared Causal Primitives (Strictly `≤ t` Close Information; Fills at `t+1`)

Inherited verbatim from [run_phase2_round2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round2.py) and [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md) (`zero OI`, `zero look-ahead`):
- **Log return:** $r_{i,t} = \ln(C_{i,t}/C_{i,t-1})$ (masked `NaN` on frozen / cross-epoch / missing bars).
- **Multi-horizon `E6` signal** (valid iff all `L ∈ {72, 168, 336, 720}` valid in same `contract_epoch` with `>= 80%` non-frozen bars, `sigma_720 > 0`, finite `sigma_ann`):
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{72,\,168,\,336,\,720\}} \tanh\!\left(z^{(L)}_{i,t}\right) \in (-1, 1)$$
- **Annualized vol floor:** $\sigma^{\text{ann}}_{i,t} = \max(\sigma_{i,t}(720)\sqrt{8760},\; 0.10)$.
- **Shrinkage covariance (`λ_cov = 0.10`, `720h` window, `min_periods = 24`):**
  $$\Sigma_t^{(0.10)} = 8760 \cdot \left(0.90\,S_t + 0.10\,\text{diag}(S_t)\right)$$
  symmetrized and min-eigenvalue floored at `1e-12`.
- **Parameterized `VolNorm` operator (`G_max ∈ {2.0, 3.0, 5.0}`):**
  $$\hat{\sigma}_{\text{port}}(w_{\text{raw}}) = \sqrt{\max\!\left(w_{\text{raw}}^T \Sigma_t^{(0.10)} w_{\text{raw}},\; 0\right)}, \qquad s_{\text{vol}} = \min\!\left(\frac{\sigma_{\text{target}}}{\max(\hat{\sigma}_{\text{port}},\, 10^{-8})},\; \frac{G_{\max}}{\max(\sum_i |w_{\text{raw},i}|,\, 10^{-8})}\right)$$
  $$w_{\text{tgt}} = \begin{cases} s_{\text{vol}} \cdot w_{\text{raw}}, & \sum_i |w_{\text{raw},i}| > 10^{-12} \\ \mathbf{0}, & \text{otherwise} \end{cases}$$
- **Scale-invariant no-trade buffer (`κ_b = 4.0`, `assumed`):**
  $$\delta_{i,t}(\sigma_{\text{target}}) = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(4.0 \cdot c_{\text{RT},i,t}^{1/3} \cdot \sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
  Numeric check at `c_RT = 0.0025` (`25 bps`, `measured` arithmetic): `0.1321` (`σ=0.12`), `0.2097` (`σ=0.24`), `0.2747` (`σ=0.36`), `0.3862` (`σ=0.60`) — all strictly inside `[0.10, 0.40]`! Execute coin `i` iff `|w_tgt_i - w_cur_i| > δ_{i,t}` OR `w_tgt_i == 0` OR (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > δ_{i,t}`).
- **Causal `ATR_24` (stateless SMA-24 of True Range, zero Wilder initialization drift):**
  $$\text{TR}_{i,u} = \max\!\left(H_{i,u} - L_{i,u},\; |H_{i,u} - C_{i,u-1}|,\; |L_{i,u} - C_{i,u-1}|\right), \qquad \text{ATR}_{24,i,t} = \frac{1}{|V_{i,t}|}\sum_{u \in V_{i,t}} \text{TR}_{i,u}$$
  where $V_{i,t} \subseteq [t-23..t]$ are non-frozen bars in the **same `contract_epoch`** as bar `t` (with valid `C_{i,u-1}` in same epoch). Require `|V_{i,t}| >= 18` and `ATR_{24,i,t} > 0`, else coin `i` is ineligible for new entries / keeps previous valid `ATR_24` for existing stops.
- **Conservative Intrabar Stop/TP Fill Convention (zero favorable OHLC look-ahead!):**
  On every hourly bar `u` strictly *after* entry fill bar (`u >= t_entry + 2` for a signal at `t_entry` filled at `p_bar_5m[t_entry + 1]`):
  1. **Causal stop threshold fixed BEFORE bar `u` opens** (uses `<= u-1` data only!).
  2. **Gap-through check at `open_u`:** If Long and `open_u <= stop_u` → fill at `open_u` (SL); if Short and `open_u >= stop_u` → fill at `open_u` (SL). If Long and `open_u >= tp_u` → fill at `open_u` (TP); if Short and `open_u <= tp_u` → fill at `open_u` (TP).
  3. **Worst-case `SL-first` intrabar touch:** If Long and `low_u <= stop_u` → trigger SL at `stop_u` (even if `high_u >= tp_u`!). Else if Long and `high_u >= tp_u` → trigger TP at `tp_u`. Symmetric for Short (`high_u >= stop_u` first, then `low_u <= tp_u`).
  4. **Exit execution cost:** ALL stop-loss, trailing-stop, and break/liquidation exits pay **full taker cost** (`taker_fee + half_spread + base_slip + k_vol * sigma_1h` of bar `u`, scaled by cost multiplier `m`). Primary TP fills also pay taker cost (`taker_1x`; optionally note maker-TP sensitivity separately).
  5. **Re-entry lockout:** Any coin stopped/TP'd out on bar `u` is flattened to `w_i = 0` immediately and **locked out until the next `00:00Z` rebalance** (prevents same-day intrabar churn!).
- **Global safety checks on ALL 7 variants (every hour `u`):** Forced taker closes on delistings, `*SETTLED` epoch exits, halts (`>= 24h`), or monthly universe exits; external **`-25.0%` UTC daily-loss breaker**; **hourly cross-margin liquidation check** (`MMR = 0.005` BTC/ETH, `0.010` alts, `assumed`). Also record `G_max_trade`, `G_max_hourly`, `min_margin_ratio`, `liquidated`, and `breaker_fired`.

---

### 5.2 Leveraged `E6` Variants (`L1`–`L3`)

Rebalance cadence: **Daily `00:00 UTC`** (forced closes / breaker / liquidation checked hourly). Raw weights: `w_raw_{i,t} = s_{i,t} / sigma_ann_{i,t}`.

| Variant ID | `σ_target` | Max Trade-Time Gross `G_max` | Buffer `δ_{i,t}` | Exact Sizing Rule |
| --- | ---: | ---: | --- | --- |
| **`L1_e6_lev2x_s24`** | **`0.24`** | **`2.0×`** | `δ_{i,t}(0.24)` | `w_tgt = VolNorm(w_raw, Σ_t^{(0.10)}, σ_target=0.24, G_max=2.0)` + buffer + `Decimal` floor |
| **`L2_e6_lev3x_s36`** | **`0.36`** | **`3.0×`** | `δ_{i,t}(0.36)` | `w_tgt = VolNorm(w_raw, Σ_t^{(0.10)}, σ_target=0.36, G_max=3.0)` + buffer + `Decimal` floor |
| **`L3_e6_lev5x_s60`** | **`0.60`** | **`5.0×`** | `δ_{i,t}(0.60)` | `w_tgt = VolNorm(w_raw, Σ_t^{(0.10)}, σ_target=0.60, G_max=5.0)` + buffer + `Decimal` floor |

*Note:* Post-`Decimal` rounding check enforces $\sum_i |w_i| \le G_{\max} + 10^{-12}$ at trade time (no-leverage override **intentionally** raised to `G_max` strictly for Phase 4B research testing). Track funding drag (`funding_per_h` charged on full notional `Q_i`), hourly MTM gross drift, and margin ratio continuously.

---

### 5.3 Discrete Asymmetric R:R TSMOM Variants (`R1`–`R3`)

**Identical entry & position-sizing engine for `R1`, `R2`, and `R3`** (zero parameter tuning):
- **Signal & Entry Trigger (`00:00 UTC` bar `t` close, flat coins only, 1 position per coin, no pyramiding):**
  Coin `i` enters iff:
  1. Currently flat (`pos_i == 0`), AND
  2. In active universe (`top30_pit` / `alt5_pit_nosurv`), `tradable`, non-frozen, `can_hold_next`, AND
  3. Valid `E6` signal $s_{i,t}$ AND valid $\text{ATR}_{24,i,t} > 0$ (`|V_{i,t}| >= 18`), AND
  4. **`|s_{i,t}| >= 0.50`** (`assumed` threshold).
  - Entry direction: $d_i = \operatorname{sign}(s_{i,t}) \in \{+1, -1\}$.
  - Fill price: $P^{\text{entry}}_i = P^{\text{bar}}_{i,t+1}$ (`p_bar_5m[t+1]`).
  - **Unit risk distance (`1R`, frozen at entry!):**
    $$1R_i = 2.0 \cdot \text{ATR}_{24,i,t}$$
- **Exact Risk-Per-Trade Quantity Formula (`1.5%` equity risk per `1R` stop, `assumed`, strictly causal using `C_{i,t}`):**
  $$q^{\text{raw}}_i = \frac{0.015 \cdot \text{Equity}_t}{1R_i} = \frac{0.015 \cdot \text{Equity}_t}{2.0 \cdot \text{ATR}_{24,i,t}}, \qquad w^{\text{raw}}_i = d_i \cdot \frac{q^{\text{raw}}_i \cdot C_{i,t}}{\text{Equity}_t} = d_i \cdot \frac{0.015 \cdot C_{i,t}}{2.0 \cdot \text{ATR}_{24,i,t}}$$
  *(Sizing intuition, `measured` arithmetic: at `ATR_24/C = 0.5%`, `w_raw = 1.500×`; at `1.0%`, `0.750×`; at `1.5%`, `0.500×`; at `2.0%`, `0.375×`; at `3.0%`, `0.250×`. Thus `G_max = 3.0×` binds whenever `~4–8` signals trigger concurrently!)*
- **Portfolio `max gross <= 3.0×` Cap (priority-preserving — open trades untouched!):**
  Let $G_{\text{open}} = \sum_{j \in \text{open}} |w^{\text{cur}}_j|$ and $G_{\text{new}} = \sum_{k \in \text{new}} |w^{\text{raw}}_k|$.
  - If $G_{\text{open}} + G_{\text{new}} > 3.0$, scale **only `new` entries** uniformly by:
    $$\alpha_{\text{cap}} = \frac{\max(0.0,\; 3.0 - G_{\text{open}})}{\max(G_{\text{new}},\; 10^{-12})}, \qquad q^{\text{cap}}_k = \alpha_{\text{cap}} \cdot q^{\text{raw}}_k$$
  - Quantize $q^{\text{cap}}_k$ via `Decimal` `ROUND_FLOOR` to exchange `step_size`; reject any order violating `min_notional` / `min_qty`. Verify post-rounding $\sum_i |w_i| \le 3.0 + 10^{-12}$.
- **No signal-flip or time-stop exit inside `R1`–`R3`:** Open positions exit **only** via their SL/TP/trailing rule, forced close (delist/halt/epoch/universe exit), `25%` daily-loss breaker, or liquidation — keeping the test strictly pure on the R:R exit mechanics!

| Variant ID | Initial Stop (`SL_0`) | Take Profit (`TP`) | Trailing Update (Causal, evaluated BEFORE bar `u`, monotone ratchet!) |
| --- | --- | --- | --- |
| **`R1_tsmom_2R_1R`** | $P^{\text{entry}}_i - d_i \cdot (2.0\,\text{ATR}_{24,i,t})$ (`1R`) | $P^{\text{entry}}_i + d_i \cdot (4.0\,\text{ATR}_{24,i,t})$ (`2R`) | Fixed (no trail). |
| **`R2_tsmom_3R_1R`** | $P^{\text{entry}}_i - d_i \cdot (2.0\,\text{ATR}_{24,i,t})$ (`1R`) | $P^{\text{entry}}_i + d_i \cdot (6.0\,\text{ATR}_{24,i,t})$ (`3R`) | Fixed (no trail). |
| **`R3_tsmom_trail_1R`** | $P^{\text{entry}}_i - d_i \cdot (2.0\,\text{ATR}_{24,i,t})$ (`1R`) | **Uncapped (`∞`)** | For $u \ge t_{\text{entry}}+2$, track $HH_{u-1} = \max_{v=t_{\text{entry}}+1..u-1} H_{i,v}$ (long) / $LL_{u-1} = \min_{v=t_{\text{entry}}+1..u-1} L_{i,v}$ (short):<br>• Long: $\text{stop}_u = \max\!\left(\text{stop}_{u-1},\; HH_{u-1} - 2.5\,\text{ATR}_{24,i,u-1}\right)$<br>• Short: $\text{stop}_u = \min\!\left(\text{stop}_{u-1},\; LL_{u-1} + 2.5\,\text{ATR}_{24,i,u-1}\right)$ |

---

### 5.4 Direct Trailing-Stop Ablation on Levered `E6` (`R4`)

| Variant ID | Base Engine | Hard Trailing-Stop Overlay (Exact Causal Rule) |
| --- | --- | --- |
| **`R4_e6_lev2x_trail`** | Identical to **`L1_e6_lev2x_s24`** (`σ_target = 0.24`, `G_max = 2.0×`, `Σ_t^{(0.10)}`, `κ_b = 4.0`, daily `00:00Z` rebalance). | Every open position (`d_i = sign(w_cur_i)`) maintains a monotone causal Chandelier stop:<br>• **Init** at new entry or sign flip (filled at $P^{\text{entry}}_i = P^{\text{bar}}_{i,t+1}$): $\text{stop}_0 = P^{\text{entry}}_i - d_i \cdot 2.5\,\text{ATR}_{24,i,t}$, $HH = P^{\text{entry}}_i$ / $LL = P^{\text{entry}}_i$. *(Do **not** reset on same-side rebalance nudges!)*<br>• **Hourly update** (before testing bar $u$, $u \ge t_{\text{entry}}+2$):<br>&nbsp;&nbsp;Long: $HH_{u-1} = \max(HH_{u-2}, H_{i,u-1})$, $\text{stop}_u = \max(\text{stop}_{u-1},\; HH_{u-1} - 2.5\,\text{ATR}_{24,i,u-1})$.<br>&nbsp;&nbsp;Short: $LL_{u-1} = \min(LL_{u-2}, L_{i,u-1})$, $\text{stop}_u = \min(\text{stop}_{u-1},\; LL_{u-1} + 2.5\,\text{ATR}_{24,i,u-1})$.<br>• **Trigger (gap-aware, taker cost):** If breached on bar $u$, flatten **100%** of coin `i` (`w_i = 0`) and set `stopped_out_lock[i] = True`. Lock persists until the **next `00:00Z` rebalance**, where it clears and `E6` may re-enter if still eligible. |

**Direct Scientific Hypothesis:** Comparing **`R4_e6_lev2x_trail − L1_e6_lev2x_s24`** (paired `168h` circular block-bootstrap diff on `ΔLogG`, `ΔNSR`, `ΔMaxDD`, `ΔP(DD≥30%)`, `ΔTurnover`) cleanly isolates whether adding a hard `2.5 * ATR_24` trailing stop **helps or hurts** `E6` at `2×` leverage after taker exit friction.

---

## 6. Accounting & Next-Step Preregistration Checklist (Zero Peeking!)

- **Sealed slice invariant:** Every Phase 4B run **MUST** call `assert_unsealed(...)` (`max(open_time_ms) < 1702857600000`, `2023-12-18 00:00:00 UTC`).
- **Multiple-testing accounting:** `trials.parquet` enters Phase 4B with `K_nominal = 216` (`2,997` data rows, `measured` [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md)); adding `7` Phase 4B candidates across primary tracks/cost regimes MUST increment `K_nominal` monotonically (never reset!).
- **Account tracks:** Run independently on `acct_10k_top30` (primary), `acct_1k_top30`, and `acct_100_alt5_nosurv` (`Decimal` `ROUND_FLOOR` + liquidation check + external `25%` daily-loss breaker).
- **Mandatory stress checks for Phase 4B:** `taker_1x`, `taker_2x`, `taker_3x`, `+1h` delayed entry fills, `ρ = 1.0` tail-shock `10,000`-path `P(DD>=30%, 12m)` MC, and `50 bps` liquidation clearance penalty check.
- **No-promise honesty note:** Finding that **`L1`–`L3` violate `P(DD>=30%, 12m) < 5%`** and/or that **`R1`–`R4` lose to `P1_e6_base` / `P0_no_trade`** is a **valid, successful scientific result** — never loosen the `5%` DD constraint or hide negative trials.
