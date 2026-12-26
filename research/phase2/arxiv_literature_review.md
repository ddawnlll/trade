# Phase 2 arXiv Literature Review & Candidate Edge Specifications

**Owner:** Edge Researcher  
**Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Market:** Binance USDT-M Perpetual Futures (`<= 1.0×` gross equity, no leverage; VIP 0 all-taker floor `5.0 bps/side` = `10.0 bps` RT, `sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule); `10–15 bps` RT cost band with spread/slippage, `assumed` base case; stress `20–30 bps` RT, `assumed`)  
**Capital Tracks:** Primary `ACCOUNT_SIZE_USDT = 100` (alt-only `N=3–5`, quantized min order `<= $6.00`, `$0/mo` local PC baseline + `$2/$5/$10/$20/mo` infra sensitivity), alongside `1,000` and `10,000` USDT and `N=30` research universe (`sourced`: [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md#L16-L24)).  
**Data Constraint (v1):** Strictly `1h`/`5m` OHLCV, `fundingRate` (`funding_per_h`, `time_to_next_funding`), `markPriceKlines/1h`, and `premiumIndexKlines/1h` — **NO Open Interest (`OI`) in v1** (excluded due to `51.54%` missing Pre-training coverage, `measured`: [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md#L62)).  
**Seal Rule:** Unsealed research window ONLY (`2021-01-01` – `2023-12-17`; Pre-training `2021-01-01..2022-10-10`, Gap 1 `2022-10-11`, Selection `2022-10-12..2023-12-17`; `25h` open-time purge gap, last valid `h=24` `open_time = 2023-12-16 22:00 UTC`, `measured`: [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md#L33-L41)). **Final slice (`>= 2023-12-18 00:00 UTC`) remains strictly sealed.**

**Verification Method:** `28` papers verified live via `https://export.arxiv.org/api/query` (`2026-12-25`, full XML metadata + abstracts read; `27` in the Pillar 1–5 tables + `2609.04917` contextual review) and `1` paper (`1204.6488`) verified via `search_web(domain="arxiv.org")` (`2026-12-25`, abstract summary retrieved) = **`29` unique verified arXiv papers**, plus `2` non-arXiv classic journal/NBER anchors referenced qualitatively only (zero unverified figures).  
**Number Labeling:** Every numeric claim is tagged **`measured`** (computed/verified in workspace or exact arithmetic), **`sourced (<link>)`** (from verified arXiv abstract/API/official doc), or **`assumed`** (design parameter, turnover estimate, or cost scenario).

---

## 1. Verified arXiv Literature Table (`28` Tabulated + `1` Contextual = `29` Verified Papers Across `5` Pillars)

> **Important Epistemic Flag:** Numbers cited in paper abstracts are tagged `sourced (arXiv:<id>)`. Preprints with unusually high reported Sharpe ratios (`2009.12155`, `2602.11708`) are treated as **un-audited hypotheses**, NOT expectations — directly motivated by the `2611.01951` CTREND audit finding that bug/timing fixes flipped net weekly return from `+2.93%` to `-0.87%`.

### Pillar 1 — Perpetual Futures Funding Rates, Basis & Carry Arbitrage (`5` Verified Papers)

| arXiv ID | Year (Pub/Upd) | Authors & Title | Exact URL | Key Quantitative / Structural Takeaway | Limitation / Cost Caveat |
| --- | --- | --- | --- | --- | --- |
| `2212.06888v7` | `2022` / upd `2026` | He, Manela, Ross, von Wachter — *Fundamentals of Perpetual Futures* | https://arxiv.org/abs/2212.06888 | Derives frictionless no-arbitrage pricing and trading-cost bounds for perps without expiry; empirically finds crypto deviations are larger than FX carry, comove across coins, **diminish over time**, and implied arbitrage yields high Sharpe (`sourced`: [arXiv:2212.06888](https://arxiv.org/abs/2212.06888)). | Classic cash-and-carry needs spot+perp legs (`2×` leg fees, capital split). Diminishing mispricing over time implies lower forward yield than early-sample history. |
| `2310.11771v2` | `2023` / upd `2024` | Ackerer, Hugonnier, Jermann — *Perpetual Futures Pricing* | https://arxiv.org/abs/2310.11771 | Closed-form no-arbitrage prices for linear, inverse, and quanto perps: perp price equals risk-neutral expectation of spot sampled at a **random time reflecting anchoring intensity** (`sourced`: [arXiv:2310.11771](https://arxiv.org/abs/2310.11771)). | Theoretical frictionless replication; real-world discrete `8h`/`4h`/`2h` funding settlements and basis blowouts break continuous hedging. |
| `2506.08573v1` | `2025` | Kim & Park — *Designing funding rates for perpetual futures in cryptocurrency markets* | https://arxiv.org/abs/2506.08573 | Uses path-dependent infinite-horizon BSDEs to characterize funding rules keeping perp aligned with target value; constructs issuer replicating portfolios and analyzes **path-dependent funding rates** (`sourced`: [arXiv:2506.08573](https://arxiv.org/abs/2506.08573)). | Issuer/pricing theory without empirical taker fees or altcoin liquidation risk; confirms funding rates are path-dependent, motivating lagged funding averages rather than spot snapshots. |
| `2605.11263v2` | `2026` | Lorig — *Optimal Control of the Ethena Yield-Bearing Stablecoin* | https://arxiv.org/abs/2605.11263 | Models delta-neutral carry (long stETH + short ETH perp) separating **permanent impact** (compresses basis & erodes future funding income) from **temporary impact** (execution slippage per leg); solves finite/infinite-horizon optimal sizing (`sourced`: [arXiv:2605.11263](https://arxiv.org/abs/2605.11263)). | Spot-staking leg unavailable in pure USDT-M scope; key lesson for `E3`: scaling carry too fast incurs slippage and compresses spread. |
| `2601.06084v1` | `2025` / `2026` | Badawi, Hani, Taufikin — *Who sets the range? Funding mechanics and 4h context in crypto markets* | https://arxiv.org/abs/2601.06084 | Frames perp funding as a disciplinary cost on leveraged positioning: when funding aligns with `4h` market context, price expansion persists; **when funding diverges, compression/range-bound behavior dominates** (`sourced`: [arXiv:2601.06084](https://arxiv.org/abs/2601.06084)). | Qualitative/conceptual abstract without reported out-of-sample Sharpe or t-stat; treat strictly as an economic hypothesis for `E5_mom_plus_funding`. |

### Pillar 2 — Crypto Time-Series Trend (TSMOM), Volatility & Skew Management (`6` Verified Papers)

| arXiv ID | Year (Pub/Upd) | Authors & Title | Exact URL | Key Quantitative / Structural Takeaway | Limitation / Cost Caveat |
| --- | --- | --- | --- | --- | --- |
| `2009.12155v1` | `2020` | Rozario, Holt, West, Ng — *A Decade of Evidence of Trend Following Investing in Cryptocurrencies* | https://arxiv.org/abs/2009.12155 | Reports `255%` walk-forward annualized return on early Bitcoin trend-following, commodity-like risk-adjusted behavior, and bear-market equity diversification (`sourced`: [arXiv:2009.12155](https://arxiv.org/abs/2009.12155)). | Pre-2021 infancy era (illiquid, massive secular bull drift, `1` asset). Expect severe decay in 2021–2026 competitive USDT-M perps. |
| `2602.11708v1` | `2026` | Bui & Nguyen — *Systematic Trend-Following with Adaptive Portfolio Construction: Enhancing Risk-Adjusted Alpha in Cryptocurrency Markets* | https://arxiv.org/abs/2602.11708 | `AdaptiveTrend` (`6h` bars, `150+` pairs, `2022–2024`, vol-calibrated trailing stops + rolling-SR selection + **asymmetric `70/30` long/short** exploiting crypto positive drift): reports `SR = 2.41`, `max DD = -12.7%`, `Calmar = 3.18` (`sourced`: [arXiv:2602.11708](https://arxiv.org/abs/2602.11708)). | `cs.CE` preprint; un-audited for survivorship/delisting/timing bugs (cf. `2611.01951`). `150+` pairs impossible on `$100` (`N=3–5`). Conceptually motivates testing long-biased/long-flat vs symmetric L/S. |
| `2611.01951v1` | `2026` | Wang & Pang — *The Cryptocurrency Trend Factor Revisited: Predictive Information, Portfolio Construction, and Pricing Claims* | https://arxiv.org/abs/2611.01951 | **Landmark audit of CTREND:** fixing look-ahead/settlement rules drops annualized SR `2.08 → 1.48` (gross weekly `4.07% → 4.25%`); comprehensive indicator/accounting fixes crush gross weekly `→ 0.05%`, **SR `→ 0.01`**, alpha `→ -1.38%`, and **net weekly return (lowest assumed cost) `2.93% → -0.87%`**; top-100 coins drop `2.93% → 1.00%` gross (`sourced`: [arXiv:2611.01951](https://arxiv.org/abs/2611.01951)). | Brutal warning for `E1`/`E2`: published crypto trend/factor alphas evaporate under strict causal timing, delisting handling, and trading costs. |
| `2611.04533v1` | `2026` | Bicki & Akdogan — *How market volatility responds to a preceding price trend: a lag-resolved measurement in cryptocurrencies and equities* | https://arxiv.org/abs/2611.04533 | Minute-resolution BTC/ETH (`2020–2026`): **positive leverage-like asymmetry** (trend drives future vol, NOT vice versa) peaking at **`20 min`**, decaying to half by **`~90 min`**; purely time-arrowed (`T-odd / T-even = 0.4–0.9` at `10–20 min` windows) unlike US equities (`0` detectable) (`sourced`: [arXiv:2611.04533](https://arxiv.org/abs/2611.04533)). | Tested on `3` large coins on a single venue; directly motivates **asymmetric downside-vs-upside vol scaling** (`E6_skew_asym_tsmom`) instead of lagging symmetric rolling std. |
| `2605.09123v1` | `2026` | Fanous — *The Engineering of Skew: A Path-Dependent Framework for Asymmetric Volatility Management* | https://arxiv.org/abs/2605.09123 | Formalizes recovery nonlinearity `R = 1/(1-D) - 1` and geometric drag `g ≈ μ - 0.5 σ²`; argues **symmetric vol de-risking harms rebound participation**, favoring **skew engineering** (cut downside participation more than upside) (`sourced`: [arXiv:2605.09123](https://arxiv.org/abs/2605.09123)). | Conceptual allocator framework (no Binance backtest); gives exact theoretical basis linking `E6` asymmetric sizing to our hard `P(30% DD in 12m) < 5%` constraint. |
| `2609.22612v1` | `2026` | Vera-Marun — *Asymptotic Invariance of Kelly Allocation Under Power-Law Asset Dynamics: Evidence from Bitcoin* | https://arxiv.org/abs/2609.22612 | Shows log-optimal Kelly fraction `K*(t) = (α/σ₀²) t^(2γ-1)` is time-invariant only at volatility-decay exponent `γ = 0.5`; empirically estimates BTC **`γ = 0.53 ± 0.03`** (4–9y rolling windows), while variance jumps break invariance (`sourced`: [arXiv:2609.22612](https://arxiv.org/abs/2609.22612)). | Overlapping single-asset BTC sample (sensitivity, not formal CI); warns that stationary leverage/Kelly estimates drift if crypto volatility regime shifts. |

### Pillar 3 — Crypto Cross-Sectional Momentum, Reversal, Factor Pricing & Liquidity Sorts (`5` Verified Papers)

| arXiv ID | Year (Pub/Upd) | Authors & Title | Exact URL | Key Quantitative / Structural Takeaway | Limitation / Cost Caveat |
| --- | --- | --- | --- | --- | --- |
| `1904.00890v1` | `2019` | Begušić & Kostanjčar — *Momentum and liquidity in cryptocurrencies* | https://arxiv.org/abs/1904.00890 | Bivariate momentum–liquidity sorts show **strong momentum in the *most liquid* coins** (consistent with herding), plus two long-only buckets (**illiquid losers** and **liquid winners**) beating mcap-weighted benchmark (`sourced`: [arXiv:1904.00890](https://arxiv.org/abs/1904.00890)). | Pre-2019 spot era; omits perp funding and short-side squeezes. Directly supports restricting `E2_csmom` to liquid Top-30 perps (not illiquid tails). |
| `1811.07860v2` | `2018` / upd `2019` | Kakushadze — *Cryptoasset Factor Models* | https://arxiv.org/abs/1811.07860 | Cross-sectional daily crypto factor model finds a single **dominant leading factor** driving daily returns; notes cross-sectional stat-arb requires efficient execution and shorting (`sourced`: [arXiv:1811.07860](https://arxiv.org/abs/1811.07860)). | Daily close spot data (`2018`), ignores perp borrow/funding shifts & `10–15 bps` taker costs; motivates market/BTC-beta neutralization in `E2`. |
| `2412.04263v1` | `2024` | Giller — *Correlation without Factors in Retail Cryptocurrency Markets* | https://arxiv.org/abs/2412.04263 | Measures effective degrees of freedom `N*(N)` across retail crypto assets: finds **high ~`60%` average pairwise daily correlation**, well described by an **isotropic correlation model** (not sparse multi-factor structure), stable over time (`sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263)). | Robinhood retail spot universe (narrower than Binance Top-30 perps). **Crucial implication:** `N=30` directional bets behave like `N* ≈ 1.6` independent bets (`measured` approx `1 / 0.60`), making directional DD control much harder than assumed! |
| `2608.21888v1` | `2026` | Kitron & Wengrowicz — *Short-horizon mean reversion in cryptocurrency markets: a matched cross-market measurement* | https://arxiv.org/abs/2608.21888 | **`15m` horizon, `183` Binance pairs vs `187` US stocks (`2021–2026`):** `90%` of Binance pairs exhibit significant directional reversal (vs `2.7%` US equities), concentrated after aggressive taker flow — **BUT gross edge peaks near `1.3 bp`/trade vs `5 bp` RT spot cost**! AUC gap `+0.031` (conservative `+0.011`, `95%` CI `[+0.008, +0.014]`) (`sourced`: [arXiv:2608.21888](https://arxiv.org/abs/2608.21888)). | **Direct killer of naive taker short-horizon reversal:** statistically rock-solid (`p << 0.001`, 6m holdout), yet **economically dead (`1.3 bp << 10–15 bp` RT)** for VIP 0 takers! |
| `2610.39205v1` | `2026` | Han & Qu — *Sparse Autoencoders as Implicit Diversification Regularisers for Cross-Sectional Cryptocurrency Returns* | https://arxiv.org/abs/2610.39205 | Time-ordered crypto evaluation finds sparse autoencoders lower portfolio volatility via lower asset correlations — **but do NOT beat a simple contrarian strategy on risk-adjusted return**, and learned factor identities are unstable across runs (`sourced`: [arXiv:2610.39205](https://arxiv.org/abs/2610.39205)). | Strong evidence favoring simple diversification/volatility controls over complex neural factor discovery. |

*Non-arXiv foundational anchor (qualitative reference only, verified via web search, zero unverified stats):* **Liu, Tsyvinski & Wu** (*Common Risk Factors in Cryptocurrency*, *Journal of Finance* / [NBER WP 25882](https://www.nber.org/papers/w25882)) — established the three-factor crypto pricing model (`CMKT`, `CSMB`, `CMOM`), documenting that crypto returns are priced by crypto-specific market, size, and momentum factors rather than equity factors.

### Pillar 4 — Liquidation Cascades, Microstructure Impact & Optimal No-Trade Execution (`6` Verified Papers)

| arXiv ID | Year (Pub/Upd) | Authors & Title | Exact URL | Key Quantitative / Structural Takeaway | Limitation / Cost Caveat |
| --- | --- | --- | --- | --- | --- |
| `2607.27070v1` | `2026` | Seuma — *Where does the criticality live? Early-warning signals are event-heterogeneous across seven crypto-perpetual liquidation cascades* | https://arxiv.org/abs/2607.27070 | Studies **`7` major BTC perp liquidation cascades (`2022–2025`, incl. `$19B` Oct 10, 2025)**: **no variable is event-invariant**. Price slowing-down appears in `5/7` endogenous buildups but is **silent in `2/2` exogenous tariff-shock crashes**. Only **taker order-flow variance compression** survives all events (`300`-onset placebo Fisher `p ~ 5e-6`), yet only as a population precursor — not a per-event alarm (`sourced`: [arXiv:2607.27070](https://arxiv.org/abs/2607.27070)). | **Direct warning for `E4_post_liq_reversal`:** cascades split into endogenous vs shock-driven transitions — blind knife-catching on extreme moves risks catastrophic continuation during exogenous shocks. |
| `2603.09164v1` | `2026` | Sepper — *Slippage-at-Risk (SaR): A Forward-Looking Liquidity Risk Framework for Perpetual Futures Exchanges* | https://arxiv.org/abs/2603.09164 | Proposes order-book-derived `SaR(α)` / `ESaR(α)` / `TSaR(α)` with maker-concentration penalty; validated on Hyperliquid incl. Oct 10, 2025 cascade as leading systemic-stress indicator (`sourced`: [arXiv:2603.09164](https://arxiv.org/abs/2603.09164)). | Requires L2 order-book depth (unavailable historically in Binance v1 S3 klines); confirms `RT-P0-06`'s regime-dependent `3×`/`5×` slippage multiplier during cascades. |
| `2610.21510v1` | `2026` | Adadurov, Airapetian, Chtepine et al. — *How Much Screening Buys a Second? Speed, Selection, and the Maker's Spread* | https://arxiv.org/abs/2610.21510 | Binance ETH-USDT benchmark (`Jun–Aug 2026`): **`73%` of seconds show zero price change** (highly non-Gaussian); cutting repricing cadence `12s → 1s` sheds `84.5%` of expected shock (vs `71.1%` Gaussian). In trending markets, stale makers get picked off: **with-trend fills realize effective spread `11.1 bps` worse than against-trend fills** (`sourced`: [arXiv:2610.21510](https://arxiv.org/abs/2610.21510)). | On-chain pools benchmarked vs Binance; critical takeaway for passive limit orders: naive maker execution during trends suffers **`~11 bps` adverse selection** — eroding maker fee rebates! |
| `2606.15715v2` | `2026` | Barone & Lillo — *Trading in the Sunshine or in the Shade: Market Impact and Adverse Selection on Hyperliquid* | https://arxiv.org/abs/2606.15715 | Compares `465,000` preannounced TWAP orders vs `4.3M` unannounced large perp orders on Hyperliquid: announced orders move price **`~10 bps` less during execution** and leave **`~5 bps` less permanent impact** (`sourced`: [arXiv:2606.15715](https://arxiv.org/abs/2606.15715)). | Large institutional size (irrelevant at `$100`, mildly relevant at `$10k+` altcoins), but illustrates magnitude of taker temporary+permanent impact (`5–10+ bps`) on crypto perp LOBs. |
| `1204.6488` *(web-verified)* | `2012` | Martin — *Optimal multifactor trading under proportional transaction costs* | https://arxiv.org/abs/1204.6488 | Derives optimal `DT-NT-DT` **no-trade (NT) zone** under proportional costs (contrasted with Gârleanu-Pedersen quadratic costs): **NT width scales `∝ c^(1/3) · σ_pos^(2/3)`** (faster signals need wider buffers!), and midpoint shifts `∝ width² ∝ c^(2/3)` (`sourced`: [arXiv:1204.6488](https://arxiv.org/abs/1204.6488), verified via `search_web(domain="arxiv.org")`). | Continuous diffusive approximation; exact algebraic formula for our Phase 2 cost-aware buffering rule (subject to `$6` `MIN_NOTIONAL` quantization at `$100`!). |
| `2411.07949v2` | `2024` | Ma & Smith — *Optimal two-parameter portfolio management strategy with transaction costs* | https://arxiv.org/abs/2411.07949 | Optimizes `[-1, +1]` position with (1) linear signal filter and (2) symmetric **no-trade zone** threshold: proves **removing signal autocorrelation + maintaining a no-trade zone** is locally optimal for minimizing trade frequency at fixed return (`sourced`: [arXiv:2411.07949](https://arxiv.org/abs/2411.07949)). | Single-asset, unit-position theory; directly explains why combining EMA smoothing + dead-band `b_t` cuts whipsaw turnover far better than raw signals. |

*Non-arXiv foundational anchor (qualitative reference only, verified via web search, zero unverified stats):* **Gârleanu & Pedersen (2013)** (*Dynamic Trading with Predictable Returns and Transaction Costs*, *Journal of Finance* / [NBER](https://www.nber.org/papers/w15205)) — under quadratic costs, optimal policy partially trades toward an aim portfolio blending current and expected future signals; proportional costs (`1204.6488`) convert partial tracking into discrete no-trade bands.

### Pillar 5 — Recent `2024–2026` Binance Perpetual Audits, ML Reality Checks & Deployment (`6` Verified Papers)

| arXiv ID | Year (Pub/Upd) | Authors & Title | Exact URL | Key Quantitative / Structural Takeaway | Limitation / Cost Caveat |
| --- | --- | --- | --- | --- | --- |
| `2608.25348v1` | `2026` | Zeng, Yang, Han, He — *Point-in-Time Audit Before Alpha: Public-Archive Availability and a Negative Matched-Budget Study on BTC Perpetual Futures* | https://arxiv.org/abs/2608.25348 | Audits public Binance BTCUSDT USDT-M archives: gapless `5m` OI failed (`304.6d` max); revised mask without OI kept **`727` UTC days**. Full auditor cut null false-pass rate `0.2910 → 0.0625`. **Crucially:** adaptive agent tied random search; **all holdout runs had positive IC yet NEGATIVE net Sharpe** under primary costs (`sourced`: [arXiv:2608.25348](https://arxiv.org/abs/2608.25348)). | **Mirror image of our Phase 0–1 findings** (missing OI, strict PIT audit, positive IC ≠ positive net Sharpe after costs!). Strong prior to expect negative net SR unless turnover is slashed. |
| `2607.19453v1` | `2026` | Jadouli — *Predictive Extrema, Unprofitable Policies: An AI-Assisted Audit of Candle-Based Binance Spot Timing Models* | https://arxiv.org/abs/2607.19453 | Candle-only Binance Spot ML models: `10`-pair daily selector lost **`-6.72%`** (`19` cycles, `31 bps` RT, `3W/16L`); extrema models achieved **`ROC AUC 0.874/0.896`** yet precision `0.134/0.116` and lost **`-44.30%`** (vs `-41.20%` B&H). Gross mean advantages **`11.11` & `12.21 bps` failed even `21 bps` stress**; forensic audit invalidated prior unpurged `4h` holdout. Operational verdict: **`NO_TRADE`** (`sourced`: [arXiv:2607.19453](https://arxiv.org/abs/2607.19453)). | Spot (no shorts), short `19`-cycle July window; reinforces that **high AUC on candle extrema does NOT clear taker friction**! |
| `2606.00060v1` | `2026` | Bysik & Ślepaczuk — *Machine Learning-Based Bitcoin Trading Under Transaction Costs: Evidence From Walk-Forward Forecasting* | https://arxiv.org/abs/2606.00060 | `~70,000` hourly BTC-USDT bars (`2018–2026`), `27`-fold walk-forward comparing XGBoost, LSTM, **iTransformer**: **naive sign-based strategies FAIL at `10 bps` cost**! Adding a **cost-aware execution filter** (trade only if `|forecast| > threshold`) restores profitability; best long-only XGBoost reports `>65%/yr`, `SR > 1.0`, though bootstrap shows **no formal dominance over neural nets** (`sourced`: [arXiv:2606.00060](https://arxiv.org/abs/2606.00060)). | Long-only single-asset BTC (positive secular drift helps); confirms **execution filtering beats architecture complexity** (`XGBoost ≥ iTransformer/LSTM`). |
| `2607.28577v1` | `2026` | Dutta — *Train Often, Deploy Selectively: Forward-Gated Model Replacement in Crypto Markets* | https://arxiv.org/abs/2607.28577 | **`Shadow Before Swap (SBS)`** across `48` UTC Binance weeks, `8` underlyings, `2` perp types: warm-refit challenger off-path, promote only on paired NLL gain on next week's delayed labels → cuts NLL **`-0.1472%`** vs calendar replace (`-0.0428%` vs continuous), promoting only **`114/528`** challengers (**`-78.4%`** model swaps!) (`sourced`: [arXiv:2607.28577](https://arxiv.org/abs/2607.28577)). | Probabilistic forecast improvement (`NLL`), not live net-of-fee PnL proof; directly upgrades the monograph Transformer's retraining/swap rule if ever promoted. |
| `2512.22476v3` | `2025` / upd `2026` | Deng — *AutoQuant: An Auditable Expert-System Framework for Execution-Constrained Auto-Tuning in Cryptocurrency Perpetual Futures* | https://arxiv.org/abs/2512.22476 | `BTC/ETH/SOL/AVAX` perps: fee-only/zero-cost backtests **materially inflate** performance vs fully costed (funding + slippage + strict execution timing). Two-stage screening favors **lower-drawdown / less extreme** configs over max-return configs (`sourced`: [arXiv:2512.22476](https://arxiv.org/abs/2512.22476)). | Small-account linear-cost simulation (excludes L2 market impact); aligns directly with our `RT-P0-06`/`RT-P0-08` discipline. |
| `2612.18797v1` | `2026` | Suwanphibun, Prakash, Soo — *What Can Machine Learning Learn About Bitcoin's Next-Day Direction?* | https://arxiv.org/abs/2612.18797 | `20` models (`8` families) on `25` causal Binance BTC features (`2019–2022` dev, frozen `2023–2026` OOS): **`24h` pooled AUC `0.49–0.54`, max acc `52%`, NONE beats constant log-loss**. RBF SVM drops `0.539 → 0.503`; flexible learners tie **ridge logit or `1`-variable momentum**; **funding, ETH, OI, and neural change-point detector add nothing**! Yet **`1h`/`4h` AUC = `0.54–0.56`** every quarter (`sourced`: [arXiv:2612.18797](https://arxiv.org/abs/2612.18797)). | Spot BTC single-asset (no cross-sectional altcoins). Confirms `1h/4h` predictability exists statistically but **24h+ direction is dominated by drifting up-day base rate** — high bar for the monograph's Transformer! |

*(Additional verified contextual review noted in scratch cache: [`2609.04917v1`](https://arxiv.org/abs/2609.04917) Zhu & Cai 2026 — critical AI review confirming **no general AI architecture delivers persistent, cross-regime, capacity-aware net alpha** in public literature through Aug 2026!)*

---

## 2. Cross-Cutting Quantitative Synthesis (What Actually Changes Phase 2 Design)

1. **Cost-Turnover Reality Check (`measured` arithmetic using `10–15 bps` RT cost band):**
   - Annual cost drag `D_cost = RT/yr × c_RT`. At `σ_port = 0.20` (`assumed` monograph default; note `σ ≤ 0.12–0.15` needed for `P(30% DD in 12m) < 5%` under zero-drift GBM: `2.08%` at `σ=15%`, `0.35%` at `σ=12%`, `8.88%` at `σ=20%`, `measured`: [edge_researcher.md](file:///c:/Users/lgtm/Documents/trade/research/round1/edge_researcher.md#L39)):
     - **`12 RT/yr`** (`1/mo`): `1.20%–1.80%/yr` drag → **`0.06–0.09` SR** at `σ=0.20` (`measured`).
     - **`26 RT/yr`** (`1/2wk`): `2.60%–3.90%/yr` drag → **`0.13–0.20` SR** at `σ=0.20` (`measured`).
     - **`52 RT/yr`** (`1/wk`): `5.20%–7.80%/yr` drag → **`0.26–0.39` SR** at `σ=0.20` (`measured`).
     - **`150 RT/yr`** (`~3/wk`): `15.0%–22.5%/yr` drag → **`0.75–1.13` SR** at `σ=0.20` (`measured`).
     - **`365 RT/yr`** (`1/d`): `36.5%–54.8%/yr` drag → **`1.83–2.74` SR** at `σ=0.20` (`measured`).
   - **Implication:** Phase 2 edges **MUST target `~8–50 RT/yr`**, NOT `365+ RT/yr`! Anything trading `1–4h` taker flips is mathematically dead on arrival unless gross edge/trade exceeds `15–20 bps` (contradicted by `2608.21888`'s `1.3 bp` and `2607.19453`'s `11–12 bps`).
2. **Buffer Design Principle (`1204.6488` + `2411.07949` + `2606.00060`):**
   - Replace naive sign-flipping with a **no-trade band (`Δa_min`)** scaling as `k_b · c_RT^(1/3) · σ_target^(2/3)` (or cost-threshold gate `|E[r_h]| > m · c_RT`, `m ≥ 1.5` `assumed`). For `100 USDT` (`$20` slots, quantized min `$6.00`), the exchange floor **already enforces** `|a_i| ≥ 0.30` and suppresses sub-`$6` rebalances (`measured`: [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md#L21)) — making **low-turnover multi-day signals** natively compatible with `$100`!
3. **Effective Breadth Trap (`2412.04263`):**
   - At `ρ̄ ≈ 0.60` (`sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263)), equal-weighted directional `N=30` yields effective independent bets `N* = N / (1 + (N-1)ρ̄) = 30 / 18.4 ≈ 1.63` (`measured` formula). Directional crypto portfolios (`E1`, `E5`, `E6`) carry **concentrated BTC-regime risk**, whereas beta-neutralized spreads (`E2`, `E3`, `E7`) strip out common-mode variance — **at the cost of halving raw active exposure under `<= 1.0×` gross equity** (`0.5×` long + `0.5×` short).
4. **Monograph Continual-Learning Transformer Stance (Governance Note):**
   - Across `2612.18797`, `2608.25348`, `2606.00060`, `2607.19453`, and `2609.04917`, deep/ML models on candle+funding features **consistently fail to beat simple linear/momentum baselines net of costs**. Therefore: **do NOT train the 170k-parameter Transformer until at least one low-turnover rule/linear edge (`E1`–`E7`) clears cost-adjusted screening on Pre-train + Selection**. If the Transformer is later tested, wrap retraining in **`2607.28577`'s Shadow Before Swap (SBS)** paired-NLL gate + **`2606.00060`'s cost-aware execution filter**.

---

## 3. Detailed Phase 2 Candidate Edge Specifications (`E1`–`E5` + `2` Round 2 Hypotheses)

### Common Causal Notation (Zero Look-Ahead, Zero OI, Frozen-Bar Masked)
- `C_{i,t}` = hourly close of coin `i` at bar `t` (`open_time` `t`); `r_{i,t} = ln(C_{i,t} / C_{i,t-1})` (masked `NaN` on frozen/cross-epoch bars per `RT-P0-04`/`RT-P0-10`).
- `R_{i,t}(L) = ln(C_{i,t} / C_{i,t-L}) = Σ_{k=0}^{L-1} r_{i,t-k}` = causal `L`-hour log return (`L ∈ {72, 168, 336, 720}` hours = `3d, 7d, 14d, 30d`, `assumed` standard slow lookbacks).
- `σ_{i,t}(W)` = causal rolling std (`ddof=1`) of `r_{i,·}` over past `W` active hours (default `W = 720h = 30d` or `168h = 7d`, annualized `σ^ann_{i,t} = σ_{i,t} · √8760`).
- `f_{i,t}` = realized `funding_per_h` derived via `±1,000 ms` snapped `calc_time` and `Δcalc_time` (`RT-P0-09`); `F̄_{i,t}(L) = mean(f_{i,t-L+1..t}) × 8,760` = annualized trailing funding rate.
- `p_{i,t}` = hourly close of `premiumIndexKlines/1h` (proxy for `(Perp - Index) / Index`); `m_{i,t}` = `markPriceKlines/1h` close; `b_{i,t} = ln(m_{i,t} / C_{i,t})` = mark-to-last dislocation (`basis` proxy vs spot index when combined with `p_{i,t}`).
- `V_{i,t}` = hourly base volume; `DV_{i,t} = quote_volume` (`1h`); `W_low_{i,t} = (min(O,C) - L) / (O · σ_{i,t})`, `W_up_{i,t} = (H - max(O,C)) / (O · σ_{i,t})`.
- **Execution Fill:** Delayed `P_bar_t` (`+1..+5m` post-close `1m` average), VIP 0 taker `5.0 bps/side` + spread/slippage (`1×`/`3×`/`5×` stress), `Decimal` floor-to-step rounding, `<= 1.0×` gross equity, daily-loss breaker `-25%` outside model.
- **No-Trade Buffering (`1204.6488`):** Execute `w_exec_{i,t} = w*_{i,t}` **only** if `|w*_{i,t} - w_exec_{i,t-1}| > δ_{i,t}`, where `δ_{i,t} = min(0.5, κ_b · c_RT^(1/3) · (σ_Δw_{i,t})^(2/3))` (fixed pre-registered constant `κ_b`, e.g., calibrated analytically — zero label peeking!).

---

### `E1_tsmom` — Causal Multi-Horizon Volatility-Scaled Time-Series Trend

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Late-entering retail momentum chasers, discretionary holders slow to reprice fundamental/macro regime shifts, and leveraged counterparties forced to cover/liquidate sequentially along multi-day/week price breaks.
   - *Why it persists after `10 bps` RT + spread/slippage:* Slow institutional/retail capital rotation, disposition effect, and forced stop-out cascades create serial persistence over `7d–30d` horizons (`2009.12155`, `2602.11708`). Crucially, **slow lookbacks (`168–720h`) + no-trade buffering (`1204.6488`, `2411.07949`) keep annual turnover near `10–30 RT/yr`**, so `10–15 bps` RT cost consumes only **`1.0%–4.5%/yr`** (`measured`) — leaving room for modest net SR if real drift exists.
   - *Caveat from `2611.01951` & `2612.18797`:* Must verify net of strict causal timing and separate **long-only drift** from true **timing skill** (compare against equal-weight B&H and constant-sign baseline!).

2. **Exact Causal Formula (evaluated at decision bar `t`, e.g., every `24h` UTC `00:00`):**
   $$z_{i,t}^{(L)} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720) \sqrt{L}}, \qquad s_{i,t} = \frac{1}{3}\sum_{L \in \{168, 336, 720\}} \tanh\!\left(\frac{z_{i,t}^{(L)}}{1.0}\right)$$
   - Variant `E1a` (**Long/Short**): `a_{i,t} = s_{i,t}`.
   - Variant `E1b` (**Long/Flat**, drift-aligned per `2602.11708`): `a_{i,t} = max(0, s_{i,t})`.
   - Vol-scaled raw target weight: `w_raw_{i,t} = (σ_target / σ^ann_{i,t}(720)) · (a_{i,t} / N_active)`, scaled down proportionally whenever `Σ_i |w_raw_{i,t}| > 1.0` (`<= 1.0×` gross equity). Apply `1204.6488` no-trade buffer `δ_{i,t}` before `Decimal` step quantization.
   - *Inputs used:* `1h` `close` only (plus `1m` `P_bar` for fills, `fundingRate` for exact carry PnL accounting). **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`12–30 RT/yr`** (`assumed` daily rebalance with `7–30d` blend + no-trade buffer; lower for `E1b`).
   - Cost drag at `10 bps` RT: **`1.20%–3.00%/yr`** (`0.06–0.15` SR at `σ=0.20`).
   - Cost drag at `15 bps` RT: **`1.80%–4.50%/yr`** (`0.09–0.23` SR at `σ=0.20`).
   - Account note: On `100 USDT` (`N=3–5` alt-only), discrete `$6` min order forces `E1a`/`E1b` into lumpy `{0, ±$20}` slots — viable at `$0/mo` PC baseline, **negative-EV at `$5/mo` VPS (`60%/yr` fixed drag, `measured`)**.

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* Multi-month choppy sideways ranges (whipsaw bleed, e.g., mid-2023) and abrupt V-shaped crash-rebound reversals (`2021-05` / `2022-05`); high `~60%` pairwise correlation (`2412.04263`) means all coins whipsaw simultaneously.
   - *Cheapest falsification test (`< 15 min` CPU):* On Pre-train (`2021-01..2022-10`) and Selection (`2022-10..2023-12`), run parameter-free `sign(R_{i,t}(L))` for `L ∈ {168, 336, 720}h` (NO optimization!) with `P_bar` fills, realized funding, and `10/15/20 bps` RT costs. Compare **E1 vs equal-weight B&H** and **E1 vs circular block-bootstrap (`L=168h, B=1,000`) null**:
     - **Kill E1** if net `SR_log <= 0` on Selection OR gross return/RT `< 20 bps` OR `E1a` fails to beat a random-timing sign-preserving drift control on Pre-train + Selection.

---

### `E2_csmom` — Beta-Adjusted Liquid Cross-Sectional Momentum (Dollar-Neutral)

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Bag-holders anchored to underperforming altcoins ("waiting for breakeven") and narrative-chasing retail rotating late out of laggards and into exhausted winners (`1904.00890`).
   - *Why it persists after `10 bps` RT + spread/slippage:* Staggered narrative/ecosystem capital flows and disposition effect generate multi-week relative-strength dispersion inside the **liquid Top-30 universe** (`1904.00890`, Liu-Tsyvinski-Wu `CMOM`). Stripping out rolling **BTC beta** removes the isotropic `~60%` common-mode factor (`2412.04263`), slashing directional drawdown!
   - *Critical constraint (`<= 1.0×` gross equity):* Dollar-neutral `0.5×` long + `0.5×` short **halves raw exposure** relative to directional `E1`, so gross spread return must be `≥ 2×` turnover drag to clear costs.

2. **Exact Causal Formula (rebalanced weekly, e.g., Monday `00:00 UTC`, on causal Top-30 liquid coins):**
   - Estimate causal coin-vs-BTC beta over past `W_β = 720h` (`30d`):
     $$\hat{\beta}_{i,t} = \frac{\widehat{\text{Cov}}_{720}(r_{i,\cdot}, r_{\text{BTC},\cdot})}{\widehat{\text{Var}}_{720}(r_{\text{BTC},\cdot})}, \qquad r^{\text{res}}_{i,u} = r_{i,u} - \hat{\beta}_{i,t}\, r_{\text{BTC},u}$$
   - Residual momentum score (skipping most recent `24h` to dodge `15m–4h` short-horizon reversal per `2608.21888`!):
     $$M_{i,t} = \frac{\sum_{u=t-L}^{t-24} r^{\text{res}}_{i,u}}{\sigma^{\text{res}}_{i,t}(720)\sqrt{L - 24}}, \qquad L \in \{336, 720\}\text{ h}$$
   - Liquidity filter: strictly causal trailing `30d` `quote_volume` Top-30 (`N=3–5` live track uses fixed Top-5 alt-only eligible rule).
   - Rank portfolio (quintiles on `N=30`: long top `Q5 = 6` coins, short bottom `Q1 = 6` coins; on `N=4–5`: long rank `#1`, short rank `#N`): equal-vol weighted inside each leg, normalized to `Σ_{long} w = +0.50`, `Σ_{short} w = -0.50` (`Σ |w| = 1.00`, zero leverage!). Buffer rebalance using rank hysteresis (keep existing long if still in top `40%`, short if in bottom `40%`).
   - *Inputs used:* `1h` `close` (plus `quote_volume` for causal Top-30 ranking, `P_bar` fills, `fundingRate` accounting). **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`20–45 RT/yr`** (`assumed` weekly check + rank hysteresis; `1` full leg swap = `1.0` equity RT).
   - Cost drag at `10 bps` RT: **`2.00%–4.50%/yr`** (`measured`; equals `4%–9%` on each `0.5×` leg notional!).
   - Cost drag at `15 bps` RT: **`3.00%–6.75%/yr`** (`measured`).
   - Account note: On `100 USDT`, `0.5×` = `$50`/side → max `2` coins/side at `$25` (barely feasible for alt-only `MIN_NOTIONAL <= $6`, breaks badly with vol-scaling). Cleanly suited to `1,000–10,000 USDT` (`N=12–30`).

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Momentum crashes / altcoin short squeezes** when beaten-down high-beta losers violently rebound (`+50%–100%` in days, e.g., Jan 2023 recovery) and sudden delisting-gap jumps on short legs (`LUNA`/`FTT`-style squeeze dynamics — cf. `RT-P0-04` forced closes!). Also vulnerable if net funding paid by the long-winner leg exceeds momentum spread!
   - *Cheapest falsification test (`< 15 min` CPU):* Parameter-free weekly `Q5 - Q1` sort on `L = 336h` and `L = 720h` (`skip 24h`), comparing **raw vs BTC-beta-residual** returns gross, net of `10/15/20 bps`, and net of realized funding on Pre-train + Selection. **Kill E2** if net `Q5 - Q1` spread `SR_log <= 0` on Selection OR gross spread per rotated unit `< 30 bps` (insufficient buffer for `15 bps` RT + momentum-crash skew).

---

### `E3_funding_carry` — Pure-Perp Cross-Sectional Funding-Rate Carry Spread

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Leveraged directional retail traders willing to pay persistent positive funding as an embedded "option-like leverage fee" on crowded long-perp positions (`2212.06888`, `2310.11771`).
   - *Why it persists after `10 bps` RT + spread/slippage:* Retail prefers single-venue leveraged perps over borrowing stablecoins on-chain, creating structural long-perp demand imbalance. **Scope Critical Note:** Classic **spot-perp cash-and-carry** (long spot + short perp, delta-neutral) is **OUT of pure USDT-M perpetual scope** unless the owner explicitly authorizes a spot leg (`2212.06888` shows high SR historically for spot-perp, though diminishing over time and incurring `2×` leg fees). Under **pure USDT-M `<= 1.0×` gross equity**, only **perp-vs-perp cross-sectional carry** (`0.5×` short highest-funding / `0.5×` long lowest/negative-funding) is tradable!
   - *Honest Economic Prior:* In pure perp-vs-perp, `10%/yr` funding differential × `0.5×` notional = **`5.0%/yr` gross yield** (`measured`) — **dangerously small vs altcoin idiosyncratic basis volatility (`40%–100%/yr` `assumed`)**! Expect `E3` to look much weaker in pure-perp than textbook spot-perp carry.

2. **Exact Causal Formula (rebalanced every `24h`–`72h`, held through `8h` funding windows):**
   - Trailing causal smoothed annualized funding rate (path-dependent per `2506.08573`, avoiding single-print `8h` spikes):
     $$C_{i,t}(L) = \frac{8760}{L} \sum_{k=0}^{L-1} f_{i,t-k} \quad (L = 168\text{ h} = 7\text{d}), \qquad \hat{c}_{i,t} = C_{i,t}(168) - \lambda_p \cdot \text{annualized\_basis\_risk}$$
   - Exclude coins with missing funding months (`NaN`, `RT-P0-09`), active crisis `interval_h <= 2h` (`SOL 2022-11` regime, `RT-P0-09`), or `k > 3d` inactivity (`RT-P0-10`).
   - Portfolio: **Short** bottom/highest-funding quintile (highest `C_{i,t}` = collect positive funding), **Long** lowest/most-negative-funding quintile (collect negative funding), normalized `Σ_{long} w = +0.50`, `Σ_{short} w = -0.50` (`Σ |w| = 1.00`).
   - **Carry entry gate (cost-aware):** Only trade into a pair `(long j, short i)` if smoothed annualized carry spread `C_{i,t} - C_{j,t} > 10%/yr` (`assumed`, so `15 bps` RT is amortized within `~11 days` at `0.5×` exposure: `0.0015 / (0.10 / 365) = 5.48d` on unit leg, `10.95d` on `0.5×` portfolio, `measured`). Hold-buffer: stay flat if spread `< 5%/yr`.
   - *Separate Benchmark Track (flagged OUT-of-scope unless authorized):* Spot-Perp Cash-and-Carry (`0.5×` long spot + `0.5×` short perp when `C_{i,t} > 15%/yr`).
   - *Inputs used:* `fundingRate` (`funding_per_h`, `interval_h` via `Δcalc_time`), `1h` `close` (for PnL/vol/rank), `P_bar` fills. **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`10–25 RT/yr`** (`assumed` with `7d` funding smoothing + `10%/5%` hysteresis gate).
   - Cost drag at `10 bps` RT: **`1.00%–2.50%/yr`** (`measured`).
   - Cost drag at `15 bps` RT: **`1.50%–3.75%/yr`** (`measured`).
   - Account note: On `100 USDT` (`$50`/side), `$5%/yr` gross yield = **`$5/yr`**, crushed by any paid VPS (`$60/yr`) and vulnerable to a single `-10%` altcoin pump on the short leg (`-$5` wipes an entire year of carry!).

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Bear-market funding collapse** (2022–mid-2023: spreads compress near `0%`, leaving pure basis noise), **short-squeeze spikes** (most-negative-funding coins are often distressed/squeezed tokens, and highest-funding coins are parabolic meme/alt runners — **negative correlation between carry and momentum crash!**).
   - *Cheapest falsification test (`< 15 min` CPU):* Measure **gross annualized funding yield** vs **price-leg PnL** separately for top-vs-bottom quintile sorted on `C_{i,t}(168)` across Pre-train (2021–2022) and Selection (2022–2023). **Kill pure-perp E3** if `(funding_spread - price_leg_loss - 15 bps*RT)` has `SR_log <= 0` OR funding yield alone `< 6%/yr` gross on Selection (`0.5×` leg = `< 3%/yr` equity yield). Also report **theoretical spot-perp yield** separately as decision input for the owner!

---

### `E4_post_liq_reversal` — Post-Cascade Extreme-Move / Volume-Surge / Wick Exhaustion Reversal Proxy

1. **Economic Rationale (Loser & Persistence) — *Explicitly Skeptical Prior!*:**
   - *Who loses:* Forced-liquidation market orders dumped indiscriminately by the exchange liquidation engine when over-leveraged accounts hit maintenance margin, pushing `last` / `mark` temporarily beyond fundamental clearing value.
   - *Why it might persist — AND why it probably dies under VIP 0 taker:* Patient liquidity providers historically demand a reversal premium after forced flow. **HOWEVER, three live arXiv findings severely downgrade `E4` for our setup:**
     1. `2608.21888` proves Binance `15m` taker-flow reversal is real (`90%` of `183` pairs) **yet peaks at only `1.3 bp` gross** vs `10–15 bps` VIP 0 taker RT!
     2. `2607.27070` proves cascades split into **endogenous buildups (`5/7`) vs exogenous shocks (`2/7`)** — there is NO universal critical-slowing-down alarm to avoid catching a falling knife during tariff/news crashes!
     3. Without Binance's historical liquidation feed or `OI` (excluded from v1), we rely purely on noisy OHLCV/funding/premium flushes, AND passive maker fills during violent trends suffer **`~11.1 bps` adverse selection** (`2610.21510`)!
   - *Testing verdict:* Include **ONLY** as a disciplined, ultra-selective **rare-event tail test** (`≥ 3.5σ` crash + `≥ 4×` volume + funding flush + lower/upper wick rejection, held `4h–24h`), expecting a high likelihood of **`NO_TRADE` / killed at screening**.

2. **Exact Causal Formula (hourly bar `t` event trigger; `1h`/`5m` OHLCV + `fundingRate` + `premiumIndex`, ZERO OI):**
   - Causal flush indicators:
     - Return shock: `z_r = (ln(C_{i,t} / C_{i,t-4})) / (σ_{i,t}(168) · √4)` (4h shock in units of `7d` realized vol)
     - Volume surge: `z_v = ln(V_{i,t} / mean_{168}(V_{i,·}))`
     - Exhaustion wick (long reversal): `W_low_{i,t} = (min(O,C) - L) / (O · σ_{i,t}(168))` (short reversal: `W_up_{i,t}`)
     - Premium dislocation: `z_p = (p_{i,t} - mean_{168}(p_{i,·})) / std_{168}(p_{i,·})`
     - Funding flush sign: `f_{i,t} < 0` for long bounce (shorts piling in), `f_{i,t} > 0` for short fade.
   - **Strict sparse event trigger (fixed pre-registered thresholds, NO grid-search):**
     - **Long bounce (`a_{i,t} = +1`, hold `H = 12h` or `24h` via `P_bar`):** `z_r ≤ -3.5` AND `z_v ≥ 1.4` (`≥ 4×` mean vol, `e^1.4 ≈ 4.06`, `measured`) AND `W_low_{i,t} ≥ 1.0` AND `z_p ≤ -1.5`.
     - **Short fade (`a_{i,t} = -1`, hold `H = 12h` or `24h`):** `z_r ≥ +3.5` AND `z_v ≥ 1.4` AND `W_up_{i,t} ≥ 1.0` AND `z_p ≥ +1.5`.
     - Max `1` coin/event cap per `24h` cooldown; total gross `<= 1.0×` (slot size `1/5` = `0.20×` per fired event, max `5` concurrent).
   - *Inputs used:* `1h` OHLCV, `premiumIndexKlines/1h`, `fundingRate`. **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`5–25 RT/yr`** (`assumed` sparse `≥ 3.5σ` triggers; note **cascade slippage is `3×–5×` normal spread**, `RT-P0-06`, so realistic `c_RT = 25–50 bps`!).
   - Cost drag at `10–15 bps` baseline: `0.50%–3.75%/yr` (`measured`).
   - Cost drag at realistic **crisis `3×–5×` stress (`30–50 bps` RT)**: **`1.50%–12.50%/yr`** (`measured`) — **and single-event tail loss risk dominates annual drag!**
   - Account note: Poor fit for `100 USDT` taker-only execution; high slippage variability.

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Multi-hour/multi-day exogenous cascading crashes** (`LUNA` May 2022, `FTX` Nov 2022 — buying `-3.5σ` catches the first leg of a `-50%` death spiral!) and illiquid spread blowouts where `P_bar` fill slips far below trigger close.
   - *Cheapest falsification test (`< 10 min` CPU):* Event study on Pre-train + Selection (no optimization): compute **exact event count `n_events`**, mean/median/p05 `12h` and `24h` forward `P_bar` return **gross AND net of `30 bps` crisis RT cost**, with `LUNA`/`FTT` delistings explicitly included! **Kill E4** immediately if `n_events < 30` (underpowered) OR `median` net return `<= 0` OR `p05` tail loss `< -15%` at `1×` slot OR `L95` block-bootstrapped mean net return `<= 0`.

---

### `E5_mom_plus_funding` — Funding-Filtered / Carry-Tilted Time-Series Momentum

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Overcrowded leveraged trend-chasers paying extreme positive funding into late-stage tops (or short-crowded panic sellers paying extreme negative funding into bottoms), directly grounded in `2601.06084` (funding aligned with trend supports expansion; extreme/divergent funding signals compression/exhaustion).
   - *Why it persists after `10 bps` RT + spread/slippage:* Combines **two orthogonal structural premia** without doubling turnover:
     1. Slow multi-day/week trend (`E1`, behavioral under-reaction), AND
     2. Structural perp funding carry (`E3`, retail leverage demand).
     Specifically, **avoiding longs when funding is painfully elevated (`F̄ > +30%/yr`)** cuts both direct funding drag AND crowded-long flush risk, while **shorts that *collect* high positive funding** get paid to wait during breakdowns!
   - *Hypothesis Check (`2612.18797` caution):* On BTC spot `24h`, funding added nothing to ML direction AUC (`sourced`: [arXiv:2612.18797](https://arxiv.org/abs/2612.18797)). Therefore `E5` **MUST** prove incremental net log-growth over plain `E1_tsmom` (not just `> 0` standalone!) via paired block bootstrap!

2. **Exact Causal Formula (evaluated every `24h` UTC `00:00`):**
   - Trend signal `s_{i,t}` identical to `E1_tsmom` (`L ∈ {168, 336, 720}h` tanh z-score average).
   - Causal annualized funding z-score (using strictly past `720h = 30d` history):
     $$F^{(7d)}_{i,t} = \frac{8760}{168}\sum_{k=0}^{167} f_{i,t-k}, \qquad z^f_{i,t} = \text{clip}\!\left(\frac{F^{(7d)}_{i,t} - \text{mean}_{720}(F^{(24h)}_{i,\cdot})}{\max(\text{std}_{720}(F^{(24h)}_{i,\cdot}),\, 0.05)},\; -3,\; +3\right)$$
   - **Carry-aligned crowding multiplier** (monotone, `1` fixed parameter `η = 0.25`, `assumed`):
     - When **long** (`s_{i,t} > 0`): tilt `g_{i,t} = clip(1 - η · max(0, z^f_{i,t}) + 0.5 η · max(0, -z^f_{i,t}), 0.25, 1.25)` *(penalize crowded positive funding, mildly reward negative-funding short squeezes).*
     - When **short** (`s_{i,t} < 0`): tilt `g_{i,t} = clip(1 + η · max(0, z^f_{i,t}) - η · max(0, -z^f_{i,t}), 0.25, 1.25)` *(reward shorts collecting positive funding, penalize crowded negative-funding shorts).*
   - Combined action: `a_{i,t} = clip(s_{i,t} · g_{i,t}, -1, +1)` (also test `E5b` long/flat `max(0, a_{i,t})`), vol-scaled to `σ_target`, capped `Σ|w| <= 1.0`, buffered with `1204.6488` no-trade zone `δ_{i,t}`.
   - *Inputs used:* `1h` `close`, `fundingRate` (`funding_per_h`, `Δcalc_time` interval). **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`15–35 RT/yr`** (`assumed`; slightly higher than `E1` due to funding tilt modulation, damped by `δ_{i,t}`).
   - Cost drag at `10 bps` RT: **`1.50%–3.50%/yr`** (`measured`).
   - Cost drag at `15 bps` RT: **`2.25%–5.25%/yr`** (`measured`).
   - Net funding impact: Expected **positive tailwind (`+1% to +4%/yr` `assumed`)** relative to unfiltered `E1` because positions systematically tilt away from paying extreme funding.

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Parabolic blow-off bull runs** where funding stays `> +50%/yr` for weeks while price doubles anyway (the crowding penalty prematurely under-weights the biggest trend winner, e.g., early 2021 altseason), and prolonged sideways zero-funding chop (behaves identically to `E1`).
   - *Cheapest falsification test (`< 15 min` CPU):* Run `E5` side-by-side against `E1` on Pre-train + Selection with exact same `L`, `σ_target`, buffer, and `10/15/20 bps` costs. Compute **paired difference `(r_{E5} - r_{E1})`** block-bootstrapped (`L=168h, B=1,000`). **Kill E5** (collapse back to simpler `E1`) if incremental net `ΔSR_log <= 0` OR `Δlog_growth` 95% CI straddles `0` while turnover rises.

---

### Round 2 Hypothesis `E6_skew_asym_tsmom` — Asymmetric Downside-Semivol & Short-Horizon Stress-Gated Trend

*(Inspired by verified `2026` preprints: `2611.04533` asymmetric trend-to-vol response peaking `20–90m`, `2605.09123` skew engineering for DD control, `2602.11708` long-biased crypto drift, and `1204.6488` no-trade buffer.)*

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Symmetric vol-targeted funds and unhedged leveraged longs that scale down *too slowly* during sudden downward trend shocks (when crypto volatility spikes asymmetrically at `20–90m` lag per `2611.04533`!) AND stay under-invested during slow low-vol recoveries (`2605.09123`).
   - *Why it persists after `10 bps` RT + spread/slippage:* Directly optimizes our **hard objective**: maximizing expected log growth subject to **`P(30% DD in 12m) < 5%`**. By conditioning risk exposure on **downside semivolatility (`σ^-`)** plus **short-horizon negative-BTC-trend stress** (rather than symmetric trailing 30d vol), we cut left-tail compounding drag (`R = 1/(1-D) - 1`, `2605.09123`) while keeping turnover low (`15–35 RT/yr`).

2. **Exact Causal Formula (evaluated every `24h` UTC `00:00`, plus emergency de-risk check every `4h`):**
   - Trend signal `s_{i,t}` = `E1_tsmom` multi-horizon score, with **asymmetric long bias (`2602.11708`):** `a_{i,t} = s_{i,t}` if `s_{i,t} > 0`, else `0.4 · s_{i,t}` (cap short side at `40%` weight of long side, fixed a priori).
   - **Causal downside vs upside semivolatility** (`W = 720h`):
     $$\sigma^-_{i,t} = \sqrt{\frac{8760}{W}\sum_{k=0}^{W-1} \min(r_{i,t-k},\, 0)^2}, \qquad \sigma^+_{i,t} = \sqrt{\frac{8760}{W}\sum_{k=0}^{W-1} \max(r_{i,t-k},\, 0)^2}$$
     Use conservative **effective risk vol** `σ_eff_{i,t} = max(√2 · σ^-_{i,t},\; σ^ann_{i,t}(720))` (penalizes negative skew immediately without inflating size on low-downside outliers).
   - **Short-horizon asymmetric stress gate (`2611.04533` `20–90m` BTC response):** using `1h` BTC return `r_{BTC,t}` and `24h` vs `720h` vol ratio, apply monotone de-risk scalar ONLY when BTC drops sharply:
     $$q_t = \begin{cases} 0.50, & \text{if } r_{\text{BTC},t} < -2.5\,\sigma_{\text{BTC},t}(168) \text{ AND } \sigma_{\text{BTC},t}(24) > 1.5\,\sigma_{\text{BTC},t}(720) \\ 1.00, & \text{otherwise (restore smoothly via } 48\text{h linear ramp)} \end{cases}$$
   - Target weight: `w_raw_{i,t} = q_t · (σ_target / σ_eff_{i,t}) · (a_{i,t} / N_active)`, gross-capped `<= 1.0×`, buffered with `1204.6488` no-trade zone `δ_{i,t}` (no buffer when `q_t` steps down to `0.50` — fast defensive cut, slow recovery!).
   - *Inputs used:* `1h` `close` (coin + BTC), `P_bar` fills, `fundingRate` accounting. **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`18–38 RT/yr`** (`assumed`; `q_t` fires `~4–10×/yr` on `-2.5σ` BTC hourly drops).
   - Cost drag at `10 bps` RT: **`1.80%–3.80%/yr`** (`measured`).
   - Cost drag at `15 bps` RT: **`2.70%–5.70%/yr`** (`measured`; crisis exit pays `3×` spread on the `q_t` trims).

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Sharp V-shaped "stop-hunt" flush followed by instant rebound** (`q_t` cuts exposure right at the wick bottom and ramps back in higher — buying back above exit price!). Also still carries structural crypto bear-market drag if `0.4×` short weight under-hedges a `2022`-style `-70%` drawdown.
   - *Cheapest falsification test (`< 15 min` CPU):* Ablate `E6` vs `E1a`/`E1b` on Pre-train + Selection: compare **(i) max drawdown**, **(ii) `12m` bootstrap `P(DD >= 30%)`**, and **(iii) net log growth** (`Δg_net`). **Kill E6** if `q_t` + `σ^-` fails to lower max DD by `≥ 3 pct-pts` OR degrades net log growth relative to plain `E1` after `15 bps` (crisis `30 bps` on `q_t` trims!).

---

### Round 2 Hypothesis `E7_basis_mean_rev_filter` — Multi-Day `premiumIndex` Dislocation Mean Reversion (Funding-Aligned)

*(Inspired by verified perp pricing papers: `2212.06888` no-arbitrage bounds & comoving deviations, `2310.11771` random-time spot-anchoring intensity, `2506.08573` path-dependent funding — strictly slow multi-day horizon to clear `10–15 bps` RT, avoiding `2608.21888`'s dead `15m` reversal!)*

1. **Economic Rationale (Loser & Persistence):**
   - *Who loses:* Forced margin buyers/sellers and hype-driven retail pushing perp price `premiumIndex` far outside theoretical no-arbitrage funding bands (`2212.06888`) relative to spot index, while simultaneously over-paying funding to hold the mispriced leg.
   - *Why it persists after `10 bps` RT + spread/slippage:* Cross-venue capital fragmentation and slow rebalancing keep **multi-day altcoin perp basis dislocations** open for `2–7` days during sentiment spikes (`2212.06888`). Unlike `E3_funding_carry` (which harvests average funding levels cross-sectionally), `E7` trades **z-scored basis extremes** where **both (a) basis convergence AND (b) funding carry pay you in the same direction** — requiring only `8–20 RT/yr`!

2. **Exact Causal Formula (evaluated every `8h` or `24h`, strictly aligned with `premiumIndexKlines/1h` and `fundingRate`):**
   - Causal smoothed basis (`24h` mean of `premiumIndex` close `p_{i,t}` to kill `1h` noise, normalized against `30d = 720h` causal distribution):
     $$\bar{p}_{i,t} = \frac{1}{24}\sum_{k=0}^{23} p_{i,t-k}, \qquad z^{\text{prem}}_{i,t} = \frac{\bar{p}_{i,t} - \text{mean}_{720}(p_{i,\cdot})}{\max(\text{std}_{720}(p_{i,\cdot}),\, 0.0005)}$$
   - **No-arbitrage band entry (`2212.06888`):**
     - **Short perp (`a_{i,t} = -1`):** `z^{prem}_{i,t} >= +2.0` **AND** `p̄_{i,t} > +0.0004` (`+4 bps/8h` ≈ `+44%/yr` annualized premium, `measured`: `0.0004 * 3 * 365 = 43.8%`!) **AND** `f_{i,t} > 0` (collecting funding while awaiting convergence!).
     - **Long perp (`a_{i,t} = +1`):** `z^{prem}_{i,t} <= -2.0` **AND** `p̄_{i,t} < -0.0004` (`-4 bps/8h`!) **AND** `f_{i,t} < 0` (collecting negative funding!).
   - **Hysteresis exit:** Close position when `|z^{prem}_{i,t}| <= 0.3` OR funding sign flips against position OR max hold `168h` (`7d`) elapsed.
   - **CRITICAL directional risk caveat:** Because pure USDT-M has **no spot hedge leg**, `E7` holds **unhedged directional perp exposure**! To prevent BTC-beta wipeouts, either (a) hedge against `β_{i,t} · BTCUSDT` perpetual (`0.5×` active + `0.5×` BTC hedge within `<= 1.0×` gross) OR (b) rank cross-sectionally against Top-30 `p̄_{t}` median (dollar-neutral `0.5×/0.5×` relative basis!).
   - *Inputs used:* `premiumIndexKlines/1h`, `fundingRate`, `1h` `close` (and `markPriceKlines/1h` integrity check). **Zero OI.**

3. **Expected Turnover & Cost Drag (`assumed` turnover; `measured` drag):**
   - Expected turnover: **`8–20 RT/yr`** (`assumed` sparse `2σ` + `±4 bps/8h` absolute band triggers; ~`1–2` trades/mo/coin).
   - Cost drag at `10 bps` RT: **`0.80%–2.00%/yr`** (`measured`).
   - Cost drag at `15 bps` RT: **`1.20%–3.00%/yr`** (`measured`).
   - Account note: Well suited to `100 USDT` (`$20–$33` slots, zero leverage, `0.08–0.30 bps/day` avg cost drag) on the directional-filtered variant — though **beta-hedged / relative-basis variant needs `1,000+ USDT`** so `$50` leg isn't distorted by `BTC` `$99.31` `qMin` (`measured`: [EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md#L11)).

4. **Expected Failure Regime & Cheapest Falsification Test (`2021-01..2023-12` Unsealed Only):**
   - *Failure regime:* **Sustained one-way altcoin blow-off / solvency spiral** where perp trades at huge *persistent* discount (`LUNA`, `FTT`) while spot collapses `-80%` faster than funding pays back, OR parabolic bull market where `premiumIndex > +4 bps/8h` persists for weeks while shorts get liquidated! Also: `2022-10..2023-12` calm bear market may produce very few `|p̄| > 4 bps/8h` triggers (`n_events` power risk).
   - *Cheapest falsification test (`< 15 min` CPU):* Audit `premiumIndexKlines/1h` distribution on Pre-train + Selection FIRST (count triggers at `±4 bps/8h` and `±2 bps/8h`, zero return peeking on Final!). Then run fixed-rule event test separating **(a) funding collected**, **(b) basis change**, and **(c) underlying spot/index move**. **Kill E7** if `n_events < 30` on unsealed data OR underlying directional variance overwhelms basis+funding convergence (`net SR_log <= 0` at `15 bps` RT).

---

## 4. Side-by-Side Comparison & Phase 2 Testing Priority

| Edge ID | Horizon / Rebal | Expected RT/yr (`assumed`) | Cost Drag @ `10–15 bps` RT (`measured`) | OI Needed? | `100 USDT` Fit (`$0/mo` PC) | Economic Prior (Post-arXiv Review) | Testing Priority |
| --- | --- | ---: | ---: | :---: | --- | --- | :---: |
| **`E1_tsmom`** | `7–30d` / daily w/ buffer | `12–30` | `1.20%–4.50%/yr` | No | Moderate (alt-only `3–5`, lumpy `$20` slots) | **Moderate** (strongest classic low-turnover baseline; beware `2611.01951` drift bias) | **#1 (Baseline Anchor)** |
| **`E5_mom_plus_funding`** | `7–30d` / daily w/ buffer | `15–35` | `1.50%–5.25%/yr` | No | Moderate (same as `E1`) | **Moderate** (must prove incremental `ΔSR > 0` vs `E1`; `2612.18797` skeptic) | **#2** |
| **`E6_skew_asym_tsmom`** | `7–30d` + `4h` shock gate | `18–38` | `1.80%–5.70%/yr` | No | Moderate (lumpy `$6` floor may blunt `0.5×` trims) | **Moderate–High for DD** (targets `P(30% DD) < 5%` directly via `2605.09123`/`2611.04533`) | **#3 (Round 2)** |
| **`E2_csmom`** | `14–30d` / weekly w/ hyst. | `20–45` | `2.00%–6.75%/yr` | No | Poor (`0.5×` = `$50`/side, max `2` coins/side) | **Low–Moderate** (beta-neutral helps DD, `<=1×` halves alpha, crash risk) | **#4 (`$1k+` focus)** |
| **`E7_basis_mean_rev_filter`** | `2–7d` / `8h–24h` event | `8–20` | `0.80%–3.00%/yr` | No | Moderate (directional alt-only); Poor (BTC-hedged) | **Moderate–Low** (aligned carry+basis, but unhedged spot beta + sparse events) | **#5 (Round 2)** |
| **`E3_funding_carry`** | `7d+` / `1–3d` w/ hyst. | `10–25` | `1.00%–3.75%/yr` | No | Poor (`$50`/side → `~$5/yr` gross yield) | **Low (pure-perp)** / High (spot-perp, out of scope unless authorized) | **#6 (Also report spot-perp)** |
| **`E4_post_liq_reversal`** | `12–24h` / sparse `≥3.5σ` | `5–25` | `1.50%–12.50%/yr` *(at `30–50 bps` crisis)* | No (proxy) | Very Poor (knife-catch + crisis slippage) | **Very Low** (`2608.21888` `1.3 bp` cap, `2607.27070` exogenous shock risk) | **#7 (Kill-screen only)** |

### Governance & Multiple-Testing Reminder (Before Any Phase 2 Run)
- Every single edge variant evaluated on Pre-train + Selection **MUST be pre-registered and logged in [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)** (including `K_nominal` and `K_eff` for Deflated Sharpe Ratio accounting!).
- Remember our standing truth: **"No tradable edge found" is a completely valid, successful scientific outcome** — backed directly by `2608.25348`, `2607.19453`, `2611.01951`, and `2609.04917`.
- **Owner Decision Needed Before Running `E3` Spot-Perp:** Confirm whether `E3` remains strictly pure USDT-M perpetuals only, or if a spot-perp cash-and-carry comparison track (`2212.06888`) is authorized at `>= $1,000–$10,000 USDT`.
- **Before `E4`/`E7` Backtests:** Run the carried-over Phase 1 non-blocking data audit (`RT-P0-16`: `1m` coverage on unsealed Top-30 pairs; verify `premiumIndexKlines/1h` missing-month masks under `RT-P0-09`).
