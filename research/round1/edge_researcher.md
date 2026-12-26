# Round 1 — Edge Researcher Assessment

**Role:** Edge Researcher | **Scope:** Independent Round 1 (no other `research/round1/` files read) | **Target:** Binance USDS-M Perpetuals (`<= 1x` gross equity, primary `ACCOUNT_SIZE_USDT = 100`, comparison `1,000` and `10,000` USDT)  
**Source Baseline:** [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md) (untested hypotheses; zero experiments executed).

**Labeling Convention:** Every numeric claim below is tagged **`measured`** (computed analytically/verified from formula or tool), **`sourced`** (with URL or workspace file link), or **`assumed`** (modeling input/estimate pending Phase 2 measurement).

---

## 1. #1 Failure Mode: Negative Net Edge (Cost-Erosion × Non-Stationarity × 100 USDT Capital Friction)

**What is most likely to make this system lose money?**  
**Insufficient gross edge per unit turnover to clear round-trip friction and fixed costs** — amplified by three compounding traps specific to this design:

### A. Turnover-vs-Cost Cliff at the 1–24h Horizon
- Taker fee floor: `0.0500%`/side = `0.1000%` round-trip (`sourced`: https://www.binance.com/en/fee/feeSchedule, VIP 0, no BNB discount).
- Estimated altcoin spread + slippage: `0.02%–0.10%` round-trip (`assumed`, pending Phase 2 `bookTicker`/1m measurement), giving total round-trip cost `c_RT = 0.12%–0.20%` (`assumed`; `0.15%` midpoint `assumed`).
- Symmetric barrier break-even win rate `p* = (h + c) / (2h)` at `c_RT = 0.10%` (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L56-L65)): `66.7%` at `h = 0.3%`, `55.0%` at `h = 1.0%`, `52.5%` at `h = 2.0%` (`measured` via formula).
- **Annual turnover ceiling** at the monograph's default target vol `σ = 20%` (`assumed`, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L225)) — full portfolio round-trips/year that wipe out **100% of gross return** (`measured` analytically as `SR × σ / c_RT`):

| Gross Annual Sharpe | Gross Return (`σ = 20%`, `assumed`) | `c_RT = 0.10%` (`sourced` floor) | `c_RT = 0.15%` (`assumed`) | `c_RT = 0.20%` (`assumed`) |
| --- | --- | --- | --- | --- |
| `0.50` (`assumed` scenario) | `10.0%` | `100 RT/yr` (`1.9/wk`, `0.27/d`) | `67 RT/yr` (`1.3/wk`, `0.18/d`) | `50 RT/yr` (`1.0/wk`, `0.14/d`) |
| `1.00` (`assumed` scenario) | `20.0%` | `200 RT/yr` (`3.8/wk`, `0.55/d`) | `133 RT/yr` (`2.6/wk`, `0.37/d`) | `100 RT/yr` (`1.9/wk`, `0.27/d`) |
| `1.50` (`assumed` scenario) | `30.0%` | `300 RT/yr` (`5.8/wk`, `0.82/d`) | `200 RT/yr` (`3.8/wk`, `0.55/d`) | `150 RT/yr` (`2.9/wk`, `0.41/d`) |

- For context: the monograph's own FX benchmark (Borrageiro et al., 2021, `sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L84)) reached only `0.52` IR net of costs over `7` years. Passing the monograph's Gate 2 (`95%` one-sided lower bound `SR > 0` over `3.0` years) requires `≈0.95` net annualized Sharpe under normality (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L422); higher under crypto fat tails). At `1.0` full turnover/day (`365 RT/yr`, `assumed` active 1–24h rate), `c_RT = 0.15%` burns **`54.75%/yr`** (`measured`) — `2.74×` the `20%` volatility budget.
- Given the owner's prior unsuccessful attempts with trained trading models, the base-rate hypothesis is **no net edge on 14 backward-looking OHLCV/funding features** (`sourced` feature count: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L97-L107)) rather than an execution bug.

### B. 100 USDT Capital-Scale Killers (Fixed Costs + Exchange Filters)
- **Fixed infrastructure drag:** A modest `5–10 USD/mo` VPS (`60–120 USD/yr`, `assumed`) imposes a **60%–120%/yr** hurdle on `100 USDT`, vs `6%–12%/yr` on `1,000 USDT`, and `0.6%–1.2%/yr` on `10,000 USDT` (`measured` ratios from `assumed` VPS cost). Unless run on an already-owned machine (`0 USD/yr` marginal cost, `assumed`), `100 USDT` is structurally negative-EV before the first trade.
- **Order-filter quantization (`MIN_NOTIONAL` and `LOT_SIZE`):** Training runs on `N = 30` coins (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L95)), where `a_i = 1` equals `100 / 30 = 3.33 USDT` (`measured`). Public Binance USD-M rules put `MIN_NOTIONAL` at `50 USDT` for `BTCUSDT` (lowered from `100 USDT` in April 2026), `20 USDT` for `ETHUSDT`, and `5 USDT` for `SOLUSDT` (`sourced`: [Binance Futures Trading Rules](https://www.binance.com/en/futures/trading-rules/perpetual), to be re-verified live via `GET /fapi/v1/exchangeInfo` in Phase 2), and `BTCUSDT` `MIN_QTY = 0.001 BTC` (`≈80–100 USDT` at `80k–100k` BTC, `assumed` price range). Even with `3–5` live coins (`20–33.3 USDT` equal-weight slice at `<= 1x` equity, `measured`), **BTC cannot be traded inside a diversified `100 USDT` portfolio, ETH barely clears `1× MIN_NOTIONAL`, and continuous dead-band sizing `a_t ∈ [-1, 1]` collapses into lumpy binary orders** — destroying the monograph's no-trade band (`b_t`) cost protection.

### C. Risk-Budget Mismatch (`σ_target = 20%` vs `P(30% DD in 12m) < 5%`)
- Using the exact geometric Brownian motion barrier formula for a zero-arithmetic-return process (`μ_log = -0.5 σ²`), `P(running min ≤ -30% in 12m)` is **`8.88%`** at `σ = 20%`, **`2.08%`** at `σ = 15%`, **`0.35%`** at `σ = 12%`, and **`0.04%`** at `σ = 10%` (`measured` analytically; peak-to-trough max DD probability is strictly *higher* than running-min probability, and crypto kurtosis pushes it higher still). Default `σ = 20%` violates the `< 5%` DD constraint unless realized net Sharpe is strongly positive with controlled tails.

---

## 2. Cheapest Falsification Test (Do This Before Building Any Transformer)

Run a **single-script diagnostic on the 30% pre-train + 20% selection slices ONLY (sealed 50% untouched)** — takes `< 2 hours` of engineering (`assumed`), zero neural networks:

1. **Cost-Adjusted Signal-to-Turnover Test (Baseline Gate):**  
   Compute gross *and* net forward returns (using `P_bar` = 1–5m post-close average, `c_RT = 0.10%` floor, `0.15%` base, `0.20%` stress, plus historical funding) across `h ∈ {1, 4, 24, 72, 168}h` for **trivial parameter-free predictors** (sign of past `h`-hour return, cross-sectional 7d/30d return rank, negative funding rate, extreme volume-wick exhaustion) **using only the 30% pre-train slice** to measure decay/IC, and confirm once on the 20% selection slice with block-bootstrap `SE`.
2. **Simultaneous `100 / 1,000 / 10,000 USDT` Filter Replay:**  
   Fetch current `GET /fapi/v1/exchangeInfo` for the top 30 liquid perps and run the exact continuous target through discrete `LOT_SIZE`/`MIN_NOTIONAL` rounding on `3–5` coins at `100`, `1,000`, and `10,000 USDT`. Measure **signal tracking error** and **cost drag from forced rounding**.
3. **Kill Criteria (Fail Fast):**
   - **Kill 1 (Edge):** If NO simple predictor achieves **gross expected return per unit turnover `> 0.15%` RT** (`assumed` base case) at any horizon `1–168h` (with 1-sided 95% block-bootstrap lower bound `> 0` on selection), stop investing compute in a 170k-parameter Transformer on the same 14 features — continual learning can track an edge, not invent one ([MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L430)).
   - **Kill 2 (Scale):** If rounded `100 USDT` execution drops `> 30%` (`assumed` threshold) of ideal portfolio signals or loses `> 0.30` net Sharpe vs unrounded `10,000 USDT`, formally recommend raising minimum live capital or switching to spot/smaller-notional venue.

---

## 3. Economic Rationale for Phase 2 Candidate Edges

Every candidate below must name **(i) who loses**, **(ii) why it persists after fees/spread/slippage/funding**, **(iii) structural constraint/failure mode**, and **(iv) smallest viable account** (assuming `0 USD/yr` self-hosted runner vs `60 USD/yr` VPS, `assumed`; `<= 1x` gross equity, no leverage).

| Candidate Edge | Who Is on the Losing Side? | Why Does It Persist After Costs? | Expected Horizon & Failure Mode | Smallest Viable Account (`<= 1x`, 3–5 coins) |
| --- | --- | --- | --- | --- |
| **1. Time-Series Trend (TSMOM)** | Late-entering retail breakout chasers, slow-adjusting discretionary holders, under-hedged leveraged longs/shorts forced to stop out during regime breaks; hedgers trading for risk transfer. | Behavioral under-reaction to regime shifts + slow capital rotation + liquidation cascades sustain multi-day/week drift. **Low turnover** (`~10–30 RT/yr`, `assumed`) keeps `0.15%` RT cost to `1.5%–4.5%/yr` (`measured`). | `3d–30d` (`assumed`). Fails in choppy sideways ranges (whipsaw bleed) and V-shaped crash reversals; altcoins share BTC beta (effective `N ≈ 1–3`, `assumed`). | **No VPS:** `~100–250 USDT` on `SOL/XRP/DOGE`-tier `5–20 USDT` `MIN_NOTIONAL` coins (`assumed` pending live `exchangeInfo`; excludes BTC). **With `60 USD/yr` VPS:** `≥ 2,000–5,000 USDT` (`assumed`, `<3%` fixed drag). |
| **2. Cross-Sectional Momentum (XSMOM)** | Bag-holders anchored to losing altcoins ("wait for breakeven") and narrative-driven retail rotating late into exhausted leaders vs disciplined trend capital; liquidity providers absorbing sector rotation. | Narrative dispersion, staggered exchange listings, and behavioral disposition effect create relative-strength persistence. Dollar-neutral long-top / short-bottom reduces BTC beta, lowering DD vs directional bets. | `3d–14d` (`assumed`). Fails in violent **"altcoin short squeezes / momentum crashes"** when high-beta losers rebound sharply. **Critical constraint:** `<= 1x` gross means max `0.5x` long + `0.5x` short (`50 USDT` per side on `100 USDT`), halving raw return & worsening `MIN_NOTIONAL`. | **No VPS:** `~500–1,000 USDT` (`assumed`) to hold `2–3` coins/side without rounding distortion. **With `60 USD/yr` VPS:** `≥ 3,000–5,000 USDT` (`assumed`). |
| **3. Funding Carry (Perp-vs-Perp Spread or Funding-Tilt)** | Leveraged directional retail traders demanding upside exposure who pay persistent positive funding (willingly paying carry as option-like leverage cost). | Structural demand imbalance: retail in crypto prefers leveraged long perps over borrowing stablecoins on-chain. **Critical constraint:** Classic spot-perp cash-and-carry is **OUT of pure-perp scope** unless a spot leg is permitted. Under pure USDT-M `<= 1x` gross equity, only **(a) perp-vs-perp carry** (`0.5x` short high-funding / `0.5x` long low/negative-funding) or **(b) funding-rate tilt** on another strategy is feasible. | `8h` settlements held `days–weeks` (`assumed`). Fails when funding flips negative in bear markets (zero/negative yield) or basis blows out between long/short altcoin legs (spread/basis risk >> carry). On `0.5x` leg, `10%/yr` funding yield = only `5%/yr` gross (`measured`), easily erased by `0.15%` RT + altcoin volatility. | **Pure perp-vs-perp:** `≥ 1,000–2,000 USDT` (`assumed`, needs low-turnover hedged legs); **Spot-perp cash-and-carry (if authorized):** `~1,000+ USDT` (`assumed`, `0.20%` spot+perp round-trip amortized over weeks). |
| **4. Post-Liquidation Reversal** | Forced-liquidation flow from over-leveraged accounts (exchange liquidation engine dumps market orders indiscriminately without price sensitivity). | Mandatory, price-insensitive selling/buying temporarily pushes mark price below/above fair value; patient liquidity providers earn a reversal premium for absorbing inventory risk during panic. | `15m–4h` (`assumed`). **Severe data & execution risks:** (1) Binance archive lacks historical liquidation stream (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L131-L141) notes missing OI pre-Dec 2021 and no liquidation feed); proxy (wick + volume + funding flush) is noisy. (2) Knife-catching during multi-hour cascades blows up tail risk. (3) Needs **maker limit fills** (`0.02%`/side, `sourced`: fee schedule) — under `0.10%` taker + high volatility slippage (`0.10%–0.30%`, `assumed`), short-horizon edge is often eaten alive. | **Maker-only live WS required:** `≥ 1,000–5,000 USDT` (`assumed`), plus latency-tolerant VPS. Poor fit for `100 USDT` taker-only execution. |
| **5. Monograph Continual-Learning Transformer** | **Unclear — hypothesis only.** If it wins, it must exploit non-linear combinations of lagged vol/wick/funding/BTC regimes mispriced by linear traders and too fast for discretionary traders. | Persistence is **unproven** (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L27)). With `14` public backward-looking inputs and `~170k` parameters (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L155)), the economic prior is **skeptical**: any real edge is likely low-dimensional (trend/vol/funding) and better captured by simpler linear/LightGBM models unless non-linear regime switching demonstrably survives costs and DSR deflation. | `1h–24h` (`sourced`: [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L33)). Fails via (1) **overfitting / turnover bleed** at `1–24h`, (2) **plasticity/adaptation dilemma** (fast = chases noise, slow = frozen twin, [MONOGRAPH.md](file:///c:/Users/lgtm/Documents/trade/docs/MONOGRAPH.md#L434)), (3) **no edge beyond linear/GBDT baselines**. | Same execution limits as TSMOM/XSMOM; additionally requires GPU/compute cost (`assumed` `10–50 USD/mo` if cloud = `120–600 USD/yr`), making `100 USDT` unviable unless trained locally (`0 USD`, `assumed`). **Minimum practical account if edge exists:** `≥ 5,000–10,000 USDT` (`assumed`). |

---

## 4. Key Open Questions to Carry Into Round 2

1. **Pure-perp vs spot+perp:** Is a spot leg allowed for Funding Carry, or are we strictly USDT-M perpetuals only?
2. **Turnover / horizon constraint:** Should Phase 2 explicitly test **lower-frequency horizons (`24h, 72h, 168h`)** alongside `1h, 4h` so cost-drag doesn't structurally doom the baseline rules?
3. **Zero-cost local runner vs VPS:** Is live execution budgeted at `0 USD/yr` (existing home hardware) or must it clear `~60–120 USD/yr` (`assumed`) VPS cost? That single assumption flips `100 USDT` from "constrained by exchange filters" to "mathematically insolvent."
4. **Live `exchangeInfo` audit:** Freeze the exact `MIN_NOTIONAL` and `LOT_SIZE` filters across all 30 candidate coins before finalizing the 3–5 coin live basket.
