# Phase 6 Research Design: New Verified-arXiv Causal Edges (`N1`–`N4`) & Transformer Pre-/Post-Training (`T1`–`T4`)

**Owner:** Edge Researcher  
**Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Market:** Binance USDT-M Perpetual Futures (research docs only — zero live orders, zero exchange keys, zero real money)  
**Hard Objective:** Maximize expected net log growth after VIP 0 taker fees (`5.0 bps/side` = `10.0 bps` RT floor, `sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)), spread, slippage, and funding; `P(30% DD in 12m) < 5%`; external `-25%` UTC daily-loss breaker outside every model; primary track **`ACCOUNT_SIZE_USDT = 100`** (`<= 1.0×` gross equity, zero leverage; also compare `1,000` and `10,000` USDT separately).  
**Data & Seal Constraint:** Strictly unsealed `data/unsealed_panel/hourly_panel.parquet` (`2021-01-01 00:00Z` – `2023-12-17 23:00Z`; Pre-training `2021-01-01..2022-10-09 22:00Z`, Purge Gap 1 `2022-10-11`, Selection `2022-10-12..2023-12-16 22:00Z`; **Final 50% `>= 2023-12-18 00:00Z` is STRICTLY SEALED — zero reads, zero plots, zero statistics**). **Zero Open Interest (`OI`)** globally per owner decision (`sourced`: [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md), [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md)).  
**Epistemic Rule:** This document contains **zero backtest results** and **zero fabricated metrics**. Every number/claim is explicitly tagged **`measured`**, **`sourced (<link>)`**, or **`assumed`**. *"No tradable edge found"* remains a valid, successful scientific outcome.

---

## 0. Baseline Context & Why Phase 6 Exists

Existing pipeline baselines (`measured` post-fix Selection `2022-10-12..2023-12-16`, `acct_10k_top30`, `taker_1x`, from [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md#L56-L58) & [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md#L52-L54)):

- **`P1_e6_base` (`1×`, `<= 1.0×` gross):** `sigma_target = 0.12`, daily `00:00Z`, `{72, 168, 336, 720}h` `tanh` TSMOM, `sigma_720` scaling, `lambda_cov = 0.10`, `kappa_b = 4.0`. Selection `taker_1x`: net return `+19.72%`, annualized log growth `+0.1524`, `Net SR = +1.1590` (`95%` CI `[-0.55, +2.85]`), max DD `10.04%`, `P(DD >= 30%, 12m) = 0.05%` base / `2.04%` (`ρ=1.0`), turnover `39.1 RT/yr`, `DSR(K=216) = 6.36%`. Under **`taker_2x`**, `Net SR` drops to **`+0.47`** (`+6.84%` net); under **`taker_3x`**, `E6` turns negative (`-0.22` SR, `measured`). On `acct_100_alt5_nosurv` (`$100`), Selection `taker_1x` net return is `+9.41%` (`+0.0762/yr` log growth, max DD `6.74%`).
- **`L3_e6_lev5x_s60` (`5×` research comparison track, NOT primary `<= 1×`):** identical `E6` engine scaled to `sigma_target = 0.60`, `G_max = 5.0` (`sourced`: [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md#L92)).
- **Core gap:** All Phase 2–4 edges used only `close` (plus sparse `funding_per_h` / `premium_close` attempts). Rich **strictly causal microstructure, mark/premium, and cross-asset columns already stored in `hourly_panel.parquet`** remain untouched: `taker_buy_volume`, `taker_buy_quote_volume`, `quote_volume`, `volume`, `trades`, `mark_open/high/low/close`, `premium_open/high/low/close`, `last_funding_rate`, `funding_per_h`, `funding_event_rate`, `funding_interval_h`, `time_to_next_funding` (`measured` via parquet schema check).

### Standing Council View Across the 5 Core Edge Families

| Edge Family | Current Evidence / Prior | Role in Phase 6 |
| --- | --- | --- |
| **Time-series trend** | Only surviving Phase 2–4 baseline (`E6`, low `DSR` and `taker_3x`-fragile, `measured`). | Anchors `N3_uncrowded_trend` & `T4` residual Transformer. |
| **Cross-sectional momentum** | Beta-neutral `0.5×/0.5×` halves active exposure under `<= 1×` gross; vulnerable to alt short squeezes (`sourced`: [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md)). | Evolved into directional/spillover `N4_btc_spillover_trend` (avoids halving gross). |
| **Funding carry** | Static pure-perp carry (`E3`) has tiny yield vs idiosyncratic basis vol; spot-perp is out of USDT-M scope (`sourced`: [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md)). | Converted from static *level* into **basis drift (`N2`)** and **crowding-acceleration defense (`N3`)**. |
| **Post-liquidation reversal** | `15m` taker reversal peaks near `1.3 bp` gross (`sourced`: [arXiv:2608.21888](https://arxiv.org/abs/2608.21888)) and exogenous shocks defeat slowing-down alarms (`sourced`: [arXiv:2607.27070](https://arxiv.org/abs/2607.27070)). | **Not pursued as standalone taker knife-catching**; cascade/crowding intuition informs `N3` defensive gating. |
| **Monograph Transformer** | Frozen `170k`-param net faces massive overfitting risk on `~914` effective `24h` blocks (`measured` arithmetic, `ρ=0.7` `assumed` in [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)). | Tested cleanly in **Phase 6B (`T1`–`T4`)** starting small (`~35k` params) with 22 causal inputs and `E6`-residual regularization. |

---

## 1. Summary Table of 12 Live-Verified arXiv Papers

> **Citation integrity note:** Only the 12 live-verified arXiv IDs provided for Phase 6 plus verified IDs already recorded in [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md) and [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md) are cited. Where the workspace files do not store verbatim abstract figures for a paper (`2602.00776`, `1903.06033`, `2205.00974`, `2206.03246`, `1911.10107`, `2610.34153`), only qualitative structural intuition matching the verified paper title/topic is stated — **zero unverified numbers are attributed to those abstracts**.

| # | arXiv ID & Date | Authors & Title | Economic Intuition | Who Is on the Losing Side? | Why Might It Persist Post-Costs? | Exact `hourly_panel.parquet` Column Mapping (Zero OI) |
| :-: | --- | --- | --- | --- | --- | --- |
| 1 | [`2602.00776`](https://arxiv.org/abs/2602.00776) (`2026-01-31`) | Bieganowski & Slepaczuk — *Explainable Patterns in Cryptocurrency Microstructure* | Trade/order-flow imbalance, signed volume intensity, and bar-level microstructure encode persistent aggressive demand vs passive absorption. | Passive limit-order posters picking off stale quotes during directional flow regimes and uninformed retail crossing the spread late. | Slow institutional/whale execution splits orders across hours/days; multi-day aggregated OFI avoids micro-horizon fee drag (`10–15 bps` RT). | `taker_buy_quote_volume`, `taker_buy_volume`, `quote_volume`, `volume`, `trades`, `open/high/low/close` |
| 2 | [`2607.27070`](https://arxiv.org/abs/2607.27070) (`2026-07-29`) | Garcia Seuma — *Early-warning signals across seven crypto-perpetual liquidation cascades* | Across `7` major BTC perp cascades (`2022–2025`), no indicator is event-invariant (`5/7` endogenous vs `2/2` exogenous tariff shocks); only taker order-flow variance compression appears across all events (`300`-onset placebo Fisher `p ~ 5e-6`, `sourced`: [arXiv:2607.27070](https://arxiv.org/abs/2607.27070)). | Over-leveraged directional traders liquidated by the exchange engine and knife-catchers fading exogenous shock cascades. | Cascades arise structurally from perpetual margin mechanics; motivates using taker-flow/crowding **defensively** rather than blind bounce trades. | `taker_buy_quote_volume`, `quote_volume`, `trades`, `funding_interval_h`, `close`, `low`, `high` |
| 3 | [`2212.06888`](https://arxiv.org/abs/2212.06888) (`2022-12-13`) | He, Manela, Ross, von Wachter — *Fundamentals of Perpetual Futures* | Derives no-arbitrage pricing and trading-cost bounds for expiry-free perps; documents deviations comoving across coins and **diminishing over time** (`sourced`: [arXiv:2212.06888](https://arxiv.org/abs/2212.06888)). | Leveraged retail traders paying elevated perp premia/funding as an implicit leverage convenience fee. | Capital segmentation across spot/perp/on-chain venues leaves multi-day convenience-yield drift before arbitrage capital restores parity. | `premium_open/high/low/close`, `mark_close`, `close`, `funding_per_h`, `funding_event_rate`, `last_funding_rate` |
| 4 | [`2310.11771`](https://arxiv.org/abs/2310.11771) (`2023-10-18`) | Ackerer, Hugonnier, Jermann — *Perpetual Futures Pricing* | Closed-form perp pricing: perpetual price equals risk-neutral expected spot sampled at a **random time reflecting anchoring intensity** (`sourced`: [arXiv:2310.11771](https://arxiv.org/abs/2310.11771)). | Traders ignoring discrete settlement cadence and fluctuating anchoring strength when holding directional perp exposure. | Discrete `8h`/`4h`/`2h` funding settlements and variable anchoring intensity create predictable basis/mark-to-last drift over multi-day windows. | `mark_open/high/low/close`, `premium_close`, `close`, `funding_interval_h`, `time_to_next_funding`, `funding_per_h` |
| 5 | [`1903.06033`](https://arxiv.org/abs/1903.06033) (`2019-03-13`) | Kakushadze & Yu — *Altcoin-Bitcoin Arbitrage* | Structural statistical relationship and relative pricing dynamics linking altcoins to BTC, enabling cross-asset beta/lead-lag modeling. | Slow-adjusting altcoin liquidity pools and retail traders rotating sequentially from BTC into major/mid-cap alts. | Attention and balance-sheet fragmentation mean macro information prices into BTC first and diffuses into thinner altcoin perps over hours to days. | `close`, `log_return_1h`, `quote_volume`, `symbol` (`BTCUSDT` vs alts) |
| 6 | [`2205.00974`](https://arxiv.org/abs/2205.00974) (`2022-04-28`) | Li, Gong, Xu, Zhou — *Cross Cryptocurrency Relationship Mining for Bitcoin Price Prediction* | Cross-coin dependency structure and lead-lag graphs carry incremental predictive information beyond single-asset univariate price histories. | Siloed single-asset trend/discretionary traders reacting only to own-coin charts while missing systemic cross-coin contagion or rotation. | Shared collateral, unified margin accounts, and cross-venue arbitrage transmit shocks across coins asynchronously; graph/correlation conditioning dampens idiosyncratic noise. | `close`, `log_return_1h`, `quote_volume`, `symbol`, `in_top30_pit` |
| 7 | [`2206.03246`](https://arxiv.org/abs/2206.03246) (`2022-06-07`) | Kisiel & Gorse — *Portfolio Transformer for Attention-Based Asset Allocation* | End-to-end attention architecture mapping features directly to portfolio weights using differentiable risk-adjusted return loss rather than surrogate MSE/quantile error. | Naive two-stage pipelines optimizing forecast metrics poorly aligned with realized portfolio risk, correlation, and turnover. | Direct optimization concentrates model capacity on economically meaningful allocation tilts rather than wasting parameters on symmetric noise variance. | All 22 causal features + `p_bar_5m` (next-bar fill), `funding_event_rate`, `funding_settles_at_close`, `mark_close` |
| 8 | [`1911.10107`](https://arxiv.org/abs/1911.10107) (`2019-11-22`) | Zhang, Zohren, Roberts — *Deep Reinforcement Learning for Trading* | Formulates continuous position sizing (`[-1, +1]`) trained end-to-end with **cost-aware direct policy / Sharpe-like objectives** rather than separate forecast + ad-hoc rule. | High-turnover sign-flipping classifiers ignoring transaction costs and holding-period inertia during whipsaw regimes. | Embedding explicit proportional turnover penalties inside the loss teaches persistence directly, matching slow-horizon execution economics. | All 22 causal features + `p_bar_5m`, `funding_event_rate`, `mark_close`, `is_frozen`, `contract_epoch` |
| 9 | [`2009.12155`](https://arxiv.org/abs/2009.12155) (`2020-09-25`) | Rozario, Holt, West, Ng — *A Decade of Evidence of Trend Following Investing in Cryptocurrencies* | Documents strong early-era BTC trend-following performance (`255%` walk-forward ann. return reported in infancy era; treat as un-audited upper bound, `sourced`: [arXiv:2009.12155](https://arxiv.org/abs/2009.12155)). | Late-entering behavioral chasers, slow institutional allocators, and forced stop-out flow extending multi-week price moves. | Behavioral under-reaction and sequential capital flows persist at multi-day/week horizons (`72–720h`) with low turnover (`~10–40 RT/yr`), though alpha decays sharply vs pre-2021. | `close`, `log_return_1h`, `p_bar_5m`, `contract_epoch`, `is_frozen` |
| 10 | [`2602.11708`](https://arxiv.org/abs/2602.11708) (`2026-02-12`) | Bui & Nguyen — *Systematic Trend-Following with Adaptive Portfolio Construction in Cryptocurrency Markets* | `AdaptiveTrend` (`6h`, `150+` pairs, `2022–2024`, vol-calibrated stops + asymmetric `70/30` L/S bias): reports `SR = 2.41`, `max DD = -12.7%` (un-audited preprint; treat skeptically post-[arXiv:2611.01951](https://arxiv.org/abs/2611.01951), `sourced`: [arXiv:2602.11708](https://arxiv.org/abs/2602.11708)). | Symmetric risk-parity/constant-size trend followers caught in altcoin drawdowns and whipsawing in low-quality pairs. | Adaptive volatility scaling and trend diversification cut compounding drag while preserving multi-day trend persistence net of taker fees. | `close`, `log_return_1h`, `high`, `low`, `quote_volume`, `in_top30_pit`, `in_alt5_pit_nosurv` |
| 11 | [`2611.04533`](https://arxiv.org/abs/2611.04533) (`2026-11-03`) | Bicki & Akdogan — *How market volatility responds to a preceding price trend* | Minute-level BTC/ETH (`2020–2026`): positive **leverage-like time-arrowed asymmetry** (preceding trend drives future vol, peaking at `20 min`, half-decay `~90 min`; `T-odd/T-even = 0.4–0.9`, `sourced`: [arXiv:2611.04533](https://arxiv.org/abs/2611.04533)). | Symmetric rolling-vol targeters reacting too slowly to negative trend shocks that rapidly inflate realized volatility. | Structural margin/liquidation asymmetry makes downside shocks self-exciting; scaling/gating exposure asymmetrically reduces left-tail DD drag. | `close`, `log_return_1h`, `high`, `low`, `symbol` (`BTCUSDT`), `is_frozen` |
| 12 | [`2610.34153`](https://arxiv.org/abs/2610.34153) (`2026-10-25`) | Tavakoli et al. — *Certifying Reward Alignment in Portfolio Reinforcement Learning* | Formalizes the gap between surrogate training rewards (e.g., MV, Sharpe, shaped RL penalties) and the true constrained investor objective, highlighting when learned policies become misaligned. | ML/RL researchers promoting backtest winners optimized on misaligned proxies (e.g., symmetric variance or turnover-blind returns) that fail live tail/cost constraints. | No edge by itself — acts as a **mandatory governance check** for Phase 6B (`T2`/`T3`/`T4`) to avoid false discoveries and reward hacking. | All target/PnL accounting columns (`p_bar_5m`, `funding_event_rate`, `funding_settles_at_close`, `mark_close`) + `trials.parquet` |

*Additional cross-checked workspace anchors referenced qualitatively/quantitatively below (all verified in [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md) & [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)):* [`2611.01951`](https://arxiv.org/abs/2611.01951) (CTREND audit), [`2608.21888`](https://arxiv.org/abs/2608.21888) (`1.3 bp` `15m` reversal cap), [`2412.04263`](https://arxiv.org/abs/2412.04263) (`~60%` isotropic crypto correlation), [`1204.6488`](https://arxiv.org/abs/1204.6488) (`DT-NT-DT` proportional-cost buffer), [`2601.06084`](https://arxiv.org/abs/2601.06084) (funding-trend divergence), [`2612.18797`](https://arxiv.org/abs/2612.18797) (`24h` BTC ML ceiling), [`2608.25348`](https://arxiv.org/abs/2608.25348) (PIT audit & negative net SR), [`2612.23048`](https://arxiv.org/abs/2612.23048) (predictive rank ≠ post-cost rank), [`2205.13504`](https://arxiv.org/abs/2205.13504) (Linear vs Transformer), [`2306.13812`](https://arxiv.org/abs/2306.13812) (plasticity loss), [`1811.11682`](https://arxiv.org/abs/1811.11682) (experience replay), [`2605.01176`](https://arxiv.org/abs/2605.01176) (SPO turnover inflation), [`2607.00475`](https://arxiv.org/abs/2607.00475) (diff-Sharpe futures timing), [`2607.28577`](https://arxiv.org/abs/2607.28577) (Shadow Before Swap), [`2608.23761`](https://arxiv.org/abs/2608.23761) & [`2610.27255`](https://arxiv.org/abs/2610.27255) (high-shrinkage Ridge / SNR frontier).

---

## 2. Phase 6A — Four Strictly-Causal Orthogonal Edges (`N1`–`N4`)

### 2.1 Shared Causal Hygiene, Portfolio Wrapper & Edge-Case Rules (Identical to `E6`)

Every signal below is computed strictly from information **available at bar `t` close (`<= t`)**, executed at **`p_bar_5m[t+1]`** (with existing `ohlc4` fallback tracking from [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py)), zero OI, and passed through the **exact locked `E6` portfolio engine** (`research/phase2/run_phase2_edges.py` & `run_phase2_round2.py`):

1. **Active non-frozen mask:**
   $$\mathcal{A}_{i,t} = \text{present}_{i,t} \land (\neg\,\text{is\_frozen}_{i,t}) \land (\text{contract\_epoch}_{i,t} \ge 0) \land \text{isfinite}(\text{close}_{i,t}) \land (\text{close}_{i,t} > 0)$$
   Never treat frozen bars or zero-volume halts as valid `0`-return or `0`-OFI observations.
2. **Same-epoch rolling window $\mathcal{V}^{(L)}_{i,t}$:** The set of bars $u \in \{t-L+1, \dots, t\}$ satisfying $\text{contract\_epoch}_{i,u} = \text{contract\_epoch}_{i,t}$ and $\mathcal{A}_{i,u}$ (plus any stream-specific validity mask). A rolling statistic over lag $L$ is **valid iff $|\mathcal{V}^{(L)}_{i,t}| \ge 0.80\,L$** (`min_active_frac = 0.80`, matching `_rolling_epoch_log_ret` in [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py#L246)) and `epoch_active_run[t, i] >= L` (for burn-in on slow components; else output `NaN` and exclude coin `i` from eligible set $\mathcal{E}_t$ — **never impute `0`**).
3. **Common price/vol primitives (`<= t`):**
   - $r_{i,t} = \ln(\text{close}_{i,t}/\text{close}_{i,t-1})$ (`NaN` on cross-epoch/frozen bars).
   - $\sigma_{i,t}(720) = \text{std}_{\text{ddof}=1}(r_{i,u}: u \in \mathcal{V}^{(720)}_{i,t})$ (`min_periods` inherited from `PanelData`), $\sigma^{\text{ann}}_{i,t} = \max(\sigma_{i,t}(720)\sqrt{8760},\; 0.10)$ (`SIGMA_ANN_FLOOR = 0.10`, `assumed`).
   - Exact `E6` base signal (used inside `N3` and `N4`):
     $$s^{E6}_{i,t} = \frac{1}{4}\sum_{L \in \{72, 168, 336, 720\}} \tanh\!\left(\frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}\right) \in (-1, 1)$$
     where $R_{i,t}(L) = \ln(\text{close}_{i,t}/\text{close}_{i,t-L})$ requires same epoch at $t$ and $t-L$ and $\ge 80\%$ active bars.
4. **Exact `E6` sizing, covariance & no-trade buffer (`<= 1.0×` primary, zero selection tuning):**
   - Shrinkage covariance: $\Sigma^{(0.10)}_t = 8760\,(0.90\,S_t + 0.10\,\operatorname{diag}(S_t))$ (`720h` window, `min_periods=24`, symmetrized, min eig floored at `1e-12`).
   - Raw vol-scaled vector: $w^{\text{raw}}_{i,t} = s_{i,t} / \sigma^{\text{ann}}_{i,t}$ for $i \in \mathcal{E}_t$.
   - `VolNorm` (primary `P1` parity): $\sigma_{\text{target}} = 0.12$, $G_{\max} = 1.0$ (zero leverage). Research-only comparison track (`L3` parity): $\sigma_{\text{target}} = 0.60$, $G_{\max} = 5.0$ (must still report real Binance Tier 1 MMR liquidation & ruin flags, never replace the `<= 1.0×` primary objective).
   - Daily `00:00Z` rebalance with scale-invariant [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer ($\kappa_b = 4.0$, `assumed`):
     $$\delta_{i,t} = \frac{\max(G_t, 0.05)}{|\mathcal{E}_t|}\cdot\operatorname{clip}\!\left(4.0\,c_{\text{RT},i,t}^{1/3}\,\sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
   - Hourly forced closes on halts/delistings/epoch exits/universe exits + external `-25%` UTC daily-loss breaker.
   - **Data-loader note:** `PanelData` in [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py) does not yet load `quote_volume`, `taker_buy_quote_volume`, `taker_buy_volume`, `trades`, `mark_open/high/low`, `premium_open/high/low`, or `last_funding_rate` — Phase 6 code will load them strictly from unsealed `hourly_panel.parquet` with `assert_unsealed()` enabled.

---

### 2.2 `N1_ofi_trend` — Multi-Day Persistent Aggressive Taker Quote-Volume Imbalance

- **Literature anchor:** [`2602.00776`](https://arxiv.org/abs/2602.00776) (Bieganowski & Slepaczuk), [`2607.27070`](https://arxiv.org/abs/2607.27070) (taker-flow dynamics).
- **Economic rationale:**
  - *Who loses:* Passive liquidity providers quoting stale depth against persistent institutional/informed market orders, and retail traders fading multi-day aggressive accumulation/distribution too early.
  - *Why it persists post-costs:* Unlike `15m` taker reversal (capped near `1.3 bp` gross, `sourced`: [arXiv:2608.21888](https://arxiv.org/abs/2608.21888)), aggressive dollar order-flow imbalance aggregated over **`3d–30d`** reflects slow position building (TWAPs, fund inflows, sequential de-risking). It is **price-level-free** (depends purely on buy/sell aggression shares, NOT `close`), providing genuine orthogonal input to `E6`.
- **Window selection justification (`{72, 168, 336, 720}h` chosen over `{24, 72, 168, 336}h`):**
  - Aligns `1:1` with `E6`'s exact lookbacks (zero extra hyperparameter degrees of freedom) and removes the noisy `24h` component from daily-rebalanced `00:00Z` trading, keeping expected turnover in **`~20–45 RT/yr`** (`assumed` → `2.0%–6.75%/yr` drag at `10–15 bps` RT, `measured` arithmetic) rather than `100+ RT/yr`. (`ofi_24h` is reserved for the Phase 6B Transformer input feature vector, where a smooth model can gate short-term exhaustion!)
- **Exact strictly-causal formula:**
  1. **Hourly valid flow mask:**
     $$\mathcal{F}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{QV}_{i,u}) \land (\text{QV}_{i,u} > 0) \land \text{isfinite}(\text{TBQV}_{i,u}) \land (\text{TBQV}_{i,u} \ge 0)$$
     where $\text{QV} = \text{quote\_volume}$ and $\text{TBQV} = \text{taker\_buy\_quote\_volume}$.
  2. **Hourly aggressive imbalance (safe clip handles tiny floating-point overshoot `TBQV = QV + 1e-12`):**
     $$\text{ofi}_{i,u} = \begin{cases} \operatorname{clip}\!\left(\dfrac{2\,\text{TBQV}_{i,u}}{\text{QV}_{i,u}} - 1,\; -1.0,\; +1.0\right), & \text{if } \mathcal{F}_{i,u} \\ \text{NaN}, & \text{otherwise} \end{cases}$$
  3. **Quote-volume-weighted multi-day OFI** (down-weights thin dead hours, emphasizes real dollar flow; let $\mathcal{V}^{(L)}_{i,t}$ be same-epoch bars in $\{t-L+1,\dots,t\}$ satisfying $\mathcal{F}_{i,u}$):
     $$\overline{\text{OFI}}^{(L)}_{i,t} = \operatorname{clip}\!\left(\frac{2\sum_{u \in \mathcal{V}^{(L)}_{i,t}} \text{TBQV}_{i,u}}{\sum_{u \in \mathcal{V}^{(L)}_{i,t}} \text{QV}_{i,u}} - 1,\; -1.0,\; +1.0\right)$$
     Valid iff $|\mathcal{V}^{(L)}_{i,t}| \ge 0.80\,L$ AND $\sum \text{QV} > 0$ (else `NaN`).
  4. **Causal dispersion scaling (zero trend-cancellation!):** Do **NOT** subtract a `720h` mean (that would erase the `720h` directional signal). Because `ofi` is structurally centered at `0.0` (`50/50` aggressive buy/sell), scale solely by causal `720h` hourly std (`min_periods = 168`, same epoch):
     $$\sigma^{\text{ofi}}_{i,t}(720) = \text{std}_{\text{ddof}=1}\!\left(\text{ofi}_{i,u}: u \in \mathcal{V}^{(720)}_{i,t}\right), \qquad s^{\text{eff}}_{L,i,t} = \max\!\left(\sigma^{\text{ofi}}_{i,t}(720)\sqrt{\frac{4.0}{L}},\; 0.005\right)$$
     *(The factor `4.0` conservatively adjusts for mild positive hourly OFI autocorrelation, `assumed`, placing `z` in `O(1)` inside `tanh` with the same `720h` burn-in as `E6`.)*
  5. **Composite `N1` signal:**
     $$s^{N1}_{i,t} = \frac{1}{4}\sum_{L \in \{72, 168, 336, 720\}} \tanh\!\left(\frac{\overline{\text{OFI}}^{(L)}_{i,t}}{s^{\text{eff}}_{L,i,t}}\right) \in (-1, 1)$$
     Eligible iff all four horizons AND $\sigma^{\text{ofi}}_{i,t}(720)$ are finite (`NaN` burn-in `< 720h` excluded cleanly).
- **Expected turnover & cost drag:** `20–45 RT/yr` (`assumed`) → `2.0%–6.75%/yr` at `10–15 bps` RT (`measured` arithmetic).
- **Failure regime & honesty check:** In crypto, aggressive buying can either *drive* trends (continuation) OR reflect *exhausted* market-order FOMO (mean reversion). Also check `corr(N1, E6)` and paired `168h` block bootstrap — if `N1` merely lags price with worse net SR, kill it. For `$100` (`alt5_pit_nosurv`), quantized `$5–$6` floors dampen small tilts; evaluate separately from `$1k`/`$10k`.

---

### 2.3 `N2_basis_momentum` — Perpetual Premium Slope & `close / mark_close` Basis Momentum

- **Literature anchor:** [`2212.06888`](https://arxiv.org/abs/2212.06888) (He et al.), [`2310.11771`](https://arxiv.org/abs/2310.11771) (Ackerer et al.), [`2601.06084`](https://arxiv.org/abs/2601.06084) (Badawi et al.).
- **Economic rationale:**
  - *Who loses:* Static carry traders staying flat or mispositioned when leverage demand shifts structurally (e.g., shorting high static basis right as convenience yield surges in an early bull phase, or longing deeply discounted basis during a solvency spiral).
  - *Why it persists post-costs:* Measures **drift / momentum in futures convenience yield** rather than static carry level (`E3`). When the `3d–7d` perpetual premium rises steadily relative to its `14d–30d` baseline — *and* traded `close` leads smoothed `mark_close` — arbitrageurs and slow margin traders take days to reallocate collateral across venues. Static level bias cancels out automatically inside the fast-minus-slow differences.
- **Exact strictly-causal formula:**
  1. **Safe stream masks:**
     - Premium valid: $\mathcal{P}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{premium\_close}_{i,u}) \land (\text{funding\_interval\_h}_{i,u} > 2.0 \lor \text{isnan}(\text{funding\_interval\_h}_{i,u}))$ *(masks crisis `<= 2h` regime prints; clip `premium_close` to `[-0.05, +0.05]` to protect against single-bar corruption)*.
     - Mark-basis valid: $\mathcal{B}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{mark\_close}_{i,u}) \land (\text{mark\_close}_{i,u} > 0) \land (\text{close}_{i,u} > 0)$.
       $$b_{i,u} = \begin{cases} \operatorname{clip}\!\left(\ln\!\left(\dfrac{\text{close}_{i,u}}{\text{mark\_close}_{i,u}}\right),\; -0.05,\; +0.05\right), & \text{if } \mathcal{B}_{i,u} \\ \text{NaN}, & \text{otherwise} \end{cases}$$
  2. **Causal smoothed means & dispersions** (same-epoch window, require `>= 0.80 * W` valid observations):
     $$\bar{p}^{(W)}_{i,t} = \operatorname{mean}_{u \in \mathcal{V}^{(W)}_{i,t}}(\text{premium\_close}_{i,u}), \qquad \bar{b}^{(W)}_{i,t} = \operatorname{mean}_{u \in \mathcal{V}^{(W)}_{i,t}}(b_{i,u})$$
     $$\sigma^{p}_{i,t}(720) = \text{std}_{\text{ddof}=1}\!\left(\text{premium\_close}_{i,u}: u \in \mathcal{V}^{(720)}_{i,t}\right), \qquad \sigma^{b}_{i,t}(720) = \text{std}_{\text{ddof}=1}\!\left(b_{i,u}: u \in \mathcal{V}^{(720)}_{i,t}\right)$$
     *(Floors: `1e-4` = `1 bp` on `sigma_p_720` and `1e-4` on `sigma_b_720`, `assumed`, preventing blow-up during dead-flat basis periods.)*
  3. **Three normalized slope components (pure drift, zero static level):**
     $$z^{\text{pm},(72,336)}_{i,t} = \frac{\bar{p}^{(72)}_{i,t} - \bar{p}^{(336)}_{i,t}}{\max(\sigma^{p}_{i,t}(720),\, 10^{-4})}, \qquad z^{\text{pm},(168,720)}_{i,t} = \frac{\bar{p}^{(168)}_{i,t} - \bar{p}^{(720)}_{i,t}}{\max(\sigma^{p}_{i,t}(720),\, 10^{-4})}$$
     $$z^{\text{bm}}_{i,t} = \frac{\bar{b}^{(24)}_{i,t} - \bar{b}^{(168)}_{i,t}}{\max(\sigma^{b}_{i,t}(720),\, 10^{-4})}$$
  4. **Composite `N2` signal (fixed a priori weights `0.40 / 0.40 / 0.20`, `assumed`):**
     $$s^{N2}_{i,t} = 0.40\,\tanh\!\left(z^{\text{pm},(72,336)}_{i,t}\right) + 0.40\,\tanh\!\left(z^{\text{pm},(168,720)}_{i,t}\right) + 0.20\,\tanh\!\left(z^{\text{bm}}_{i,t}\right) \in (-1, 1)$$
     Eligible iff all three components, both `720h` stds, and `epoch_active_run >= 720` are satisfied.
- **Expected turnover & cost drag:** `18–40 RT/yr` (`assumed`) → `1.8%–6.0%/yr` at `10–15 bps` RT (`measured` arithmetic).
- **Failure regime & honesty check:** In calm `2023` chop when `premium_close` oscillates tightly near Binance's `+0.01%/8h` clamp (`interest rate` baseline), slope noise can dominate real convenience-yield shifts. Also note: `b_{i,t}` (`close/mark_close`) can mean-revert rapidly after wick spikes rather than drift — report an **informational** decomposition of the `0.80` premium-slope leg vs the `0.20` mark-basis leg (do NOT re-weight on Selection!).

---

### 2.4 `N3_uncrowded_trend` — `E6` Conditioned/Damped by Funding Acceleration & Premium Crowding

- **Literature anchor:** [`2601.06084`](https://arxiv.org/abs/2601.06084) (funding-trend divergence), [`2212.06888`](https://arxiv.org/abs/2212.06888) (perp premia), [`2607.27070`](https://arxiv.org/abs/2607.27070) (cascade risk), [`2611.04533`](https://arxiv.org/abs/2611.04533) (asymmetric trend-to-vol shocks).
- **Why this differs cleanly from Phase 2's weak `E5_mom_plus_funding`:** Phase 2 `E5` used a *static* funding level with a *two-sided* multiplier (`[0.25, 1.25]`), hurting performance in sustained positive-funding bulls and flipping exposure inside zero-funding ranges (`Selection NSR = +0.5144` vs `E6 +1.1591`, `measured` [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md#L53-L57)). **`N3` fixes all three flaws:** (1) measures **funding *acceleration* (`72h − 336h`) + `premium_close` z-score**, (2) adds a **`0.5σ` dead-zone** so healthy aligned trends are untouched, and (3) is **strictly defensive** (`d_{i,t} ∈ [0.20, 1.00]`, zero amplification above `1.0`).
- **Economic rationale:**
  - *Who loses:* Late-cycle leveraged longs piling into surging positive funding / stretched premia right before a liquidation flush (and panic shorts piling into plunging negative funding right before a violent short squeeze).
  - *Why it persists post-costs:* Retail chases leverage nonlinearly at trend tops/bottoms; throttling *only* the overcrowded tail preserves `E6`'s core trend edge while trimming drawdown and funding drag without adding much turnover!
- **Exact strictly-causal formula:**
  1. **Base trend:** $s^{E6}_{i,t}$ (exact `E6` formula).
  2. **Causal funding validity & acceleration (`Δf`):**
     - Valid mask $\mathcal{D}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{funding\_per\_h}_{i,u}) \land (\text{funding\_interval\_h}_{i,u} > 2.0)$ (excludes `<= 2h` crisis interval regimes; require `>= 0.80 * W` valid bars in window).
     - $\bar{f}^{(72)}_{i,t} = \operatorname{mean}_{72}(f_{i,u})$, $\bar{f}^{(336)}_{i,t} = \operatorname{mean}_{336}(f_{i,u})$, $\sigma^{f}_{i,t}(720) = \text{std}_{\text{ddof}=1}(f_{i,u} \in \mathcal{V}^{(720)}_{i,t})$.
     - Floor `5e-6 /h` (`= 4.38%/yr` annualized, `measured`: `5e-6 * 8760 = 0.0438`, `assumed` floor):
       $$z^{\Delta f}_{i,t} = \operatorname{clip}\!\left(\frac{\bar{f}^{(72)}_{i,t} - \bar{f}^{(336)}_{i,t}}{\max(\sigma^{f}_{i,t}(720),\, 5 \times 10^{-6})},\; -3.0,\; +3.0\right)$$
  3. **Causal premium crowding z-score (`z_p`):** Using mask $\mathcal{P}_{i,u}$ and `premium_close` clipped to `[-0.05, +0.05]`:
     $$z^{p}_{i,t} = \operatorname{clip}\!\left(\frac{\bar{p}^{(72)}_{i,t} - \mu^{p}_{i,t}(720)}{\max(\sigma^{p}_{i,t}(720),\, 10^{-4})},\; -3.0,\; +3.0\right)$$
  4. **Composite crowding index & directional misalignment:**
     $$C_{i,t} = 0.50\,z^{\Delta f}_{i,t} + 0.50\,z^{p}_{i,t}, \qquad q^{\text{crowd}}_{i,t} = \operatorname{sign}(s^{E6}_{i,t}) \cdot C_{i,t}$$
     - When **long** (`s^{E6} > 0`): `q_crowd > 0` iff funding is surging AND/OR premium is stretched above its `30d` mean.
     - When **short** (`s^{E6} < 0`): `q_crowd > 0` iff funding is plunging AND/OR premium is stretched below its `30d` mean.
  5. **Monotone defensive damper (`η = 0.35`, dead-zone `0.50`, floor `0.20`, all `assumed` fixed priors):**
     $$d_{i,t} = \operatorname{clip}\!\left(1.0 - 0.35 \cdot \max\!\left(0.0,\; q^{\text{crowd}}_{i,t} - 0.50\right),\; 0.20,\; 1.00\right)$$
     *Special safety rule:* if `funding_interval_h[t, i] <= 2.0` (live crisis funding cadence), force `d_{i,t} = 0.50` rather than silently bypassing the guard. If `z^{\Delta f}` or `z^p` is `NaN` during benign burn-in (`< 720h`), mark coin ineligible for `N3` (do not silently fall back to `E6` when testing `N3`!).
  6. **Signal:**
     $$s^{N3}_{i,t} = d_{i,t} \cdot s^{E6}_{i,t} \in (-1, 1)$$
- **Expected turnover & cost drag:** `30–50 RT/yr` (`assumed`; slightly above `E6`'s `39.1 RT/yr` `measured` if crowding flips inside trends, partially muted by `kappa_b = 4.0` buffer) → `3.0%–7.5%/yr` at `10–15 bps` RT (`measured` arithmetic).
- **Failure regime & honesty check:** In parabolic blow-off rallies (early 2021 altseason), throttling longs early sacrifices right-tail upside. **Strict kill rule vs `E6`:** Must either (a) beat `P1_e6_base` on paired `168h` block-bootstrapped net log growth / Sharpe **OR** (b) slash max DD and `P(DD >= 30%, 12m)` while preserving `>= 90%` of `E6` net log growth at both `taker_1x` and `taker_2x`. Otherwise retain simpler `E6`.

---

### 2.5 `N4_btc_spillover_trend` — BTC-to-Altcoin Lead-Lag Spillover & Downside Correlation-Crowding Trend

- **Literature anchor:** [`1903.06033`](https://arxiv.org/abs/1903.06033) (Kakushadze & Yu), [`2205.00974`](https://arxiv.org/abs/2205.00974) (Li et al.), [`2412.04263`](https://arxiv.org/abs/2412.04263) (`~60%` isotropic crypto correlation), [`2611.04533`](https://arxiv.org/abs/2611.04533) (BTC negative-trend volatility response).
- **Economic rationale:**
  - *Who loses:* Siloed altcoin traders ignoring BTC macro trend shifts, and over-allocated alt longs caught when BTC rolls over and pairwise correlations surge toward `1.0`.
  - *Why it persists post-costs:* Liquidity and macro order flow concentrate in `BTCUSDT` first; altcoins adjust with lag over `1–3` days during calm rotation (`1903.06033`, `2205.00974`) and snap instantaneously downward during stress (`2412.04263`, `2611.04533`). Conditioning own trend on **beta-aligned BTC trend + 3-day catch-up gap + downside correlation crowding** stays low-turnover (`daily 00:00Z`) and preserves `1.0×` directional capital efficiency (unlike `0.5×/0.5×` dollar-neutral `E2`).
- **Exact strictly-causal formula:**
  1. **For `BTCUSDT` (`i == btc_idx`):** $s^{N4}_{\text{BTC},t} = s^{E6}_{\text{BTC},t}$ (zero self-lag artifact; requires valid BTC `E6`).
  2. **For every altcoin `i != btc_idx`:** require valid `E6` on **both** coin `i` and `BTCUSDT`, valid `72h` returns on both, and `>= 168` overlapping valid same-epoch hourly return pairs in `{t-719, ..., t}`:
     $$\hat{\beta}_{i,t} = \operatorname{clip}\!\left(\frac{\widehat{\operatorname{Cov}}_{720}(r_{i,\cdot},\, r_{\text{BTC},\cdot})}{\max\!\left(\widehat{\operatorname{Var}}_{720}(r_{\text{BTC},\cdot}),\; 10^{-8}\right)},\; 0.0,\; 2.5\right)$$
     $$\rho^{+}_{i,t} = \operatorname{clip}\!\left(\frac{\hat{\beta}_{i,t}\,\sigma_{\text{BTC},t}(720)}{\max(\sigma_{i,t}(720),\, 10^{-8})},\; 0.0,\; 1.0\right)$$
     *(Note: $\rho^+_{i,t}$ is the clipped positive rolling correlation between alt `i` and BTC — naturally bounded in `[0, 1]` and excludes spurious negative-beta outliers.)*
  3. **Three-part raw spillover signal (`0.55 / 0.30 / 0.15` fixed a priori weights, `assumed`):**
     - Own trend: $s^{E6}_{i,t}$
     - BTC slow spillover: $\rho^{+}_{i,t}\,s^{E6}_{\text{BTC},t}$
     - **3-day (`72h`) beta-adjusted catch-up gap** (chosen over `24h` to slash daily-rebal turnover):
       $$g^{(72)}_{i,t} = \tanh\!\left(\frac{\hat{\beta}_{i,t}\,R_{\text{BTC},t}(72) - R_{i,t}(72)}{\sigma_{i,t}(720)\sqrt{72}}\right)$$
     $$s^{\text{raw}}_{i,t} = 0.55\,s^{E6}_{i,t} + 0.30\,\rho^{+}_{i,t}\,s^{E6}_{\text{BTC},t} + 0.15\,g^{(72)}_{i,t}$$
  4. **Downside correlation-crowding haircut** (activates ONLY on alt **longs** during negative BTC trend + elevated correlation crowding `rho+ > 0.75`, floor `0.50`, `assumed`):
     $$k^{\text{corr}}_{i,t} = \begin{cases} 1.0 - 0.50 \cdot \dfrac{\rho^{+}_{i,t} - 0.75}{0.25}, & \text{if } s^{\text{raw}}_{i,t} > 0 \;\land\; s^{E6}_{\text{BTC},t} < 0 \;\land\; \rho^{+}_{i,t} > 0.75 \\ 1.0, & \text{otherwise} \end{cases}$$
     $$s^{N4}_{i,t} = \operatorname{clip}\!\left(k^{\text{corr}}_{i,t} \cdot s^{\text{raw}}_{i,t},\; -1.0,\; +1.0\right)$$
  5. **Missing BTC bar guard:** If `BTCUSDT` is frozen/missing or fails burn-in at bar `t`, exclude altcoin spillover updates (`NaN` → ineligible on `N4`; no stale BTC carry-forward).
- **Expected turnover & cost drag:** `25–50 RT/yr` (`assumed`; `g^{(72)}` adds modest turnover vs `E6`) → `2.5%–7.5%/yr` at `10–15 bps` RT (`measured` arithmetic).
- **Failure regime & orthogonality warning:** During **idiosyncratic altcoin blow-ups** (e.g., `LUNA`, `FTT` insolvency) where BTC is flat/up, a positive `g^{(72)}` gap could buy a crashing coin thinking it will "catch up" to BTC! Mitigated partially by `0.55` own-trend weight and `0.15` cap on `g^{(72)}`, **but must be explicitly audited on May 2022 & Nov 2022!** Also report `corr(N4, E6)` explicitly: if `corr > 0.90`, treat `N4` as a BTC-tilt refinement rather than an orthogonal edge.

### 2.6 Phase 6A Edge Comparison Summary

| Edge ID | Unused Panel Columns Unlocked | Expected RT/yr (`assumed`) | Cost Drag @ `10–15 bps` RT (`measured`) | `100 USDT` (`alt5_pit_nosurv`) Fit | `1k` / `10k USDT` Fit | Primary Risk / Kill Trigger |
| --- | --- | ---: | ---: | --- | --- | --- |
| **`N1_ofi_trend`** | `taker_buy_quote_volume`, `quote_volume` | `20–45` | `2.0%–6.75%/yr` | Moderate (lumpy `$6` floor) | Good | OFI may merely lag price or reflect retail exhaustion; kill if `<= E6` on `taker_1x/2x`. |
| **`N2_basis_momentum`** | `premium_close`, `mark_close` | `18–40` | `1.8%–6.00%/yr` | Moderate (calm bands reduce delta) | Good | Flat `+0.01%/8h` calm regimes; mark-basis reversion fights slope drift. |
| **`N3_uncrowded_trend`** | `funding_per_h`, `funding_interval_h`, `premium_close` | `30–50` | `3.0%–7.50%/yr` | Moderate (dampening trims lumpy slots) | Good | Cuts parabolic bull tails; must improve DD or net SR vs `P1_e6_base`. |
| **`N4_btc_spillover_trend`** | Cross-asset `BTCUSDT` `close` / `r_1h` | `25–50` | `2.5%–7.50%/yr` | Good (only `5` alts + `BTC` ref) | Good | Catch-up trap on idiosyncratic collapses (`LUNA`/`FTT`); high `corr(N4, E6)` risk. |

*(Note: Equal-risk combination blends with `P1_e6_base` — e.g. `50/50` `E6 + N*` — should be pre-registered **only** for edges that pass standalone screening, strictly logged inside `research/trials.parquet` for DSR accounting.)*

---

## 3. Phase 6B — Transformer Pre-Training & Post-Training Specification (`T1`–`T4`)

> **Governance Reminder:** Prior literature strongly cautions against un-gated deep learning on weak-SNR crypto OHLCV (`2205.13504`, `2612.18797`, `2608.25348`, `2612.23048`). Every Transformer arm (`T1`–`T4`) **MUST** be benchmarked on the **exact same `22` inputs** against (a) `P1_e6_base`, (b) a high-shrinkage **Ridge Linear baseline** (`2608.23761`, `2610.27255`), and (c) `T0` Null Canary (`0` leaks). **Start with the Monograph Small Transformer** (`2` layers, `d_model = 32`, `4` heads, `d_ff = 128`, `~35k` params, `measured` `34,837` w/ PE in [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md), `W = 256` causal mask, **no coin ID embedding**); only test Medium (`3/64/256`, `~170k` params, Monograph Sec 5) if Small beats `P1_e6_base` or Ridge out-of-sample.

### 3.1 Exact 22 Causal Transformer Input Features (Zero OI, All `<= t` Close)

All inputs mask `is_frozen` bars and cross-`contract_epoch` boundaries to `NaN` before clipping to **`[-5.0, +5.0]`** (`FEATURE_CLIP = 5.0`, Monograph Sec 4 & [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py#L18-L35)). Any train-time z-score scaler (if used) is fit **strictly inside the chronological training slice/fold** — never across Selection.

| Group | # | Exact Feature Name | Causal Formula / Source | Clip / Bounds |
| --- | :-: | --- | --- | :---: |
| **Monograph Base (14)** | 1–14 | `r_1h`, `r_4h`, `r_24h`, `body`, `upper_wick`, `lower_wick`, `vol_ratio`, `volume_ratio`, `funding_per_h`, `time_to_next_funding`, `btc_r_1h`, `btc_r_24h`, `tod_sin`, `tod_cos` | Exact output of [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py#L18-L33) (`frozen_mask=is_frozen`, `contract_epoch` passed). | `[-5.0, +5.0]` |
| **TSMOM Anchor (4)** | 15–18 | `tsmom_72h`, `tsmom_168h`, `tsmom_336h`, `tsmom_720h` | $\tanh\!\left(R_{i,t}(L) / (\sigma_{i,t}(720)\sqrt{L})\right)$ for $L \in \{72, 168, 336, 720\}\text{h}$ (exact `E6` components). | `(-1.0, +1.0)` |
| **New Phase 6B (4)** | 19 | **`ofi_24h`** | $\overline{\text{OFI}}^{(24)}_{i,t} / \max\!\left(\sigma^{\text{ofi}}_{i,t}(720)\sqrt{4.0/24.0},\; 0.01\right)$ (valid mask $\mathcal{F}$, `>= 20/24` active same-epoch bars). | `[-5.0, +5.0]` |
| | 20 | **`ofi_168h`** | $\overline{\text{OFI}}^{(168)}_{i,t} / \max\!\left(\sigma^{\text{ofi}}_{i,t}(720)\sqrt{4.0/168.0},\; 0.005\right)$ (`>= 135/168` active same-epoch bars). | `[-5.0, +5.0]` |
| | 21 | **`premium_mom_168h`** | $\left(\bar{p}^{(168)}_{i,t} - \bar{p}^{(720)}_{i,t}\right) / \max\!\left(\sigma^{p}_{i,t}(720),\; 10^{-4}\right)$ (mask $\mathcal{P}$, `premium_close` clipped `[-0.05, +0.05]`). | `[-5.0, +5.0]` |
| | 22 | **`funding_delta_72h`** | $\left(\bar{f}^{(72)}_{i,t} - \bar{f}^{(336)}_{i,t}\right) / \max\!\left(\sigma^{f}_{i,t}(720),\; 5 \times 10^{-6}\right)$ (mask $\mathcal{D}$, `funding_interval_h > 2.0`). | `[-5.0, +5.0]` |

**NaN Handling Protocol (strictly leak-free):** Emit a binary validity flag or substitute `0.0` *only after* verifying inputs are zero-centered standardized ratios, **and mask the loss at bar `t`** whenever the target bar or `> 25%` of the `22` features at the query step are missing (never drop a delisted coin's terminal `force_close_flag` loss term!).

---

### 3.2 Four Transformer Training / Post-Training Arms (`T1`–`T4`)

#### `T1` — Pinball Quantile Forecast Loss (Monograph Sec 6.1 Baseline)
- **Target & loss:** Normalized delayed `p_bar_5m` log return $y_{t,h} = \ln(\bar{P}_{t+h}/\bar{P}_t) / (\sigma_t\sqrt{h})$ across $H = \{1, 4, 24\}\text{h}$ and $Q = \{0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98\}$:
  $$\mathcal{L}_{\text{tahmin}} = \frac{1}{|H||Q|}\sum_{h \in H}\sum_{\tau \in Q}\max\!\big(\tau e,\; (\tau - 1)e\big), \qquad e = y_{t,h} - \hat{q}^{\tau}_{t,h}$$
- **Decision map:** Fixed deterministic Monograph Sec 5.2 rule ($\mu_{t,h}$, schedule-aware funding $F_{t,h}$, no-trade band $b_t$, portfolio multiplier $m_t$) — zero gradient flowing from PnL back into the Transformer.
- **Why included & key weakness:** Strong distributional control (outlier-robust, captures skew/tail width). **Weakness:** Spends the vast majority of model capacity modeling symmetric volatility scale rather than directional sign, and **lower pinball loss does NOT guarantee higher post-cost net log growth** (`sourced`: [arXiv:2612.23048](https://arxiv.org/abs/2612.23048)).

#### `T2` — Differentiable Direct Net-of-Cost Policy Loss (`L_poz` / `L_log`)
- **Literature anchor:** Monograph Sec 6.2, [`2206.03246`](https://arxiv.org/abs/2206.03246) (Kisiel & Gorse Portfolio Transformer), [`1911.10107`](https://arxiv.org/abs/1911.10107) (Zhang, Zohren & Roberts Deep RL), [`2607.00475`](https://arxiv.org/abs/2607.00475) (Pollok & Robik diff-Sharpe futures).
- **Smooth differentiable policy head (replaces zero-gradient clip/dead-band in Monograph Sec 5.2 during backprop):**
  $$a_{i,t}(\theta) = \tanh\!\big(u_{i,t}(\theta)\big) \in (-1, 1), \qquad \tilde{a}_{i,t}(\theta) = \frac{a_{i,t}(\theta)}{\max\!\left(1.0,\; \frac{1}{G_{\max}}\sum_{j \in \mathcal{U}_t}|a_{j,t}(\theta)| + \varepsilon\right)}$$
  *(Primary: $G_{\max} = 1.0$, $\varepsilon = 10^{-8}$, `assumed`. For `T2`, evaluate at daily `00:00Z` decision bars with `24h` realized net returns $r^{(24)}_{i,t+1} = \ln(\bar{P}_{i,t+24}/\bar{P}_{i,t})$ and cumulative `24h` funding $f^{(24)}_{i,t+1}$, matching `E6`'s cadence and eliminating `1h` fee churn! Also compare `1h` cadence only as diagnostic.)*
- **Exact net-of-cost differentiable portfolio return (pseudo-Huber `L1` turnover for finite gradients at `Δa = 0`):**
  $$R_{t+1}(\theta) = \sum_{i \in \mathcal{U}_t}\left[\tilde{a}_{i,t}(\theta)\,\big(r_{i,t+1} - f_{i,t+1}\big) - m_{\text{cost}}\,c_{i,t}\sqrt{\big(\tilde{a}_{i,t}(\theta) - \tilde{a}_{i,t-1}(\theta)\big)^2 + \varepsilon_c^2}\right]$$
  with $\varepsilon_c = 10^{-4}$ (`assumed`), actual per-coin one-way VIP 0 cost $c_{i,t}$ (`5.0 bps` fee + half-spread + base slip + `0.05 * sigma_1h`), and optional cost-multiplier training regularizer $m_{\text{cost}} \in \{1.0, 2.0\}$ (`assumed`; training at `2×` suppresses fragile micro-trades per [`2605.01176`](https://arxiv.org/abs/2605.01176)).
- **Two exact objective options (lock ONE per `trials.parquet` entry!):**
  - **`L_poz` (Monograph Sec 6.2 quadratic MV):** $\mathcal{L}_{\text{poz}}(\theta) = \frac{1}{T}\sum_t\left[\frac{\lambda}{2} R_{t+1}(\theta)^2 - R_{t+1}(\theta)\right]$ ($\lambda = 1.0$ approximates full Kelly; $\lambda = 2.0$–$4.0$ approximates half/quarter-Kelly, `assumed`).
  - **`L_log` (Exact log-growth alignment):** $\mathcal{L}_{\text{log}}(\theta) = -\frac{1}{T}\sum_t \ln\!\big(1 + \operatorname{clip}(R_{t+1}(\theta),\; -0.95,\; +\infty)\big) + \frac{\lambda_{\text{var}}}{2}\operatorname{Var}(R)$ (directly optimizes the owner's primary log-growth objective!).
- **Inference execution:** Feed the learned signal through exact `VolNorm(..., sigma_target=0.12, G_max=1.0)` + `kappa_b = 4.0` buffer + `Decimal` floor rounding + `-25%` daily-loss breaker so `T2` competes on an **identical footing** with `P1_e6_base`!
- **Why `T2` beats `T1` theoretically:** Zero wasted capacity on symmetric volatility scale; **exact cross-sectional + cost-adjusted gradient signal** flows directly into attention weights (`2206.03246`, `1911.10107`). Note, however, that backpropagating through realized returns cuts effective SNR drastically compared to vol prediction!

#### `T3` — Weekly Online Continual Post-Training (vs Weekly From-Scratch Rival)
- **Protocol (adapted from Monograph Sec 7 & upgraded with verified arXiv guards):**
  1. Pre-train `T2` (or `T1`) on Pre-training (`2021-01..2022-10-09`) → save frozen twin $\theta_{\text{frozen}}$.
  2. Walk forward **weekly** (`Mon 00:00Z`) through Selection using **strictly matured labels only** (respect `24h` label delay — zero unmatured bar leaks!).
  3. **50/50 Replay Buffer ([`1811.11682`](https://arxiv.org/abs/1811.11682)):** Half of each mini-batch sampled uniformly from all prior matured windows; half sampled with `30d` exponential recency half-life (`assumed`, Monograph Sec 7.2). *Ablate uniform-only replay* to prevent chasing `4`-week regime noise.
  4. **Slow EMA Deployment Copy (Monograph Sec 7.3):** Trade with $\bar{\theta}_w = (1 - \alpha_w)\bar{\theta}_{w-1} + \alpha_w \theta_w$ ($\alpha_w = 0.25$ weekly ≈ `~2.4w` effective half-life, matching hourly `α = 0.01` `~69h` smoothed scale at weekly cadence, `assumed`).
  5. **Plasticity Protection ([`2306.13812`](https://arxiv.org/abs/2306.13812)):** L2 weight decay (`1e-2` AdamW, `assumed`) + small weight perturbation option; track hidden-layer effective rank weekly (Monograph Sec 7.4).
  6. **Shadow Before Swap (`SBS`) Promotion Gate ([`2607.28577`](https://arxiv.org/abs/2607.28577)):** Do NOT blindly deploy every weekly update — promote challenger $\theta_w$ only if it improves paired validation loss (`L_poz` or `NLL`/pinball) over incumbent $\bar{\theta}_{w-1}$ on the most recent matured out-of-sample holdout window (Dutta cut model swaps by **`-78.4%`**, `sourced`: [arXiv:2607.28577](https://arxiv.org/abs/2607.28577)).
- **Mandatory rival:** Compare **`T3` continual** strictly against **(a) `T2` frozen** (tests whether updating helps *at all*) AND **(b) weekly from-scratch retrain** (Monograph Sec 10.2: tests whether continual state beats clean resets!).

#### `T4` — `E6`-Residual Transformer Post-Training (Highest-Prior Phase 6B Architecture)
- **Exact residual signal formula:**
  $$s^{T4}_{i,t}(\theta) = \operatorname{clip}\!\left(s^{E6}_{i,t} + 0.50 \cdot \tanh\!\big(f_\theta(X_{i,t-W+1:t})\big),\; -1.0,\; +1.0\right)$$
  - **Zero-initialization invariant:** Initialize the final linear head `(W_out, b_out) = (0, 0)` so at training step `0`, **`T4 ≡ P1_e6_base` exactly**! Every gradient step must earn its departure from the surviving economic baseline.
  - **Bounded adjustment (`±0.50`):** Prevents the neural network from flipping a strong `+1.0` macro trend into `-1.0` short purely on transient noise; allows `f_theta` to dampen crowded/exhausted trends by up to `50%` or add orthogonal conviction from `ofi_24h`, `ofi_168h`, `premium_mom_168h`, `funding_delta_72h`.
- **Objective with shrinkage-to-`E6` prior (`2608.23761`, `2610.27255`):**
  $$\mathcal{L}_{T4}(\theta) = \mathcal{L}_{\text{poz/log}}\!\big(s^{T4}(\theta)\big) + \beta_{\text{res}}\cdot\frac{1}{T N}\sum_{t,i}\Big(0.50\,\tanh\!\big(f_\theta(X_{i,t-W+1:t})\big)\Big)^2$$
  where $\beta_{\text{res}} > 0$ (`assumed`, e.g., strong fixed prior penalty) guarantees that **when SNR ≈ 0, the optimal solution gracefully collapses back to `s^{E6}`** instead of overfitting noise!
- **Inference wrapper:** Pass $s^{T4}_{i,t}$ into exact `E6` `VolNorm(s^{T4} / sigma_ann, Sigma_t^{(0.10)}, 0.12)` + `kappa_b = 4.0` buffer + `Decimal` floor rounding + `-25%` daily-loss breaker.
- **Why `T4` has the strongest scientific prior of `T1`–`T4`:** On `~914` effective `24h` blocks (`measured` arithmetic), learning `{72..720}h` trend from scratch wastes parameters and variance. Starting *at* `E6` isolates the exact incremental value of the `22` features + attention nonlinearity as a **falsifiable residual hypothesis** (`Δ = T4 − P1_e6_base`).

---

### 3.3 Honest Failure Modes & Reward-Alignment Risks (Citing [`2610.34153`](https://arxiv.org/abs/2610.34153))

Following Tavakoli et al. ([`2610.34153`](https://arxiv.org/abs/2610.34153)), **optimizing a differentiable surrogate loss does NOT certify alignment with our real constrained objective** (`max E[log W_T]`, `P(30% DD in 12m) < 5%`, `<= 1.0×` equity, `-25%` daily breaker, quantized `$100` orders). Seven concrete failure modes must be policed before trusting any Phase 6B result:

1. **Quadratic MV vs. tail-DD mismatch (`L_poz`):** Single-step `R_{t+1}^2` penalizes upside trend outliers identically to downside crashes and **ignores multi-day autocorrelation of losses** — the exact mechanism driving `12m` max DD! Even `L_log` is myopic (one-step) and ignores the non-differentiable `P(DD >= 30%) < 5%` barrier.
2. **Turnover inflation & fee-regime fragility (`2605.01176`):** Decision-focused losses chase tiny marginal return differences (`2605.01176`). Recall **`P1_e6_base` already collapses from `+1.16` SR (`taker_1x`) to `+0.47` (`taker_2x`) and `-0.22` (`taker_3x`)** (`measured` [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md#L56-L58))! Training `T2`/`T4` at `m_cost = 1.0` risks learning `80–200 RT/yr` churn that looks profitable in-sample and dies immediately under realistic slippage.
3. **Parameter-to-effective-sample explosion:** Pre-training contains only **`~914` effective `24h` cross-sectional blocks** (`15,552h`, `ρ=0.7` `assumed`, `measured` arithmetic in [arxiv_ml_notes.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/arxiv_ml_notes.md)). Even the *Small* `~35k`-parameter Transformer carries **`~38` parameters per effective `24h` block** (`~186` for the `170k` Medium net, `measured` arithmetic!). Backpropagating directly through noisy `r_{t+1}` returns makes Pre-training regime memorization the **default outcome**, not the exception.
4. **Reward-vs-execution quantization gap (`$100` vs `$10,000`):** The smooth policy loss assumes continuous fractional rebalancing (`Δa = 0.02`). On **`ACCOUNT_SIZE_USDT = 100`**, Binance `MIN_NOTIONAL` (`$5–$6`, `measured`) turns continuous adjustments into discrete step-jumps — breaking alignment between training reward and live `$100` fills! Always report `$100` (`alt5_pit_nosurv`), `$1,000`, and `$10,000` independently.
5. **Delayed-label / `close`-vs-`p_bar_5m` ghost alpha:** If `L_poz` evaluates `r_{t+1}` using `close` ratios instead of post-close `p_bar_5m` VWAP fills, the Transformer immediately learns to exploit un-tradable close-bar bid-ask bounce (`RT-P0-01`/`RT-P1-01`).
6. **Continual-learning noise chasing & plasticity collapse (`2306.13812`):** Selection contains only `~61.6` independent `168h` blocks (`measured` [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md#L33)). Weekly updates can fit `2–4`-week noise spikes or silently degrade representation rank, making `T3` look worse than frozen `T2` or weekly from-scratch resets.
7. **Multiple-testing / DSR mirage (`K_nominal` inflation):** Every `N1`–`N4` run, `T1`–`T4` seed, loss choice (`L_poz` vs `L_log`), `λ`, `β_res`, and `m_cost` adds to `research/trials.parquet`. With `P1_e6_base` already at `DSR(K=216) = 6.36%` (`measured` [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md#L53)), un-penalized Phase 6 sweeps will almost certainly produce false positives.

---

## 4. Pre-Registration Discipline & Minimum Pass/Kill Criteria

Before executing **any** Phase 6A or 6B code:

1. **Freeze exact specs & SHA-256 hash** (zero Selection grid search; at most `3` fixed random seeds per Transformer arm, reporting seed mean/min/max — never cherry-picking best seed!).
2. **Append every run to `research/trials.parquet`** and recompute Deflated Sharpe Ratio (`DSR`) and `K_eff` across cumulative Phases 1–6.
3. **Mandatory paired `168h` circular block bootstrap (`B = 1,000`, joint across coins) vs `P1_e6_base` (and vs Ridge for Phase 6B):**
   - **Cost survival gate:** Must remain positive net log growth under **`taker_2x`** (not just `taker_1x`).
   - **Risk gate:** `10,000`-path MC `P(DD >= 30%, 12m) < 0.05` (both base and disclosed `ρ = 1.0` tail check), external `-25%` daily breaker active, `<= 1.0×` trade-time gross on primary track.
   - **Simplicity tie-break:** If `N1`–`N4` or `T1`–`T4` fails to deliver a statistically credible improvement over `P1_e6_base` (or degrades `taker_2x` / `DSR`), **reject it and retain `P1_e6_base` (or "no tradable edge found")**.
   - **Zero sealed peeks:** Keep `>= 2023-12-18 00:00Z` strictly locked until **one** final preregistered winner (if any) is promoted.

---

*Research design document only. Zero empirical backtests run, zero sealed data touched, zero OI used, zero fabricated metrics or arXiv IDs.*
