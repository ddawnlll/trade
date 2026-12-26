# Phase 2 Round 2 — Targeted arXiv Research & Pre-Registration Blueprint

**Owner:** Edge Researcher  
**Date (UTC):** `2026-12-25` (`measured` session date)  
**Inputs:** [phase2_round1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_report.md), [phase2_round1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_results.json), [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md), [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md)  
**Data & Seal Constraint:** Strictly unsealed warehouse (`< 2023-12-18 00:00:00 UTC`; Pre-training `T = 15,527h`, Selection `T = 10,343h`, `measured`). **Zero Open Interest (`OI`).** **Zero touches on Final sealed slice.**  
**Hard Objective:** Maximize expected net log growth after fees, spread, slippage, and funding; `P(DD >= 30%, 12m) < 5%`; external `25%` daily-loss breaker; `<= 1.0×` gross equity (zero leverage); primary `ACCOUNT_SIZE_USDT = 100` (`alt5_pit`) alongside `1,000` and `10,000` USDT (`top30_pit`).  
**Verification Method:** **`6` brand-new arXiv papers** queried and verified live via `https://export.arxiv.org/api/query` on `2026-12-25` (full XML metadata + complete abstracts read; **zero overlap** with the `29` papers in Round 1 [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md)).  
**Number Labeling:** Every numeric claim is tagged **`measured`**, **`sourced (<url>)`**, or **`assumed`**.

---

## 1. Exact Empirical Diagnosis of Round 1 (Why 4 Variants — Not a Grid Search!)

From [phase2_round1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_results.json) (`acct_10k_top30`, `taker_1x`, `measured`):

| Edge | Pretrain Net / SR | Selection Net / SR / LogG | Implied Vol (`LogG/SR`, `measured` approx) | Turn/yr | Cost bps RT | Funding Income ($) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `E1a_tsmom` | `+$328.99` / `+0.55` | `+$381.34` / `+0.80` / `+0.0317` | **`~4.0%`** (Pretrain `~3.3%`) | `5.4` | `24.01` | `-$15.61` | **PASS** |
| `E1b_tsmom_longflat` | `+$351.28` / `+1.02` | `+$318.91` / `+0.92` / `+0.0266` | **`~2.9%`** (Pretrain `~1.9%`) | `2.6` | `23.92` | `-$2.18` | **PASS** |
| `E5_mom_plus_funding` | `-$37.44` / `-0.07` | `+$198.34` / `+0.51` / `+0.0166` | **`~3.3%`** | `2.7` | `24.38` | `+$77.60` | **PASS** |
| `E3_funding_carry` | `+$1,472.51` / `+0.88` | `-$592.71` / `-0.46` / `-0.0517` | **`~11.2%`** | `30.6` | `25.79` | **`+$1,022.79`** | **KILLED** |
| `E2_csmom` | `+$986.02` / `+0.55` | `-$631.16` / `-0.44` / `-0.0552` | `~12.5%` | `20.5` | `25.54` | `+$315.98` | **KILLED** |
| `E4_post_liq_reversal` | `-$8,124.35` / `-1.06` | `-$5,998.17` / `-1.53` / `-0.7757` | `~50.7%` | `235.8` | `26.34` | `-$185.71` | **KILLED** |

**Three Structural Root Causes Identified (`measured` from code + results):**

1. **Bug-level Under-Deployment in `E1a` / `E1b` (`~3–4%` realized vol vs `12%` target!):**
   In [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py#L1147-L1148), `w_raw = (0.12 / sigma_ann) * (a / N_act)` followed by a **one-way cap-only** `_apply_vol_and_gross_cap` **never scaled UP** to the portfolio vol target! With typical altcoin `sigma_ann ≈ 0.75` and `|a| ≈ 0.45`, each coin got `0.12/0.75 * 0.45/30 ≈ 0.0024` equity → **`~7%–16%` total gross exposure**, **`~3%–4%` realized vol**, **`1,062` rejected orders at `$10k`**, **`5,293` at `$1k`**, and **`873/873` (`100%`) rejected at `$100` (`alt5_pit`)** because `$100 × 0.015 = $1.50 < $5–$6 minNotional`!
2. **Realized Cost Band Is `24–31 bps` RT, NOT `10–15 bps` RT!**
   Because `k_vol * sigma_1h` adds substantial volatility-scaled slippage on top of `10 bps` VIP 0 taker fees + `0.5–4.0 bps` spread + `2–4 bps` base slip, actual measured RT costs were **`23.9–26.3 bps` on Selection** and **`27.5–30.8 bps` on Pre-training** (`measured`). Therefore **every `10×/yr` RT turnover burns `~2.5%–3.0%/yr` (`~5.0%–6.0%/yr` under `taker_2x`!)** — making `30.6×/yr` carry fatal even when earning **`+8.66%/yr`** annualized funding income (`+$1,022.79 / (10,000 × 1.181 yr)`, `measured`)!
3. **Carry Loss Decomposition + `50%`-Shrunk Covariance Bias:**
   - `E3_funding_carry` **actually made `+$1,022.79` funding income on Selection** (`+$1,403.29` on Pre-training, `measured`), yet lost `$894.15` to `30.6×/yr` turnover + `-$721.35` to adverse price moves (shorting parabolic uptrends and longing distressed collapsing coins).
   - Meanwhile, [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py#L774) uses `COV_SHRINK = 0.50`, which cuts crypto's true `ρ̄ ≈ 0.60` (`sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263)) in half to `~0.30`! On `N=30`, `sqrt((1+29×0.60)/30) = 0.783` vs `sqrt((1+29×0.30)/30) = 0.569` (`measured` arithmetic) — **under-estimating portfolio vol by `27%` (`1.38×` oversizing)** if used for upward vol-normalization! Using **`COV_SHRINK = 0.10`** preserves cross-asset correlation so `12%` target vol actually lands near `10%–13%`!
4. **Concentrated Liquid-Coin Reality at `$100` (`alt5_pit`):**
   Even with true portfolio vol-normalization (`12%` target vol, `ρ̄ ≈ 0.60`, `sigma_coin ≈ 0.70`, `sigma_port_1x ≈ 0.577` on `N=5`), total gross exposure is `0.12 / 0.577 ≈ 20.8%` = **`$20.80` on `$100`** (`measured` arithmetic) → **`$4.16`/coin across `5` coins**, STILL below Binance `$5–$6` `minNotional`! By contrast, concentrating to **`N=3` slots (`$6.93`/coin)** or **`N=2` slots (`$10.40`/coin)** clears `$5–$6` `minNotional` natively with zero leverage. We report `E6`–`E8` on the exact locked 3 tracks (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5`) without bloating `K`, and flag **`top-2`/`top-3` liquid-slot concentration** as a clean Phase 3/4 `$100` deployment diagnostic.

---

## 2. Six New Live-Verified arXiv Papers (`2026-12-25`, Zero Overlap with Round 1)

| # | arXiv ID | Pub / Upd | Authors & Title | Exact URL | Key Finding Directly Shaping Round 2 | Caveat / Limitation |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **`2603.01298v3`** | `2026-03` / `2026-12` | Devanathan, Rueter, Boyd, Candès, Hastie, Kochenderfer, Apoorv, Soronow, Zamkovsky — *Feedback Control for Target-Volatility Strategies* | https://arxiv.org/abs/2603.01298 | Evaluates target-vol `15%` / leverage limit `1.5` across `17` liquid ETFs (`2010–2024` OOS): clipped/smoothed realized-vol feedback narrows relative tracking gap **`~14% → 2%`** (vs EWM forecast alone), **AT the cost of raising median annual turnover `78.9% → 530.0%`** (`sourced`: [arXiv:2603.01298](https://arxiv.org/abs/2603.01298)). | Equity ETFs (`0` crypto); explicitly claims **no alpha**, only tighter vol control. **Crucial lesson:** do NOT aggressively chase daily realized vol at `24–30 bps` RT crypto cost — use **proper static portfolio-vol normalization (`λ_cov = 0.10`)** without high-turnover feedback! |
| 2 | **`2607.19497v1`** | `2026-07` | Sepp & Lucic — *The Science and Practice of Trend-Following Systems* | https://arxiv.org/abs/2607.19497 | Unified European/American/TSMOM theory: derives exact **net Sharpe ratio and cost-optimal filter span under trading costs**. Trend alpha = excess low-frequency spectral mass; **longer lookbacks also capture squared drift**; positive skewness is structural and **peaks near half the filter span** (`sourced`: [arXiv:2607.19497](https://arxiv.org/abs/2607.19497)). | Liquid futures contracts, continuous analytical model; directly justifies **shifting `E6` horizons longer (`72–720h`) and dropping noisy `24h`** under `24–26 bps` RT measured crypto costs! |
| 3 | **`1404.3274v1`** | `2014-04` | Lempérière, Deremble, Seager, Potters, Bouchaud — *Two centuries of trend following* | https://arxiv.org/abs/1404.3274 | Across commodities, FX, equities, bonds (`1800–2013`): overall trend `t-stat ≈ 5` since `1960` and `≈ 10` since `1800` net of drift. Shows **saturation for large signals** (`tanh` shape!) and finds **no degradation in long trends, whereas shorter trends significantly withered** (`sourced`: [arXiv:1404.3274](https://arxiv.org/abs/1404.3274)). | Classic trad-fi futures (not crypto perps); reinforces `tanh` saturation + dropping `24h` in favor of `3d–30d` horizons (`{72, 168, 336, 720}h`). |
| 4 | **`2201.06635v1`** | `2022-01` | Valeyre — *Optimal trend following portfolios* | https://arxiv.org/abs/2201.06635 | Derives optimal multi-asset trend portfolio from trend covariance + risk premia; decomposes into **Markowitz, Risk Parity, Agnostic Risk Parity** *(cf. `1610.08818`)*, and **Trend Following on Risk Parity** — confirmed empirically out-of-sample across cross-asset universe (`sourced`: [arXiv:2201.06635](https://arxiv.org/abs/2201.06635)). | Assumes stable trend/correlation structure (crypto correlations jump during crashes); directly motivates **`E8_trend_carry_riskparity`** combining normalized risk budgets of trend (`E6`) + orthogonal carry (`E7`). |
| 5 | **`2510.19271v2`** | `2025-10` / `2026-06` | Barunik, Janasek, Sarkany — *Managing Portfolios Across the Return Distribution* | https://arxiv.org/abs/2510.19271 | Dynamic portfolio policies targeting the return distribution form an ordered OOS frontier: **downside-focused policy delivers strongest left-tail protection AND highest Sharpe ratio**, with gains over symmetric volatility-managed portfolios **concentrated when downside-tail dispersion is high** (`sourced`: [arXiv:2510.19271](https://arxiv.org/abs/2510.19271)). | Broad asset allocation, not hourly crypto perps; reinforces Round 1 papers `2611.04533` & `2605.09123` to justify **`E6b_skew_asym_tsmom`** using **downside semivolatility `σ^-`**. |
| 6 | **`2605.05089v1`** | `2026-05` | Krestenko, Butov, Berezovskiy, Bolotin — *Dynamic Collateral Control for Permissionless Spot Perpetual Basis Trading* | https://arxiv.org/abs/2605.05089 | Solves dynamic spot–perp carry control under frictions: **asymmetric intervention bands** (solvency-driven lower bound vs **carry-loss vs rebalance-cost upper bound**); justifies **minimum effective rebalance size + positive execution buffer**; long-tail alts (`LINK`, `DOGE`) need far higher collateral under vol stress; **performance is dominated by the funding environment** (`sourced`: [arXiv:2605.05089](https://arxiv.org/abs/2605.05089)). | DeFi spot–perp setting (pure USDT-M lacks spot leg); directly explains why `E3` failed at `30.6×/yr` and anchors **`E7_slow_trend_gated_carry`** (`14d` smoothing + `15%/5%` hysteresis + `±1σ` trend gate). |

*(Supporting live-verified context fetched same session: [`1610.08818v1`](https://arxiv.org/abs/1610.08818) Benichou et al. 2016 *Agnostic Risk Parity* and [`2601.10812v1`](https://arxiv.org/abs/2601.10812) Donnelly, Lin & Lorig 2026 *Optimal Liquidation of Perpetual Contracts*; Round 1 cross-references already verified: `2611.04533`, `2605.09123`, `2602.11708`, `2412.04263`, `1204.6488`, `2601.06084`, `2212.06888`, `2506.08573`.)*

---

## 3. Exactly `4` Pre-Registerable Round 2 Variants (Zero Ambiguity, Zero OI, Strictly Causal)

> **Multiple-Testing Budget Discipline:** Adding **only `4` variants** adds `4 × 3 tracks × 3 cost regimes = 36` Selection rows to [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (cumulative Selection `K = 63 + 36 = 99`, distinct non-null strategies `6 + 4 = 10`, `measured`), preserving Deflated Sharpe Ratio power. **All parameters are fixed a priori — zero grid search.**

### Shared Causal Notation & Round 2 Risk Engine (Identical Hygiene to Round 1)
- Inherit **exact** Round 1 splits, seeds (`SEED_P2_BOOT = 20260201`, `SEED_P2_MC_DD = 20260202`), `assert_unsealed()` (`< 2023-12-18 00:00:00Z`), `p_bar_5m` fill + physical-range guard (catching corrupt `p_bar_5m` outside next-1h `[low, high]`), `Decimal` `ROUND_FLOOR` quantization, `<= 1.0×` gross equity, external `25%` daily-loss breaker, `taker_1x` / `taker_2x` / `maker_70`, and `$0/$2/$5/$10/$20/mo` infra tracks.
- `r_{i,t} = ln(C_{i,t}/C_{i,t-1})` (masked `NaN` on frozen / cross-epoch / missing bars).
- `R_{i,t}(L) = ln(C_{i,t}/C_{i,t-L})` valid iff same `contract_epoch` at `t` and `t-L`, `>= 80%` active non-frozen bars in `(t-L, t]`.
- `sigma_{i,t}(W)` = causal rolling std (`ddof=1`) of non-frozen `r_{i,·}` over `[t-W+1 .. t]` (`min_periods = 168` for `W=720`, `72` for `W=168`, `12` for `W=24`); `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`.
- **Round 2 Correlation-Preserving Portfolio Covariance (`Sigma_t^{(0.10)}`):** Over past `720h` (`[t-719 .. t]`), compute pairwise-safe sample covariance (`min_periods = 24`, NaN off-diag → `0`, NaN diag → median valid var or `0.10^2 / 8760`), shrink with **`lambda_cov = 0.10`** (`0.90 * S + 0.10 * diag(S)` — `assumed` Round 2 fix to preserve `ρ̄ ≈ 0.60`!), symmetrize, floor min eigenvalue at `1e-12`, multiply by `8,760` (annualized).
- **Exact Portfolio Vol-Normalization Operator `VolNorm(w_raw, Sigma_t^{(0.10)}, sigma_target = 0.12)`** *(scales UP or DOWN, strictly `<= 1.0×` gross equity!)*:
  $$\hat{\sigma}_{\text{port}}(w_{\text{raw}}) = \sqrt{\max\!\left(w_{\text{raw}}^T\,\Sigma_t^{(0.10)}\,w_{\text{raw}},\; 0\right)}, \qquad s_{\text{vol}} = \min\!\left(\frac{0.12}{\max(\hat{\sigma}_{\text{port}}(w_{\text{raw}}),\, 10^{-8})},\; \frac{1.0}{\max(\sum_i |w_{\text{raw},i}|,\, 10^{-8})}\right)$$
  $$w_{\text{tgt}} = \begin{cases} s_{\text{vol}} \cdot w_{\text{raw}}, & \text{if } \sum_i |w_{\text{raw},i}| > 10^{-12} \\ \mathbf{0}, & \text{otherwise} \end{cases}$$
- **Exact Cap-Only Operator `VolCap(w_ls, Sigma_t^{(0.10)}, sigma_target = 0.12)`** *(used for `E7` beta-neutral carry where `gross <= 1.0` already sets size)*: multiply by `min(1.0, 0.12 / max(sigma_port, 1e-8))`, then divide by `max(1.0, sum(|w|))`.

---

### Variant 1 — `E6_tsmom_volnorm_12` *(Vol-Normalized Slow Multi-Horizon TSMOM)*

- **Economic Rationale:** Captures behavioral under-reaction and slow institutional/retail rotation (`1404.3274`, `2607.19497`), fixing Round 1 `E1a`'s `3–4%` under-vol bug via `VolNorm` (`lambda_cov = 0.10`, `sigma_target = 0.12`, `<= 1.0×` equity) and dropping noisy `24h` whipsaw to lower measured `24–26 bps` RT cost drag.
- **Rebalance cadence:** Daily at **`00:00 UTC`** (forced closes / breaker checked hourly).
- **Eligibility (`e_idxs`):** `tradable`, in universe, non-frozen at `t`, finite `sigma_ann`, `sigma_720 > 0`, `can_hold_next`, and valid `R_{i,t}(L)` for **all** `L ∈ {72, 168, 336, 720}` hours.
- **Exact Causal Formula:**
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{72,\, 168,\, 336,\, 720\}} \tanh\!\left(z^{(L)}_{i,t}\right)$$
  $$w^{\text{raw}}_{i,t} = \frac{s_{i,t}}{\sigma^{\text{ann}}_{i,t}}, \qquad w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
- **Scale-Invariant No-Trade Buffer (`1204.6488` fixed `kappa_b = 4.0`, `assumed`):**
  Let `G_t = sum_i |w_tgt_{i,t}|` and `c_RT_{i,t} = 2 * c_one_way_taker_1x_{i,t}` (decimal fraction).
  $$\delta_{i,t} = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(4.0 \cdot c_{\text{RT},i,t}^{1/3} \cdot 0.12^{2/3},\; 0.10,\; 0.40\right)$$
  *(Check at `c_RT = 0.0025`: `4.0 × 0.1357 × 0.2433 = 0.132` → `13.2%` of average active slot weight, `measured`.)*
  Execute coin `i` (`w_exec = w_tgt`) **iff** `|w_tgt_i - w_cur_i| > delta_{i,t}` **OR** `w_tgt_i == 0` **OR** (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > delta_{i,t}`). Exit any held coin not in `e_idxs`.
- **Expected behavior (`assumed`):** Realized vol `~10%–13%/yr` (vs `~3–4%` in `E1a`), turnover `~4–10×/yr` (per unit equity), dramatically fewer `minNotional` rejections on `$10k`/`$1k`.
- **Falsification / Kill Test:** Beats `E0` (`LogG > 0`, `NSR > 0`, `P(DD>=30%, 12m) < 5%` on Selection `acct_10k_top30 taker_1x`) AND **compare directly vs `E1a_tsmom`** on realized vol, `LogG`, `NSR`, `DSR`, and `taker_2x`. Kill if `LogG <= 0` OR `P(DD>=30%, 12m) >= 5%` (unless flagged `PASS_NEEDS_VOL_CAL`).

---

### Variant 2 — `E6b_skew_asym_tsmom` *(Downside-Semivolatility + Fast BTC Stress-Gated TSMOM)*

- **Economic Rationale:** Directly optimizes our hard objective (**max expected log growth s.t. `P(DD >= 30%, 12m) < 5%`**). Crypto volatility spikes asymmetrically after downward trends at `20–90m` lag (`2611.04533`), downside-focused policies beat symmetric vol management on tail protection & Sharpe (`2510.19271`, `2605.09123`), and long-biased trend aligns with crypto's drift & `E1b > E1a` empirical evidence (`2602.11708`).
- **Rebalance cadence:** Daily at **`00:00 UTC`** for signal/sizing; **hourly (`1h`)** check ONLY for the BTC defensive stress gate `q_t` (forced closes / breaker checked hourly).
- **Signal & Asymmetric Long/Short Tilt (identical `s_{i,t}` to `E6`):**
  $$a_{i,t} = \begin{cases} s_{i,t}, & \text{if } s_{i,t} \ge 0 \\ 0.40 \cdot s_{i,t}, & \text{if } s_{i,t} < 0 \end{cases}$$
- **Causal Downside Semivolatility (`W = 720h`, same valid non-frozen active set `A_{i,t}`, `|A_{i,t}| >= 168`):**
  $$\sigma^-_{i,t} = \sqrt{\frac{8760}{|A_{i,t}|} \sum_{u \in A_{i,t}} \min(r_{i,u},\, 0)^2}, \qquad \sigma^{\text{eff}}_{i,t} = \max\!\left(\sqrt{2}\,\sigma^-_{i,t},\; \sigma^{\text{ann}}_{i,t},\; 0.10\right)$$
  Build downside-floored covariance `Sigma_t^{(down)}` from `Sigma_t^{(0.10)}` by setting each diagonal entry `j` to `max(Sigma_t^{(0.10)}[j,j], (sigma_eff_{j,t})^2)` *(annualized units; preserves correlation matrix shape? Better: inflate symmetrically via `D * Sigma_t^{(0.10)} * D` where `D_j = sigma_eff_{j,t} / sigma_ann_{j,t} >= 1.0`, guaranteeing exact PSD matrix!)*.
  $$w^{\text{raw}}_{i,t} = \frac{a_{i,t}}{\sigma^{\text{eff}}_{i,t}}, \qquad w^{\text{base}}_t = \text{VolNorm}\!\left(w^{\text{raw}}_t,\; \Sigma_t^{(\text{down})},\; 0.12\right)$$
- **Fast Defensive BTC Stress Gate (`q_t`, evaluated every hourly bar `t` close, fills `t+1` `P_bar`):**
  Let BTC trigger `stress_t = True` iff BTC is valid & non-frozen at `t` AND `r_{BTC,t} < -2.5 * sigma_{BTC,t}(168)` AND `sigma_{BTC,t}(24) > 1.5 * sigma_{BTC,t}(720)`:
  $$q_t = \begin{cases} 0.50, & \text{if } \text{stress}_t = \text{True} \\ \min\!\left(1.00,\; q_{t-1} + \frac{0.50}{48}\right), & \text{otherwise} \end{cases}$$
  *(Initial state `q = 1.00`. Whenever `stress_t` triggers, `q_t` drops immediately to `0.50` and **bypasses the no-trade buffer** for fast defensive exit; recovery ramps linearly over `48h` back to `1.00`.)*
  - On `00:00 UTC` rebalance: `w_tgt_t = q_t * w_base_t`, apply same `delta_{i,t}` buffer as `E6` (unless `q_t < q_{t-1}` step-down, which bypasses buffer!).
  - On non-`00:00 UTC` hours: trade **only** if `stress_t` newly triggers (`q_t == 0.50` and `q_{t-1} > 0.50`), scaling current held weights uniformly by `0.50 / q_{t-1}` (bypassing buffer). *(Wait: to keep turnover bounded and code crystal clean, restore exposure only at `00:00 UTC` using current `q_t` — zero hourly micro-rebalancing!)*
- **Expected behavior (`assumed`):** Realized vol `~8%–11%/yr`, lower max DD & lower `P(DD>=30%, 12m)` than `E6`, `~5–14×/yr` turnover (gate fires `~4–10×/yr`).
- **Falsification / Kill Test:** Compare directly against **`E6_tsmom_volnorm_12`** on `(a) Max DD`, `(b) P(DD>=30%, 12m)`, `(c) Net SR & LogG` after `taker_1x` and `taker_2x`. Kill if fails to improve risk-adjusted return (`NSR`) or DD vs `E6`!

---

### Variant 3 — `E7_slow_trend_gated_carry` *(Ultra-Low-Turnover `14d`-Smoothed Trend-Gated Funding Carry)*

- **Economic Rationale:** Captures the **verified `+$1,022.79` Selection (`+$1,403.29` Pre-training) funding income** (`measured`) paid by leveraged directional retail traders (`2212.06888`, `2506.08573`, `2605.05089`), while directly fixing **both** failure modes that killed `E3_funding_carry`:
  1. Slashes turnover from `30.6×/yr` → **`~5–10×/yr`** via **`14d` (`336h`) smoothing + weekly rebalance + `15%/5%` spread hysteresis + top/bottom `40%` rank buffer** (`2605.05089`).
  2. Eliminates adverse price-leg squeezes (`-$721.35` in `E3`) via a **symmetric `±1.0σ` `14d` trend gate** blocking shorts against rallies and longs into solvency spirals (`2601.06084`).
- **Rebalance cadence:** Weekly, **Monday `00:00 UTC`** for full rank/fill rebalance; **daily `00:00 UTC`** check ONLY to exit any held coin that hits the trend gate or loses eligibility (forced closes / breaker checked hourly).
- **Eligibility (`e_idxs`):** `tradable`, in universe, non-frozen at `t`, `can_hold_next`, `epoch_active_run >= 336`, **complete `336h` funding history** (zero `NaN` in `[t-335 .. t]`), current `funding_interval_h > 2.0` (`RT-P0-09`), finite `sigma_ann`, finite `beta_720`, valid `r_336h`.
- **Smoothed Pure-Funding Carry Score & Trend Gate (`zero` premiumIndex noise, `zero` tuned weights):**
  $$C^{(336)}_{i,t} = \frac{8760}{336}\sum_{k=0}^{335} f_{i,t-k}, \qquad z^{(336)}_{i,t} = \frac{R_{i,t}(336)}{\sigma_{i,t}(720)\sqrt{336}}$$
  - **Short-eligible:** `i ∈ e_idxs` AND `z^{(336)}_{i,t} <= +1.0` AND `C^{(336)}_{i,t} >= +0.02` (`+2%/yr` exit floor; `+0.05` required for **new** entries!).
  - **Long-eligible:** `i ∈ e_idxs` AND `z^{(336)}_{i,t} >= -1.0`.
- **Selection & Wide Hysteresis (deterministic tie-break: ascending `symbol`):**
  - Target leg count `k_leg = max(1, N_active // 5)` (`6`/leg on `N=30`; `1`/leg on `N=5`).
  - Rank `C^{(336)}` descending over Short-eligible coins (`rank_desc`); rank `C^{(336)}` ascending over Long-eligible coins (`rank_asc`). Keep-band = `k_keep = ceil(0.40 * |pool|)`.
  - **Daily (`00:00 UTC`) non-Monday check:** drop any currently held Short coin no longer Short-eligible (`z > +1.0` or `C < +0.02` or ineligible); drop any held Long coin no longer Long-eligible (`z < -1.0` or ineligible). If either leg empties, close the other leg too (`flat`). Re-apply weights if any exit occurs.
  - **Monday (`00:00 UTC`) rebalance:**
    1. Keep held Shorts still in top `k_keep` of Short-eligible; keep held Longs still in top `k_keep` of Long-eligible (disjoint; if overlap, exclude from both).
    2. Fill remaining Short slots up to `k_leg` from unheld Short-eligible coins with **`C^{(336)} >= +0.05`** (highest first); fill remaining Long slots up to `k_leg` from unheld Long-eligible coins (lowest `C^{(336)}` first).
    3. Balance legs to equal count `m_cnt = min(len(S), len(L))` by trimming weakest surplus names.
    4. **Basket Spread Gate (`2605.05089` — amortizes `~26 bps` measured RT cost in `~25d` at `0.5×` leg!):**
       - If **currently flat** (`basket_active == False`): enter **only** if `m_cnt >= 1` AND **`mean_S(C^{(336)}) - mean_L(C^{(336)}) >= 0.15`** (`15%/yr`).
       - If **currently active** (`basket_active == True`): hold **only** if `m_cnt >= 1` AND **`mean_S(C^{(336)}) - mean_L(C^{(336)}) >= 0.05`** (`5%/yr`); otherwise close all to flat!
- **Weighting & Beta Neutralization:** Identical to Round 1 `E3`: inverse-vol inside each leg (`+0.50` Long, `-0.50` Short), locked 1-step BTC-beta hedge (`alpha_short` clipped `[0.50, 2.00]`), gross `<= 1.0`, `VolCap(w_hedged, Sigma_t^{(0.10)}, 0.12)` (cap-only).
- **Mandatory Diagnostics:** Log `funding_income_usdt`, `price_actual_usdt`, `n_short_blocked`, `n_long_blocked`, `mean_entry_spread_ann`, `pct_time_active`, `turnover_rt_per_yr`.
- **Falsification / Kill Test:** Directly beats `E3` (`-$592.71`, `30.6×/yr`) AND clears `LogG > 0`, `NSR > 0`, `P(DD>=30%, 12m) < 5%` on Selection `acct_10k_top30 taker_1x`. Kill honestly if pure-perp funding carry still fails after `~70%` turnover cut + trend gate!

---

### Variant 4 — `E8_trend_carry_riskparity` *(Fixed `70/30` Trend + Carry Risk-Parity Combination)*

- **Economic Rationale:** Tests whether combining two **economically distinct, low-turnover premia** — multi-week behavioral trend (`E6_tsmom_volnorm_12`) and retail-leverage funding carry (`E7_slow_trend_gated_carry`) — raises portfolio Sharpe, log growth, and DSR via diversification and automatic cross-sleeve order netting (`2201.06635`, `1610.08818`), **with zero fitted blend weights**.
- **Fixed A Priori Risk-Budget Weights (`assumed`, zero in-sample optimization):** **`0.70` `E6` + `0.30` `E7`** *(reflecting Round 1 empirical prior: trend passed both Pre-train and Selection; carry is regime-dependent)*.
- **Exact Causal Formula (evaluated daily at **`00:00 UTC`**; forced closes / breaker checked hourly):**
  1. Compute `w^{(E6)}_t` (exact `E6_tsmom_volnorm_12` **unbuffered** target vector at `sigma_target = 0.12`, gross `<= 1.0`) and `w^{(E7)}_t` (exact `E7_slow_trend_gated_carry` target vector at `sigma_target = 0.12` on Monday rebalance / daily trend-gate exit, carried forward between Mondays; `0` when carry spread gate is inactive!).
     *(To guarantee zero ambiguity: run `E7`'s internal state machine — held sets, `basket_active` — identically inside `E8` on Monday `00:00 UTC` / daily trend-gate exits.)*
  2. **Blend rule (union of active symbols `u_idxs`):**
     $$w^{\text{blend}}_t = \begin{cases} w^{(E6)}_t, & \text{if } \sum_i |w^{(E7)}_{i,t}| = 0 \\ 0.70\, w^{(E6)}_t + 0.30\, w^{(E7)}_t, & \text{otherwise} \end{cases}$$
     *(Cross-sleeve opposite signals on the same coin cancel automatically before trading — saving `24–26 bps` RT per netted dollar!)*
  3. **Re-normalize to portfolio vol target `0.12`** (strictly `<= 1.0×` gross equity):
     $$w^{\text{tgt}}_t = \text{VolNorm}\!\left(w^{\text{blend}}_t,\; \Sigma_t^{(0.10)},\; 0.12\right)$$
  4. Apply `E6`'s scale-invariant `1204.6488` no-trade buffer `delta_{i,t}` (`kappa_b = 4.0`, computed with `G_t = sum_i |w_tgt_{i,t}|` and `N_act = count(union_active)`). Exit any held coin with `w_tgt == 0`.
- **Mandatory Diagnostics:** Report `realized_vol_ann`, `avg_gross_exposure`, `max_gross_exposure`, `corr_E6_E7_hourly`, **`taker_2x` net PnL / SR / LogG**, and **paired `168h` block-bootstrap diffs**: `(E8 - E6)`, `(E8 - E7)`, and `(E8 - E5)`.
- **Falsification / Kill Test:** Standard Phase 2 survival gates (`LogG > 0`, `NSR > 0`, `P(DD>=30%, 12m) < 5%` on Selection `acct_10k_top30 taker_1x`), **PLUS** incremental check vs `E6`: `E8` only earns promotion over simpler `E6` if `ΔNSR > 0` (stopping-rule materiality bar: `ΔNSR >= +0.15` OR `ΔLogG >= +0.02`, per [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L266-L270)) **while surviving `taker_2x` (`LogG > 0`)**.

---

## 4. Summary Table & Pre-Registration Checklist for Statistician

| Variant ID | Horizons / Cadence | Vol Engine (`<= 1.0×`) | Expected Vol (`assumed`) | Expected Turn/yr (`assumed`) | Key Round 2 arXiv Basis | Primary Hypothesis Tested |
| --- | --- | --- | ---: | ---: | --- | --- |
| **`E6_tsmom_volnorm_12`** | `{72,168,336,720}h` / daily `00:00` | `VolNorm` (`λ_cov=0.10`, `σ*=0.12`) | `10%–13%` | `4–10×` | `2603.01298`, `2607.19497`, `1404.3274` | Fixing `E1a` under-vol + dropping `24h` triples `LogG` while keeping `P(DD>=30%) < 5%` |
| **`E6b_skew_asym_tsmom`** | `{72,168,336,720}h` + `1h` BTC gate | `VolNorm` w/ `σ^-` + `q_t ∈ [0.5, 1]` | `8%–11%` | `5–14×` | `2510.19271`, `2611.04533`, `2605.09123` | Downside semivol + fast `-2.5σ` BTC gate cuts DD & boosts `NSR` vs `E6` |
| **`E7_slow_trend_gated_carry`** | `336h` carry / Mon `00:00` + daily gate | Beta-neutral `±0.50` + `VolCap` | `7%–12%` | `5–10×` | `2605.05089`, `2212.06888`, `2601.06084` | `14d` smoothing + `15%/5%` hyst. + `±1σ` trend gate turns `+$1,023` funding positive net |
| **`E8_trend_carry_riskparity`** | Daily `00:00` (`70% E6 + 30% E7`) | `VolNorm` (`λ_cov=0.10`, `σ*=0.12`) | `10%–13%` | `5–12×` | `2201.06635`, `1610.08818` | Orthogonal trend + carry blend beats standalone `E6` & `E7` on `NSR`, `DSR`, `taker_2x` |

### Handoff Checklist Before Running Round 2
1. Statistician freezes `research/phase2/phase2_round2_prereg.md` + external SHA-256 lock (`phase2_round2_prereg.sha256`).
2. Add **mandatory new reported fields** to JSON/report for Round 2: `realized_vol_ann`, `avg_gross_exposure`, `max_gross_exposure`, `pct_time_active`, `n_short_blocked`, `n_long_blocked`, `corr_E6_E7_hourly`, and paired `168h` bootstrap diffs `(E6 - E1a)`, `(E6b - E6)`, `(E7 - E3)`, `(E8 - E6)`, `(E8 - E5)`.
3. Enforce Round 1 **stopping rule**: if neither `E6`, `E6b`, `E7`, nor `E8` achieves `ΔNSR >= +0.15` or `ΔLogG >= +0.02` over Round 1's best (`E1b`: `NSR = +0.92`, `E1a`: `LogG = +0.0317`), count Round 2 as `1` non-improving round toward the `2`-consecutive-round stop cap!
4. Keep `trials.parquet` cumulative (**never reset `K`**; `K_sel` grows from `63` → `99` across Round 1 + 2 non-audit runs).
5. Confirm upstream Data Engineer patches `ARBUSDT 2023-09-19 15:00Z` corrupted `p_bar_5m` row (caught by Round 1 guard) in `build_unsealed_dataset.py` before/alongside Round 2 run.
6. **Reminder on `100 USDT` (`acct_100_alt5`):** Expect `E6`–`E8` to remain partially rejected under `N=5` `$5–$6 minNotional` math (`$20.80 / 5 = $4.16`, `measured` arithmetic). Report honestly — if `E6`/`E8` clears Selection on `$10k`, run a separately pre-registered **Phase 3/4 concentrated `top-2`/`top-3` liquid-slot execution study** specifically for `$100` (`$0/mo` PC baseline)!
