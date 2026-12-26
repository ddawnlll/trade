# Phase 2 Pre-Registration — Real-Data Edge Discovery (Round 1)

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 2 real-data strategy backtest executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase2/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Inputs & Governing Docs:**
- Literature specs (`29` verified arXiv papers): [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md)
- Canonical `25h`-buffered splits & sealed-slice rule: [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md)
- Standing owner decisions: [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md)
- Cost & accounting implementation: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py)
- Unsealed warehouse builder: [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py)

**Number-Labeling Convention:** Every numeric value is tagged **`measured`** (exact arithmetic, calendar computation, or previously verified repo value), **`sourced (<link/ref>)`**, or **`assumed`** (owner decision, design default, simulation parameter, or cost scenario).

---

## 1. Canonical Split Boundaries & Sealed Final Slice (Hard Runtime Block)

All Phase 2 Round 1+ work is restricted strictly to **`timestamp < 2023-12-18 00:00:00 UTC`** (`RT-P0-05` `25h` open-time purge buffer; inherited verbatim from [phase1_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase1/phase1_preregistration.md#L33-L41)):

| Slice | Role in Phase 2 | Start `open_time` (UTC, incl.) | Raw End `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Approx. Years (`measured`) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-11-01 00:00` / `2020-12-01 00:00` | `2020-12-31 23:00` | — | `744` (`2020-12`) | — | — |
| **Pre-training** | Calibration & Round diagnostics | `2021-01-01 00:00` | `2022-10-10 23:00` | **`2022-10-09 22:00`** | `15,552` (`648 d`) | **`15,527`** | **`1.772 yr`** (`15,527 / 8,760`) |
| **Purge Gap 1** | **Excluded** (`24h` gap + `25h` open-time buffer) | `2022-10-11 00:00` | `2022-10-11 23:00` | — | `24` (`1 d`) | `0` | — |
| **Selection** | **OOS Phase 2 evaluation & kill decisions** | `2022-10-12 00:00` | `2023-12-17 23:00` | **`2023-12-16 22:00`** | `10,368` (`432 d`) | **`10,343`** | **`1.181 yr`** (`10,343 / 8,760`) |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | `2023-12-18 23:00` | — | `24` (`1 d`) | `0` | — |
| **Final** | **STRICTLY SEALED** (zero reads, zero stats, zero plots, zero debugging) | `2023-12-19 00:00` | `2026-11-30 23:00` | — | `25,872` (`1,078 d`) | — | `2.953 yr` |

**Hard Enforcement Rules:**
- Any non-metadata access requesting `timestamp >= 2023-12-18 00:00:00 UTC` **MUST** raise `SealedSliceError`.
- Latest `P_bar_{t+24}` timestamp used on Pre-training is `2022-10-10 23:05 UTC` (`< 2022-10-11 00:00 UTC`, `measured`); latest on Selection is `2023-12-17 23:05 UTC` (`< 2023-12-18 00:00 UTC`, `measured`).
- **Open Interest (`OI`) excluded** from global v1 features (`assumed` owner decision, triggered by `51.54%` missing Pre-training OI coverage, `measured` [DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md#L62)).
- **Data hygiene:** Enforce `RT-P0-04` (`(symbol, contract_epoch)` splits + `1,440h` burn-in + forced taker close), `RT-P0-09` (`±1,000 ms` snapped funding + `Δcalc_time` interval + explicit `NaN` mask), and `RT-P0-10` (`daily/klines/` patch + causal `k <= 3d` recency + hard frozen-bar mask).

---

## 2. Immutable Random Seeds

All Phase 2 bootstraps, Monte Carlo drawdown paths, and tie-breaking draws MUST use these exact, immutable seeds (`assumed` locked constants):

```text
SEED_P2_BOOT  = 20260201
SEED_P2_MC_DD = 20260202
```

Sub-streams MUST be derived deterministically via `numpy.random.SeedSequence(SEED_P2_*)`. Wall-clock time, OS entropy, and hash randomization are prohibited.

---

## 3. Execution, Cost, Infrastructure & Account-Track Regimes

### 3.1 Execution Fill & Forced-Close Rule
- **Execution fill price:** Post-close **`5m` VWAP `P_bar`** immediately following the decision bar close; fallback to `(O + H + L + C) / 4` strictly flagged per bar (`fill_source = "ohlc4_fallback"`) and reported as a % of total fills.
- **Forced close:** Any open position hitting a trading halt (`>= 24h`), delisting, `*SETTLED` epoch boundary (`RT-P0-04`), or monthly universe exit (`top30_pit` / `alt5_pit`) is forcibly closed at the last active bar prior to exit paying **full taker execution cost** under the active cost regime.
- **Post-rounding leverage cap:** `sum(|qty_i| * price_i) / equity <= 1.0 + 1e-12` (`assumed` hard owner rule; zero leverage to force min orders to fit). Exact `decimal.Decimal` `ROUND_FLOOR` to `effective_step_size` (`RT-P0-07`).
- **External daily-loss breaker (outside model):** Intraday UTC equity drawdown **`<= -25.0%`** forces immediate flat (`0` exposure across all coins) and blocks all new orders for the remainder of the UTC day (`assumed` hard owner rule).

### 3.2 Transaction-Cost Regimes (VIP 0, No BNB Discount)
Fee schedule (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule), [Binance Futures FAQ](https://www.binance.com/en/support/faq/binance-futures-fee-structure-fee-calculations-360033544231)): **`5.0 bps/side` taker (`10.0 bps` RT)**, **`2.0 bps/side` maker (`4.0 bps` RT)**.

Where per-coin historical `spread_bps` is unavailable, apply the exact **Phase 0 live tier proxy** (where mapped) or **`assumed` conservative tier fallback**:

| Tier (`top30_pit` causal monthly rank / class) | `spread_bps_coin` RT | `half_spread_bps` (1-way) | `base_slip_bps` (1-way) | `k_vol` (multiplier on causal `sigma_1h`) |
| --- | ---: | ---: | ---: | ---: |
| **Majors** (`BTCUSDT`, `ETHUSDT`) | `0.5 bps` (`assumed` fallback; Phase 0 snapshot: `0.02–0.06 bps`, `measured` [symbol_feasibility.parquet](file:///c:/Users/lgtm/Documents/trade/research/phase0/symbol_feasibility.parquet)) | `0.25 bps` | `1.0 bps` (`assumed`) | `0.05` (`assumed`) |
| **Liquid alts** (causal monthly rank `3–15`) | `2.0 bps` (`assumed` fallback; Phase 0 snapshot examples: `SOL 1.63`, `XRP 1.23 bps`, `measured`) | `1.00 bps` | `2.0 bps` (`assumed`) | `0.05` (`assumed`) |
| **Mid-tier alts** (causal monthly rank `16–30` + remaining `alt5_pit`) | `4.0 bps` (`assumed` fallback) | `2.00 bps` | `2.0 bps` (`assumed`) | `0.05` (`assumed`) |

*(Note: `sigma_1h` is causal `720h` hourly return std, masked for frozen/cross-epoch bars. At `sigma_1h = 0.010`, `k_vol * sigma_1h = 5.0 bps/side`, `measured` arithmetic; `k_vol = 0.05` matches Phase 1 [test_rt_execution.py](file:///c:/Users/lgtm/Documents/trade/research/phase1/test_rt_execution.py#L213).)*

Three locked cost regimes:
1. **Base Case (`taker_1x` — PRIMARY decision regime):**
   ```text
   c_one_way = compute_one_way_cost(
       half_spread_bps = 0.5 * spread_bps_coin,
       base_slip_bps   = base_slip_bps,
       regime_mult     = 1.0,
       vol_1h          = sigma_1h,
       k_vol           = 0.05,
       taker_fee       = 0.0005,   # 5.0 bps/side sourced
   )
   ```
   *(All-in one-way: `taker_fee + (half_spread_bps + base_slip_bps) * 1e-4 + 0.05 * sigma_1h`.)*
2. **Stress Case (`taker_2x` — mandatory stress check):**
   ```text
   c_one_way = 2.0 * c_one_way(taker_1x)
   ```
   **Exact definition:** Doubles **ALL** trading costs (`10.0 bps/side` taker fee + `2×` half-spread + `2×` base slippage + `2×` vol-scaled slippage) — strictly harsher than scaling spread/slippage alone.
3. **Sensitivity Case (`maker_70` — informational ONLY; NEVER replaces `taker_1x`):**
   ```text
   c_one_way = compute_maker_effective_cost(
       half_spread_bps = 0.5 * spread_bps_coin,
       maker_fee       = 0.0002,   # 2.0 bps/side sourced
       fill_prob       = 0.70,     # assumed
       adverse_sel_bps = 2.0,      # assumed
       taker_fee       = 0.0005,   # 5.0 bps/side sourced (30% fallback)
   )
   ```
   Blends to `(4.9 + 0.30 * half_spread_bps) bps/side` (`9.95 / 10.40 / 11.00 bps` RT across the three tiers, `measured` arithmetic). Clearly labeled **`assumed`** sensitivity — does **not** include extra vol-scaled slippage on the `30%` taker leg and ignores trending-market adverse selection (`~11.1 bps` noted in `sourced`: [arXiv:2610.21510](https://arxiv.org/abs/2610.21510)).

### 3.3 Fixed Infrastructure Cost Scenarios
API access fee = **`$0/mo`** (`sourced`: [Binance USDS-M Futures API docs](https://developers.binance.com/docs/derivatives/usds-margined-futures/general-info)). Report net PnL (USDT & `%`) across **all `5`** fixed monthly scenarios (`assumed` scenarios):
- **`$0/mo`** — local PC baseline (primary for `100 USDT`)
- **`$2/mo`** — local PC always-on electricity sensitivity (`$24/yr`)
- **`$5/mo`** — entry VPS (`$60/yr`)
- **`$10/mo`** — mid VPS (`$120/yr`)
- **`$20/mo`** — standard VPS (`$240/yr`)

*(Annualized drag on `100 USDT`: `0% / 24% / 60% / 120% / 240%/yr`; on `1,000 USDT`: `0% / 2.4% / 6% / 12% / 24%/yr`; on `10,000 USDT`: `0% / 0.24% / 0.6% / 1.2% / 2.4%/yr`, `measured` arithmetic.)*

### 3.4 Account Tracks (ALL Reported Separately — Zero Cross-Track Reuse)
**Hard Rule:** Never reuse `top30_pit` (`30`-coin) returns, Sharpes, or PnLs as proxies for `100 USDT`. Every edge variant is simulated independently on **all `3` tracks**:

| Track ID | Equity (`assumed`) | Universe Rule (strictly causal PIT monthly) | Leverage & Rounding |
| --- | ---: | --- | --- |
| **`acct_10k_top30`** | **`10,000 USDT`** | `top30_pit`: top `30` eligible pure-crypto USDT-M perps by trailing-30d `quote_volume` (`k <= 3d`, `>= 60d` burn-in) | `<= 1.0×` equity; exact `Decimal` floor rounding |
| **`acct_1k_top30`** | **`1,000 USDT`** | `top30_pit`: identical universe rule to `acct_10k_top30` | `<= 1.0×` equity; exact `Decimal` floor rounding |
| **`acct_100_alt5`** | **`100 USDT`** | `alt5_pit`: exclude `BTCUSDT`/`ETHUSDT`, require `smallest_valid_order_usdt <= $6.00` and `lot_step_usdt <= $1.00`, rank top `5` by trailing-30d `quote_volume` ([build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py#L125-L127)) | `<= 1.0×` equity; exact `Decimal` floor rounding |

---

## 4. Round 1 Candidate Economic Edges (`E0`–`E5` — Zero-Tuned Fixed Defaults)

**Shared Causal Notation (zero look-ahead, zero OI, frozen/cross-epoch bars masked `NaN`):**
- `r_{i,t} = ln(C_{i,t} / C_{i,t-1})`: causal `1h` log return (`t` = bar `open_time`).
- `R_{i,t}(L) = ln(C_{i,t} / C_{i,t-L})`: causal `L`-hour log return (only valid if start & end bars lie in the **same `contract_epoch`** and have `>= 80%` active non-frozen bars in window).
- `sigma_{i,t}(W)`: causal rolling std (`ddof=1`) of non-frozen `r_{i,·}` over past `W` hours (default `W = 720h = 30d`, `min_periods = 168`); annualized `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`.
- `f_{i,t}`: realized `funding_per_h` (`±1,000 ms` snapped, `interval_h = Δcalc_time`, `RT-P0-09`); `F_bar_{i,t}(L) = (8760 / L) * sum_{k=0}^{L-1} f_{i,t-k}` annualized trailing funding rate.
- `p_{i,t}`: close of `premiumIndexKlines/1h`.
- `sigma_target = 0.12` (`12.0%/yr` annualized portfolio vol target, `assumed` conservative constant inside `12%–15%` band; under zero-drift GBM, `12%` gives `P(DD >= 30% in 12m) ≈ 0.35%` vs `2.08%` at `15%` and `8.88%` at `20%`, `measured` [edge_researcher.md](file:///c:/Users/lgtm/Documents/trade/research/round1/edge_researcher.md#L39)).
- Portfolio volatility cap estimator: causal `720h` rolling diagonal-shrinkage covariance matrix `Sigma_t` (`RT-P0-07`; shrinkage weight `0.50` toward diagonal variance, `assumed`). Whenever projected portfolio vol `sigma_port_est = sqrt(w^T Sigma_t w) > sigma_target`, multiply entire vector `w` by `sigma_target / sigma_port_est`. Then if `sum(|w_i|) > 1.0`, divide `w` by `sum(|w_i|)`.
- Signal evaluation timestamps use strictly information available at bar `t` close; execution fills at post-close `5m` VWAP `P_bar` of bar `t+1`.

### 4.1 `E0_no_trade` — Null Benchmark (Always Flat)
- **Rule:** `w_{i,t} = 0.0` for all `(i, t)`.
- **Outputs:** `0.0%` return, `0.0` net log growth, `0.0%` max DD, `0` turnover, `0.0` cost (`$0` infra baseline; negative `-fixed_cost` reported under paid VPS scenarios). Used strictly as the dominance floor.

### 4.2 `E1_tsmom` — Multi-Horizon Low-Turnover Vol-Managed Time-Series Trend
*Grounded in [arXiv:2009.12155](https://arxiv.org/abs/2009.12155), [arXiv:2602.11708](https://arxiv.org/abs/2602.11708), [arXiv:1204.6488](https://arxiv.org/abs/1204.6488), [arXiv:2411.07949](https://arxiv.org/abs/2411.07949); drift/audit caution [arXiv:2611.01951](https://arxiv.org/abs/2611.01951).*

- **Rebalance cadence:** Daily at **`00:00 UTC`** (signals frozen between daily rebalances except forced closes / breaker).
- **Signal horizons (`assumed` fixed Round 1 set — supersedes `720h` draft in lit review; zero tuning):** `L ∈ {24, 72, 168, 336}` hours.
- **Exact formula:**
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{24, 72, 168, 336\}} \tanh\!\left(z^{(L)}_{i,t}\right)$$
  - **`E1a_tsmom` (primary, Long/Short):** `a_{i,t} = s_{i,t}`.
  - **`E1b_tsmom_longflat` (secondary drift-aligned control, Long/Flat per `2602.11708`):** `a_{i,t} = max(0.0, s_{i,t})`.
- **Sizing:** Let `N_active` = count of eligible universe coins with valid `s_{i,t}` and `sigma_ann_{i,t}` (`>= 1`).
  $$w^{\text{raw}}_{i,t} = \frac{\sigma_{\text{target}}}{\sigma^{\text{ann}}_{i,t}} \cdot \frac{a_{i,t}}{N_{\text{active}}}$$
  Apply `Sigma_t` vol cap (`<= 0.12`) and gross cap (`sum(|w|) <= 1.0`).
- **Low-turnover no-trade buffer (`1204.6488`-motivated slot-relative rule, bug-free across `N=30` and `N=5`):**
  $$\delta_{i,t} = \frac{1}{N_{\text{active}}} \cdot \text{clip}\!\left(1.5 \cdot c_{\text{RT},i,t}^{1/3} \cdot \sigma_{\text{target}}^{2/3},\; 0.05,\; 0.35\right)$$
  *(Exact units: `c_RT = 2 * c_one_way(taker_1x)` as decimal fraction. Check: at `c_RT = 0.0020, sigma_target = 0.12`, `1.5 * 0.1260 * 0.2433 = 0.046 → 0.05` slot fraction; on `N=30` `δ = 0.00167` equity; on `N=5` `δ = 0.010` equity.)*
  Execute rebalance on coin `i` (`w_exec_{i,t} = w_target_{i,t}`) **ONLY** if:
  1. `|w_target_{i,t} - w_exec_{i,t-1}| > delta_{i,t}`, **OR**
  2. `w_target_{i,t} == 0.0` (exit / universe drop / halt), **OR**
  3. Sign flip `w_target_{i,t} * w_exec_{i,t-1} < 0` with `|w_target_{i,t}| > delta_{i,t}`.

### 4.3 `E2_csmom` — Beta-Neutral Cross-Sectional Momentum
*Grounded in [arXiv:1904.00890](https://arxiv.org/abs/1904.00890), [arXiv:1811.07860](https://arxiv.org/abs/1811.07860), [arXiv:2412.04263](https://arxiv.org/abs/2412.04263), [arXiv:2608.21888](https://arxiv.org/abs/2608.21888).*

- **Rebalance cadence:** Weekly, **Monday `00:00 UTC`** (forced closes still apply hourly).
- **Causal BTC beta (`W_beta = 720h`, `min_periods = 168`):**
  $$\hat{\beta}_{i,t} = \text{clip}\!\left(\frac{\widehat{\text{Cov}}_{720}(r_{i,\cdot}, r_{\text{BTC},\cdot})}{\widehat{\text{Var}}_{720}(r_{\text{BTC},\cdot})},\; 0.0,\; 3.0\right), \qquad r^{\text{res}}_{i,u} = r_{i,u} - \hat{\beta}_{i,t}\, r_{\text{BTC},u}$$
  *(BTCUSDT itself has `beta_hat = 1.0`, `r^res = 0.0`, excluded from ranking or ranked neutral.)*
- **Score (equal-weight `168h` and `336h` risk-adjusted residual return, skipping most recent `24h` to avoid short-horizon reversal per `2608.21888`):**
  $$M_{i,t} = \frac{1}{2}\sum_{L \in \{168, 336\}} \frac{\sum_{u=t-L}^{t-24} r^{\text{res}}_{i,u}}{\sigma^{\text{res}}_{i,t}(720)\sqrt{L - 24}}$$
- **Cross-sectional rank selection & hysteresis (`k_leg = max(1, N_active // 3)` — terciles on `N=30` ⇒ `10` long / `10` short; on `N=5` ⇒ `1` long / `1` short):**
  - Enter Long if rank in top `k_leg`; keep existing Long while rank in top `ceil(0.45 * N_active)`.
  - Enter Short if rank in bottom `k_leg`; keep existing Short while rank in bottom `ceil(0.45 * N_active)`.
  - Enforce equal final count `min(|Long|, |Short|)` by trimming weakest-ranked surplus names to keep legs symmetric.
- **Weighting (inverse-vol inside leg + dollar-neutral + deterministic 1-step BTC-beta neutralization):**
  - Raw leg weights proportional to `1 / sigma_ann_{i,t}`, normalized to `sum_{Long} w = +0.50`, `sum_{Short} w = -0.50`.
  - Compute `alpha_short = clip((sum_{Long} w_i * beta_hat_i) / max(sum_{Short} |w_i| * beta_hat_i, 1e-6), 0.50, 2.00)`.
  - Multiply Short leg weights by `alpha_short`, then divide all weights by `max(1.0, sum(|w_i|))` so gross `<= 1.0`, then apply `Sigma_t` vol cap (`<= 0.12`).
  - Log realized portfolio `sum(w_i * beta_hat_i)` and `sum(w_i)` at every rebalance.

### 4.4 `E3_funding_carry` — Pure USDT-M Perp Funding & Premium-Index Carry
*Grounded in [arXiv:2212.06888](https://arxiv.org/abs/2212.06888), [arXiv:2310.11771](https://arxiv.org/abs/2310.11771), [arXiv:2506.08573](https://arxiv.org/abs/2506.08573).*

- **Scope Restriction (explicit):** **Classic spot-perp cash-and-carry is NOT simulated** in Round 1 because Binance spot legs and spot margin borrow are out of pure USDT-M perpetual scope unless the owner explicitly authorizes a spot-perp branch ([DECISIONS.md](file:///c:/Users/lgtm/Documents/trade/docs/DECISIONS.md)).
- **Rebalance cadence:** Daily at **`00:00 UTC`**.
- **Eligibility mask:** Exclude any coin with missing (`NaN`) funding inside the trailing `168h` window, active crisis funding interval `interval_h <= 2h` (`RT-P0-09`), or `< 168h` non-frozen active history in current `contract_epoch`.
- **Carry score (annualized, path-dependent `7d` smoothing):**
  $$C_{i,t} = F_{\text{bar},i,t}(168), \qquad P_{i,t} = 1095 \cdot \text{mean}_{168}(p_{i,\cdot})$$
  *(Check: `3 * 365 = 1,095` annualizes `8h` premiumIndex units, `measured`.)*
  $$S^{\text{carry}}_{i,t} = \begin{cases} 0.75\, C_{i,t} + 0.25\, P_{i,t}, & \text{if } p_{i,\cdot} \text{ has } \ge 80\% \text{ valid bars in } 168\text{h} \\ 1.00\, C_{i,t}, & \text{otherwise} \end{cases}$$
- **Selection & cost-aware hysteresis gate (`k_leg = max(1, N_active // 5)` — quintiles on `N=30` ⇒ `6` long / `6` short; on `N=5` ⇒ `1` long / `1` short):**
  - **Short** top-`k_leg` highest `S^carry` (collect positive crowded funding); **Long** bottom-`k_leg` lowest `S^carry` (collect negative funding).
  - **Entry gate:** Open/replace basket **only** if `mean_{Short}(C) - mean_{Long}(C) >= 0.10` (`10%/yr` annualized funding spread, `assumed`).
  - **Exit hysteresis:** Hold existing basket while active spread `>= 0.05` (`5%/yr`); go flat (`w = 0`) if active spread `< 0.05`.
- **Weighting & beta hedge:** Inverse-vol within each leg (`+0.50` Long, `-0.50` Short), exact same 1-step BTC-beta neutralization (`alpha_short` clipped `[0.50, 2.00]`), gross `<= 1.0`, `Sigma_t` vol cap `<= 0.12`. Report **funding PnL** and **price-leg PnL** separately!

### 4.5 `E4_post_liq_reversal` — Extreme Move + Volume Surge Post-Cascade Reversal Proxy
*Grounded in [arXiv:2607.27070](https://arxiv.org/abs/2607.27070), [arXiv:2608.21888](https://arxiv.org/abs/2608.21888), [arXiv:2610.21510](https://arxiv.org/abs/2610.21510). Explicitly skeptical prior: included as a disciplined falsification test (zero OI, no raw liquidation feed).*

- **Evaluation cadence:** Every hourly bar `t` close (causal entry at bar `t+1` `P_bar`).
- **Exact trigger (per eligible coin `i`, same `contract_epoch`, non-frozen bar `t`):**
  - Let `sigma_1h = sigma_{i,t}(168)` (causal `7d` hourly return std, `min_periods = 72`).
  - **Extreme move:** `|r_{i,t}| / sigma_1h > 3.0` **OR** `|R_{i,t}(4)| / (2.0 * sigma_1h) > 2.5`.
  - **Volume surge:** `V_{i,t} > 3.0 * mean_{168}(V_{i,·})` (using strictly past `168` hours `[t-168 .. t-1]`, excluding frozen bars).
  - **Cooldown & non-overlap:** No active position on coin `i` AND `>= 24h` elapsed since last exit on `(i, contract_epoch)`.
- **Direction & sizing:** Fade the shock: `dir = -sign(r_{i,t})` if `|r_{i,t}| / sigma_1h > 3.0` else `-sign(R_{i,t}(4))`. Fixed slot weight **`0.20 * dir`** (`max 5` concurrent positions, total gross `<= 1.0×`). If `> 5` coins trigger on the same hour, rank by descending `max(|r_1h|/sigma_1h, |R_4h|/(2*sigma_1h))` and tie-break deterministically by ascending `symbol`.
- **Exit rules (strictly causal, paying full taker cost at next bar `P_bar`):**
  1. **Fixed max hold:** Exit after **`24h`** (`H = 24` bars after entry).
  2. **Causal stop-out:** Checked at each hourly bar close `u` while open: if `dir * ln(C_{i,u} / P_entry) <= -2.0 * (2.0 * sigma_1h_entry)` (i.e., `-2.0 * sigma_4h`, where `sigma_4h = 2 * sigma_1h_entry` frozen at entry), exit at bar `u+1` `P_bar`.
  3. **Forced close:** Halt/delisting/universe-drop overrides hold timer.
- **Note on Round 2:** Tighter `3.5σ` + wick + premiumIndex filter from lit review may **only** be tested in Round 2 under a separate pre-registration if Round 1 justifies follow-up.

### 4.6 `E5_mom_plus_funding` — Mandatory Simple Benchmark (`50/50` Trend + Funding Carry Sign)
*Grounded in [arXiv:2601.06084](https://arxiv.org/abs/2601.06084) and [arXiv:2612.18797](https://arxiv.org/abs/2612.18797) skeptic check. Zero ML, simple buffered rule.*

- **Rebalance cadence:** Daily at **`00:00 UTC`**.
- **Sleeve 1 — Simple `168h` trend/momentum (`50%` risk budget):**
  $$s^{\text{mom}}_{i,t} = \tanh\!\left(\frac{R_{i,t}(168)}{\sigma_{i,t}(720)\sqrt{168}}\right), \qquad w^{\text{mom}}_{i,t} = \frac{\sigma_{\text{target}}}{\sigma^{\text{ann}}_{i,t}} \cdot \frac{s^{\text{mom}}_{i,t}}{N_{\text{active}}}$$
  Vol-capped to `sigma_target = 0.12` via `Sigma_t` and gross-capped `<= 1.0`.
- **Sleeve 2 — Simple funding-rate carry sign (`50%` risk budget):**
  $$s^{\text{fund}}_{i,t} = \begin{cases} -\text{sign}(F_{\text{bar},i,t}(168)), & \text{if } |F_{\text{bar},i,t}(168)| \ge 0.05 \text{ (5\%/yr dead-band)} \\ 0.0, & \text{otherwise} \end{cases}, \qquad w^{\text{fund}}_{i,t} = \frac{\sigma_{\text{target}}}{\sigma^{\text{ann}}_{i,t}} \cdot \frac{s^{\text{fund}}_{i,t}}{N_{\text{active}}}$$
  Exclude coins with `NaN` funding or `interval_h <= 2h`. Vol-capped to `sigma_target = 0.12` via `Sigma_t` and gross-capped `<= 1.0`.
- **Equal-risk combination:**
  $$w^{\text{target}}_{i,t} = 0.50\, w^{\text{mom}}_{i,t} + 0.50\, w^{\text{fund}}_{i,t}$$
  Re-apply `Sigma_t` vol cap (`<= 0.12`) and gross cap (`sum(|w|) <= 1.0`).
- **Simple buffer rule:** Execute rebalance on coin `i` only if `|w_target_{i,t} - w_exec_{i,t-1}| > 0.05 / N_active` (or forced exit / `w_target == 0`).

### 4.7 Reserved for Round 2 (NOT Run in Round 1!)
The following two hypotheses from [arxiv_literature_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/arxiv_literature_review.md#L194-L253) are **explicitly reserved** for **Round 2** after Round 1 Pre-training diagnostics, and **MUST** be pre-registered & SHA-256 hashed in a separate `research/phase2/phase2_round2_prereg.md` before execution:
- **`E6_skew_asym_tsmom`** — Asymmetric downside-semivolatility (`sigma^-`) & short-horizon BTC trend-shock stress-gated trend ([arXiv:2611.04533](https://arxiv.org/abs/2611.04533), [arXiv:2605.09123](https://arxiv.org/abs/2605.09123)).
- **`E7_basis_mean_rev_filter`** — Multi-day `premiumIndex` dislocation mean reversion aligned with funding carry ([arXiv:2212.06888](https://arxiv.org/abs/2212.06888), [arXiv:2310.11771](https://arxiv.org/abs/2310.11771)).

---

## 5. Mandatory Metrics, Multiple-Testing Accounting & Survival Gates

### 5.1 Mandatory Metrics Reported for Every Variant (`research/trials.parquet` Logged!)
Every evaluated `(edge_id, account_track, cost_regime, slice)` cell MUST be computed identically on Pre-training (diagnostic) and Selection (evaluation) and appended to [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (**never deleted or overwritten**; current prior row count `K_prior = 0`, `measured`):

| Metric | Exact Definition & Inference Spec |
| --- | --- |
| **`net_log_growth_ann`** | `(8760 / T_valid) * ln(equity_end / equity_start)` (annualized geometric net log growth; `-inf` / capped `-1e9` if ruin `equity_end <= 0`) |
| **`net_return_pct`** | `((equity_end - equity_start) / equity_start) * 100.0` |
| **`net_pnl_usdt`** | Exact `equity_end - equity_start` conserving `gross - (fees + spread + slippage + rounding_drag + funding + fixed_cost)` within `1e-9` USDT (`RT-P0-08`) |
| **`gross_sharpe`** | Annualized hourly Sharpe before fees/spread/slippage/rounding/fixed costs (`sqrt(8760) * mean(r_gross) / std(r_gross, ddof=1)`) |
| **`net_sharpe`** | Annualized hourly net Sharpe **plus** `168h` circular block bootstrap (`B = 1,000`, `SEED_P2_BOOT = 20260201`): two-sided **`95%` CI** `[p2.5, p97.5]` and one-sided **`L95`** (`p5.0`) |
| **`max_drawdown_pct`** | Maximum peak-to-trough percentage equity drawdown on the hourly equity curve |
| **`turnover_rt_per_yr`** | `(8760 / T_valid) * 0.5 * sum_t sum_i |w_exec_{i,t} - w_exec_{i,t-1}|` (round-trip equity turnovers/yr) |
| **`avg_cost_bps_rt`** | Realized `(fees + spread + slippage) / (0.5 * total_traded_notional) * 1e4` (in bps RT) |
| **`funding_usdt`** | Net funding cashflow in USDT (sign clearly labeled using `costs.py` convention: positive = paid drag, negative = received income) |
| **`p_dd30_12m`** | **`10,000`-path** `168h` circular block-bootstrap Monte Carlo (`SEED_P2_MC_DD = 20260202`), path length **`8,760h` (`12` months)**, resampling Selection net hourly returns with the external **`25%` daily-loss breaker active** inside every simulated UTC day; fraction of paths hitting **`>= 30.0%` peak-to-trough drawdown** |
| **`be_sr_log`** | Closed-form `compute_be_sr_log(...)` (`RT-P0-08`) using realized drags and realized `sigma_ann` |
| **`dsr_running`** | Deflated Sharpe Ratio (Bailey & López de Prado 2014, hourly units matched consistently, adjusting for sample skewness `gamma_3` and excess kurtosis `gamma_4` of net hourly returns) across cumulative **`K_nominal`** trials logged in `research/trials.parquet` (`K_strategies` = distinct non-null strategy configs tested on Selection; **conservative primary `DSR` uses cumulative `K_nominal` of Selection rows**). Also report empirical **`K_eff`** (eigenvalue participation ratio `(sum λ)^2 / sum λ^2` of Selection strategy return correlation matrix) alongside `K_nominal`! |

*(Also report `n_trades`, `fill_fallback_pct`, `rounding_drag_usdt`, and `effective_sample_size` distinguishing nominal `T = 10,343` hours from `~61.6` independent `168h` blocks on Selection, `measured`: `10,343 / 168 = 61.57`!)*

### 5.2 Phase 2 Edge Survival / Kill Gates (Evaluated on **Selection**: `2022-10-12` → `2023-12-16 22:00 UTC`)
Primary gating track: **`10,000 USDT` (`acct_10k_top30`)** under **`taker_1x` base costs** (`$0/mo` baseline; paid VPS reported separately).

An edge is classified **`PASS`** (eligible to carry forward to Phase 3 benchmark / Phase 4 combination) **if and only if ALL `3` conditions hold**:
1. **Positive Selection edge:** **`net_log_growth_ann > 0.0`** **AND** **`net_sharpe > 0.0`** on `acct_10k_top30` under **`taker_1x` base costs**.
2. **Drawdown risk gate:** **`p_dd30_12m < 0.05`** (`< 5.0%`) on `acct_10k_top30` under `taker_1x` — **OR** flagged explicitly as **`PASS_NEEDS_VOL_CAL`** if `gross_sharpe > 0.50` AND `net_log_growth_ann > 0.0` (requiring lower `sigma_target` calibration in Phase 4, never silently passed!).
3. **Non-dominance gate:** Strictly **NOT dominated** by **`E0_no_trade`** (and transparently compared side-by-side against **`E5_mom_plus_funding`** and **`taker_2x` stress**).

**Kill Rule (strict, zero exceptions):**
- Any edge with **`net_log_growth_ann <= 0.0`** on Selection (`acct_10k_top30`, `taker_1x`) is marked **`KILLED`** permanently in `research/trials.parquet` (never hidden, never dropped, never re-tuned inside the same round).
- **`E5_mom_plus_funding`** benchmark comparison: for a candidate edge to claim *incremental* value over `E5`, it must also show positive paired `168h` block-bootstrapped difference in net log growth (reported, not substituted for Rule 1–3).
- **`100 USDT` (`acct_100_alt5`) viability:** Evaluated independently against `$0/mo`, `$2/mo`, `$5/mo`, `$10/mo`, `$20/mo`. An edge can `PASS` research at `$10k` while being **`NON-VIABLE` at `$100` + paid VPS** — report honestly!

### 5.3 Round-Loop Cap & Stopping Rule
- **Max rounds:** **`5` rounds** (`assumed` governance cap).
- **Early stopping rule:** Stop Phase 2 exploration when **`2` consecutive rounds** produce **no material improvement** over the running best surviving edge on Selection (`acct_10k_top30`, `taker_1x`), defined as:
  $$\Delta\,\text{net\_sharpe} < +0.15 \quad \mathbf{OR} \quad \Delta\,\text{net\_log\_growth\_ann} < +0.02$$
- **Valid outcome:** **"No tradable edge found"** across all rounds is a **complete, successful scientific outcome**. Never weaken a gate or threshold.
- **No peeking rule:** Every subsequent round (`Round 2..5`) requires its own pre-registered `.md` + `.sha256` file locked **before** execution, and every trial keeps adding to cumulative `K` in `research/trials.parquet` (`DSR` never resets!).

---

## 6. Independent Verification & Governance

1. **Author ≠ Verifier:** Whoever implements and runs Phase 2 backtests does **not** certify their own outputs. The Statistician independently reruns the backtest / reproduction script from a clean start and spot-checks raw unsealed OHLCV/funding/PnL calculations against `data/unsealed_panel/`.
2. **No Final-Slice Touches:** Gap 2 + Final (`>= 2023-12-18 00:00:00 UTC`) remain **strictly sealed** throughout all Phase 2 rounds.
3. **Immutability:** Seeds (`Sec 2`), split/purge boundaries (`Sec 1`), cost/account definitions (`Sec 3`), `E0`–`E5` formulas (`Sec 4`), and survival/kill gates (`Sec 5`) are **immutable** once hashed below.

---

## 7. Lock Integrity Check (SHA-256 Verification)

Because a document cannot contain its own SHA-256 digest without altering itself, the canonical lock hash is recorded **externally** in [phase2_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.sha256) and verified via:

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase2\phase2_preregistration.md"
```

Any mismatch between the recorded digest and the file on disk invalidates all Phase 2 Round 1 results until audited and reconciled.
