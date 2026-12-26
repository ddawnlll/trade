# Phase 7 Pre-Registration — Daily `00:00Z` Multi-Timeframe Factor Set (`M5_lin8`), Low-Capacity Causal Transformer (`M6a`–`M6c`), Post-Hoc Benchmark (`S1`) & Step 4 Stress Suite

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 7 feature build, model training, backtest, or stress script executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase7/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Phase 7 Literature Review & Exact Causal Daily Feature Design: [arxiv_daily_mtf_factors.md](file:///c:/Users/lgtm/Documents/trade/research/phase7/arxiv_daily_mtf_factors.md)
- Phase 6 Red Team Review (`RT-P6-01`–`RT-P6-07` fixes): [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase6/red_team_review.md)
- Phase 6 Pre-Registration & Reports (`N4_btcspill` anchors, `trials.parquet` schema): [phase6_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase6/phase6_preregistration.md), [phase6a_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase6/phase6a_results.json), [phase6b_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase6/phase6b_report.md)
- Phase 4 & 4B Anchors (`P1_e6_base`, `L1_e6_lev2x_s24`, `L3_e6_lev5x_s60`, shared simulator): [phase4_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_results.json), [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md), [phase4b_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_results.json)
- Split & seal guard module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction cost module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 7 evaluates **exactly `15` locked variants** (`5` models × `3` leverage modes: `1×`, `2×`, `5×`) — **zero** TBDs, **zero** hyperparameter ranges, **zero** Selection tuning, **zero** seed cherry-picking, **zero** Open Interest (`OI`) features globally, **zero** live orders/exchange keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is tagged **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No variant beats baseline anchors or clears `P7-1X`/`BAR-A`; no tradable edge improvement found"* is a valid, successful scientific outcome.

---

## 1. Immutable Splits, Hard Seal, Seeds, Determinism & Verified Anchors

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Phase 7 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Months / Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | :---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | Training (`M5_lin8`, `M6a`, `M6b` + `M6a–M6c` z-score scaler fit) & Bar A / `P7-1X` Pre-train check (`IN_SAMPLE_PRETRAIN` caveat for fitted models) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | `15,527` | `21.26 mo` / `1.772 yr` | `92.4` |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **Primary OOS evaluation & `trials.parquet` append** (`M6c` updates weekly strictly on matured labels `<= t - 26h`) | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | `10,343` | `14.17 mo` / `1.181 yr` | `61.6` |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `35.44 mo` / `2.953 yr` | — |

- **Hard seal invariant (`assert_unsealed()`):** Every Phase 7 loader, feature builder, trainer, backtester, and stress script **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` where **`SEALED_CUTOFF_MS = 1702857600000`** (`2023-12-18 00:00:00 UTC`; verified unsealed ceiling `1702854000000` = `2023-12-17T23:00:00Z`, `measured` [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase6/red_team_review.md#L28)). Any request `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **Purge Gap 1 target cutoff:**
  - `M5_lin8` & `M6b_dmtf_pt` (`24h` `p_bar_5m[t+24]` target): last valid decision day is `t = 2022-10-09 00:00Z` (label ends `2022-10-10 01:05:00Z < 2022-10-11 00:00:00Z`).
  - `M6a_dmtf_pre` (`H = {24, 72, 168}h` `p_bar_5m[t+h]` targets): mask out each horizon `(t, h)` independently whenever `t + h + 1h` exceeds `2022-10-10 23:00Z` (i.e., `h=24h` valid through `2022-10-09 00:00Z`, `h=72h` through `2022-10-07 00:00Z`, `h=168h` through `2022-10-03 00:00Z`). Zero labels may touch Purge Gap 1 or Selection!
- **Zero Open Interest (`OI`) invariant:** Zero OI columns loaded, derived, or passed into any Phase 7 feature, model, or stress test.
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Pre-training contains `15,527` nominal hourly bars (**`92.4` independent `168h` blocks**, `measured`; `~647` daily `00:00Z` panels). Under cross-coin correlation `ρ = 0.7` (`assumed`), `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All bootstrap CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 1,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (zero-2026-survivorship `alt5_pit_nosurv`), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, and **`RT-P6-07` unified `active_nf` mask** across ALL Phase 7 features and models.

### 1.2 Immutable Phase 7 Seeds & CPU Determinism (`assumed` locked constants)

```text
SEEDS_P7_TORCH = (20260701, 20260702, 20260703)
SEED_P7_BOOT   = 20260711
SEED_P7_MC_DD  = 20260712
SEED_P7_M5     = 20260701
```

- **PyTorch CPU determinism (locked):** `torch.set_num_threads(6)`, `torch.use_deterministic_algorithms(True)`, CPU-only (`torch 2.16.0+cpu`, `measured`). For each seed `s` in `SEEDS_P7_TORCH`: set `torch.manual_seed(s)`, `random.seed(s)`, and `np.random.default_rng(s)` independently before initializing and training that seed's `M6a → M6b → M6c` chain.
- **3-seed ensemble rule:** For `M6a`, `M6b`, and `M6c`, the traded signal is the **unweighted arithmetic mean across all 3 seeds** computed *before* portfolio construction (zero seed cherry-picking). Reports **MUST** also disclose individual seed `min` / `max` / `std` of Selection `acct_10k_top30` `taker_1x` `net_sharpe` and `ann_log_growth`!
- **`M5_lin8` seed:** Fixed `SEED_P7_M5 = 20260701` (deterministic initialization `w = [1, 0, 0, 0, 0, 0, 0, 0]`, full-panel chronological daily training).
- **Bootstrap & Monte Carlo:** `numpy.random.SeedSequence(SEED_P7_BOOT)` for all `168h` circular block-bootstrap CIs and paired tests (`B = 1,000`); `numpy.random.SeedSequence(SEED_P7_MC_DD)` for all `10,000`-path `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock).

### 1.3 Verified Entering Baseline Anchors (Read Cleanly — NOT Re-Added to `trials.parquet`)

All values verified directly against [phase4_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_results.json), [phase4b_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_results.json), and [phase6a_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase6/phase6a_results.json) (`measured`):

| Anchor ID | Mode | Slice | Track | Cost | Net PnL ($) | Ann LogG (`/yr`) | Net SR | Max DD (`%`) | `P30` Base / `ρ=1.0` |
| --- | :---: | :---: | --- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`P1_e6_base`** | `1×` (`σ=0.12, G=1.0`) | Selection | `acct_10k_top30` | `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.1590` | `10.04%` | `0.0005` / `0.0204` |
| `P1_e6_base` | `1×` (`σ=0.12, G=1.0`) | Selection | `acct_10k_top30` | `taker_2x` | `+$683.84` | `+0.0560` | `+0.4686` | `14.01%` | `0.0081` / `0.0000` |
| `P1_e6_base` | `1×` (`σ=0.12, G=1.0`) | Selection | `acct_100_alt5_nosurv` | `taker_1x` | `+$9.41` | `+0.0762` | `+0.9989` | `6.74%` | `0.0000` / `0.0000` |
| **`P1_e6_base`** *(P4 cal `σ=0.12`)* | `1×` (`σ=0.12, G=1.0`) | **Pre-train** | `acct_10k_top30` | `taker_1x` | `+$2,701.31` | **`+0.1349`** | `+1.1356` | `10.77%` | `0.0003` / — |
| **`L1_e6_lev2x_s24`** | `2×` (`σ=0.24, G=2.0`) | Selection | `acct_10k_top30` | `taker_1x` | `+$4,326.03` | `+0.3045` | `+1.2255` | `18.98%` | `0.1014` / `0.3980` |
| `L1_e6_lev2x_s24` | `2×` (`σ=0.24, G=2.0`) | Selection | `acct_10k_top30` | `taker_2x` | `+$1,432.82` | `+0.1134` | `+0.5432` | `25.88%` | `0.2653` / `0.6221` |
| `L1_e6_lev2x_s24` | `2×` (`σ=0.24, G=2.0`) | Selection | `acct_100_alt5_nosurv` | `taker_1x` | `+$19.65` | `+0.1519` | `+0.8219` | `23.24%` | `0.0493` / `0.1032` |
| **`L3_e6_lev5x_s60`** | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_10k_top30` | `taker_1x` | `+$11,887.13` | `+0.6634` | `+1.2978` | `41.76%` | `0.9049` / `0.9915` |
| `L3_e6_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_10k_top30` | `taker_2x` | `+$3,109.66` | `+0.2293` | `+0.6757` | `54.58%` | `0.9711` / `0.9982` |
| `L3_e6_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_100_alt5_nosurv` | `taker_1x` | `+$26.44` | `+0.1987` | `+0.6294` | `60.76%` | `0.9025` / `0.9667` |
| **`N4_btcspill_s12`** | `1×` (`σ=0.12, G=1.0`) | Selection | `acct_10k_top30` | `taker_1x` | `+$2,691.26` | `+0.2019` | `+1.5458` | `6.83%` | `0.0000` / `0.0049` |
| `N4_btcspill_s12` | `1×` (`σ=0.12, G=1.0`) | Selection | `acct_100_alt5_nosurv` | `taker_1x` | `+$6.49` | `+0.0533` | `+0.7854` | `4.80%` | `0.0000` / `0.0000` |
| **`N4_btcspill_lev5x_s60`** | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_10k_top30` | `taker_1x` | `+$18,800.10` | `+0.8959` | `+1.6623` | `32.16%` | `0.7576` / `0.9795` |
| `N4_btcspill_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_10k_top30` | `taker_2x` | `+$9,946.17` | `+0.5848` | `+1.1996` | `40.85%` | `0.8841` / `0.9897` |
| `N4_btcspill_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | Selection | `acct_100_alt5_nosurv` | `taker_1x` | `+$86.06` | **`+0.5259`** | `+1.1497` | `35.90%` | `0.7791` / `0.9706` |

- **Verified JSON anchor corrections (recorded for audit transparency):**
  1. `P1_e6_base` Pre-training `acct_10k_top30` `taker_1x` `ann_log_growth` verified directly from `phase4_results.json` (`p2_pretrain_calibration.grid[sigma_target=0.12]`): **`+0.1349`** (`0.134906`, `+$2,701.31`, `NSR=+1.1356`, `DD=10.77%`, `measured`).
  2. `N4_btcspill_lev5x_s60` Selection `acct_100_alt5_nosurv` `taker_1x` `ann_log_growth` verified directly from `phase6a_results.json`: **`+0.5259`** (`0.525871`, `+$86.06`, `NSR=+1.1497`, `DD=35.90%`, `measured`; note `+0.5336` in earlier draft notes belonged to `T1_xf_q_lev5x_s60`).
- **Entering `trials.parquet` state (`measured`):** **`4,239` data rows**, `15` columns, `471` total configs (`417` Selection rows × `9` metrics = `3,753` rows), **`K_nominal = 354`**, **`K_audit_grid = 361`**.

---

## 2. Shared Portfolio Simulator (Exact Phase 4B / Phase 6 Engine, Zero Tuning)

All `15` Phase 7 variants execute through the **exact locked Phase 4B / Phase 6 portfolio simulator** ([phase4b_preregistration.md Sec 2–3](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md)) with zero SL/TP/trailing stops:

- **Rebalance cadence:** Daily `00:00Z` signal observation at bar `t` close (`<= t`), executed at **`p_bar_5m[t+1]`** (`ohlc4` fallback only if `p_bar_5m` unavailable, rate logged).
- **Annualized vol floor & covariance:** $\sigma^{\text{ann}}_{i,t} = \max(\sigma_{i,t}(720)\sqrt{8760},\; 0.10)$ (`SIGMA_ANN_FLOOR = 0.10`, `assumed`); shrinkage covariance $\Sigma^{(0.10)}_t = 8760\,(0.90\,S_t + 0.10\,\operatorname{diag}(S_t))$ (`720h` window, `min_periods = 24`, symmetrized, min eig floored at `1e-12`, `lambda_cov = 0.10`, `assumed`).
- **Three locked leverage modes (every model run at ALL THREE):**
  - **`1×` mode (`_s12`, primary `<= 1.0×` equity):** `sigma_target = 0.12`, `G_max = 1.0` (zero leverage).
  - **`2×` mode (`_lev2x_s24`, intermediate comparison vs `L1_e6_lev2x_s24`):** `sigma_target = 0.24`, `G_max = 2.0`.
  - **`5×` mode (`_lev5x_s60`, research comparison vs `L3_e6_lev5x_s60` & `N4_btcspill_lev5x_s60`):** `sigma_target = 0.60`, `G_max = 5.0` (never replaces `<= 1.0×` primary mandate; `P30` and `DD` always disclosed).
- **Scale-invariant [`1204.6488`](https://arxiv.org/abs/1204.6488) no-trade buffer (`kappa_b = 4.0`, `assumed`):**
  $$\delta_{i,t} = \frac{\max(G_t, 0.05)}{N_{\text{act}}}\cdot\operatorname{clip}\!\left(4.0\,c_{\text{RT},i,t}^{1/3}\,\sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
- **Order quantization:** `Decimal` `ROUND_FLOOR` to exchange `step_size`; reject violating `min_notional` / `min_qty`; enforce post-rounding trade-time gross $\le G_{\max} + 10^{-12}$.
- **Transaction costs:** `5.0 bps/side` VIP 0 taker fee (`sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule)) + `half_spread_bps` + `base_slip_bps` + `K_VOL_SLIP * sigma_1h` (`K_VOL_SLIP = 0.05`, `assumed`), scaled by `m = 1.0` (`taker_1x`), `m = 2.0` (`taker_2x`), and `m = 3.0` (`taker_3x`, stress suite only).
- **Cross-margin Tier 1 liquidation (`ruin = True`):** `MMR = 0.005` (`0.50%`) for `BTCUSDT` & `ETHUSDT`; `MMR = 0.010` (`1.00%`) for all alts (`sourced`: [Binance Leverage & Margin FAQ](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192), conservative zero maintenance amount, `assumed`); **`0.50%` (`50 bps`) liquidation clearance fee** (`assumed`). Dual hourly check: intra-bar adverse extreme (`low` longs, `high` shorts) AND close equity.
- **External daily-loss breaker:** `-25.0%` from UTC `00:00` equity anchor (`assumed`), flattening all open positions at taker exit cost and locking trading until next `00:00Z`. Hourly forced closes on halts (`>= 24h`), delistings, epoch exits, and monthly universe exits.

---

## 3. Exactly `12` Strictly-Causal Daily `00:00Z` Features (Zero OI)

### 3.1 Shared `active_nf` Mask, Window Hygiene & Missing-Feature Policy (Fixes `RT-P6-07`)

Evaluated strictly at daily `t` = `00:00:00Z` bar close using hourly history `u <= t` (`assert_unsealed()` active; **zero OI columns**):
- **Unified active non-frozen mask (identical for ALL `12` features and ALL `5` models):**
  $$\mathcal{A}_{i,u} = \text{present}_{i,u} \land (\neg\,\text{is\_frozen}_{i,u}) \land (\text{contract\_epoch}_{i,u} \ge 0) \land \operatorname{isfinite}(\text{close}_{i,u}) \land (\text{close}_{i,u} > 0)$$
- **Same-epoch rolling window $\mathcal{V}^{(W)}_{i,t}$:** hourly bars $u \in \{t-W+1, \dots, t\}$ with $\text{contract\_epoch}_{i,u} = \text{contract\_epoch}_{i,t}$ satisfying $\mathcal{A}_{i,u}$ (plus stream-specific mask), requiring $|\mathcal{V}^{(W)}_{i,t}| \ge \lceil 0.80\,W \rceil$ (`assumed`) and `epoch_active_run[t, i] >= 720` for `720h`-baseline features. Cross-epoch resets yield `NaN`.
- **Volatility primitives (`ddof=1`, `min_periods`: `W=24 -> 20`, `W=168 -> 135`, `W=720 -> 168`, `assumed`):** $\sigma_{i,t}(W) = \operatorname{std}_{\text{ddof}=1}(r_{i,u} : u \in \mathcal{V}^{(W)}_{i,t})$, require $\sigma_{i,t}(W) > 0$. Log return $R_{i,t}(L) = \ln(\text{close}_{i,t}/\text{close}_{i,t-L})$ requires same epoch at `t` and `t-L` and `>= ceil(0.80 * L)` valid bars.
- **Universe set $\mathcal{U}^{\text{top30}}_t$:** Strictly point-in-time `in_top30_pit` active non-frozen coins at bar `t` close.
- **Standardization & `NaN` mask (`M6a`–`M6c`):** Fit per-feature z-score mean $\mu_j$ and std $\sigma_j$ (`ddof=1`, std floored at `1e-6`) **strictly on Pre-training `top30_pit` valid rows (`2021-01-01 00:00Z -> 2022-10-09 22:00Z`)**. Transform $x^{\text{std}}_j = \operatorname{clip}((x_j - \mu_j)/\sigma_j,\; -5.0,\; +5.0)$. Replace remaining `NaN`s with `0.0` **only after** standardization. **Drop any target bar `(t, i)` from training loss if `> 25%` (`> 3` of `12`) query-day features are missing** (never drop terminal `force_close_flag` loss terms where target price is valid).
- **`M5_lin8` input rule:** Operates directly on the raw `8` bounded core factors `f_1..f_8 ∈ [-1, +1]` (zero intercept, zero z-score shift so `w = [1,0,0,0,0,0,0,0]` starts symmetrically at `tanh(s_E6)`). Exclude any coin-day `(t, i)` with **any** `NaN` among the `8` core factors (no silent zero-imputation).

### 3.2 Exact `8` Core Economic Factors (`M5_lin8` AND `M6a`–`M6c`)

| # | Feature | Bounds | Fix / Role | Exact Strictly-Causal Formula (`<= t` Close) | Stream Mask / `NaN` Guard |
| :-: | --- | :---: | --- | --- | --- |
| 1 | **`s_E6`** | `(-1, +1)` | Own multi-horizon TSMOM anchor (`{3,7,14,30}d`) | $\frac{1}{4}\sum_{L \in \{72,168,336,720\}} \tanh\!\left(\frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}\right)$ | All 4 `R(L)` valid, `sigma_720 > 0`, `epoch_active_run >= 720`. |
| 2 | **`s_BTC_E6`** | `(-1, +1)` | Macro leader trend (replaces `g72`, `RT-P6-01`) | $s^{E6}_{\text{BTCUSDT},\,t}$ (broadcast to all `i`) | `BTCUSDT` passes $\mathcal{A}$ & burn-in at `t`; else `NaN`. |
| 3 | **`s_ETH_E6`** | `(-1, +1)` | Alt/DeFi beta anchor ([`1802.03708`](https://arxiv.org/abs/1802.03708)) | $s^{E6}_{\text{ETHUSDT},\,t}$ (broadcast to all `i`) | `ETHUSDT` passes $\mathcal{A}$ & burn-in at `t`; else `NaN`. |
| 4 | **`s_mkt_breadth`** | `(-1, +1)` | Aggregate trend participation ([`2412.04263`](https://arxiv.org/abs/2412.04263)) | $\frac{1}{\|\mathcal{S}_t\|}\sum_{j \in \mathcal{S}_t} s^{E6}_{j,t}$, $\mathcal{S}_t = \{j \in \mathcal{U}^{\text{top30}}_t : \operatorname{isfinite}(s^{E6}_{j,t})\}$ | Require **`\|\mathcal{S}_t\| >= 5`** (`assumed`); else `NaN`. |
| 5 | **`s_ofi_z`** | `(-1, +1)` | **Fixes `RT-P6-02`!** Demeaned relative OFI | $\text{ofi}_{i,u} = \operatorname{clip}\!\left(\frac{2\,\text{TBQV}_{i,u}}{\text{QV}_{i,u}} - 1, -1, 1\right)$; $\frac{1}{3}\sum_{L \in \{72,168,336\}} \tanh\!\left(\frac{\bar{o}^{(L)}_{i,t} - \bar{o}^{(720)}_{i,t}}{\max(\sigma^{\text{ofi}}_{i,t}(720)\sqrt{4/L},\; 0.005)}\right)$ | $\mathcal{F}_{i,u} = \mathcal{A}_{i,u} \land \operatorname{isfinite}(\text{QV}) \land (\text{QV}>0) \land \operatorname{isfinite}(\text{TBQV}) \land (\text{TBQV}\ge 0)$, `>= 0.80*W`, `min_std=168`, `run>=720`. **Unit-assert Pre-train `mean ∈ [-0.15, +0.15]` (zero short bias)!** |
| 6 | **`s_prem_slope`** | `(-1, +1)` | **Fixes `RT-P6-06`!** Premium-slope only (drops `mark_close` leg) | $0.50\tanh\!\left(\frac{\bar{p}^{(72)}-\bar{p}^{(336)}}{\max(\sigma^p_{720},10^{-4})}\right) + 0.50\tanh\!\left(\frac{\bar{p}^{(168)}-\bar{p}^{(720)}}{\max(\sigma^p_{720},10^{-4})}\right)$ | $\mathcal{P}_{i,u} = \mathcal{A}_{i,u} \land \operatorname{isfinite}(\text{prem}) \land \operatorname{isfinite}(f_{\text{int}}) \land (f_{\text{int}} > 2.0)$; clip `prem` `[-0.05,+0.05]`, `>= 0.80*W`, `run>=720`. |
| 7 | **`s_crowd_damp`** | `[-1, +1]` | Directional crowding brake ([`2601.06084`](https://arxiv.org/abs/2601.06084)) | $q = \operatorname{sign}(s^{E6})\!\left(0.5\,z^{\Delta f} + 0.5\,z^p\right)$; $s^{\text{crowd\_damp}} = -\operatorname{sign}(s^{E6})\cdot\frac{\operatorname{clip}(\max(0, q-0.5), 0, 2.5)}{2.5}$ where $z^{\Delta f} = \operatorname{clip}\!\left(\frac{\bar{f}^{(72)}-\bar{f}^{(336)}}{\max(\sigma^f_{720},5\times10^{-6})},-3,3\right)$, $z^p = \operatorname{clip}\!\left(\frac{\bar{p}^{(72)}-\bar{p}^{(720)}}{\max(\sigma^p_{720},10^{-4})},-3,3\right)$ | $\mathcal{D}_{i,u} = \mathcal{A}_{i,u} \land \operatorname{isfinite}(f_{\text{ph}}) \land \operatorname{isfinite}(f_{\text{int}}) \land (f_{\text{int}} > 2.0)$. Crisis rule: if `f_int[t,i] <= 2.0` & `isfinite(s_E6)`, set `-sign(s_E6) * 0.50`; burn-in `<720h` → `NaN`. |
| 8 | **`s_vol_regime`** | `(-1, +1)` | Causal market vol regime (`median`, immune to single-coin death spirals) | $\sigma^{\text{mkt},W}_t = \operatorname{median}\{\sigma_{j,t}(W) : j \in \mathcal{R}_t\}$; $\tanh\!\left(\frac{\sigma^{\text{mkt},168}_t}{\max(\sigma^{\text{mkt},720}_t, 10^{-6})} - 1.0\right)$ | $\mathcal{R}_t = \{j \in \mathcal{U}^{\text{top30}}_t : \operatorname{isfinite}(\sigma_{168}) \land \operatorname{isfinite}(\sigma_{720}) \land (\sigma_{720}>0)\}$, require **`\|\mathcal{R}_t\| >= 5`** (`assumed`). Broadcast to all `i`. |

- **Mandatory `s_ofi_z` Pre-training Sanity Gate (`RT-P6-02`):** Before training `M5_lin8` or `M6a–M6c`, **unit-assert `s_ofi_z` Pre-training `top30_pit` daily `00:00Z` mean is strictly inside `[-0.15, +0.15]`** (vs `-0.7819` in Phase 6A!). Also log `% negative`, `BTC % > 0`, and `% |s_ofi_z| > 0.9` explicitly (flag if `% |s_ofi_z| > 0.9 > 25%` — do **not** retune `sqrt(4/L)`).

### 3.3 Exact `4` Daily Context Features (`M6a`–`M6c` Daily MTF Only)

| # | Feature | Raw Clip | Role | Exact Strictly-Causal Formula (`<= t` Close) | `NaN` Guard |
| :-: | --- | :---: | --- | --- | --- |
| 9 | **`r_24h_norm`** | `[-5, +5]` | Daily own return shock | $\operatorname{clip}\!\left(\frac{R_{i,t}(24)}{\sigma_{i,t}(720)\sqrt{24}}, -5.0, +5.0\right)$ | Same-epoch valid `R(24)`, `sigma_720 > 0`. |
| 10 | **`vol_ratio`** | `[-5, +5]` | Own `1d / 30d` vol regime | $\operatorname{clip}\!\left(\ln\!\left(\frac{\sigma_{i,t}(24)}{\sigma_{i,t}(720)}\right), -5.0, +5.0\right)$ | Same-epoch valid `sigma_24 > 0`, `sigma_720 > 0`. |
| 11 | **`funding_scaled`** | `[-5, +5]` | Hourly funding rate (`bps/h`) | $\operatorname{clip}(\text{funding\_per\_h}_{i,t} \times 10^4, -5.0, +5.0)$ | Valid $\mathcal{A}_{i,t} \land \operatorname{isfinite}(\text{funding\_per\_h}_{i,t})$. |
| 12 | **`btc_r24_norm`** | `[-5, +5]` | Daily macro `BTC` impulse | $\operatorname{clip}\!\left(\frac{R_{\text{BTC},t}(24)}{\sigma_{\text{BTC},t}(720)\sqrt{24}}, -5.0, +5.0\right)$ | Broadcast to all `i`; `BTCUSDT` valid at `t`. |

---

## 4. Exact Specification of All `5` Models × `3` Leverage Modes (`15` Variants)

### 4.1 Locked PyTorch `2.16.0+cpu` Daily MTF Transformer Architecture (`M6a`–`M6c`)

| Component | Locked Specification | Trainable Params / Seed (`measured`, `torch 2.16.0+cpu`) |
| --- | --- | ---: |
| Input projection | `Linear(12, 16)` (no coin ID embedding) | **`208`** |
| Positional encoding | Fixed sinusoidal PE buffer `(1, 32, 16)` (non-trainable) | **`0`** |
| Transformer encoder | `2` × `TransformerEncoderLayer(d_model=16, nhead=2, dim_feedforward=32, dropout=0.15, activation='gelu', batch_first=True, norm_first=True)` + upper-triangular causal mask (`-inf` future) | **`4,448`** |
| Final norm | `LayerNorm(16)` | **`32`** |
| **Shared backbone subtotal** | **`proj + enc + norm`** (warm-started `M6a → M6b → M6c` per seed) | **`4,688`** |
| `M6a` multi-horizon head | `Linear(16, 3)` (`H = {1, 3, 7}` days, last token `t`) | **`51`** (Total `M6a`: **`4,739`**) |
| `M6b / M6c` residual scalar head | `Linear(16, 1)` (last token `t`; **`(W_out, b_out) = (0, 0)`** init for `M6b`) | **`17`** (Total `M6b/M6c`: **`4,705`**) |

- **Context length:** `L = 32` consecutive daily `00:00Z` bars (`768h`, `{t-31d, ..., t}`). Zero future tokens visible; verify via unit test.

### 4.2 Exact Locked Model & Training Specs (Zero TBDs)

| Model | Tag / Role | Params | Initialization | Data & Schedule | Exact Loss & Hyperparameters | Signal Output → Engine |
| --- | :---: | ---: | --- | --- | --- | --- |
| **`S1_e6btc`** | **`POST_HOC_ABLATION_BENCHMARK`** *(NOT blind OOS!)* | `0` trained | Fixed from `RT-P6-01` | No training | Fixed blend (zero fit). **Never claim as blind confirmatory winner!** | `s_S1 = 0.65 * s_E6 + 0.35 * s_BTC_E6` |
| **`M5_lin8`** | Primary Linear Benchmark | **`8`** *(zero intercept)* | `w = [1, 0, 0, 0, 0, 0, 0, 0]` (`w_E6`) | Pre-training daily `00:00Z` `top30_pit` panels (`<= 2022-10-09`), **`epochs = 30`**, `AdamW(lr=2e-2, wd=0.0)`, grad clip `1.0` | `VolNorm`-aligned direct net-of-cost **`L_log`**: inverse-vol raw `w_i = s_i / sigma_ann_i`, scaled differentiably to daily target vol `sigma_d = 0.12 / sqrt(365)` and `G_max = 1.0` (`s_vol = min(sigma_d / sqrt(sum_i (w_i * sigma_d_i)^2 + 1e-12), 1.0 / (sum_i |w_i| + 1e-12))`); `R_t = sum_i [a_i * (r24_i - f24_i) - m_cost * c_i * sqrt((a_i - a_{i,prev})^2 + eps_c^2)]`, **`m_cost = 2.0`** (exact per-coin 1-way VIP 0 cost), `eps_c = 1e-4`, **`lambda_var = 0.5`**, shrinkage **`+ 0.02 * ||w - w_E6||_2^2`**. Frozen on Selection. | `s_M5 = tanh(sum_{k=1..8} w_k * f_k)` |
| **`M6a_dmtf_pre`** | Stage 1 Pre-train (3-seed, Frozen) | **`4,739`/seed** | Random (`SEEDS_P7_TORCH`) | Pre-training daily `00:00Z` `top30_pit` pooled valid bars (`L=32d`), **`epochs = 15`**, **`batch = 256`**, `AdamW(lr=1e-3, wd=2e-2)`, grad clip `1.0` | Multi-horizon **`H = {1, 3, 7}`-day** (`{24, 72, 168}h`) vol-normalized `p_bar_5m` log-return target $y_{t,h} = \ln(\text{p\_bar\_5m}[t+h]/\text{p\_bar\_5m}[t]) / (\max(\sigma_{720}, 0.10/\sqrt{8760})\sqrt{h})$, **Huber loss (`delta = 1.0`)**, equal-weighted across valid masked horizons strictly respecting Purge Gap 1 (`t+h+1h <= 2022-10-10 23:00Z`). Frozen on Selection. | `s_M6a = mean_seed[tanh(0.25*y_1d + 0.35*y_3d + 0.40*y_7d)]` |
| **`M6b_dmtf_pt`** | Stage 2 Zero-Init `M5`-Residual (3-seed, Frozen) | **`4,705`/seed** | Warm-start `M6a` encoder (per seed); **head `(W_out, b_out) = (0, 0)`** (`step 0 ≡ M5`!) | Pre-training daily `00:00Z` `top30_pit` **chronological `32`-day chunks** (`<= 2022-10-09`), **`epochs = 12`**, `AdamW(lr=5e-4, wd=2e-2)`, grad clip `1.0` | Exact **`VolNorm`-scaled `L_log`** (same differentiable inverse-vol daily target `0.12/sqrt(365)` & `G_max=1.0`, **`m_cost = 2.0`**, `eps_c = 1e-4`, **`lambda_var = 0.5`**) **+ residual shrinkage `beta_res * mean((0.50 * tanh(f_theta))^2)`** with **`beta_res = 0.05`**. Frozen on Selection. | `s_M6b = mean_seed[clip(s_M5_frozen + 0.50*tanh(f_theta(X_32d)), -1, +1)]` |
| **`M6c_dmtf_cont`** | Stage 3 Contiguous Weekly Continual + `SBS` (3-seed) | **`4,705`/seed** | Warm-start `M6b` (per seed) | Selection every **`Mon 00:00Z`**, strictly **matured daily labels `<= t - 26h`**; **`4` AdamW steps/wk** (`lr=1e-4, wd=2e-2`, grad clip `1.0`) | **Contiguous `16`-day chronological chunks (`RT-P6-03` fix!):** `2` chunks/step (1 sampled uniformly from contiguous `16d` windows ending in recent `60d` matured window; 1 sampled uniformly from all prior matured contiguous `16d` windows; **unit-assert `100%` consecutive `1d` spacing & `0` duplicate days!**). Loss: `VolNorm`-scaled `L_log` (`m_cost=2.0, lambda_var=0.5, beta_res=0.05`) **`+ 2e-3 * ||theta - theta_prev||_2^2`** L2 anchor. Slow EMA copy: **`alpha_w = 0.25`** (`theta_cand = 0.75 * theta_inc + 0.25 * theta_new`). **`SBS` gate ([`2607.28577`](https://arxiv.org/abs/2607.28577)):** promote `theta_cand -> theta_inc` **only if** trailing **`28d` matured `L_log(theta_cand) < L_log(theta_inc)`** (strictly cheaper loss on contiguous matured `28d` window); log weekly swap rate (`swaps / total_weeks`) per seed! | `s_M6c = mean_seed[clip(s_M5_frozen + 0.50*tanh(f_{theta_inc}(X_32d)), -1, +1)]` |

- **Exact `VolNorm`-aligned daily `L_log` formula clarification:** On each day `t`, across valid `top30_pit` coins with non-missing features/target, compute `w_raw_i = s_i / sigma_ann_i`, daily volatility `sigma_d_i = sigma_ann_i / sqrt(365)`, differentiable scale `s_vol = min(0.12/sqrt(365) / max(sqrt(sum_i (w_raw_i * sigma_d_i)^2), 1e-8), 1.0 / max(sum_i |w_raw_i|, 1e-8))`, and `a_i = s_vol * w_raw_i`. Turnover penalty uses strictly adjacent days `a_t - a_{t-1}` inside **contiguous chronological chunks** (`0` duplicate days, `100%` `1d` spacing).

### 4.3 Mandatory Pre-Result Unit Tests (`PASS` Required Before Accepting Any Results)

1. **`assert_unsealed()` & Zero-OI:** Max timestamp `< 1702857600000`; `0` OI columns/refs.
2. **`s_ofi_z` Zero-Short-Bias Gate (`RT-P6-02`):** Pre-training `top30_pit` daily `00:00Z` mean strictly inside **`[-0.15, +0.15]`**; log `% < 0`, `BTC % > 0`, `% |s_ofi_z| > 0.9`.
3. **Causal-Mask & Future-Perturbation Invariance:** Perturbing any raw bar strictly `> t` yields **`max |delta_out(t)| == 0.0`** across all `12` features, `S1`, `M5_lin8`, and `M6a/M6b/M6c`.
4. **`M6b` Step-0 Exact `M5` Parity:** Before gradient step `1`, **`max |s_M6b - s_M5_frozen| == 0.0`** for all 3 seeds.
5. **`M6c` Contiguous-Chunk & Maturity Assertions (`RT-P6-03`):** Every weekly training chunk (`16d`) and `SBS` validation window (`28d`) has **`100%` consecutive `86,400,000 ms` (`1d`) spacing**, **`0` duplicate days**, and **`max_label_end_ms <= t_ms - 26 * 3_600_000`**.
6. **Param Count Verification:** Assert `M6a == 4,739` and `M6b/M6c == 4,705` trainable params per seed; `M5_lin8 == 8` trainable params.
7. **In-Sample Disclosure:** Pre-training metrics are computed for all `15` variants; **`M5_lin8`, `M6a`, `M6b`, and `M6c` MUST be tagged `IN_SAMPLE_PRETRAIN` on Pre-training** (`S1_e6btc_*` tagged **`POST_HOC_ABLATION_BENCHMARK`** on **both** slices!).

### 4.4 Exact `15` Phase 7 Variant IDs

| # | Variant ID | Model | Mode (`σ_target, G_max`) | Role / Tag |
| :-: | --- | --- | :---: | --- |
| 1 | `S1_e6btc_s12` | `S1` (`0.65·E6 + 0.35·BTC`) | `1×` (`0.12, 1.0`) | **`POST_HOC_ABLATION_BENCHMARK`** |
| 2 | `S1_e6btc_lev2x_s24` | `S1` (`0.65·E6 + 0.35·BTC`) | `2×` (`0.24, 2.0`) | **`POST_HOC_ABLATION_BENCHMARK`** |
| 3 | `S1_e6btc_lev5x_s60` | `S1` (`0.65·E6 + 0.35·BTC`) | `5×` (`0.60, 5.0`) | **`POST_HOC_ABLATION_BENCHMARK`** |
| 4 | `M5_lin8_s12` | `M5_lin8` (`8` params, frozen) | `1×` (`0.12, 1.0`) | Primary linear (`<= 1×`) |
| 5 | `M5_lin8_lev2x_s24` | `M5_lin8` (`8` params, frozen) | `2×` (`0.24, 2.0`) | Linear `2×` |
| 6 | `M5_lin8_lev5x_s60` | `M5_lin8` (`8` params, frozen) | `5×` (`0.60, 5.0`) | Linear `5×` (research) |
| 7 | `M6a_dmtf_pre_s12` | `M6a` (3-seed pre-train, frozen) | `1×` (`0.12, 1.0`) | Daily MTF Stage 1 (`<= 1×`) |
| 8 | `M6a_dmtf_pre_lev2x_s24` | `M6a` (3-seed pre-train, frozen) | `2×` (`0.24, 2.0`) | Daily MTF Stage 1 `2×` |
| 9 | `M6a_dmtf_pre_lev5x_s60` | `M6a` (3-seed pre-train, frozen) | `5×` (`0.60, 5.0`) | Daily MTF Stage 1 `5×` (research) |
| 10 | `M6b_dmtf_pt_s12` | `M6b` (3-seed zero-init `M5`-res, frozen) | `1×` (`0.12, 1.0`) | Daily MTF Stage 2 (`<= 1×`) |
| 11 | `M6b_dmtf_pt_lev2x_s24` | `M6b` (3-seed zero-init `M5`-res, frozen) | `2×` (`0.24, 2.0`) | Daily MTF Stage 2 `2×` |
| 12 | `M6b_dmtf_pt_lev5x_s60` | `M6b` (3-seed zero-init `M5`-res, frozen) | `5×` (`0.60, 5.0`) | Daily MTF Stage 2 `5×` (research) |
| 13 | `M6c_dmtf_cont_s12` | `M6c` (3-seed contiguous continual + `SBS`) | `1×` (`0.12, 1.0`) | Daily MTF Stage 3 (`<= 1×`) |
| 14 | `M6c_dmtf_cont_lev2x_s24` | `M6c` (3-seed contiguous continual + `SBS`) | `2×` (`0.24, 2.0`) | Daily MTF Stage 3 `2×` |
| 15 | `M6c_dmtf_cont_lev5x_s60` | `M6c` (3-seed contiguous continual + `SBS`) | `5×` (`0.60, 5.0`) | Daily MTF Stage 3 `5×` (research) |

---

## 5. Tracks, Mandatory Step 4 Stress Suite & Promotion Gates

### 5.1 Evaluation Matrix & Diagnostics

- **Tracks (evaluated separately — never pool `$100` with `$10k`):** `acct_10k_top30` (`$10,000`), `acct_1k_top30` (`$1,000`), and **`acct_100_alt5_nosurv`** (`$100`, primary owner account size, zero survivorship).
- **Cost regimes:** `taker_1x` and `taker_2x`.
- **Fixed infra cost deductions (`assumed` VPS tiers):** **`$0 / $2 / $5 / $10 / $20 / month`** across exact slice duration (`14.17 mo` Selection / `21.26 mo` Pre-training).
- **Mandatory metrics per variant × track × cost:** `ann_log_growth`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_return_pct`, `net_sharpe` (`168h` circular block-bootstrap `95%` CI, `B=1,000`, `SEED_P7_BOOT`), `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m` (**base** AND **`ρ=1.0` tail shock**, `10,000` paths, `SEED_P7_MC_DD`, `25%` breaker active), `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `kelly_ceiling_gmax`, `max_gross_hourly`, `min_eq_mm_ratio`, cumulative **`DSR(K=444)`** & **`DSR(K=451)`** (plus `psr_k1`).
- **Paired `168h` block-bootstrap diffs (`B = 1,000`, `SEED_P7_BOOT`, `acct_10k_top30` & `acct_100_alt5_nosurv`, `taker_1x`):**
  - Every `1×` variant **`− P1_e6_base`** (and blind-OOS `M6*` **`− M5_lin8_s12`** & **`− S1_e6btc_s12`**).
  - Every `2×` variant **`− L1_e6_lev2x_s24`**.
  - Every `5×` variant **`− L3_e6_lev5x_s60`** AND **`− N4_btcspill_lev5x_s60`**.
  - **`M6c − M6b`** at all 3 leverage modes (isolates whether contiguous weekly continual + `SBS` adds value vs frozen `M6b`).
  - Individual seed dispersion (`min`, `max`, `std` of `net_sharpe` & `ann_log_growth`) for `M6a`, `M6b`, `M6c`.

### 5.2 Mandatory Step 4 Stress & Concentration Suite (Pure Diagnostics — NOT Appended to `trials.parquet`)

Executed on **top blind-OOS (`M5/M6*`, excluding `S1`) `1×`, `2×`, and `5×` Phase 7 models** (selected by Selection `acct_10k_top30` `taker_1x` `ann_log_growth`), **plus** reference anchors **`P1_e6_base`** (`1×`), **`N4_btcspill_s12`** (`1×`), and **`N4_btcspill_lev5x_s60`** (`5×`), across **both `acct_10k_top30` and `acct_100_alt5_nosurv`**:

1. **`taker_2x` & `taker_3x`** cost multipliers (`m = 2.0, 3.0`).
2. **Break-even cost multiplier `m*`:** exact linear/bracketed root where Selection `ann_log_growth(m*) == 0.0` (solve on `[0.5, 10.0]` via simulator bisection, tol `0.02`).
3. **`+1h` execution delay:** daily `00:00Z` signal executes at `p_bar_5m[t+2]` instead of `p_bar_5m[t+1]`.
4. **`-30%` 1h flash crash + `-25%` daily breaker verification:** inject deterministic `-30%` instantaneous adverse price gap across **all active coins** at the model's peak-gross-exposure hour in Selection (marking close & intra-bar adverse extreme); verify exact liquidation count, `min_eq_mm_ratio`, post-shock equity, and whether the `-25%` UTC daily-loss breaker triggers and flattens cleanly.
5. **`ρ = 1.0` `10,000`-path MC `P(DD >= 30%, 12m)`** (`SEED_P7_MC_DD`, `25%` breaker active).
6. **`6h` and `24h` execution downtime:** delay rebalance execution to `t+1+6` (`07:00Z`) and `t+1+24` (next day `01:00Z`), while open positions continue marking/liquidating hourly.
7. **Concentration ablations:**
   - **`ex-SOLUSDT`:** zero out / exclude `SOLUSDT` from trading universe.
   - **`ex-2023-01`:** exclude UTC month `2023-01` returns from Selection equity/SR/LogG recomputation.
   - **`ex-2023-03`:** exclude UTC month `2023-03` (`SVB`/USDC depeg) returns from Selection equity/SR/LogG recomputation.

### 5.3 Immutable Promotion Gates (Primary Check on `acct_10k_top30`; Separately Disclosed on `acct_100_alt5_nosurv`)

1. **Gate `P7-1X` (beats `P1_e6_base` at `<= 1×` equity, blind-OOS only — `S1` excluded from confirmatory claim!):**
   - Selection `taker_1x` `ann_log_growth > +0.1524` **AND** `net_sharpe > +1.1590`
   - `p_dd30_12m < 0.05` (base) **AND** `p_dd30_12m_tail_rho1 < 0.05` (`ρ = 1.0`)
   - `ruin == False` (`liquidations == 0`)
   - Selection `taker_2x` `ann_log_growth > 0.0`
   - Positive concentration resilience: **`ann_log_growth > 0.0` on `ex-2023-03` AND `ex-SOLUSDT`**
   - Pre-training `taker_1x` **`ann_log_growth >= +0.1349`** (verified `P1_e6_base` Pre-train anchor; flag `IN_SAMPLE_PRETRAIN` for fitted models!)
2. **Gate `P7-2X` (beats `L1_e6_lev2x_s24` at `2×` leverage; always disclose `P30` & `DD`!):**
   - Selection `taker_1x` `ann_log_growth > +0.3045` **AND** `net_sharpe > +1.2255`
   - `ruin == False` (`liquidations == 0`), Selection `taker_2x` `ann_log_growth > 0.0`
3. **Gate `P7-5X` (beats `L3_e6_lev5x_s60` at `5×` research leverage; always disclose `P30`, `DD`, and comparison vs `N4_5x` `+0.8959` / `+1.6623`!):**
   - Selection `taker_1x` `ann_log_growth > +0.6634` **AND** `net_sharpe > +1.2978`
   - `ruin == False` (`liquidations == 0`), Selection `taker_2x` `ann_log_growth > 0.0`
4. **Gate `BAR-A` (Owner `+10.0%/month` compounded target):**
   - Selection `taker_1x` `monthly_comp_return_pct >= 10.0%` **AND** `ann_log_growth >= 1.1437` (`12 * ln(1.10) = 1.143722`, `measured` arith.)
   - `ruin == False` (`liquidations == 0`), Selection `taker_2x` `ann_log_growth > 0.0`
   - Pre-training `taker_1x` `monthly_comp_return_pct >= 3.0%` (`ann_log_growth >= 0.3547`, `12 * ln(1.03) = 0.354706`, `measured` arith.; **explicitly disclose `IN_SAMPLE_PRETRAIN` for fitted models!**)

---

## 6. Multiple-Testing Ledger Append (`research/trials.parquet`)

| Stage | Variants | Tracks | Cost Regimes | New Configs (`K`) | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 6)** | — | — | — | — | — | — | **`4,239`** | **`354`** | **`361`** |
| **Phase 7 (`phase7_daily_mtf`)** | **`15`** (`5` models × `3` modes) | **`3`** | **`2`** | **`90`** | **`9`** | **`+810`** | **`5,049`** | **`444`** | **`451`** |

- **Exact `15`-column schema (unchanged):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`.
- **Exact `9` `metric_name` entries (unchanged):** `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k444`** using final pooled Selection `net_sharpe` variance across all `444` configs — fixes `RT-P6-07` mismatch; store `dsr_k451`, `psr_k1`, `monthly_comp_pct`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `seed_min_sr`, `seed_max_sr`, `sbs_swap_rate`, `K_nominal_sel=444`, `K_audit=451` in `notes`).
- **Non-counted items:** Pre-training slice rows, Step 4 stress/concentration runs, unit tests, reference anchor replays, and `S1` role disclosures are logged in Phase 7 JSON/MD only — **NOT** double-counted into `trials.parquet` (note `S1_e6btc_*` IS counted once among the `15` variants / `90` configs above for strict conservatism!).

---

## 7. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever runs Phase 7 training/backtests/stresses does **not** certify their own outputs. Independent Red Team / Statistician audits `assert_unsealed()`, `s_ofi_z` Pre-train mean in `[-0.15, +0.15]`, zero future-perturbation leak, `M6b` step-0 `M5` parity, `M6c` `100%` contiguous `1d` chunks & `0` duplicate days & `<= t - 26h` maturity, exact `trials.parquet` (`5,049` rows, `K_nominal=444`, `K_audit_grid=451`), and `DSR(K=444/451)` arithmetic.
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is written to [phase7_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase7/phase7_preregistration.sha256). Any byte modification invalidates Phase 7 results until re-audited and re-locked.
