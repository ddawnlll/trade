# Phase 4B Pre-Registration — Leveraged `E6`, Asymmetric R:R Stops, Trailing-Stop Ablation & Real Binance MMR Liquidation

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 4B backtest or simulation script executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase4b/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Phase 4B Literature Review & 7-Variant Spec: [arxiv_stop_leverage.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md)
- Phase 4 Pre-Registration & Report (`P1_e6_base` reference anchor): [phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md), [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md)
- Split & seal guard module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction cost module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony & Zero-Curve-Fitting Mandate:** Phase 4B evaluates **exactly `7` locked variants** (`L1`–`L3`, `R1`–`R4`) — **zero** threshold tuning, **zero** Selection grid search, **zero** OI features, **zero** live orders/keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`).  
**Tightening Note vs [arxiv_stop_leverage.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md):** This pre-registration locks **stricter pessimistic fills** than the base draft: (a) stop-loss / trailing-stop exits pay **`2×` base slippage + `2×` `k_vol * sigma_1h`** (plus `5.0 bps` taker fee + half-spread), (b) TP fills cap at exact `TP` (no favorable gap improvement) paying `1×` taker friction, and (c) cross-margin liquidation checks **both** worst-case intra-bar adverse extremes (`low` for longs, `high` for shorts) **and** bar close equity, charging a **`0.5%` (`50 bps`) liquidation clearance fee** (`assumed`).  
**Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url>)`**, or **`assumed`**.

---

## 1. Immutable Splits, Strict Seal Guard, Seeds & Reference Anchor

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Phase 4B | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Months / Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | :---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | Secondary target-bar check (`>= +3.0%/mo`, non-gating for `K_nominal`) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | `15,527` | `21.26 mo` / `1.772 yr` | `92.4` |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **Primary OOS evaluation & `trials.parquet` append** | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | `10,343` | `14.17 mo` / `1.181 yr` | `61.6` |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `35.44 mo` / `2.953 yr` | — |

- **Hard seal invariant (`assert_unsealed()`):** Every Phase 4B data load and script **MUST** assert `max(open_time_ms) < 1702857600000` (`2023-12-18 00:00:00 UTC`; verified unsealed ceiling `1702854000000` = `2023-12-17T23:00:00Z`, `measured` [phase2_postfix_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_postfix_report.md)). Any request `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **Effective sample size disclosure:** Selection has `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Under cross-coin correlation `ρ = 0.7` (`assumed`), `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All bootstrap CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 1,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored: `30` top-30 / `5` alt5), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (zero-2026-survivorship `alt5_pit_nosurv`), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, and zero OI features.

### 1.2 Immutable Phase 4B Seeds (`assumed` locked constants)

```text
SEED_P4B_BOOT  = 20260451
SEED_P4B_MC_DD = 20260452
```

- All block-bootstrap CIs, paired diffs (`R4 - L1`, `L* - P1`, `R* - P1`), and `10,000`-path `P(DD>=30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock) derive deterministically via `numpy.random.SeedSequence`. Wall-clock time, OS entropy, and hash randomization are prohibited.

### 1.3 `P1_e6_base` (`1×`) Reference Anchor (Read Cleanly — NOT Re-Added to `trials.parquet`)

Measured Selection (`1.181 yr`) anchors from [phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md) (`taker_1x`, `≤ 1.0×` trade-time gross, `measured`):

| Track | Capital | Universe | Net PnL ($) | Net Ret | Ann LogG (`/yr`) | Monthly Comp (`%`) | Net SR (`168h` 95% CI) | Max DD | `P(DD≥30%, 12m)` Base / `ρ=1.0` | `taker_2x` Net / Ann LogG / SR | Turn/yr | `DSR(K=216)` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | :---: | --- | ---: | ---: |
| `acct_10k_top30` | `$10,000` | `top30_pit` | `+1,971.55` | `+19.72%` | `+0.1524` | `+1.28%` | `+1.1590` (`[-0.55, +2.85]`) | `10.04%` | `0.05%` / `2.04%` | `+683.84` / `+0.0560` / `+0.47` | `39.1` | `6.36%` |
| `acct_100_alt5_nosurv` | `$100` | `alt5_pit_nosurv` | `+9.41` | `+9.41%` | `+0.0762` | `+0.64%` | `+1.00` *(rounded)* | `6.74%` | *(ref json)* | `+3.42` / *(ref json)* / `+0.40` | *(ref json)* | *(ref json)* |

- **Kelly ceiling context (`measured` arithmetic from `P1_e6_base` `SR = 1.1590`, [arxiv_stop_leverage.md Sec 2](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md)):** Full-Kelly optimistic GBM upper bound is `g_max = SR^2 / 2 = 0.6716/yr` (`+5.76%/mo`) — **`41.3%` below** the owner's `+10.0%/mo` (`g_tgt = 1.1437/yr`) target (`measured` arithmetic). Achieving `g = 1.1437/yr` with `P(DD>=30%, 12m) < 5%` requires **`SR >= 3.1242`** even under optimistic GBM (`measured` MC, `50,000` paths).

---

## 2. Exact Locked `7` Phase 4B Variants (Zero Parameter Tuning)

### 2.1 Shared Causal Primitives (`<= t` Close Information; Fills at `t+1`)

Verbatim from [arxiv_stop_leverage.md Sec 5.1](file:///c:/Users/lgtm/Documents/trade/research/phase4b/arxiv_stop_leverage.md) (all parameters `assumed` unless noted):
- **Log return:** $r_{i,t} = \ln(C_{i,t}/C_{i,t-1})$ (`NaN` on frozen / cross-epoch / missing bars).
- **Multi-horizon `E6` signal** (valid iff all `L ∈ {72, 168, 336, 720}` valid in same `contract_epoch`, `>= 80%` non-frozen bars, `sigma_720 > 0`, finite `sigma_ann`):
  $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{72,\,168,\,336,\,720\}} \tanh\!\left(z^{(L)}_{i,t}\right) \in (-1, 1)$$
- **Annualized vol floor:** $\sigma^{\text{ann}}_{i,t} = \max(\sigma_{i,t}(720)\sqrt{8760},\; 0.10)$.
- **Shrinkage covariance (`λ_cov = 0.10`, `720h` window, `min_periods = 24`):** $\Sigma_t^{(0.10)} = 8760 \cdot (0.90\,S_t + 0.10\,\text{diag}(S_t))$, symmetrized, min eigenvalue floored at `1e-12`.
- **Parameterized `VolNorm` (`G_max ∈ {2.0, 3.0, 5.0}`):**
  $$\hat{\sigma}_{\text{port}}(w_{\text{raw}}) = \sqrt{\max(w_{\text{raw}}^T \Sigma_t^{(0.10)} w_{\text{raw}},\, 0)}, \qquad s_{\text{vol}} = \min\!\left(\frac{\sigma_{\text{target}}}{\max(\hat{\sigma}_{\text{port}},\, 10^{-8})},\; \frac{G_{\max}}{\max(\sum_i |w_{\text{raw},i}|,\, 10^{-8})}\right)$$
  $w_{\text{tgt}} = s_{\text{vol}} \cdot w_{\text{raw}}$ if $\sum_i |w_{\text{raw},i}| > 10^{-12}$, else $\mathbf{0}$.
- **Scale-invariant no-trade buffer (`κ_b = 4.0`):**
  $$\delta_{i,t}(\sigma_{\text{target}}) = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \text{clip}\!\left(4.0 \cdot c_{\text{RT},i,t}^{1/3} \cdot \sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
  Execute coin `i` iff `|w_tgt_i - w_cur_i| > δ_{i,t}` OR `w_tgt_i == 0` OR (`w_tgt_i * w_cur_i < 0` AND `|w_tgt_i| > δ_{i,t}`).
- **Causal `ATR_24` (stateless SMA-24 of True Range, same `contract_epoch`, non-frozen, require `|V_{i,t}| >= 18` and `ATR_{24,i,t} > 0`):**
  $$\text{TR}_{i,u} = \max(H_{i,u} - L_{i,u},\; |H_{i,u} - C_{i,u-1}|,\; |L_{i,u} - C_{i,u-1}|), \qquad \text{ATR}_{24,i,t} = \frac{1}{|V_{i,t}|}\sum_{u \in V_{i,t}} \text{TR}_{i,u}$$
- **Order quantization:** `Decimal` `ROUND_FLOOR` to exchange `step_size`; reject orders violating `min_notional` / `min_qty`. Enforce post-rounding trade-time gross $\le G_{\max} + 10^{-12}$.
- **Entry fills:** Signal at `00:00Z` bar `t` close executes at `p_bar_5m[t+1]`. Base entry cost: `5.0 bps` taker fee (`sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule)) + `half_spread_bps` + `1×` `base_slip_bps` + `1×` `K_VOL_SLIP * sigma_1h` (`K_VOL_SLIP = 0.05`, `assumed`, [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py#L79)), all scaled by cost multiplier `m ∈ {1.0, 2.0}` (`taker_1x`, `taker_2x`).

### 2.2 Complete `7`-Variant Table (`L1`–`L3`, `R1`–`R4`)

| # | Variant ID | Family | Rebal | `σ_target` / Risk | `G_max` | Exact Entry / Exit / Stop Formula (`assumed` constants) |
| :-: | --- | --- | :---: | :---: | :---: | --- |
| 1 | **`L1_e6_lev2x_s24`** | Levered `E6` | Daily `00:00Z` | `σ_target = 0.24` | `2.0×` | `w_tgt = VolNorm(s/σ_ann, Σ_t^{(0.10)}, 0.24, G_max=2.0)` + buffer `δ(0.24)`. No SL/TP. |
| 2 | **`L2_e6_lev3x_s36`** | Levered `E6` | Daily `00:00Z` | `σ_target = 0.36` | `3.0×` | `w_tgt = VolNorm(s/σ_ann, Σ_t^{(0.10)}, 0.36, G_max=3.0)` + buffer `δ(0.36)`. No SL/TP. |
| 3 | **`L3_e6_lev5x_s60`** | Levered `E6` | Daily `00:00Z` | `σ_target = 0.60` | `5.0×` | `w_tgt = VolNorm(s/σ_ann, Σ_t^{(0.10)}, 0.60, G_max=5.0)` + buffer `δ(0.60)`. No SL/TP. |
| 4 | **`R1_tsmom_2R_1R`** | Discrete R:R | Daily `00:00Z` | `1.5%` eq / `1R` | `3.0×` | Flat-only entry if `\|s_{i,t}\| >= 0.50`, `d = sign(s)`, `1R = 2.0 * ATR_24`. `q_raw = 0.015 * Equity_t / 1R` (scale **new** entries only by `α_cap` if `G_open + G_new > 3.0`). **Fixed `SL = P_entry - d * 2.0 * ATR_24` (`1R`), `TP = P_entry + d * 4.0 * ATR_24` (`2R`).** No signal-flip/time exit. |
| 5 | **`R2_tsmom_3R_1R`** | Discrete R:R | Daily `00:00Z` | `1.5%` eq / `1R` | `3.0×` | Identical entry/sizing to `R1`. **Fixed `SL = P_entry - d * 2.0 * ATR_24` (`1R`), `TP = P_entry + d * 6.0 * ATR_24` (`3R`).** No signal-flip/time exit. |
| 6 | **`R3_tsmom_trail_1R`** | Discrete R:R | Daily `00:00Z` | `1.5%` eq / `1R` | `3.0×` | Identical entry/sizing to `R1`. **Initial `SL_0 = P_entry - d * 2.0 * ATR_24` (`1R`), `TP = ∞` (uncapped).** For `u >= t_entry + 2`: Long `stop_u = max(stop_{u-1}, HH_{u-1} - 2.5 * ATR_24_{u-1})`; Short `stop_u = min(stop_{u-1}, LL_{u-1} + 2.5 * ATR_24_{u-1})`. |
| 7 | **`R4_e6_lev2x_trail`** | Ablation vs `L1` | Daily `00:00Z` | `σ_target = 0.24` | `2.0×` | Identical base engine to **`L1_e6_lev2x_s24`**, plus hard causal Chandelier trail on open positions: **init** on new entry or sign flip at `stop_0 = P_entry - d * 2.5 * ATR_24`, `HH/LL = P_entry` (do **not** reset on same-side rebalance nudges); **hourly ratchet** (`u >= t_entry + 2`) with `2.5 * ATR_24_{u-1}`. Breach flattens `100%` of coin `i` and locks re-entry until next `00:00Z`. |

- **Scientific ablation hypothesis:** Paired `168h` block-bootstrap diff **`R4_e6_lev2x_trail − L1_e6_lev2x_s24`** cleanly isolates whether a hard `2.5 * ATR_24` trailing stop improves or degrades net log growth, Sharpe, and drawdown on `E6` at `2×` leverage after stressed stop friction.

---

## 3. Pessimistic Intra-Bar Stop/TP Fill, Cross-Margin Liquidation & Daily Breaker

### 3.1 Intra-Bar Stop-Loss, Trailing-Stop & Take-Profit Mechanics (`u >= t_entry + 2`)

Every stop/TP threshold tested on hourly bar `u` is strictly **causal** (computed using data `<= u - 1` before bar `u` opens):

1. **Same-bar tie-break (`SL` first):** If **both** `SL` (`stop_u`) and `TP` (`tp_u`) lie inside `[low_u, high_u]` on the same `1h` bar `u`, assume **`SL` hit FIRST** (`tp_u` is ignored).
2. **Gap-through worse fill price:**
   - **Long SL / Trail:** breach if `open_u <= stop_u` or `low_u <= stop_u`; fill price = **`min(open_u, stop_u)`**.
   - **Short SL / Trail:** breach if `open_u >= stop_u` or `high_u >= stop_u`; fill price = **`max(open_u, stop_u)`**.
   - **Long TP (conservative cap):** hit (only if SL not hit) if `high_u >= tp_u` (or `open_u >= tp_u`); fill price = **`tp_u` exact** (zero favorable gap improvement).
   - **Short TP (conservative cap):** hit (only if SL not hit) if `low_u <= tp_u` (or `open_u <= tp_u`); fill price = **`tp_u` exact**.
3. **Asymmetric Exit Cost Friction (`m = 1.0` for `taker_1x`, `m = 2.0` for `taker_2x`):**
   - **TP fills (conservative taker):** `c_TP = m * (0.0005 + half_spread + 1.0 * base_slip + 1.0 * K_VOL_SLIP * sigma_1h)` (`0.0005` `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule); `K_VOL_SLIP = 0.05` `assumed`).
   - **SL & Trailing-Stop fills (stressed stop slippage):** **`c_SL = m * (0.0005 + half_spread + 2.0 * base_slip + 2.0 * K_VOL_SLIP * sigma_1h)`** (`2×` base slip + `2×` `k_vol * sigma_1h`, `assumed` conservative cascade penalty motivated by [`2608.03616`](https://arxiv.org/abs/2608.03616)).
4. **Same-day re-entry lockout:** Any coin stopped/trailing-stopped/TP'd on bar `u` flattens to `w_i = 0` immediately and **cannot re-enter until the next `00:00 UTC` rebalance**.
5. **Forced structural exits (all `7` variants):** Delistings, `*SETTLED` epoch exits, halts (`>= 24h`), and monthly universe exits trigger immediate taker closes every hour.

### 3.2 Real Binance Cross-Margin Tier 1 Liquidation (`ruin = True`)

| Contract Group | Binance Tier 1 `MMR` | Source | Phase 4B Conservative `MMR` (`assumed`, `Maint. Amt = 0`) |
| --- | :---: | --- | :---: |
| **`BTCUSDT`, `ETHUSDT`** | `0.40% – 0.50%` | `sourced` ([FAQ `360033162192`](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192), [Leverage & Margin Table](https://www.binance.com/en/futures/trading-rules/leverage-margin)) | **`0.005` (`0.50%`)** |
| **All Alts (top-30 / alt5)** | `0.50% – 1.00%+` | `sourced` ([FAQ `360033162192`](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192), [Leverage & Margin Table](https://www.binance.com/en/futures/trading-rules/leverage-margin)) | **`0.010` (`1.00%`)** |

- **Liquidation clearance fee:** **`0.50%` (`50 bps`, `0.005`)** of liquidated notional (`assumed` conservative bound, charged on top of taker exit friction).
- **Exact dual check on every hourly bar `u`:**
  1. **Intra-bar worst-case adverse mark move:** Longs marked at `low_u`, shorts marked at `high_u`. Compute `Equity_adv_u` and `MM_adv_u = sum_i |Q_{i,u}| * P_adv_{i,u} * MMR_i`.
  2. **Close-bar mark-to-market:** All positions marked at `C_u`. Compute `Equity_cls_u` and `MM_cls_u = sum_i |Q_{i,u}| * C_{i,u} * MMR_i`.
  - If **`Equity_adv_u <= MM_adv_u` OR `Equity_cls_u <= MM_cls_u`**: **force immediate cross-margin liquidation!** Increment `liquidations += 1`, set **`ruin = True`**, close all open positions paying taker friction + **`0.50%` liquidation clearance fee**, floor remaining equity at `max(0.0, equity)`, and halt trading for the remainder of the slice.
- **External `25.0%` UTC daily-loss breaker:** Runs **outside** all `7` variants on every UTC day (`assumed` threshold `-25.0%` from UTC `00:00` equity anchor). When tripped, flatten all open positions at stressed taker exit cost, lock trading until next `00:00Z`, and explicitly increment `breaker_trips += 1`.

---

## 4. Two Explicit Evaluation Bars (Selection, `acct_10k_top30` & `acct_100_alt5_nosurv`, `taker_1x`)

Evaluated independently on **`acct_10k_top30`** (`$10,000`, `top30_pit`) and **`acct_100_alt5_nosurv`** (`$100`, `alt5_pit_nosurv`, zero survivorship):

### 4.1 Bar A — Owner Target Bar (`+10.0%/month` Compounded)

A variant **PASSES** the Owner Target Bar on a track iff **ALL `4`** conditions hold:
1. Selection `taker_1x` **`monthly_comp_return_pct >= 10.0%`** (equivalent to **`ann_log_growth >= 1.143722/yr`**, `measured` arithmetic: `12 * ln(1.10)`).
2. **`ruin == False`** (`liquidations == 0`).
3. Selection **`taker_2x` `ann_log_growth > 0.0`**.
4. **Pre-training** `taker_1x` **`monthly_comp_return_pct >= +3.0%`** (`ann_log_growth >= 0.354706/yr`, `measured` arithmetic: `12 * ln(1.03)`).

### 4.2 Bar B — Risk-Safe Promotion Bar (to Replace `P1_e6_base`)

A variant **PASSES** the Risk-Safe Promotion Bar on a track iff **ALL `5`** conditions hold:
1. Selection `taker_1x` **`net_log_growth_ann > P1_e6_base.net_log_growth_ann`** (strictly greater, same track).
2. Selection `taker_1x` **`net_sharpe > P1_e6_base.net_sharpe`** (strictly greater, same track).
3. **`p_dd30_12m < 5.0%`** on **BOTH** base `168h` circular block-bootstrap MC **AND** `ρ = 1.0` tail-shock MC (`10,000` paths, `8,760h`, `25%` daily breaker, `SEED_P4B_MC_DD = 20260452`).
4. **`ruin == False`** (`liquidations == 0`).
5. Selection **`taker_2x` `net_log_growth_ann > 0.0`**.

- **Honesty rule:** *"No variant meets Bar A or Bar B; retain `P1_e6_base` (with `LOW_DSR_UNVALIDATED` disclosure) or `P0_no_trade`"* is a **valid, successful scientific outcome**. Never loosen `p_dd30_12m < 5%`, weaken stop slippage, or hide failed/liquidated trials. If `dsr_k258 < 0.50`, retain label **`LOW_DSR_UNVALIDATED`**.

---

## 5. Multiple-Testing Ledger Append (`research/trials.parquet`)

Verified directly from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (`measured`):
- **Entering Phase 4B:** **`2,997` data rows** (`2,998` lines incl. header), sanitized Selection **`K_nominal = 216`** (`63 + 36 + 18 + 45 + 54`).
- **Appended in Phase 4B (`phase = phase4b_stop_lev`, `slice = selection`):**
  - `7` variants (`L1`, `L2`, `L3`, `R1`, `R2`, `R3`, `R4`)
  - `× 3` tracks (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5_nosurv`)
  - `× 2` cost regimes (`taker_1x`, `taker_2x`)
  - `= 42` Selection configs × `9` standard `trials.parquet` metrics = **`+378` data rows**.
- **Exiting Phase 4B:** **`2,997 + 378 = 3,375` total data rows**, sanitized Selection **`K_nominal = 216 + 42 = 258`** (`measured` arithmetic).
- **Non-counted runs:**
  - `P1_e6_base` (`1×` anchor): read cleanly from Phase 4 artifacts — **NOT** re-added to `trials.parquet`.
  - Pre-training runs (`2021-01-01 → 2022-10-09 22:00Z`): reported in Phase 4B JSON & Markdown report — **NOT** added to Selection `K_nominal`.
  - Supplementary stress diagnostics (`taker_3x`, `+1h` delayed entry fills, `maker` TP sensitivity): reported in JSON/MD only — **NOT** added to `trials.parquet`.
- **9-metric `trials.parquet` schema (unchanged):** `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (storing `dsr_k258` in `dsr_running`, plus `dsr_k265` audit sensitivity including Phase 4's `7` Pre-training grid points, `psr_k1`, `liquidations`, `ruin`, `breaker_trips`, `monthly_comp_return_pct` in `notes`).

---

## 6. Mandatory Diagnostic Metrics (JSON + Markdown Report)

Every variant × track (`acct_10k_top30`, `acct_1k_top30`, `acct_100_alt5_nosurv`) × cost regime (`taker_1x`, `taker_2x`) MUST output ALL `20` diagnostics below:

1. `monthly_comp_return_pct` = `(exp(ann_log_growth / 12) - 1) * 100`
2. `ann_log_growth` (continuous annualized log growth `/yr`)
3. `net_pnl_usdt`
4. `net_return_pct`
5. `net_sharpe` with **`168h` circular block-bootstrap `95%` CI** (`B = 1,000`, `SEED_P4B_BOOT = 20260451`)
6. `max_drawdown_pct`
7. `p_dd30_12m` (**base** `168h` block-bootstrap MC **AND** **`ρ = 1.0` tail-shock** MC, `10,000` paths, `SEED_P4B_MC_DD = 20260452`, `25%` breaker active)
8. `liquidations` (count)
9. `ruin` (`bool`: `True` iff liquidated)
10. `breaker_trips` (count of UTC `25%` daily-loss breaker triggers)
11. `win_rate_pct` (closed-trade win rate `%`; for daily-rebalance `L1`–`L3`, round-trip coin-position episode win rate)
12. `realized_R_multiple` = `avg_win / avg_loss` (ratio of mean winning trade PnL to mean losing trade `|PnL|`; `NaN` if zero wins/losses)
13. `sl_hit_pct` (`%` of closed trades exiting via initial SL)
14. `tp_hit_pct` (`%` of closed trades exiting via hard TP)
15. `trail_hit_pct` (`%` of closed trades exiting via trailing stop)
16. `trades_per_month` (closed round-trip trades per month over slice duration)
17. `turnover_rt_per_yr` (annualized round-trip portfolio turnover)
18. `kelly_ceiling_gmax` = `max(net_sharpe, 0)^2 / 2` (optimistic GBM continuous-time upper bound `/yr`, alongside implied monthly `(exp(g_max/12)-1)*100`)
19. `dsr_k258` (hourly-matched Bailey & López de Prado 2014 Deflated Sharpe Ratio at `K_nominal = 258`, alongside `psr_k1` and `dsr_k265` audit sensitivity)
20. **Fixed-cost net PnL & `%` scenarios:** **`$0 / $2 / $5 / $10 / $20 / month`** (`assumed` VPS tiers; deducted across exact slice duration `14.17 mo` Selection / `21.26 mo` Pre-training)

Additional mandatory paired/audit diagnostics:
- Paired `168h` block-bootstrap diffs (`B = 1,000`, `SEED_P4B_BOOT`): **`R4_e6_lev2x_trail − L1_e6_lev2x_s24`**, plus `L1..L3 − P1_e6_base` and `R1..R3 − P1_e6_base` (`ΔLogG`, `ΔNSR`, `95%` CI, `P(Δ > 0)`).
- Unit-test assertions before accepting results: (i) `assert_unsealed()`, (ii) same-bar `SL+TP` tie-break picks `SL`, (iii) gap-through long/short SL fills at `min(open, SL)` / `max(open, SL)` with `2×` stop slip + `2×` `k_vol * sigma_1h`, (iv) cross-margin liquidation triggers on intra-bar adverse extreme with `0.50%` clearance fee and sets `ruin = True`, (v) external `25%` daily-loss breaker fires and flattens deterministically.

---

## 7. Independent Verification & Immutability

1. **Author ≠ Verifier:** Whoever runs the Phase 4B engine does **not** certify their own results. The Statistician independently reruns the script, audits `assert_unsealed()`, spot-checks SL/TP/trail/liquidation mechanics on synthetic edge cases and raw unsealed data, verifies `trials.parquet` (`3,375` data rows, `K_nominal = 258`), and checks `dsr_k258` and `kelly_ceiling_gmax` arithmetic.
2. **SHA-256 Lock:** The canonical digest of this file is recorded in [phase4b_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.sha256). Any byte modification invalidates Phase 4B outputs until re-audited.

```powershell
Get-FileHash -Algorithm SHA256 "c:\Users\lgtm\Documents\trade\research\phase4b\phase4b_preregistration.md"
```
