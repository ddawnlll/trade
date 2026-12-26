# Phase 6 Pre-Registration — New Causal Edges (`N1`–`N4`) & PyTorch Causal Transformer Pre-/Post-Training (`T1`–`T4`)

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 6 backtest, feature-training, or Transformer script executes  
**Lock Date (UTC):** `2026-12-25` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase6/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Phase 6 Literature Review & Exact Formulas (`N1`–`N4`, `T1`–`T4`): [arxiv_new_edges_and_posttrain.md](file:///c:/Users/lgtm/Documents/trade/research/phase6/arxiv_new_edges_and_posttrain.md)
- Phase 4B Pre-Registration & Results (`P1_e6_base` / `L3_e6_lev5x_s60` anchors, shared simulator): [phase4b_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md), [phase4b_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_results.json)
- Phase 3 Stage 1 Report (`M1`/`M3` tabular ML anchors): [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md)
- Split & seal guard module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Causal feature module (14 Monograph base features): [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py)
- Transaction cost module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 6 evaluates **exactly `16` locked variants** — **`8` in Stage 6A** (`N1`–`N4` × `{1×, 5×}`) and **`8` in Stage 6B** (`T1`–`T4` × `{1×, 5×}`) — with **zero** TBDs, **zero** hyperparameter ranges, **zero** Selection tuning, **zero** seed cherry-picking, **zero** Open Interest (`OI`) features globally, **zero** live orders/exchange keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`).  
**Epistemic Rule:** Every numeric value is explicitly tagged **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No variant beats `P1_e6_base` / `L3_e6_lev5x_s60` or clears Bar A; no tradable edge improvement found"* is a valid, successful scientific outcome.

---

## 1. Immutable Splits, Strict Seal Guard, Seeds & Reference Anchors

### 1.1 Canonical Split Boundaries & Hard Seal (`< 2023-12-18 00:00:00 UTC`)

| Slice | Role in Phase 6 | Start `open_time` (UTC, incl.) | Last Valid `h=24` `open_time` (UTC, incl.) | Raw Hours (`measured`) | Valid `h=24` Bars (`measured`) | Months / Years (`measured`) | Independent `168h` Blocks (`measured`) |
| --- | --- | --- | --- | ---: | ---: | :---: | ---: |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00` | — | `744` | — | — | — |
| **Pre-training** | Training (`T1`, `T2`, `T4` + z-score scaler fit) & Bar A check (`>= +3.0%/mo`, IS caveat for `T1/T2/T4`) | `2021-01-01 00:00` | `2022-10-09 22:00` | `15,552` | `15,527` | `21.26 mo` / `1.772 yr` | `92.4` |
| **Purge Gap 1** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00` | — | `24` | `0` | — | — |
| **Selection** | **Primary OOS evaluation & `trials.parquet` append** (`T3` updates online with matured labels `<= t - 26h`) | `2022-10-12 00:00` | `2023-12-16 22:00` | `10,368` | `10,343` | `14.17 mo` / `1.181 yr` | `61.6` |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00` | — | `24` | `0` | — | — |
| **Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00` | — | `25,872` | — | `35.44 mo` / `2.953 yr` | — |

- **Hard seal invariant (`assert_unsealed()`):** Every Phase 6 loader, feature builder, trainer, and backtester **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` where **`SEALED_CUTOFF_MS = 1702857600000`** (`2023-12-18 00:00:00 UTC`; verified unsealed ceiling `1702854000000` = `2023-12-17T23:00:00Z`, `measured` [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md)). Any request `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **Zero Open Interest (`OI`) invariant:** Zero OI columns may be loaded, derived, or fed into any Stage 6A edge or Stage 6B feature/model.
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Pre-training contains `15,527` nominal hourly bars (**`92.4` independent `168h` blocks**, `measured`; **`~914` effective `24h` cross-sectional blocks** under `ρ = 0.7` `assumed`, `measured` arithmetic). Under cross-coin correlation `ρ = 0.7` (`assumed`), `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All bootstrap CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 1,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (zero-2026-survivorship `alt5_pit_nosurv`), and `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix.

### 1.2 Immutable Phase 6 Seeds & CPU Determinism (`assumed` locked constants)

```text
SEED_P6_TORCH = 20260601
SEED_P6_BOOT  = 20260602
SEED_P6_MC_DD = 20260603
```

- PyTorch runtime settings (locked): `torch.set_num_threads(6)`, `torch.manual_seed(20260601)`, `random.seed(20260601)`, `np.random.default_rng(20260601)` (data shuffling / replay sampling), `torch.use_deterministic_algorithms(True)` (CPU only; verified installed: `torch 2.16.0+cpu`, `measured`).
- Bootstrap & Monte Carlo: `numpy.random.SeedSequence(SEED_P6_BOOT)` for all `168h` circular block-bootstrap CIs and paired tests (`B = 1,000`); `numpy.random.SeedSequence(SEED_P6_MC_DD)` for all `10,000`-path `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock). Wall-clock entropy and hash randomization are prohibited.

### 1.3 Verified Entering Baseline Anchors (Read Cleanly — NOT Re-Added to `trials.parquet`)

All values verified directly against [phase4b_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_results.json) and [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md) (`Selection`, `2022-10-12 → 2023-12-16`, `1.181 yr`, `measured`):

| Anchor ID | Leverage / Cap | Track | Cost | Net PnL ($) | Ann LogG (`/yr`) | Monthly Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base / `ρ=1.0` | Turn/yr | `DSR` |
| --- | :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **`P1_e6_base`** | `1×` (`σ=0.12, G=1.0`) | `acct_10k_top30` | `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.28%` | `+1.1590` | `10.04%` | `0.0005` / `0.0204` | `39.13` | `0.0636` (`K=216`) |
| `P1_e6_base` | `1×` (`σ=0.12, G=1.0`) | `acct_10k_top30` | `taker_2x` | `+$683.84` | `+0.0560` | `+0.47%` | `+0.4686` | `14.01%` | `0.0081` / `0.0000` | `39.14` | `0.0116` (`K=216`) |
| **`P1_e6_base`** | `1×` (`σ=0.12, G=1.0`) | `acct_1k_top30` | `taker_1x` | `+$204.41` | `+0.1575` | `+1.32%` | `+1.4301` | `8.37%` | `0.0000` / `0.0000` | `36.04` | `0.1087` (`K=216`) |
| `P1_e6_base` | `1×` (`σ=0.12, G=1.0`) | `acct_1k_top30` | `taker_2x` | `+$81.81` | `+0.0666` | `+0.56%` | `+0.6429` | `10.35%` | `0.0008` / `0.0000` | `35.89` | `0.0185` (`K=216`) |
| **`P1_e6_base`** | `1×` (`σ=0.12, G=1.0`) | `acct_100_alt5_nosurv` | `taker_1x` | `+$9.41` | `+0.0762` | `+0.64%` | `+0.9989` | `6.74%` | `0.0000` / `0.0000` | `15.65` | `0.0453` (`K=216`) |
| `P1_e6_base` | `1×` (`σ=0.12, G=1.0`) | `acct_100_alt5_nosurv` | `taker_2x` | `+$3.42` | `+0.0285` | `+0.24%` | `+0.4020` | `9.33%` | `0.0000` / `0.0000` | `15.51` | `0.0097` (`K=216`) |
| **`L3_e6_lev5x_s60`** | `5×` (`σ=0.60, G=5.0`) | `acct_10k_top30` | `taker_1x` | `+$11,887.13` | `+0.6634` | `+5.68%` | `+1.2978` | `41.76%` | `0.9049` / `0.9915` | `176.40` | `0.0226` (`K=258`) |
| `L3_e6_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | `acct_10k_top30` | `taker_2x` | `+$3,109.66` | `+0.2293` | `+1.93%` | `+0.6757` | `54.58%` | `0.9711` / `0.9982` | `176.58` | `0.0037` (`K=258`) |
| **`L3_e6_lev5x_s60`** | `5×` (`σ=0.60, G=5.0`) | `acct_1k_top30` | `taker_1x` | `+$1,232.27` | `+0.6801` | `+5.83%` | `+1.3277` | `40.72%` | `0.8991` / `0.9894` | `175.39` | `0.0244` (`K=258`) |
| `L3_e6_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | `acct_1k_top30` | `taker_2x` | `+$338.92` | `+0.2472` | `+2.08%` | `+0.7013` | `53.30%` | `0.9674` / `0.9976` | `175.06` | `0.0041` (`K=258`) |
| **`L3_e6_lev5x_s60`** | `5×` (`σ=0.60, G=5.0`) | `acct_100_alt5_nosurv` | `taker_1x` | `+$26.44` | `+0.1987` | `+1.67%` | `+0.6294` | `60.76%` | `0.9025` / `0.9667` | `96.69` | `0.0032` (`K=258`) |
| `L3_e6_lev5x_s60` | `5×` (`σ=0.60, G=5.0`) | `acct_100_alt5_nosurv` | `taker_2x` | `-$10.38` | `-0.0928` | `-0.77%` | `+0.1461` | `63.51%` | `0.9550` / `0.9842` | `96.28` | `0.0006` (`K=258`) |

- **Phase 3 Tabular ML Reference Anchors** (`Selection`, `acct_10k_top30`, `taker_1x`, `measured` [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md)):
  - `M1_ridge_14`: Net PnL `-$1,631.43`, Ann LogG `-0.1508`, Net SR `-1.0373`, Max DD `17.94%`, `P30 = 0.1666`, `taker_2x` LogG `-0.1842`.
  - `M2_ridge_18`: Net PnL `-$1,198.60`, Ann LogG `-0.1081`, Net SR `-0.7213`, Max DD `14.96%`, `P30 = 0.0857`, `taker_2x` LogG `-0.1922`.
  - `M3_lgbm_14`: Net PnL `-$2,027.16`, Ann LogG `-0.1919`, Net SR `-1.3630`, Max DD `26.35%`, `P30 = 0.2339`, `taker_2x` LogG `-0.3194`.
  - `M4_lgbm_18`: Net PnL `-$731.07`, Ann LogG `-0.0643`, Net SR `-0.4006`, Max DD `17.16%`, `P30 = 0.0365`, `taker_2x` LogG `-0.2141`.
- **Entering `trials.parquet` state (`measured`):** **`3,375` data rows**, **`K_nominal = 258`**, **`K_audit_grid = 265`** (includes Phase 4's `7` Pre-training grid points).
- **Mandatory `L3` vs `P1` disclosure:** Report paired `168h` block bootstrap (`B = 1,000`, `SEED_P6_BOOT`) of `L3_e6_lev5x_s60 − P1_e6_base` alongside Phase 6 paired comparisons.

---

## 2. Shared Portfolio Simulator (Exact Phase 4B Engine, Zero Tuning)

All `16` Phase 6 variants execute through the **exact locked Phase 4B portfolio simulator** ([phase4b_preregistration.md Sec 2–3](file:///c:/Users/lgtm/Documents/trade/research/phase4b/phase4b_preregistration.md)) with zero SL/TP/trailing stops:

- **Rebalance cadence:** Daily `00:00Z` signal observation at bar `t` close (`<= t`), executed at **`p_bar_5m[t+1]`** (`ohlc4` fallback only if `p_bar_5m` unavailable, rate logged).
- **Annualized vol floor & covariance:** $\sigma^{\text{ann}}_{i,t} = \max(\sigma_{i,t}(720)\sqrt{8760},\; 0.10)$ (`SIGMA_ANN_FLOOR = 0.10`, `assumed`); shrinkage covariance $\Sigma^{(0.10)}_t = 8760\,(0.90\,S_t + 0.10\,\operatorname{diag}(S_t))$ (`720h` window, `min_periods = 24`, symmetrized, min eig floored at `1e-12`, `lambda_cov = 0.10`, `assumed`).
- **Two locked leverage modes (every edge & model run at BOTH):**
  - **`1×` mode (`_s12`, primary `<= 1.0×` equity):** `sigma_target = 0.12`, `G_max = 1.0` (zero leverage).
  - **`5×` mode (`_lev5x_s60`, research comparison vs `L3_e6_lev5x_s60`):** `sigma_target = 0.60`, `G_max = 5.0` (does NOT replace the `<= 1.0×` primary mandate; `P30` and `DD` always disclosed).
- **Scale-invariant [`1204.6488`](https://arxiv.org/abs/1204.6488) no-trade buffer (`kappa_b = 4.0`, `assumed`):**
  $$\delta_{i,t} = \frac{\max(G_t, 0.05)}{N_{\text{act}}}\cdot\operatorname{clip}\!\left(4.0\,c_{\text{RT},i,t}^{1/3}\,\sigma_{\text{target}}^{2/3},\; 0.10,\; 0.40\right)$$
- **Order quantization:** `Decimal` `ROUND_FLOOR` to exchange `step_size`; reject violating `min_notional` / `min_qty`; enforce post-rounding trade-time gross $\le G_{\max} + 10^{-12}$.
- **Transaction costs:** `5.0 bps/side` VIP 0 taker fee (`sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule)) + `half_spread_bps` + `base_slip_bps` + `K_VOL_SLIP * sigma_1h` (`K_VOL_SLIP = 0.05`, `assumed`), scaled by `m = 1.0` (`taker_1x`) and `m = 2.0` (`taker_2x`).
- **Cross-margin Tier 1 liquidation (`ruin = True`):** `MMR = 0.005` (`0.50%`) for `BTCUSDT` & `ETHUSDT`; `MMR = 0.010` (`1.00%`) for all alts (`sourced`: [Binance Leverage & Margin FAQ](https://www.binance.com/en/support/faq/leverage-and-margin-of-usds-m-futures-360033162192), conservative zero maintenance amount, `assumed`); **`0.50%` (`50 bps`) liquidation clearance fee** (`assumed`). Dual hourly check: intra-bar adverse extreme (`low` longs, `high` shorts) AND close equity.
- **External daily-loss breaker:** `-25.0%` from UTC `00:00` equity anchor (`assumed`), flattening all open positions at taker exit cost and locking trading until next `00:00Z`. Hourly forced closes on halts (`>= 24h`), delistings, epoch exits, and monthly universe exits.

---

## 3. Stage 6A — Four New Orthogonal Edges × 2 Leverage Modes (`8` Variants)

All formulas are locked verbatim from [arxiv_new_edges_and_posttrain.md Sec 2](file:///c:/Users/lgtm/Documents/trade/research/phase6/arxiv_new_edges_and_posttrain.md) (strictly causal `<= t`, zero OI, active non-frozen mask $\mathcal{A}_{i,t}$, same-epoch window validity $|\mathcal{V}^{(L)}_{i,t}| \ge 0.80\,L$ and `epoch_active_run >= 720`, missing → `NaN` / ineligible — never impute `0`).

### 3.1 Exact Locked Edge Formulas (`assumed` prior constants unless sourced)

1. **`N1_ofi_trend`** ([`2602.00776`](https://arxiv.org/abs/2602.00776), [`2607.27070`](https://arxiv.org/abs/2607.27070)):
   - Flow mask $\mathcal{F}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{QV}) \land (\text{QV} > 0) \land \text{isfinite}(\text{TBQV}) \land (\text{TBQV} \ge 0)$.
   - Hourly imbalance: $\text{ofi}_{i,u} = \operatorname{clip}(2\,\text{TBQV}_{i,u}/\text{QV}_{i,u} - 1, -1.0, +1.0)$.
   - QV-weighted multi-day OFI for $L \in \{72, 168, 336, 720\}\text{h}$: $\overline{\text{OFI}}^{(L)}_{i,t} = \operatorname{clip}(2\sum \text{TBQV}/\sum \text{QV} - 1, -1.0, +1.0)$ (valid iff $|\mathcal{V}^{(L)}| \ge 0.80\,L$ and $\sum\text{QV} > 0$).
   - Dispersion (no mean subtraction): $\sigma^{\text{ofi}}_{i,t}(720) = \text{std}_{\text{ddof}=1}(\text{ofi}_{i,u} \in \mathcal{V}^{(720)})$ (`min_periods = 168`), $s^{\text{eff}}_{L,i,t} = \max(\sigma^{\text{ofi}}_{i,t}(720)\sqrt{4.0/L},\; 0.005)$.
   - Signal: $s^{N1}_{i,t} = \frac{1}{4}\sum_{L \in \{72,168,336,720\}} \tanh(\overline{\text{OFI}}^{(L)}_{i,t} / s^{\text{eff}}_{L,i,t})$.

2. **`N2_basis_momentum`** ([`2212.06888`](https://arxiv.org/abs/2212.06888), [`2310.11771`](https://arxiv.org/abs/2310.11771), [`2601.06084`](https://arxiv.org/abs/2601.06084)):
   - Premium mask $\mathcal{P}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{premium\_close}) \land (\text{funding\_interval\_h} > 2.0 \lor \text{isnan}(\text{funding\_interval\_h}))$, clipped `[-0.05, +0.05]`.
   - Mark-basis mask $\mathcal{B}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{mark\_close}) \land (\text{mark\_close} > 0) \land (\text{close} > 0)$; $b_{i,u} = \operatorname{clip}(\ln(\text{close}/\text{mark\_close}), -0.05, +0.05)$.
   - Same-epoch rolling means (`>= 0.80 * W` valid) and `720h` stds (`ddof=1`, floors `1e-4` on both $\sigma^p_{720}$ and $\sigma^b_{720}$):
     - $z^{\text{pm},(72,336)} = (\bar{p}^{(72)} - \bar{p}^{(336)}) / \max(\sigma^p_{720}, 10^{-4})$
     - $z^{\text{pm},(168,720)} = (\bar{p}^{(168)} - \bar{p}^{(720)}) / \max(\sigma^p_{720}, 10^{-4})$
     - $z^{\text{bm}} = (\bar{b}^{(24)} - \bar{b}^{(168)}) / \max(\sigma^b_{720}, 10^{-4})$
   - Signal: $s^{N2}_{i,t} = 0.40\,\tanh(z^{\text{pm},(72,336)}) + 0.40\,\tanh(z^{\text{pm},(168,720)}) + 0.20\,\tanh(z^{\text{bm}})$.

3. **`N3_uncrowded_trend`** ([`2601.06084`](https://arxiv.org/abs/2601.06084), [`2212.06888`](https://arxiv.org/abs/2212.06888), [`2607.27070`](https://arxiv.org/abs/2607.27070), [`2611.04533`](https://arxiv.org/abs/2611.04533)):
   - Base: exact `E6` signal $s^{E6}_{i,t} = \frac{1}{4}\sum_{L \in \{72,168,336,720\}} \tanh(R_{i,t}(L)/(\sigma_{i,t}(720)\sqrt{L}))$.
   - Funding mask $\mathcal{D}_{i,u} = \mathcal{A}_{i,u} \land \text{isfinite}(\text{funding\_per\_h}) \land (\text{funding\_interval\_h} > 2.0)$; `>= 0.80 * W` valid.
   - $z^{\Delta f} = \operatorname{clip}((\bar{f}^{(72)} - \bar{f}^{(336)}) / \max(\sigma^f_{720}, 5\times 10^{-6}), -3.0, +3.0)$.
   - $z^p = \operatorname{clip}((\bar{p}^{(72)} - \mu^p_{720}) / \max(\sigma^p_{720}, 10^{-4}), -3.0, +3.0)$ (mask $\mathcal{P}$, clipped `[-0.05, +0.05]`).
   - Crowding & defensive damper: $C = 0.50\,z^{\Delta f} + 0.50\,z^p$, $q^{\text{crowd}} = \operatorname{sign}(s^{E6})\cdot C$, $d = \operatorname{clip}(1.0 - 0.35\max(0.0, q^{\text{crowd}} - 0.50), 0.20, 1.00)$. If `funding_interval_h[t,i] <= 2.0`, force `d = 0.50`. Benign burn-in `NaN` → coin ineligible (do NOT fall back to `E6`).
   - Signal: $s^{N3}_{i,t} = d_{i,t} \cdot s^{E6}_{i,t}$.

4. **`N4_btc_spillover_trend`** ([`1903.06033`](https://arxiv.org/abs/1903.06033), [`2205.00974`](https://arxiv.org/abs/2205.00974), [`2412.04263`](https://arxiv.org/abs/2412.04263), [`2611.04533`](https://arxiv.org/abs/2611.04533)):
   - For `BTCUSDT`: $s^{N4}_{\text{BTC},t} = s^{E6}_{\text{BTC},t}$.
   - For alts (`i != btc_idx`): require valid `E6` on both `i` and `BTCUSDT`, valid `72h` returns on both, and `>= 168` overlapping valid same-epoch `r_1h` pairs in `{t-719..t}`.
   - $\hat{\beta}_{i,t} = \operatorname{clip}(\widehat{\operatorname{Cov}}_{720}(r_i, r_{\text{BTC}}) / \max(\widehat{\operatorname{Var}}_{720}(r_{\text{BTC}}), 10^{-8}), 0.0, 2.5)$; $\rho^+_{i,t} = \operatorname{clip}(\hat{\beta}_{i,t}\sigma_{\text{BTC},720} / \max(\sigma_{i,720}, 10^{-8}), 0.0, 1.0)$.
   - $g^{(72)}_{i,t} = \tanh((\hat{\beta}_{i,t} R_{\text{BTC},t}(72) - R_{i,t}(72)) / (\sigma_{i,720}\sqrt{72}))$.
   - $s^{\text{raw}}_{i,t} = 0.55\,s^{E6}_{i,t} + 0.30\,\rho^+_{i,t}\,s^{E6}_{\text{BTC},t} + 0.15\,g^{(72)}_{i,t}$.
   - Downside correlation-crowding haircut: $k^{\text{corr}}_{i,t} = 1.0 - 0.50\cdot(\rho^+_{i,t}-0.75)/0.25$ if ($s^{\text{raw}}_{i,t} > 0 \land s^{E6}_{\text{BTC},t} < 0 \land \rho^+_{i,t} > 0.75$), else `1.0`.
   - Signal: $s^{N4}_{i,t} = \operatorname{clip}(k^{\text{corr}}_{i,t}\cdot s^{\text{raw}}_{i,t}, -1.0, +1.0)$. If BTC bar is frozen/missing, mark alts ineligible (no stale BTC carry-forward).

### 3.2 Exact `8` Stage 6A Variant IDs

| # | Variant ID | Base Edge | Mode | `σ_target` | `G_max` | Comparison Anchor |
| :-: | --- | --- | :---: | :---: | :---: | --- |
| 1 | `N1_ofi_s12` | `N1_ofi_trend` | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base` |
| 2 | `N1_ofi_lev5x_s60` | `N1_ofi_trend` | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |
| 3 | `N2_basis_s12` | `N2_basis_momentum` | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base` |
| 4 | `N2_basis_lev5x_s60` | `N2_basis_momentum` | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |
| 5 | `N3_uncrowd_s12` | `N3_uncrowded_trend` | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base` |
| 6 | `N3_uncrowd_lev5x_s60` | `N3_uncrowded_trend` | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |
| 7 | `N4_btcspill_s12` | `N4_btc_spillover_trend` | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base` |
| 8 | `N4_btcspill_lev5x_s60` | `N4_btc_spillover_trend` | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |

*Informational diagnostics (non-gating, NOT added to `trials.parquet`):* signal correlation `corr(N*, E6)`, `N2` leg decomposition (`0.80` premium slope vs `0.20` mark-basis), and `N4` audit across May 2022 (`LUNA`) & Nov 2022 (`FTT`).

---

## 4. Stage 6B — PyTorch Causal Transformer (`T1`–`T4`) × 2 Leverage Modes (`8` Variants)

### 4.1 Locked Small Causal Transformer Architecture (Zero OI, CPU-Deterministic)

| Component | Locked Specification | Trainable Params (`measured`, `torch 2.16.0+cpu`) |
| --- | --- | ---: |
| Input projection | `Linear(22, 32)` (no coin ID embedding) | `736` |
| Positional encoding | Fixed sinusoidal PE buffer `(1, 64, 32)` (non-trainable) | `0` |
| Transformer backbone | `2` × `TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=128, dropout=0.10, activation='gelu', batch_first=True, norm_first=True)` + upper-triangular causal mask (`-inf` future) | `25,408` |
| Final norm | `LayerNorm(32)` | `64` |
| **Shared backbone subtotal** | **`proj + enc + norm`** (warm-started `T1 → T2 → T3`) | **`26,208`** |
| `T1` Quantile head | `Linear(32, 21)` (`|H|=3 × |Q|=7`, applied to last token `t`) | `693` (Total: **`26,901`**) |
| `T2 / T3 / T4` Scalar head | `Linear(32, 1)` (applied to last token `t`; **`(W_out, b_out) = (0, 0)`** init for `T4`) | `33` (Total: **`26,241`**) |

- **Context length:** `L = 64` consecutive causal hourly bars (`{t-63, ..., t}`).
- **Parameter-to-effective-sample ratio (`measured` arithmetic):** `26,241 / 914 = 28.7` params per effective Pre-training `24h` block (`29.4` for `T1`, under `ρ = 0.7` `assumed`). Overfitting risk is explicitly high and must be judged strictly on Selection!
- **Single locked seed:** `SEED_P6_TORCH = 20260601` (`torch.set_num_threads(6)`). Zero multi-seed cherry-picking.

### 4.2 Locked `22` Causal Inputs & Leak-Free Standardization

1. **Monograph Base (`14`):** `r_1h`, `r_4h`, `r_24h`, `body`, `upper_wick`, `lower_wick`, `vol_ratio`, `volume_ratio`, `funding_per_h`, `time_to_next_funding`, `btc_r_1h`, `btc_r_24h`, `tod_sin`, `tod_cos` (exact output of [features.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/features.py), `frozen_mask=is_frozen`, `contract_epoch` passed).
2. **TSMOM Anchor (`4`):** `tsmom_72h`, `tsmom_168h`, `tsmom_336h`, `tsmom_720h` ($\tanh(R_{i,t}(L)/(\sigma_{i,t}(720)\sqrt{L}))$).
3. **New Phase 6B (`4`):** `ofi_24h` (`>= 20/24` valid, floor `0.01`), `ofi_168h` (`>= 135/168` valid, floor `0.005`), `premium_mom_168h` (`(p_168 - p_720) / max(sigma_p_720, 1e-4)`), `funding_delta_72h` (`(f_72 - f_336) / max(sigma_f_720, 5e-6)`).
- **Standardization (strictly zero-leak):** Fit per-feature mean $\mu_j$ and std $\sigma_j$ (`ddof=1`, std floored at `1e-6`) **strictly on Pre-training `top30_pit` valid rows** (`2021-01-01 00:00Z → 2022-10-09 22:00Z`). Apply $x^{\text{std}}_j = \operatorname{clip}((x_j - \mu_j)/\sigma_j, -5.0, +5.0)$. Replace remaining `NaN`s with `0.0` **only after standardization**.
- **Loss validity mask:** Exclude any bar `t` from loss whose query step is missing **`> 25%` of features (`> 5` of `22`)** OR lacks a valid target (terminal delist / force-close returns preserved when target price is valid).

### 4.3 Exact Locked Training & Signal Rules (`T1`–`T4`, Zero TBDs)

| Arm | Initialization | Training Data & Schedule | Exact Loss & Hyperparameters (Locked) | Frozen Inference Signal Map → Phase 4B Engine |
| --- | --- | --- | --- | --- |
| **`T1`** (Pinball Quantile) | Random (`SEED_P6_TORCH`) | Pre-training `top30_pit` valid bars, `stride = 12h`, `batch = 256`, `epochs = 6` | Pinball quantile loss over `H = {1, 4, 24}h`, `Q = {0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98}`, target `y_{t,h} = ln(p_bar_5m[t+h]/p_bar_5m[t]) / (sigma_1h * sqrt(h))` where `sigma_1h = max(sigma_720, 0.10/sqrt(8760))`. `AdamW(lr=1e-3, wd=1e-2)`, grad clip `1.0`. | `s_T1 = clip((q50_24h - f_24h_norm) / max(q75_24h - q25_24h, 0.25), -1.0, 1.0)`, where `f_24h_norm = 24 * funding_per_h / (sigma_1h * sqrt(24))`. Frozen on Selection. |
| **`T2`** (Direct `L_log` Policy) | Warm-start `T1` encoder (`26,208` params) + fresh `Linear(32,1)` head | Daily `00:00Z` Pre-training `top30_pit` cross-sectional panels in chronological **`32`-day chunks** (exact differentiable `|a_t - a_{t-1}|`), `epochs = 10` | `L_log = -mean(ln(1 + clip(R_t, -0.95, +inf))) + 0.5 * Var(R_t)`, where `R_t = sum_i [a_tilde_{i,t} * (r24_{i,t} - f24_{i,t}) - m_cost * c_{i,t} * sqrt((a_tilde_{i,t} - a_tilde_{i,t-1})^2 + eps_c^2)]`, `eps_c = 1e-4`, `m_cost = 1.5` (actual 1-way per-coin VIP 0 cost), `G_max = 1.0` differentiable L1 norm, `r24` = realized `24h` `p_bar_5m` log return, `f24` = cumulative `24h` funding. `AdamW(lr=3e-4, wd=1e-2)`, grad clip `1.0`. | `s_T2 = tanh(u_theta(X))`. Frozen on Selection. |
| **`T3`** (Weekly Online Continual) | Warm-start `T2` checkpoint | Selection every `Mon 00:00Z`, strictly matured daily panels with label timestamp **`<= t - 26h`** (`0` look-ahead!) | **`6` AdamW steps** (`lr=1e-4, wd=1e-2`, grad clip `1.0`) per week on **`50/50` replay buffer** (half uniform over all prior matured daily panels, half `30d` exponential recency half-life) minimizing `L_log` (`eps_c=1e-4, m_cost=1.5, lambda_var=0.5, G_max=1.0`) **+ L2 anchor `1e-3 * ||theta - theta_prev||_2^2`** to previous week's weights. Slow EMA deployment copy: **`theta_bar = 0.75 * theta_bar_prev + 0.25 * theta_w`** (`alpha_w = 0.25`). | `s_T3 = tanh(u_{theta_bar}(X))` (slow EMA copy used for trading; updates weekly). |
| **`T4`** (Zero-Init `E6`-Residual) | Random encoder (`SEED_P6_TORCH`), **final head `(W_out, b_out) = (0, 0)`** (`step 0 ≡ E6`) | Daily `00:00Z` Pre-training `top30_pit` cross-sectional panels, chronological `32`-day chunks, `epochs = 10` | Exact `L_log` (`eps_c=1e-4, m_cost=1.5, lambda_var=0.5, G_max=1.0`) on `s_T4` **+ shrinkage penalty `beta_res * mean((0.50 * tanh(f_theta))^2)`** with **`beta_res = 0.05`**. `AdamW(lr=3e-4, wd=1e-2)`, grad clip `1.0`. | `s_T4 = clip(s_E6 + 0.50 * tanh(f_theta(X)), -1.0, +1.0)`. Frozen on Selection. |

- **Mandatory `T0` Causal-Mask & Zero-Init Unit Tests (before accepting any Stage 6B result):**
  1. **`T0` Future-Perturbation Invariance:** Perturbing any raw bar strictly `> t` yields **`max |delta_out(t)| == 0.0`** across `T1`, `T2`, `T3`, and `T4`.
  2. **`T4` Step-0 Exact Parity:** Before gradient step `1`, `max |s_T4 - s_E6| == 0.0`.
  3. **`T3` Maturity Guard:** Assert every replay label used at Monday rebalance `t` has target end timestamp `<= t - 26h` (`assert_unsealed()` also active).
  4. **In-Sample Disclosure:** Pre-training slice metrics MUST be computed and reported for all `16` variants (required for Bar A); **`T1`, `T2`, and `T4` MUST be explicitly flagged `IN_SAMPLE_PRETRAIN` on the Pre-training slice** (`T3` is warm-started in-sample on Pre-training, evaluated online OOS on Selection).

### 4.4 Exact `8` Stage 6B Variant IDs

| # | Variant ID | Model Arm | Mode | `σ_target` | `G_max` | Primary Comparison Anchor |
| :-: | --- | --- | :---: | :---: | :---: | --- |
| 9 | `T1_xf_q_s12` | `T1` Pinball Quantile | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base`, `M1/M3` |
| 10 | `T1_xf_q_lev5x_s60` | `T1` Pinball Quantile | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |
| 11 | `T2_xf_pt_s12` | `T2` Direct `L_log` Policy | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base`, `M1/M3` |
| 12 | `T2_xf_pt_lev5x_s60` | `T2` Direct `L_log` Policy | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |
| 13 | `T3_xf_cont_s12` | `T3` Weekly Online Continual | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base`, `T2_xf_pt_s12`, `M1/M3` |
| 14 | `T3_xf_cont_lev5x_s60` | `T3` Weekly Online Continual | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60`, `T2_xf_pt_lev5x_s60` |
| 15 | `T4_xf_res_s12` | `T4` Zero-Init `E6`-Residual | `1×` (primary) | `0.12` | `1.0` | `P1_e6_base`, `M1/M3` |
| 16 | `T4_xf_res_lev5x_s60` | `T4` Zero-Init `E6`-Residual | `5×` (research) | `0.60` | `5.0` | `L3_e6_lev5x_s60` |

---

## 5. Evaluation Tracks, Costs, Fixed Costs & Immutable Promotion Gates

### 5.1 Mandatory Evaluation Matrix

- **Tracks (evaluated independently — never pool `$100` with `$10k`!):**
  1. `acct_10k_top30` (`$10,000`, `top30_pit`)
  2. `acct_1k_top30` (`$1,000`, `top30_pit`)
  3. **`acct_100_alt5_nosurv`** (`$100`, `alt5_pit_nosurv`, zero survivorship — **primary owner account size!**)
- **Cost regimes:** `taker_1x` and `taker_2x`.
- **Fixed infrastructure cost deductions (`assumed` VPS tiers):** **`$0 / $2 / $5 / $10 / $20 / month`** across exact slice duration (`14.17 mo` Selection / `21.26 mo` Pre-training).
- **Mandatory statistical diagnostics per variant × track × cost:** `ann_log_growth`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_return_pct`, `net_sharpe` (`168h` circular block-bootstrap `95%` CI, `B = 1,000`, `SEED_P6_BOOT`), `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m` (**base** AND **`ρ = 1.0` tail shock**, `10,000` paths, `SEED_P6_MC_DD`, `25%` breaker active), `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `kelly_ceiling_gmax`, and cumulative **`DSR(K=354)`** & **`DSR(K=361)`** (plus `psr_k1`).
- **Mandatory paired `168h` block-bootstrap diffs (`B = 1,000`, `SEED_P6_BOOT`):**
  - Every `1×` variant (`N1..N4_s12`, `T1..T4_s12`) **− `P1_e6_base`** (`ΔLogG`, `ΔNSR`, `95%` CI, `P(Δ > 0)`).
  - Every `5×` variant (`N1..N4_lev5x_s60`, `T1..T4_lev5x_s60`) **− `L3_e6_lev5x_s60`**.
  - **`L3_e6_lev5x_s60 − P1_e6_base`** (explicit disclosure anchor).
  - **`T3 − T2`** (isolates whether online continual updating helps vs frozen checkpoint) and descriptive comparison of `T1..T4` vs Phase 3 **`M1_ridge_14`** (`-$1,631.43 / -0.1508 / -1.0373`) and **`M3_lgbm_14`** (`-$2,027.16 / -0.1919 / -1.3630`).

### 5.2 Immutable Promotion Gates

1. **Gate `P6-1X` (beats `P1_e6_base` at `<= 1×` equity; primary on `acct_10k_top30`, separately disclosed on `acct_100_alt5_nosurv` vs `P1`'s `+$9.41 / +0.0762`):**
   - Selection `taker_1x` `ann_log_growth > +0.1524`
   - Selection `taker_1x` `net_sharpe > +1.1590`
   - `p_dd30_12m < 0.05` (base) **AND** `p_dd30_12m_tail_rho1 < 0.05` (`ρ = 1.0`)
   - `ruin == False` (`liquidations == 0`)
   - Selection `taker_2x` `ann_log_growth > 0.0`
2. **Gate `P6-5X` (beats `L3_e6_lev5x_s60` at `5×` research leverage; always disclose `P30` & `DD`!):**
   - Selection `taker_1x` `ann_log_growth > +0.6634`
   - Selection `taker_1x` `net_sharpe > +1.2978`
   - `ruin == False` (`liquidations == 0`)
   - Selection `taker_2x` `ann_log_growth > 0.0`
3. **Gate `BAR-A` (Owner `+10.0%/month` compounded target):**
   - Selection `taker_1x` `monthly_comp_return_pct >= 10.0%`
   - Selection `taker_1x` `ann_log_growth >= 1.1437` (`12 * ln(1.10) = 1.143722`, `measured` arithmetic)
   - `ruin == False` (`liquidations == 0`)
   - Selection `taker_2x` `ann_log_growth > 0.0`
   - Pre-training `taker_1x` `monthly_comp_return_pct >= 3.0%` (`ann_log_growth >= 0.3547`, `12 * ln(1.03) = 0.354706`, `measured` arithmetic) — **explicitly disclose `IN_SAMPLE_PRETRAIN` caveat for `T1`, `T2`, `T4`!**

---

## 6. Multiple-Testing Ledger Append (`research/trials.parquet`)

Exact row accounting verified against [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (`measured`):

| Stage | Variants | Tracks | Cost Regimes | New Configs (`K`) | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 4B)** | — | — | — | — | — | — | **`3,375`** | **`258`** | **`265`** |
| **Stage 6A (`phase6a_new_edges`)** | `8` (`N1`–`N4` × `1×/5×`) | `3` | `2` | `48` | `9` | **`+432`** | **`3,807`** | **`306`** | **`313`** |
| **Stage 6B (`phase6b_transformer`)** | `8` (`T1`–`T4` × `1×/5×`) | `3` | `2` | `48` | `9` | **`+432`** | **`4,239`** | **`354`** | **`361`** |

- **Exact `15`-column schema (unchanged from Phase 4B):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`.
- **Exact `9` `metric_name` entries (unchanged from Phase 4B):** `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores `dsr_k354`; record `dsr_k361`, `psr_k1`, `monthly_comp_pct`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `K_nominal_sel=354`, `K_audit=361` inside `notes`).
- **Non-counted items:** Pre-training slice rows, `T0` invariance tests, `P1`/`L3`/`M1`/`M3` reference replays, and informational decompositions (`N2` legs, `corr(N*, E6)`) are logged in Phase 6 JSON/MD only — **NOT** appended to `trials.parquet`.

---

## 7. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever runs Stage 6A/6B does **not** certify their own outputs. The Statistician independently reruns checks, audits `assert_unsealed()`, `T0` zero-leak perturbation, `T4` step-0 `E6` parity, `T3` `<= t - 26h` maturity, `trials.parquet` (`4,239` data rows, `K_nominal = 354`, `K_audit_grid = 361`), and `DSR(K=354/361)` arithmetic.
2. **SHA-256 Lock:** The exact SHA-256 digest of this file is written to [phase6_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase6/phase6_preregistration.sha256). Any byte modification invalidates Phase 6 results until re-audited and re-locked.
