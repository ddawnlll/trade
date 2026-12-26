# System Design — `P1_e6_base` (`E6_tsmom_volnorm_12`)

**Scope:** Research specification and pre-paper engineering blueprint for the sole surviving, risk-matched candidate (**`P1_e6_base` = `E6_tsmom_volnorm_12`**) on Binance USDT-M perpetuals.  
**Hard Constraints:** **Research only** — zero live API keys, zero live order placement, zero real money. Total trade-time gross exposure **`≤ 1.0×` equity (no leverage)**. Primary account analyzed: **`100 USDT`**, alongside **`1,000` and `10,000 USDT`**.  
**Sealed Data Boundary:** Final 50% + Gap 2 (**`≥ 2023-12-18T00:00:00Z`**) remain **strictly sealed** (`max(open_time_ms) = 1702854000000 < 1702857600000`, `measured`).  
**Labeling Convention:** Every numeric figure is labeled **`measured`** (verified artifact output), **`sourced (<url/ref>)`**, or **`assumed`** (locked design/cost/scenario parameter).

**Verified Inputs:**
[phase4_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_report.md) ·
[red_team_review.md (P4)](file:///c:/Users/lgtm/Documents/trade/research/phase4/red_team_review.md) ·
[phase2_round2_arxiv.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_arxiv.md) ·
[EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md) ·
[RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md) ·
[phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md) (`SHA-256: ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712`)

---

## 1. Executive Overview & Evidence Status

> [!CAUTION]
> **Status: `LOW_DSR_UNVALIDATED` — NOT statistically validated, NOT live-ready.**  
> On Selection (`2022-10-12 → 2023-12-16T22:00Z`, `T = 10,343h`, `1.181 yr`, `61.6` independent `168h` blocks, `measured`), `P1_e6_base` achieves **`DSR(K_nominal = 216) = 6.36%`** (`DSR(K = 223) = 6.23%`, `SR_0_ann(216) = +2.5514`, `var_sr_hourly = 9.542695e-05`, `measured`). Even with zero multiple-testing penalty (`K = 1`), **`PSR(K = 1) = 89.79%`** (`< 95%`, excess kurtosis `33.1–35.4`, `measured`). Even stripping killed `E4` and restricting `var_sr` to `10k taker_1x` raises `DSR(216)` to only **`11.58%`** (`measured`, `RT-P4-05`). Selection alone does **not** justify unlocking the sealed Final slice without explicit informed owner acknowledgment.

### Why `P1_e6_base` (`σ_target = 0.12`) Is the Sole Freeze Candidate

- **Simple vol-normalized TSMOM beat ML, carry, and reversal:**
  - **ML (`M1–M4`, Ridge & shallow LightGBM):** `0/4` passed Phase 3 Gate 3A (`M1 -$1,631.43 / NSR -1.04`, `M2 -$1,198.60 / NSR -0.72`, `M3 -$2,027.16 / NSR -1.36`, `M4 -$731.07 / NSR -0.40`, `measured`). Trailing 2022 bear-market intercepts poisoned directional tilt, Ridge collapsed to `α = 1e6/∞`, LightGBM overfit (`OOS − Train` pinball gap `+0.0019` to `+0.0028`, `measured`). Stage 3.2 Transformer was **halted and never trained**.
  - **Funding carry (`E3`, `E7`):** Earned real funding income (`E3 +$1,022.79`, `E7 +$646.58` Sel, `measured`), but high turnover (`30.6×/yr` / `21.9×/yr`) plus adverse price-leg squeezes produced net losses (`E3 -$592.71`, `E7 -$1,216.26`, `measured`).
  - **Cross-sectional momentum (`E2`) & post-liquidation reversal (`E4`):** Killed by turnover and OOS sign flips (`E2 -$631.16`, `E4 -$5,998.17` at `235.8×/yr`, `measured`).
  - **Why `E6` beat `E1a`:** Fixed Round 1's cap-only under-deployment (`~4.0%` realized vol → **`13.99%`**, `measured`), lowered `λ_cov` from `0.50` → **`0.10`** to preserve crypto correlation (`ρ̄ ≈ 0.60`, `sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263)), and dropped the noisy `24h` horizon in favor of `{72, 168, 336, 720}h` (`sourced`: [arXiv:1404.3274](https://arxiv.org/abs/1404.3274), [arXiv:2607.19497](https://arxiv.org/abs/2607.19497)).
- **Why `P1_e6_base` (`σ = 0.12`) over `P2_e6_volcal_pretrain` (`σ* = 0.20`):** Under `ρ = 1.0` synchronized tail shocks (`|z_mkt| > 2.0`), `P2` breaches the `< 5%` `P(DD ≥ 30%, 12m)` limit by **`4.7×`** (**`23.65%` Sel / `23.75%` Pre**, `p95 DD = 40.1%`, `measured`, `RT-P4-01`), passively drifts to **`1.0901×`**, and adds only noise-level Sharpe (`ΔNSR = +0.0136`, `95% CI [-0.1763, +0.2004]`, `P(ΔNSR > 0) = 56.3%`, `DSR(216) = 6.54% vs 6.36%`, `measured`). `P1` stays `< 5%` (`2.04%` Sel / `1.35%` Pre, `measured`).
- **Caveat on concentration (`RT-P2-04`):** `2023-01` accounts for **`47.45%`** of `E6` Selection `10k` PnL, and `$100` legacy `alt5_pit` profit (`+$13.02`) was driven by `SOLUSDT` (`+$16.77`, `ex-top1 = -$3.75`, `measured`).

### Selection Reference Summary (`P1_e6_base`, `acct_10k_top30`, `taker_1x`, `measured`)

| Metric | Value | Note |
| --- | ---: | --- |
| Net PnL (`$0/mo` infra) | **`+$1,971.55`** (`+19.72%`) | `1.181 yr` Selection (`2022-10-12 → 2023-12-16T22:00Z`) |
| Annualized Net Log Growth | **`+0.1524`** | Passes `> 0` gate |
| Net SR (`95% CI`, `168h` boot) | **`+1.1590`** (`[-0.55, +2.85]`) | Gross SR **`+1.8646`** (`gap = 0.7056`) |
| Realized Ann. Vol / Max DD | **`13.99%`** / **`10.04%`** | Target `σ = 12.0%` (`assumed`) |
| `P(DD ≥ 30%, 12m)` base / `ρ=1` tail | **`0.05%`** / **`2.04%`** | `10,000`-path MC (`SEED_P4_MC_DD = 20260402`) |
| Turnover / Avg Cost RT | **`39.1×/yr`** / **`25.13 bps`** | `taker_1x` (`9,571` trades, `367` rejected `minNotional`) |
| Gross Exposure `avg / max_t / max_h` | **`0.34`** / **`1.00`** / **`1.03`** | Exact `max_G_hourly = 1.0266×` (no trim) |
| `DSR(K=216)` / `DSR(K=223)` / `PSR(1)` | **`6.36%`** / **`6.23%`** / **`89.79%`** | **`LOW_DSR_UNVALIDATED`** |

---

## 2. Data Pipeline & Point-in-Time Universe

All historical research uses Binance public Vision archives (`https://data.binance.vision/data/futures/um/`) ingested through `research/pipeline/data_loader.py` and `research/phase2/build_unsealed_dataset.py` with **strict point-in-time causality** and **zero look-ahead**.

| Stage | Rule / Implementation | Verified Evidence / Defect Prevented |
| --- | --- | --- |
| **Primary bars & fill proxy (`P_bar`)** | `1h` klines + post-close `5m` VWAP on `:00..:04 UTC` (`P_bar = qv_5m / vol_5m`; falls back to `ohlc4_5` when `vol_5m == 0`). Final bar `2023-12-17T23:00Z` sets `p_bar_5m = NaN` and `open_next_1h = NaN`. | `p_bar_5m` timing noise vs `mean(1m close)` = **`3.91 bps`** mean abs / **`13.43 bps`** p95 abs (`measured`, `RT-P2-07`). `1m` S3 coverage verified `1,080/1,080` (`100.00%`, `measured`, `RT-P0-16`). |
| **Physical-range guard** | Reject/flag any `p_bar_5m` falling outside next-`1h` `[low, high]`. | Caught corrupted `ARBUSDT 2023-09-19T15:00Z` (`4.42` vs patched `0.8451`). Rebuilt panel: **`corrupt_pbar_replaced_count = 0`** (`measured`). |
| **`daily/klines/` gap patch** | Merge `PRETRAIN_GAP_WINDOWS` daily `1h`/`1d` zips into both hourly panel and `build_monthly_universe()`. | **`94/94`** cached zips recover `2,256` bars incl. **`1,584/1,584`** missing Phase 0 top-30 bars (`2022-02-26..28`, `2022-04-01..02`). Restored `2022-03` `top30_pit = 30` coins, `alt5_pit_nosurv = 5` coins (`measured`, `RT-P0-10`, `RT-P2-01`). |
| **Causal `k ≤ 3d` recency** | Require `inactive_hours_before_month <= 72h` (`3d`, `assumed`) at monthly universe boundary, replacing `k = 30d`. | Excludes dead/recently-delisted contracts (e.g., `2022-06 LUNAUSDT`, `2022-12 FTTUSDT`, `measured`, `RT-P0-02`/`10`). |
| **`(symbol, contract_epoch)` split** | Increment `contract_epoch` on `≥ 24h` halt (`23h` does not split) or `*SETTLED` / contract migration. Forced taker close on exit; **zero** cross-epoch returns/targets. | Handles `12` halted/relisted/migrated contracts (`measured`, `RT-P0-04`, `RT-P1-01`). |
| **`60d` active-bar burn-in** | Require `≥ 1,440` (`60d × 24h`) prior **active non-frozen** bars (`vol > 0`, not flat+`trades == 0`) inside current epoch before trading eligibility. | Eliminates sparse-gap false passes (`measured`, `RT-P1-01`, `RT-P1-06c`). |
| **`Δcalc_time` funding snapping** | Snap `calc_time` within **`±1,000 ms`**, deduplicate, derive `interval_h` strictly from **`Δcalc_time`** (never CSV `interval` col; no bridging across quarantined rows → `NaN`). Missing-month zips masked `NaN` / `tradable = False`. Sign: **`+` = long pays / short receives**. | `45.17%` (`144,210/319,257`) off-hour jitter `≤ 47 ms`; catches `SOLUSDT 2022-11` `2h` regime (`98` intervals) & `FTTUSDT 2022-11-14` `6h`; `ICPUSDT 2021-08..11` masked (`measured`, `RT-P0-09`, `RT-P1-03`). |
| **`25h` open-time purge gap & seal** | Pre-training last valid `h=24`: `2022-10-09T22:00Z`; Gap 1: `2022-10-11`; Selection last valid `h=24`: `2023-12-16T22:00Z`; Gap 2 + Final (`≥ 2023-12-18T00:00:00Z`): **`SealedSliceError`**. Fails closed on `None`, `NaT`, `NaN`, `±inf`, `bool`, ambiguous Unix-seconds (`< 1e12`). | Prevents `P_bar_{t+24}` (`+1..+5m`) leaking across split boundaries (`measured`, `RT-P0-05`, `RT-P1-02`). |
| **`TRADIFI_PERPETUAL`, non-crypto & CJK tickers** | Live gate: `contractType == "PERPETUAL"`, `status == "TRADING"`, `quoteAsset == marginAsset == "USDT"`, `"Crypto" in underlyingSubType`. Historical S3 partition uses `ym < ei_onboard_ym`. Pipelines UTF-8 URL-encode S3/REST keys (pre-2024 builder skips `%`-encoded tickers defensively). | Excludes `259` live `TRADIFI_PERPETUAL` (`15` of combined top 30), `INDEX`, `RWA`, stablecoins, `CTUSDT`, `PREDICTUSDT` (`510/517` pure crypto live); recovers `3` pre-TradFi crypto collisions (`ANTUSDT`, `MDTUSDT`, `NUUSDT`); handles `5` live CJK tickers (`哈基米USDT`, `币安人生USDT`, `我踏马来了USDT`, `牛来USDT`, `龙虾USDT`) (`measured`, `RT-P0-01`, `RT-P0-11`). |
| **Open Interest (`OI`)** | **Zero OI features anywhere.** | `11/12` early-2021 majors start `2021-12-01` (**`51.54%`** Pre-training missing, `measured`). |

### Universe Definitions (Fixed Pre-Registered Rules — Never Past Profit)

- **`top30_pit` (`$1,000` / `$10,000` tracks):** Top `30` pure-crypto USDT-M perpetuals by causal trailing-30d `quote_volume` meeting `60d` active burn-in and `k ≤ 3d` recency (`measured`; `100` unique symbols seen across Selection).
- **`alt5_pit_nosurv` (`$100` canonical track, `RT-P2-03`):** Top `5` non-`BTC` / non-`ETH` pure-crypto USDT-M perpetuals by causal trailing-30d `quote_volume` (**zero** live `2026-12-24` `exchangeInfo` look-ahead; replaces legacy `alt5_pit`, which retroactively dropped `12` surviving liquid majors while defaulting `34` delisted coins to `$5`).

---

## 3. Signal & Portfolio Construction (`P1_e6_base`)

**Rebalance cadence:** Daily at **`00:00 UTC`** (signal, sizing, execution at `p_bar_5m[t]`).  
**Hourly safety checks (`1h`):** Forced taker closes on delistings, `*SETTLED` epoch exits, `≥ 24h` halts, or monthly universe exits; external `25%` UTC daily-loss breaker (Section 5).  
**Eligibility (`e_idxs` at bar `t`):** `tradable`, in active universe (`top30_pit` or `alt5_pit_nosurv`), non-frozen at `t`, finite `σ_ann`, `σ_{i,t}(720) > 0`, and valid `R_{i,t}(L)` for **all** `L ∈ {72, 168, 336, 720}h`. *(Trade decisions use strictly bar-`t` data — `RT-P2-02` decoupled `can_hold_next` peek; perturbation diff `≤ 00:00Z` = `0.000e+00`, `measured`.)*

### Exact Causal Equations

1. **Log Returns & Horizon Validity:**
   $$r_{i,t} = \ln\!\left(\frac{C_{i,t}}{C_{i,t-1}}\right), \qquad R_{i,t}(L) = \ln\!\left(\frac{C_{i,t}}{C_{i,t-L}}\right)$$
   Valid iff same `contract_epoch` at `t` and `t - L` with `≥ 80%` active non-frozen bars in `(t - L, t]` (`assumed`).

2. **Causal Volatility & Multi-Horizon `tanh`-Saturated TSMOM Signal** (`L ∈ {72, 168, 336, 720}h`, equal-weighted, `assumed` locked):
   $$\sigma_{i,t}(720) = \operatorname{std}_{\text{ddof}=1}\!\left(\{r_{i,u}\}_{u=t-719}^{t}\right) \;\;(\text{min\_periods} = 168), \qquad \sigma^{\text{ann}}_{i,t} = \max\!\left(\sigma_{i,t}(720)\sqrt{8760},\; 0.10\right)$$
   $$z^{(L)}_{i,t} = \frac{R_{i,t}(L)}{\sigma_{i,t}(720)\sqrt{L}}, \qquad s_{i,t} = \frac{1}{4}\sum_{L \in \{72,\, 168,\, 336,\, 720\}} \tanh\!\left(z^{(L)}_{i,t}\right), \qquad w^{\text{raw}}_{i,t} = \frac{s_{i,t}}{\sigma^{\text{ann}}_{i,t}}$$
   *(Saturation via `tanh` prevents outlier spikes from dominating; `sourced`: [arXiv:1404.3274](https://arxiv.org/abs/1404.3274).)*

3. **Correlation-Preserving Covariance (`λ_cov = 0.10`, `assumed`):**
   Over trailing `720h` (`[t - 719 .. t]`), compute pairwise-safe sample covariance `S` (`min_periods = 24`; missing off-diag → `0`, missing diag → median valid var or `0.10² / 8760`), shrink, symmetrize, floor minimum eigenvalue at `10⁻¹²`, and annualize:
   $$\Sigma^{(0.10)}_t = 8760 \cdot \left(0.90\,S + 0.10\,\operatorname{diag}(S)\right)$$
   *(`λ_cov = 0.10` avoids cutting crypto's `ρ̄ ≈ 0.60` in half, which under-estimated portfolio vol by `27%` under `λ_cov = 0.50`; `sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263).)*

4. **`VolNorm` Portfolio Sizing (Strictly `≤ 1.0×` Trade-Time Gross, `σ_target = 0.12`, `assumed`):**
   $$\hat{\sigma}_{\text{port}}(w^{\text{raw}}_t) = \sqrt{\max\!\left((w^{\text{raw}}_t)^T \Sigma^{(0.10)}_t w^{\text{raw}}_t,\; 0\right)}, \qquad s_{\text{vol}} = \min\!\left(\frac{0.12}{\max(\hat{\sigma}_{\text{port}},\, 10^{-8})},\; \frac{1.0}{\max(\sum_i |w^{\text{raw}}_{i,t}|,\, 10^{-8})}\right)$$
   $$w^{\text{tgt}}_t = \begin{cases} s_{\text{vol}} \cdot w^{\text{raw}}_t, & \text{if } \sum_i |w^{\text{raw}}_{i,t}| > 10^{-12} \\ \mathbf{0}, & \text{otherwise} \end{cases}$$
   *(Static portfolio vol-norm without aggressive intraday feedback avoids churning `79% → 530%/yr` turnover; `sourced`: [arXiv:2603.01298](https://arxiv.org/abs/2603.01298).)*

5. **Scale-Invariant No-Trade Buffer (`κ_b = 4.0`, `assumed`, `sourced`: [arXiv:1204.6488](https://arxiv.org/abs/1204.6488)):**
   Let `G_t = Σ_i |w_tgt_{i,t}|`, `N_act = |e_idxs|`, and `c_RT_{i,t} = 2 · c_one_way_taker_1x_{i,t}` (decimal fraction):
   $$\delta_{i,t} = \frac{\max(G_t,\, 0.05)}{N_{\text{act}}} \cdot \operatorname{clip}\!\left(4.0 \cdot c_{\text{RT},i,t}^{1/3} \cdot 0.12^{2/3},\; 0.10,\; 0.40\right)$$
   *(At `c_RT = 0.0025`, `4.0 × 0.1357 × 0.2433 = 0.132` → `13.2%` of average active slot weight, `measured`.)*  
   Execute coin `i` (`w_exec = w_tgt`) **iff** `|w_tgt_i − w_cur_i| > δ_{i,t}` **OR** `w_tgt_i == 0` **OR** (`w_tgt_i · w_cur_i < 0` AND `|w_tgt_i| > δ_{i,t}`). Exit any held coin outside `e_idxs`.

### Removed Components (Did Not Earn Their Place)

| Removed Component | Reason for Removal (`measured` on Selection `acct_10k_top30`, `taker_1x` unless noted) |
| --- | --- |
| **Open Interest (`OI`)** | `11/12` early-2021 majors missing prior to `2021-12-01` (`51.54%` Pre-training missing). |
| **`E2_csmom`** | Residual cross-sectional momentum: `-$631.16` (`NSR -0.44`, `DD 16.64%`, `20.5×/yr`, **KILLED**). |
| **`E3_funding_carry`** | Raw beta-hedged carry: `-$592.71` (`NSR -0.46`, `30.6×/yr`; price leg `-$721.35` + costs wiped `+$1,022.79` funding, **KILLED**). |
| **`E4_post_liq_reversal`** | Post-liquidation reversal: `-$5,998.17` (`NSR -1.53`, `DD 67.85%`, `235.8×/yr`, **KILLED**). |
| **`E7_slow_trend_gated_carry`** | `14d` smoothed + trend-gated carry: `-$1,216.26` (`NSR -0.94`, `21.9×/yr`, `P(DD≥30%) 4.62%`, **KILLED**). |
| **`M1–M4` (Ridge & LightGBM)** | Phase 3 Gate 3A **FAIL (`0/4`)**: `M1 -$1,631.43`, `M2 -$1,198.60`, `M3 -$2,027.16`, `M4 -$731.07`; negative/flat IC, bear-intercept bias, tree overfitting (`OOS − Train` PB `+0.0019..+0.0028`). |
| **Transformer (Stage 3.2)** | **Never trained** — Phase 3 hard-stopped when `0/4` linear/tree baselines cleared Gate 3A. |
| **EMA slow copy** | Dropped with Stage 3.2 Transformer (`~99h` lag exceeded weekly `84h` retraining cadence in design audit). |
| **Replay buffer** | Dropped with Stage 3.2 online/continual ML; `P1` is stateless daily signal evaluation. |
| **CMA-ES optimizer** | Dropped — zero hyperparameter search allowed; prevents post-hoc overfitting on `61.6` independent `168h` blocks. |
| **`P2_e6_volcal_pretrain` (`σ*=0.20`)** | Breaches `< 5%` DD-30% cap by **`4.7×`** under `ρ=1` tail shocks (**`23.65%` Sel / `23.75%` Pre**, `p95 DD 40.1%`, `RT-P4-01`); drifts to `1.0901×`; `ΔNSR = +0.0136` (noise). |
| **`P3_e6_e9b_blend`** | Dominated by `P1`: `+$1,654.60` (`NSR +0.99`, `DD 13.62%`, `ΔLogG -0.0227`, `P(Δ>0) = 23.8%`, `DSR(216) 4.39%`). |
| **`P4_e6_e1b_blend`** | **FAIL** `2×` cost gate (`-$1,169.28`); `+$639.67` (`NSR +0.44`, `DD 18.83%`, `62.3×/yr`, `DSR(216) 1.07%`). |
| **`P5_e6_e9_blend`** | **FAIL** `2×` cost gate (`-$42.11`); `+$1,052.43` (`NSR +0.69`, `ΔNSR` weekday spread widened `0.74 → 0.855` vs `E9`, `DSR(216) 2.08%`). |

*(Earlier dominated Phase 2 variants `E1a`/`E1b`/`E5` [under-vol `2.9–4.0%`], `E6b` [`NSR +0.74`, failed `2×`], `E8` [`NSR +0.77`, failed `2×`], `E9` [`NSR +0.39`, `32.9×` weekday luck], and `E9b` [`NSR +0.83`] are also excluded.)*

---

## 4. Execution, Costs & Account Sizing (`100` / `1,000` / `10,000 USDT`)

### Fee & Execution Cost Model (`research/pipeline/costs.py`, `run_phase2_edges.py`)

- **Base case — All-taker `taker_1x`:**
  - VIP 0 no-BNB taker fee: **`5.00 bps`/side (`0.0500%`, `10.0 bps` RT)** (`sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)).
  - Per-coin liquidity-tier `half_spread` + `base_slip` (`assumed`): `BTC`/`ETH` **`0.25` + `1.00` bps/side**; liquid alts (rank `3–15`) **`1.00` + `2.00` bps/side**; mid-tier alts **`2.00` + `2.00` bps/side**.
  - Volatility-scaled slippage: **`+ k_vol · σ_1h`** (`k_vol = 0.05`, `assumed`).
  - **Measured Selection RT cost (`P1`, `$10k top30`):** **`25.13 bps` RT** (`fees $496.32`, `spread $135.91`, `slippage $614.82`, `funding_inc +$102.89`, `rounding_drag -$95.84`, cash conservation error `≤ 1.16e-10 USDT`, `measured`).
- **Sensitivity only (NOT base case) — `maker_70`:** VIP 0 maker fee **`2.00 bps`/side (`0.0200%`)** (`sourced`: Binance), **`fill_prob = 0.70`**, **`adverse_sel = 2.0 bps`** (`assumed`). Yields `10.62 bps` RT (`+$2,808.06`, `NSR +1.57` on `10k`, `measured`). Do **not** underwrite live economics on `maker_70`.
- **Quantization & Binance exchange filters (`research/pipeline/execution.py`):**
  - Exact **`Decimal` `ROUND_FLOOR`** to `effective_step_size = max(LOT_SIZE.stepSize, MARKET_LOT_SIZE.stepSize)`; enforce `qty ≥ max(LOT_SIZE.minQty, MARKET_LOT_SIZE.minQty)` and `qty × price ≥ MIN_NOTIONAL["notional"]`.
  - Live Dec 24 `exchangeInfo` (`517` `TRADING` `PERPETUAL`s, `measured`): `511` at `$5`, `5` at `$20` (`ETH`, `LINK`, `LTC`, `BCH`, `ETC`), `1` at `$50` (`BTC`). Because `BTC` `stepSize = 0.001` (`$49.66`), `1` step `< $50` → **`BTCUSDT` smallest valid order = `$99.31` (`2` steps)**. Across `510` pure-crypto coins, **`0/510`** pass quantized `≤ $5.00` (`492/510` pass `≤ $6.00`, `measured`).
  - Post-cap single-step trims enforce `gross / equity ≤ 1.0 + 1e-12` and recompute `floor_error_pct` (`RT-P1-07`).
- **Quote staleness & L2 depth sweep (`RT-P0-06`, hardened `RT-P1-04`):**
  - **`StaleQuoteError`** if `|quote_time_ms − ref_time_ms| > 5,000 ms` (`5s`, `assumed`; rejects `bool` and non-finite inputs). Note live Dec 24 research snapshots lagged `8.30h` (`exchangeInfo`), `71 min` (`ticker`), `12.5 min` (`bookTicker`) (`measured`) — live/paper runners **must** pull fresh REST/WS books.
  - **Fail-closed L2 VWAP sweep:** Sorts bids desc / asks asc, rejects crossed/inverted books, caps L1 touch fill at **`25%`** (`assumed`) of L1 notional and sweeps L2+ levels for the remainder (example: `ZEC` `$57` L1 bid → `$20` sell = `35.09%` sweeps at `27.13 bps` vs naive `1.75 bps`, `measured`).

### Account Comparison — `P1_e6_base`, Selection (`taker_1x`, `measured`)

| Track | Capital | Universe | Net `$` (`$0/mo`) | Net `%` | Ann LogG | NSR | Max DD | Rej (`minNotional`) | Cost RT | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `acct_100_alt5_nosurv` | **`$100`** | `alt5_pit_nosurv` | **`+$9.41`** | `+9.41%` | `+0.0762` | `+1.00` | `6.74%` | `1,448` (`68.7%`) | `24.40 bp` | **`-$18.93`** | **`-$61.43`** | **`-$132.27`** | **`-$273.96`** |
| `acct_1k_top30` | **`$1,000`** | `top30_pit` | **`+$204.41`** | `+20.44%` | `+0.1575` | `+1.43` | `8.37%` | `4,635` (`39.9%`) | `25.28 bp` | `+$176.08` | `+$133.57` | `+$62.73` | **`-$78.96`** |
| `acct_10k_top30` | **`$10,000`** | `top30_pit` | **`+$1,971.55`** | `+19.72%` | `+0.1524` | `+1.16` | `10.04%` | `367` (`3.7%`) | `25.13 bp` | `+$1,943.21` | `+$1,900.71` | `+$1,829.87` | `+$1,688.18` |

*Fixed VPS tiers `$0/$2/$5/$10/$20/mo` are `assumed` (`1.181 yr` Selection = `14.17 mo`). **`100 USDT` (`≤ 1×`) is NOT viable on `N=30` (`97.9%` rejected: `11,830` orders), NOT viable with `BTC`/`ETH`/`LINK`, and loses money under EVERY paid VPS tier (`$2–$20/mo`)** — even on `$0/mo` local PC it earned `$9.41` pre-electricity (`$2/mo` electricity ≈ `-$18.93`). Simulated `top30_pit` equity sweep (`measured`): `$100` (`+$4.86`, `97.9%` rej), `$250` (`+$18.29`, `85.8%` rej), `$500` (`+$82.01`, `64.5%` rej), `$1,000` (`+$204.41`, `39.9%` rej), `$2,500` (`+$507.02`, `16.6%` rej), `$5,000` (`+$984.90`, `7.5%` rej), `$10,000` (`+$1,971.55`, `3.7%` rej), `$25,000` (`+$4,948.27`, `1.5%` rej).*

### Smallest Viable Account Table — `P1_e6_base` (`≤ 1.0×` Gross, `measured` on Live `exchangeInfo`)

Combined Practical = `max(E_order_fit(80%), E_rebal(med), E_fixed(≤ 5%/yr))` (fixed VPS tiers `assumed`).

| Universe | `E_order_fit (80%)` | `E_order_fit (100%)` | `E_rebal (med)` | `E_rebal (max)` | **`$0/mo`** | **`$2/mo`** | **`$5/mo`** | **`$10/mo`** | **`$20/mo`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`alt5_pit_nosurv`** *(reported)* | `$377` | `$1,377` | `$95` | `$11,698` | **`$377`** | **`$480`** | **`$1,200`** | **`$2,400`** | **`$4,800`** |
| **`alt5_pit_nosurv`** *(`RT-P4-04` unconst.)* | *`$189`* | — | *`$246`* | — | *`$246`* | *`$480`* | *`$1,200`* | *`$2,400`* | *`$4,800`* |
| **`top30_pit`** | `$468` | **`$4,695`** | **`$958`** | `$101,736` | **`$958`** | **`$958`** | **`$1,200`** | **`$2,400`** | **`$4,800`** |

- **`RT-P4-04` diagnostic note (`measured`):** Phase 4's `alt5_pit_nosurv` SVA fed from a truncated `$100` simulation (`68.7%` rejected), inflating `abs_dw_q50` (`5.28%` vs unconstrained `$10k` `2.05%`) and depressing `g_avg` (`0.1122` vs `0.2235`). Recomputed from unconstrained `$10k` sizing, `E_rebal(med)` rises `2.6×` (`$95 → $246`) and `Combined $0/mo` shifts `$377 → $246`; paid VPS tiers (`$480 / $1,200 / $2,400 / $4,800`) are unchanged. Note **`SR drag ≤ 0.25`** (`σ = 13.99%`) requires even higher capital: `$686` (`$2/mo`), `$1,715` (`$5/mo`), `$3,430` (`$10/mo`), `$6,860` (`$20/mo`) (`measured`).
- **Practical takeaway:** Even at `$1,000` on `top30_pit`, `39.9%` of orders are rejected by `minNotional`. Full `100%` `top30_pit` order fit (incl. `BTCUSDT`) requires **`≥ $4,695`** (`measured`, historical proxy median `$53.57`; **`~$9,931+`** at Dec 2026 live `$99.31` `BTCUSDT` `qMin` with `G/N` sizing!).

---

## 5. Risk Controls, Monitoring, Rollback & Shutdown Rules

### Hard Risk Controls (Enforced Outside Signal Model)

- **External `25%` UTC daily-loss breaker (`assumed`):** Monitors UTC day-to-date equity drawdown independently of signal code. Unit-test **PASS** (`measured`): `0.95×` long × `-30%` 1h shock → **`-28.5%`** loss (`$10,000 → $7,150`), fires at `h1`, flattens exposure to **`0.0`**, stays frozen the remainder of the UTC day, resets at `00:00Z`.
  - **Limitation (`RT-P4-02`):** Protects against catastrophic intraday crashes, **not** multi-week grind drawdowns — breaker fired **`0.00%`** of the time across `10,000` `ρ = 1.0` MC paths (worst single UTC day `-5.40%` for `P1`, `measured`).
- **`≤ 1.0×` trade-time gross cap + passive MTM drift control (`RT-P2-05`):** Trade-time gross strictly `≤ 1.0 + 1e-12` on every rebalance (`max_G_trade = 1.0000`, `measured`). Without intraday trims, passive MTM drift reached **`1.0266×` (`~1.03×`, `85h > 1.0×`)**. Optional **`1.02×` passive-drift trim** (`measured` check): Net `+$1,971.75` vs `+$1,971.55`, `NSR +1.1591`, `2` trims fired, `max_gross_hourly = 1.0179×` — adopt `1.02×` trim in any paper/live daemon.
- **Quote staleness & corrupt-data freeze:** Abort order cycle and hold flat/existing risk (alerting operator) if quote lag **`> 5,000 ms` (`5s`)**, L2 book missing/crossed/inverted/unsorted, `exchangeInfo` filters missing, or incoming `1h`/`5m` bars fail physical-range / finite checks.

### Selection Stress Profile (`P1_e6_base`, `acct_10k_top30`, `measured`)

| Stress Test | Key Result | Engineering Interpretation |
| --- | --- | --- |
| **Cost `2×` / `3×` / break-even `m*`** | `2×`: `+$683.84` (`+0.47 NSR`); `3×`: **`-$481.06`** (`-0.22`); **`m* = 2.554×`** | Profit vanishes past `~64 bps` RT (`2.554 × 25.13 bps`). |
| **`+1h` execution delay** | `+$2,169.65` (`+0.1663 LogG`, `+1.26 NSR`, `ΔLogG +0.0139`) | `81.9%` from skipping noisy `00:00Z` open (`RT-P4-03`, also Pre `+0.0125`). **Do NOT post-hoc tune rebalance hour to `01:00Z`.** |
| **Flash crash (`-30%` 1h)** | `argmax G_long` (`2023-10-17T03Z`): **`-5.52%`** (`DD 12.12%`, `7.0d` rec); **`argmax G_net` (`2023-10-24T00Z`, `RT-P4-02`): `-10.82%`** (`DD 12.80%`, final `+$654.20`); `+30%` squeeze: `-10.80%` | Shorts dampen `G_net`, preventing breaker trip; worst net exposure loses `2×` peak-long test. |
| **Correlation → `1.0`** | Cov `ρ=1`: `+$1,260.49` (`DD 9.73%`). Tail MC (`|z_mkt|>2.0`): base **`0.05%`** → **`2.04%`** (`p95 DD 26.8%`). **Compounded (`RT-P4-01`):** `2× costs + ρ=1` = **`7.50%`** (`p95 31.8%`); `1.5×` shocks = **`15.15%`** (`p95 35.9%`). | `< 5%` holds at `1×` costs + `ρ=1`, **breaches** under simultaneous cost spike + crash. |
| **Exchange downtime (`6h`/`24h`)** | `t_vol` (`2022-11-10T13Z`, `σ_EW=3.24%/h`): `6h` `-0.93%` (`0` rebalances crossed, `RT-P4-06`), `24h` `-1.11%`. **`worst_24h` (`2022-11-07T21Z`, FTX onset): `-4.02%` (`-$420.70`)**. | Cite `worst_24h` as binding outage risk anchor. |

### Live/Paper Telemetry & Drift Monitoring

Log every UTC hour and rebalance cycle (alert immediately on breach):
1. **Realized execution cost (`bps` RT):** Compare fill VWAP vs decision mid + exchange fee + funding vs **`25.13 bps` RT (`~25 bps`)** model assumption (`measured`). Track spread, slippage, and `L2` sweep depth separately.
2. **Portfolio risk & exposure:** `realized_vol_ann` (rolling 30d/90d vs `12%` target / `14%` realized), `avg_gross`, `max_gross_hourly` (`≤ 1.02×` trim trigger), `DD_30d`, `DD_from_peak`, daily UTC PnL vs `-25%` breaker.
3. **Operational health:** Quote lag (`≤ 5s`), API error/timeout rate, `minNotional` rejection `%` vs expected (`3.7%` at `$10k`, `39.9%` at `$1k`, `68.7%` at `$100`), fill-price divergence vs `5m` VWAP, clock skew (`NTP` sync), and live vs `exchangeInfo` filter diffs.
4. **Statistical drift:** Rolling funding credit vs historical, turnover vs `39.1×/yr`, and realized `Sharpe` vs expected zero-to-low-DSR confidence band (`[-0.55, +2.85]` at `1.2 yr`).

### Rollback & Hard Shutdown Triggers

| Trigger (`assumed` conservative operational thresholds unless linked to `measured` stress) | Action | Recovery Requirement |
| --- | --- | --- |
| **Realized RT cost `> 2.5×` model** (`> ~62.8 bps` RT over `≥ 20` fills; ≈ `m* = 2.554×`, `measured`) | **Hard shutdown** — flatten to cash, cancel all orders | Root-cause audit (spread/venue/routing) + owner sign-off |
| **Rolling 30d drawdown `> 20%`** (exceeds `2×` Selection `10.04%` max DD, `measured`) | **Hard shutdown** — flatten to cash | Regime/risk audit + full re-approval |
| **2nd `25%` UTC daily-loss breaker trip in 12 months** | **Hard shutdown** — disable scheduler | Full forensic review; do **not** auto-resume |
| **Repeated API / quote-staleness (`> 5s`) / corrupt-data events** (`≥ 3` cycles in `24h` or any bad bar ingested) | **Freeze trading** (cancel open orders; escalate if position held > `6h`) | Pipeline fix + clean checksum/replay test |
| **Any gross-exposure breach `> 1.05×` or cash-conservation drift `> 1e-6 USDT`** | **Immediate halt & rollback** to last verified config/release | Unit + invariant test pass |
| **Owner manual kill-switch** | **Immediate flatten** | Written owner restart |

---

## 6. Non-Blocking Engineering Backlog Before Any Live/Paper Run

Tracked directly from [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md) and [EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md):

| ID | Status (`2026-12-25`) | Scope & Action Required Before Paper/Live Daemon |
| --- | --- | --- |
| `RT-P1-02` | **CLOSED** *(self-check; pending indep. verifier, `H-01`)* | `assert_unsealed` rejects `None`/`NaT`/`NaN`/`±inf`/`bool`/Unix-seconds (`23` cases passing). Obtain independent Statistician sign-off. |
| `RT-P1-03` | **CLOSED** *(self-check; pending indep. verifier, `H-01`)* | `snap_funding_timestamps` sets `interval_h = NaN` after quarantined rows (no `Δcalc_time` bridge). Obtain independent sign-off. |
| `RT-P1-04` | **CLOSED** *(self-check; pending indep. verifier, `H-01`)* | `compute_l2_sweep_cost` sorts levels, rejects crossed/inverted books & `bool` timestamps. Obtain independent sign-off. |
| `RT-P1-06` | **CLOSED** *(self-check; pending indep. verifier, `H-02`)* | Schedule-aware `exp_fund`, explicit slippage (`2.0 bps + 0.05·σ_1h`), flat+`trades==0`+`vol>0` mask, in-fold CV scaler + `CV_ALPHA_GRID` to `1e6` (`98/98` pytest). Obtain independent sign-off. |
| `RT-P1-07` | **CLOSED** *(self-check; pending indep. verifier, `H-01`)* | `round_portfolio_no_leverage` recomputes `floor_error_pct` on post-cap trims. Obtain independent sign-off. |
| `RT-P0-14` | **CLOSED** *(disclosed; pending indep. verifier, `H-04`)* | `recent_2026_11_top30` isolated to `oi_coverage.parquet` metadata only; zero usage in Phase 1–4. Confirm excluded from live universe loader. |
| `RT-P0-16` | **CLOSED** *(self-check; pending indep. verifier, `H-03`)* | `1,080/1,080` (`100.00%`) unsealed top-30 `1m` coverage verified (metadata-only). Keep live `1m`/`5m` fallback guard active. |
| **`RT-P4-04`** | **OPEN** | Recompute `alt5_pit_nosurv` SVA tiers from unconstrained `$10k` sizing (fixing `$100` truncation: `E_rebal(med) $95 → $246`, `Combined $0/mo $377 → $246`) and refresh against live `exchangeInfo` before any account-sizing deployment. |
| **`RT-P4-06`** | **OPEN** | Update downtime stress harness so `6h`/`24h` windows explicitly cross at least one `00:00Z` rebalance; keep `worst_24h` (`2022-11-07T21Z`, `-4.02%`) as primary risk anchor. |

*(Related operational hygiene from `RED_TEAM.md`: implement `1.02×` passive-drift trim [`RT-P2-05`], mask `8` upstream `1h` volume bars if volume features are ever added [`RT-P2-06`], monitor dynamic L2 depth beyond static tier spreads [`RT-P2-07`], and clean stale `w_ideal_exec` shadow accounting [`RT-P2-08`/`RT-P4-07`].)*

---

## 7. Mandatory 2–3 Month Paper-Trading Gate

> [!IMPORTANT]
> **Never skip straight to real money — even if the sealed Final slice PASSES.**  
> A **60–90 calendar day (`2–3 month`) live-data paper-trading gate** with simulated fills (using live REST/WS books, live `exchangeInfo`, exact `Decimal` floor rounding, VIP 0 taker fees, actual funding settlements, and the external `25%` daily-loss breaker) is a **hard prerequisite** before committing any capital.

**Exit Criteria (`all assumed` engineering gates, evaluated over `60–90` consecutive daily `00:00 UTC` rebalances):**
1. **Execution cost parity:** Realized simulated-to-book RT cost (fee + L2 VWAP sweep + observed slippage) **`≤ 1.5×`** model (`≤ 37.7 bps` RT, leaving comfortable margin below `m* = 2.554×` ≈ `64.2 bps`).
2. **Data & clock integrity:** **`0`** silent staleness bypasses (`> 5s`), **`0`** corrupt-bar ingestions, **`0`** unhandled `exchangeInfo` filter changes, and **`0`** missing funding-rate reconciliations (`Δcalc_time` exact match vs Binance settlements).
3. **Risk & accounting invariants:** **`0`** trade-time gross breaches (`> 1.0 + 1e-12`), `100%` of passive drifts `> 1.02×` trimmed cleanly, cash-conservation error **`≤ 1e-6 USDT`**, and at least one synthetic fault-injection drill passing (`-28.5%` breaker trip, `> 5s` stale quote freeze, and `6h` API disconnect recovery).
4. **Shadow reconciliation:** Paper equity curve reconciles within rounding/latency tolerance against an offline replay run over the same live-captured `1h`/`5m`/funding archive.
5. **Owner go/no-go decision:** Even after passing items `1–4`, **any real-money allocation requires separate written owner sign-off** respecting capital minimums (`$100` only viable at `$0/mo` with `~69%` order rejection; `≥ $1,200–$4,800` for `$5–$20/mo` VPS; `≥ $4,695`–`$10,000` for full `top30_pit` incl. `BTCUSDT`).
