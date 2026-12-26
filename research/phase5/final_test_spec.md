# Phase 5 Freeze Specification & Owner Unlock Protocol (`final_test_spec.md`)

**Document Owner:** Statistician  
**Status:** **FROZEN / PRE-REGISTERED** — **Final Slice (`>= 2023-12-18 00:00:00 UTC`) remains STRICTLY SEALED**  
**Freeze Date (UTC):** `2026-12-25` (`measured` session date)  
**External SHA-256 Lock:** [final_test_spec.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase5/final_test_spec.sha256)  
**Governing Verified Reports:**
- [docs/EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md)
- [docs/RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md)
- [research/phase4/verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/verification_report.md) (`26 PASS / 0 FAIL / 1 WARN`)
- [research/phase4/red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/red_team_review.md) (`0 BLOCKING / 7 NON-BLOCKING`)
- [research/phase4/phase4_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/phase4_preregistration.md) (`SHA-256: ABFA05CB...`)
- [research/phase2/phase2_round2_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md) (`SHA-256: 5DB65C34...`)
- [research/phase2/phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md) (`SHA-256: EE2BC90D...`)

> [!CAUTION]
> **STRICT SEAL COMPLIANCE:** Zero rows, zero prices, zero returns, zero plots, zero alpha stats, and zero debugging reads were performed on Purge Gap 2 or the Final slice (`>= 2023-12-18 00:00:00 UTC`, `1702857600000 ms`). Current unsealed panel max timestamp is `2023-12-17T23:00:00+00:00` (`1702854000000 ms`, `measured` [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/verification_report.md)). **This document is strictly a freeze specification and informed owner unlock protocol.**

**Number-Labeling Convention:** Every numeric value in this specification is labeled **`measured`**, **`sourced (<url/ref>)`**, or **`assumed`**.  
**Pre-Unlock Honesty Status:** **`LOW_DSR_UNVALIDATED`** (`DSR(K_nominal=216) = 6.36%` for `P1`, `6.54%` for `P2` — **FAILS** the monograph's `DSR > 50%` gate on Selection alone).

---

## 1. Frozen Primary Candidate & Secondary Comparator

### 1.1 Primary Frozen Candidate: **`P1_e6_base`** (`= E6_tsmom_volnorm_12`)

Selected under literal adherence to Phase 4 Preregistration Sec 5.3 (*"lower or matched risk"* clause, resolving `WARN 6b` in [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/verification_report.md) and `RT-P4-01` in [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/red_team_review.md)). Zero parameters may be altered before, during, or after any Final run.

| Component | Exact Immutable Frozen Specification | Label |
| --- | --- | --- |
| **Signal Family** | Pure price-based, vol-normalized multi-horizon Time-Series Momentum (`E6_tsmom_volnorm_12`). **Zero OI. Zero ML. Zero funding tilt.** | `assumed` (frozen design) |
| **Lookback Horizons `L`** | `{72, 168, 336, 720}` hours (`3d, 7d, 14d, 30d`), requiring same `contract_epoch` at `t` and `t-L` and `>= 80%` active non-frozen bars in `(t-L, t]`. | `assumed` (frozen) |
| **Volatility Estimator `vol_720`** | Causal rolling std (`ddof=1`) of non-frozen hourly log returns `r_{i,t} = ln(C_{i,t}/C_{i,t-1})` over `[t-719 .. t]`, `min_periods = 168`; annualized `sigma_ann_{i,t} = max(sigma_{i,t}(720) * sqrt(8760), 0.10)`. | `assumed` (frozen) |
| **Signal Blend (`tanh`)** | `z^(L)_{i,t} = R_{i,t}(L) / (sigma_{i,t}(720) * sqrt(L))`; `s_{i,t} = (1/4) * sum_{L in {72,168,336,720}} tanh(z^(L)_{i,t})`; raw weight `w_raw_{i,t} = s_{i,t} / sigma_ann_{i,t}`. | `assumed` (frozen) |
| **Covariance Matrix `Σ_t^{(0.10)}`** | Causal `720h` pairwise-safe sample covariance `S` (`min_periods = 24`, `NaN` off-diag → `0`, `NaN` diag → median valid var or `0.10^2/8760`), shrinkage **`λ_cov = 0.10`**: `Σ_t = 8760 * (0.90 * S + 0.10 * diag(S))`, symmetrized, min eigenvalue floored at `1e-12`. | `assumed` (frozen; crypto `ρ̄≈0.60` `sourced`: [arXiv:2412.04263](https://arxiv.org/abs/2412.04263)) |
| **Portfolio Scaling (`VolNorm`)** | Target annualized vol **`σ_target = 0.12`** (`12%/yr`); scales UP or DOWN to match `σ_target`, strictly capped at **trade-time gross leverage `<= 1.0 + 1e-12`** (`s_vol = min(0.12 / max(σ_port, 1e-8), 1.0 / max(sum|w_raw|, 1e-8))`). | `assumed` (frozen) |
| **Rebalance Cadence** | Daily at **`00:00 UTC`** only (do **NOT** shift to `01:00Z` per `RT-P4-03`). Forced closes and daily-loss breaker checked **every hour (`1h`)**. | `assumed` (frozen) |
| **No-Trade Buffer (`κ_b = 4.0`)** | `delta_{i,t} = (max(G_t, 0.05) / N_act) * clip(4.0 * c_RT_{i,t}^(1/3) * 0.12^(2/3), 0.10, 0.40)`. Execute `w_exec = w_tgt` iff `|w_tgt - w_cur| > delta` OR `w_tgt == 0` OR (`w_tgt * w_cur < 0` AND `|w_tgt| > delta`). | `assumed` (frozen; [arXiv:1204.6488](https://arxiv.org/abs/1204.6488)) |
| **Quantization & Rounding** | Exact `decimal.Decimal` `ROUND_FLOOR` step-size quantization; post-rounding trade-time `sum(|w_exec|) <= 1.0 + 1e-12`. Rejects orders below `MIN_NOTIONAL` / `min_qty`. | `assumed` (hard rule) |
| **Fill Proxy** | Post-close `5m` VWAP **`p_bar_5m`** (`t+1` `[00:01..00:05]` window equivalent after bar `t` close) with physical-range guard (`open_next_1h` fallback if outside next-1h `[low, high]`; `ohlc4_fallback` counted & flagged). | `assumed` (frozen) |
| **Execution Cost Model (`taker_1x`)** | **VIP 0 all-taker `5.0 bps/side`** (`0.0005`, `sourced`: [Binance Fee Schedule](https://www.binance.com/en/fee/feeSchedule)) + tier `half_spread_bps` (`0.25 / 1.00 / 2.00 bps` for majors / ranks `3–15` / ranks `16–30`+alts, `assumed`) + `base_slip_bps` (`1.0 / 2.0 / 2.0 bps`, `assumed`) + vol-scaled slippage **`0.05 * sigma_1h`** (`assumed`). `taker_2x` = **`2.0 ×`** all four terms. | `sourced` (fees) / `assumed` (spread/slip) |
| **External Risk Breaker** | **`-25.0%` UTC daily-loss breaker** enforced strictly outside the signal model: flattens all positions to `0`, blocks trading through `23:59Z`, resets next UTC day `00:00Z`. | `assumed` (hard rule) |
| **Passive MTM Drift Note (`RT-P2-05`)** | Between rebalances, passive MTM gross drifted to `1.0266×` on Selection (`measured`). Optional `1.02×` passive-drift trim check is **informational only** (Selection diff `+$0.20`, `2` trims, `max_gross_hourly = 1.0179×`, `measured`). | `measured` (Selection) |

**Verified Selection Anchor (`P1_e6_base`, `acct_10k_top30`, `taker_1x`, `$0/mo`, `T = 10,343h` / `1.1807 yr` / `61.57` `168h` blocks, `measured` [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/verification_report.md), [EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md)):**
- Net PnL: **`+$1,971.55`** (`+19.72%`), Ann LogG: **`+0.1524`**, Realized Vol: **`13.99%`**, Gross SR: **`+1.8646`**, Net SR: **`+1.1590`** (`95% CI [-0.5544, +2.8470]`, `L95_1s = -0.3126`), Skew `γ_3 = +1.4410`, Excess Kurt `γ_4 - 3 = 33.11` (`measured`).
- Max DD: **`10.04%`**, Baseline `P(DD>=30%, 12m)`: **`0.05%`**, **`ρ=1.0` tail-shock `P(DD>=30%, 12m)`: `2.04% (< 5%)`** (`1.35%` Pre-training, `p95 DD = 26.8%` Sel / `25.7%` Pre, `measured`).
- Turnover: **`39.13 RT/yr`**, Avg Cost: **`25.13 bps RT`**, Fees `$496.32`, Spread `$135.91`, Slippage `$614.82`, Funding received `+$102.89`, `rounding_drag` `-$95.84` (`RT-P2-08`/`RT-P4-07`), `conservation_err <= 1.160e-10 USDT` (`measured`).
- **`taker_2x`:** **`+$683.84`** (`LogG = +0.0560`, `NSR = +0.4686`, `DD = 14.01%`, `P(DD>=30%) = 0.81%`, `avg_cost = 50.29 bps RT`); break-even multiplier **`m* = 2.554×`**; `taker_3x`: **`-$481.06`** (`measured`).
- **`maker_70` (info only):** **`+$2,808.06`** (`NSR = +1.57`, `assumed` `70%` fill / `2.0 bps` adverse sel).
- **Risk Caveats (`RT-P4-01/02/06`):** Under compounded `2× costs + ρ=1.0 |z|>2.0`, `P1` hits **`7.50%`** DD-30% (`15.15%` at `1.5×` shock scale, `measured`). Worst `-30%` 1h flash crash is **`-5.52%`** at `argmax G_long` (`2023-10-17T03:00Z`) and **`-10.82%`** at **`argmax G_net` (`2023-10-24T00:00Z`)** (`+30%` squeeze: `-10.80%`, `measured`). The `25%` daily breaker protects against catastrophic intraday crashes, **not** multi-week grind drawdowns (`min 24h` in `rr_tail = -6.33%`, worst rolling `24h` downtime `2022-11-07T21:00Z = -4.02%`, `measured`).

### 1.2 Secondary Comparator ONLY (NOT Recommended as Primary): **`P2_e6_volcal_pretrain`** (`σ* = 0.20`)

Identical to `P1_e6_base` except **`σ_target* = 0.20`** (selected on Pre-training grid `{0.08..0.20}`, hitting the **upper grid edge**). **Explicitly NOT recommended as primary** because it buys noise-level Sharpe upside with dramatically worse tail risk (`RT-P4-01`, `measured`):

| Metric (`acct_10k_top30`, `taker_1x`, Selection) | **`P1_e6_base` (`σ = 0.12`, PRIMARY)** | `P2_e6_volcal_pretrain` (`σ* = 0.20`, SECONDARY) | Delta / Verdict (`measured`) |
| --- | ---: | ---: | --- |
| Net PnL / Ann LogG | `+$1,971.55` / `+0.1524` | `+$3,298.25` / `+0.2414` | `+0.0890` (`P(Δ>0) = 85.6%`) |
| Net SR (`95% CI`) | **`+1.1590`** (`[-0.55, +2.85]`) | `+1.1726` (`[-0.51, +2.88]`) | **`+0.0136`** (`P(Δ>0) = 56.3%`, noise) |
| Realized Vol / Turn | `13.99%` / `39.13 RT/yr` | `22.80%` / `54.89 RT/yr` | `1.63×` vol, `1.40×` turnover |
| **Max DD** | **`10.04%`** | **`15.43%`** | **`+5.39 pp` worse** |
| Baseline `P(DD>=30%, 12m)` | **`0.05%`** | **`3.15%`** | **`63×` higher** |
| **`ρ=1.0` Tail `P(DD>=30%, 12m)`** | **`2.04% (< 5%)`** | **`23.65% (>> 5%)`** *(Pre: `23.75%`)* | **`4.7×` OVER `5%` cap (`11.6×` higher)** |
| `max_gross_exposure_hourly` (MTM) | `1.0266×` | **`1.0901×`** *(overall `1.0911×`)* | Higher passive leverage drift |
| `-30%` 1h Crash (`argmax G_long` / `G_net`) | **`-5.52%` / `-10.82%`** | **`-11.63%` / `-17.98%`** | `159.5d` vs `7.0d` recovery (`G_long`) |
| Worst `24h` Downtime (`2022-11-07T21:00Z`) | **`-4.02%`** | **`-6.66%`** | `1.66×` worse |
| `DSR(216)` / `DSR(223)` / `PSR(1)` | `6.36%` / `6.23%` / `89.79%` | `6.54%` / `6.41%` / `90.06%` | `+0.18 pp` (both `LOW_DSR_UNVALIDATED`) |
| `$100 alt5_pit_nosurv` (`NSR` / `MaxDD`) | **`+1.00` / `6.74%`** | `+0.77` / `18.00%` | `P1` dominates on `$100` |
| `$10k alt5_pit_nosurv` (`NSR` / `MaxDD`) | **`+0.542` / `17.64%`** | `+0.527` / `27.98%` | `P1` dominates on `alt5_nosurv` |

---

## 2. Removed Components That Did NOT Earn Their Place

Every component below is **excluded** from the frozen Final-slice system (`measured` Selection results, `acct_10k_top30`, `taker_1x`, [EVIDENCE.md](file:///c:/Users/lgtm/Documents/trade/docs/EVIDENCE.md), [RED_TEAM.md](file:///c:/Users/lgtm/Documents/trade/docs/RED_TEAM.md)):

| Removed Component | Phase | Key Empirical Reason for Removal (`measured`) |
| --- | :---: | --- |
| **Open Interest (`OI`)** | Phase 0 | `51.54%` Pre-training missing (`11/11` `ETH`+early-2021 majors start `2021-12-01`; `BTC 2020-09-01` duplicate rows). Owner decision: excluded. |
| **`E2_csmom`** | P2 R1 | **KILLED:** `-$631.16` (`-6.31%`), `LogG=-0.0552`, `NSR=-0.44`, `DD=16.64%`, `DSR(63)=0.004`. Failed OOS after Pre-train `+$986.02`. |
| **`E3_funding_carry`** | P2 R1 | **KILLED:** `-$592.71` (`-5.93%`), `LogG=-0.0517`, `NSR=-0.46`, `DD=12.84%`, `DSR(63)=0.003`. Price leg + `$894.15` costs wiped `+$1,022.79` funding. |
| **`E4_post_liq_reversal`** | P2 R1 | **KILLED:** `-$5,998.17` (`-59.98%`), `LogG=-0.7757`, `NSR=-1.53`, `DD=67.85%`, `P(DD>=30%)=98.88%`, `Turn=235.8/yr`, `DSR(63)=0.000`. |
| **`E7_slow_trend_gated_carry`** | P2 R2 | **KILLED:** `-$1,216.26` (`-12.16%`), `LogG=-0.1098`, `NSR=-0.94`, `DD=12.69%`, `DSR(99)=0.000`. Failed OOS after Pre-train `+$1,650.03`. |
| **`M1_ridge_14` / `M2_ridge_18`** | P3.1 | **FAIL Gate 3A (`C1/C2/C3` all FAIL):** `M1 -$1,631.43` (`NSR=-1.0373`, `IC=+0.00481`, `alpha=inf` on `54/62` `h=24` & `62/62` `h=4` refits); `M2 -$1,198.60` (`NSR=-0.7213`, `IC=-0.02191`, `taker_2x -$2,030.65`). Trailing 2022 bear intercept poisoned predictions (`RT-P3-01`); counterfactual `int=0` still fails `2×` and `E6`. |
| **`M3_lgbm_14` / `M4_lgbm_18`** | P3.1 | **FAIL Gate 3A (`C1/C2/C3` all FAIL):** `M3 -$2,027.16` (`NSR=-1.3630`, `ΔPB=-0.000679`, `taker_2x -$3,141.40`); `M4 -$731.07` (`NSR=-0.4006`, `ΔPB=-0.000614`, `taker_2x -$2,233.34`, `OOS-Train` PB gap `+0.002752`). |
| **Stage 3.2 Transformer Suite** | P3.2 | **NOT trained (hard stop):** hourly continual learning, weekly from-scratch training, replay buffer, EMA slow copy, and CMA-ES position rule were gated behind Stage 3.1 Gate 3A (which `0/4` ML models passed). |
| **`P3_e6_e9b_blend`** | P4 | Dominated by `P1`: `+$1,654.60` (`NSR=+0.9917`, `DD=13.62%`, `DSR(216)=4.39%`), `P(ΔLogG>0 vs P1)=23.8%`, sleeve wt corr `+0.901`. |
| **`P4_e6_e1b_blend`** | P4 | **FAIL Gate (`taker_2x`):** `+$639.67` (`NSR=+0.4372`, `DD=18.83%`), `taker_2x -$1,169.28` (`LogG=-0.1053`), `ρ=1` tail `26.73%`, `DSR(216)=1.07%`. |
| **`P5_e6_e9_blend`** | P4 | **FAIL Gate (`taker_2x`):** `+$1,052.43` (`NSR=+0.6852`, `DD=13.81%`), `taker_2x -$42.11`, `ρ=1` tail `9.68%`, `DSR(216)=2.08%`, weekday `ΔNSR=0.855` (`RT-P4-07`). |

*(Also retained strictly for historical record, not promoted: `E6b_skew_asym_tsmom` dominated by `E6` [`ΔLogG=-0.0672`, `taker_2x -$99.33`]; `E8_trend_carry_riskparity` dominated by `E6` [`ΔLogG=-0.0550`, `taker_2x -$64.47`]; `E9_e6_weekly_rebal` [`32.9×` weekday luck, `NSR=+0.39`]; `E9b_e6_slow_horizons` [fails R3 bar vs `E6`, `NSR=+0.83`].)*

---

## 3. Exact Pre-Registered Single-Run Final-Slice Test

- **Final Window:** **`2023-12-19 00:00:00Z → 2026-11-30 23:00:00Z`**, inclusive (`25,872` raw hours; **`2.951 yr`** at `8,766 h/yr` / **`2.953 yr`** at `8,760 h/yr`; **`154.0` exact `168h` blocks**, `measured` calendar arithmetic).
- **Purge Gap 2 (EXCLUDED):** `2023-12-18 00:00:00Z → 2023-12-18 23:00:00Z` (`24h` gap + `25h` open-time buffer, `RT-P0-05`).
- **Causal Warmup Allowed:** Prior unsealed data `< 2023-12-18 00:00:00Z` may feed rolling `720h` signal/vol/cov buffers cleanly across Gap 2 **only** for strictly causal feature initialization (zero Final parameter fitting, zero target leakage, zero PnL credited before `2023-12-19 00:00Z`).
- **Locked Seeds (`assumed`):** `SEED_P5_FINAL_BOOT = 20260501`, `SEED_P5_FINAL_MC = 20260502` (via `numpy.random.SeedSequence`).
- **Zero Post-Hoc Changes:** If any parameter, data filter, baseline, cost term, or pass gate is modified after viewing **any** Final-slice output, **the Final slice is permanently invalidated**.

### 3.1 Mandatory Data Ingestion & Hygiene Rules (No Silent Deviations)

Enforce **all** remediated Phase 0–4 data rules identically on Final (`2023-12-19..2026-11-30`):
1. **`RT-P0-01` (`TRADIFI_PERPETUAL`):** Partition strictly by `ym < ei_onboard_ym` so pre-TradFi crypto collisions are preserved and pure `TRADIFI_PERPETUAL` tickers remain excluded.
2. **`RT-P0-02` & `RT-P0-10` (Causal Universe & Recency):** Causal trailing-30d `vol>0`, `eligible_ge_60d_active`, paired with **`k <= 3d` recency** (prevents dead post-delisting phantoms like `ALPACA 2025-05` from entering `top30_pit`). Patch any known missing `1h` bars via Binance `daily/klines/` archive without interpolation.
3. **`RT-P0-03` & `RT-P2-03` (`alt5_pit_nosurv`):** Symmetric historical/price-based filter with **zero** retroactive `2026-12-24` live-survivorship bans; exact `Decimal` `ROUND_FLOOR` step quantization.
4. **`RT-P0-04` (`(symbol, contract_epoch)`):** Split epochs on `>= 24h` halts, `*SETTLED` renames, and contract migrations; forced taker close on epoch exit; **`1,440h` active-bar burn-in** (not calendar hours, `RT-P1-01`). Zero cross-epoch returns/targets.
5. **`RT-P0-05` (`25h` buffer):** Apply canonical split boundaries from [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py).
6. **`RT-P0-06/07/08` (Costs, Depth & Conservation):** `costs.py` `taker_1x` / `taker_2x` (plus `maker_70` info only); `conservation_error_usdt <= 1e-9` USDT on every sim (`RT-P0-08`); trade-time gross `<= 1.0 + 1e-12`; external `25%` UTC daily-loss breaker.
7. **`RT-P0-09` (Funding Integrity):** `±1,000 ms` `calc_time` snapping; derive `interval_h` strictly from **`Δcalc_time`** (never CSV column, never bridging quarantined rows per `RT-P1-03`); mask missing funding months as `NaN` (`tradable=False`, zero zero-fills).
8. **`1h` + `5m` VWAP + Physical Range Guard:** Compute `p_bar_5m` from `klines/5m/` (fallback to `open_next_1h` if outside next-1h `[low, high]`; flag/count `ohlc4_fallback` and `vol==0` fallbacks). Log upstream `1h` volume anomalies (`RT-P2-06`; `E6` ignores `1h` volume).
9. **Hard Frozen-Bar Masking (`RT-P0-05`/`RT-P0-10`):** Explicitly mask **`2024-10-28 20:00Z`** (`42/42` audited zips `vol==0, O==H==L==C, trades==0`, `measured`), **`AIAUSDT` `2025-12`** (`491` frozen bars, `measured`), and **every** bar matching `O==H==L==C & trades==0` (even when `vol > 0`, `RT-P1-06c`) — zero fake zero returns, zero entries into frozen bars.
10. **`RT-P2-01` & `RT-P2-02` (No Universe/Next-Bar Peeking):** Merge any daily kline patches into monthly universe construction; strictly decouple bar `t` trade decisions from realized `t → t+1` halt/gap liquidation handling.

### 3.2 Mandatory Baselines & Shadow Diagnostic Policy

- **`P0_no_trade`:** Always flat (`w = 0`, `0%` return, `0%` DD, `$0` costs). Null capital-preservation baseline.
- **`E5_mom_plus_funding`:** Exact frozen simple momentum + funding rule ([phase2_preregistration.md Sec 4.6](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md#L211-L227)): `50%` `tanh(R(168) / (vol_720 * sqrt(168)))` + `50%` `-sign(F_bar(168))` (`|F_bar| >= 5%/yr` dead-band), `sigma_target = 0.12` vol cap, daily `00:00Z`, buffer `0.05 / N_active`, same execution/costs/breaker.
- **Excluded from Live Trading — Linear (`M1/M2` Ridge) & LightGBM (`M3/M4`):** Both failed Phase 3 Stage 3.1 Gate 3A on **all 3 criteria** (`C1/C2/C3`, negative Selection PnL `-$731` to `-$2,027`, `measured`), so they are **NOT** trading candidates and are **NOT** part of any Final pass gate. *(An optional, strictly non-gating frozen shadow diagnostic may be logged separately if the owner explicitly requests it; zero impact on Pass/Fail.)*
- **Secondary Comparator (Reported, Non-Gating):** `P2_e6_volcal_pretrain` (`σ* = 0.20`) reported alongside `P1_e6_base` for transparency only; it does **not** alter `P1`'s Pass/Fail verdict.

### 3.3 Statistical Power Analysis (`Final` vs `Selection`, `measured` arithmetic)

| Sample Window | Nominal Hours `T` | Years (`8,760 h/yr`) | `168h` Blocks | `SE_iid` (`1/√yr`) | `SR_crit` (1-s `α=0.05`) | **`MDE_80%`** (1-s `α=0.05`) | Non-Normal `SE` / `MDE_80%` (`P1` `γ_3=+1.44, γ_4=36.1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Selection | `10,343` | `1.1807` | `61.57` | `0.9203` | `1.5138` | `2.2883` | `0.9127` / `2.2695` |
| **Final (raw)** | **`25,872`** | **`2.9534`** *(2.9514 at 8,766)* | **`154.00`** *(2.50× Sel)* | **`0.5819`** | **`0.9571`** | **`1.4468`** | **`0.5771` / `1.4349`** |
| Final (ex-25h) | `25,847` | `2.9506` | `153.85` | `0.5822` | `0.9576` | `1.4475` | — |

- **Statistical Power (1-sided `α = 0.05`, i.i.d. normal benchmark, `measured` arithmetic):**
  - True `SR = 0.50`: Selection **`13.5%`** → Final **`21.6%`**
  - True `SR = 0.80`: Selection **`21.9%`** → Final **`39.4%`**
  - True `SR = 1.00`: Selection **`28.8%`** → Final **`52.9%`**
  - True `SR = 1.16` (Selection point est.): Selection **`35.0%`** → Final **`63.6%`**
  - True `SR = 1.45`: Selection **`47.2%`** → Final **`80.2%`**
- **Interpretation:** Final has **`2.50×`** more independent `168h` blocks than Selection (`154.0` vs `61.57`), slashing `MDE_80%` from **`2.29` → `1.45`**, yet remains only **`~64%` powered** even if true net Sharpe equals `1.16`. **A null/borderline Final result is a plausible, honest outcome — never relax the gate.**

### 3.4 Exact One-Shot Final Pass Gates (`P1_e6_base`, `acct_10k_top30`)

**`P1_e6_base` passes Final validation IFF ALL `5` gates pass simultaneously (ONE SHOT — changing any gate after viewing Final invalidates Final):**

| Gate # | Exact Pre-Registered Pass Criterion | Parameters / Sub-Windows |
| :---: | --- | --- |
| **G1** | **One-sided `95%` `168h` circular block-bootstrap lower bound of Final `net_sharpe > 0.0`** (`taker_1x`, Selection-free Final returns). | `B = 10,000`, `L = 168h`, `SEED_P5_FINAL_BOOT = 20260501`, `L95 = 5th percentile > 0.0`. Report exact `p`-value & two-sided `95%` CI. |
| **G2** | **Final `net_log_growth_ann > 0.0` under `taker_1x` AND `> 0.0` under `taker_2x` (doubled costs).** | Also report `taker_3x` & exact break-even cost multiplier `m*` (and `maker_70` informational only). |
| **G3** | **Beats `E5_mom_plus_funding` AND annual consistency:** Final `net_log_growth_ann(P1) > net_log_growth_ann(E5_vol_matched)` **AND** Final `net_log_growth_ann(P1, taker_1x) > 0.0` in **`>= 2 of 3`** annual sub-windows (`Y1, Y2, Y3`). | `E5_vol_matched`: ex-ante `VolNorm(0.12)` (and also report unscaled raw `E5`!). Sub-windows (`25,872h` total, `measured`): **`Y1`**: `2023-12-19 00:00Z → 2024-12-12 23:00Z` (`8,640h`, `360d`); **`Y2`**: `2024-12-13 00:00Z → 2025-12-07 23:00Z` (`8,640h`, `360d`); **`Y3`**: `2025-12-08 00:00Z → 2026-11-30 23:00Z` (`8,592h`, `358d`). |
| **G4** | **Final tail drawdown bound:** Simulated **`P(DD >= 30.0%, 12m) < 5.0%`** (`taker_1x`, `10,000`-path `168h` block bootstrap, `8,760h`, `25%` daily-loss breaker active, `SEED_P5_FINAL_MC = 20260502`). | **Both** base bootstrap **AND** `ρ = 1.0` synchronized tail-shock (`|z_mkt| > 2.0`) `P(DD>=30%, 12m)` **MUST** be documented side-by-side (`p95 DD`, breaker trip rate, `argmax G_net` `-30%` crash, `worst_24h` downtime). |
| **G5** | **Independent Account-Size Feasibility Reporting (Separate Tracks — Zero Cross-Reuse):** Full USDT & `%` reports (`net_pnl_usdt`, `net_return_pct`, `net_log_growth_ann`, `net_sharpe`, `MaxDD`, `% rejected min_notional`, `rounding_drag`, `conservation_err <= 1e-9`) across **ALL `3` tracks** and **ALL `5` fixed infra tiers (`$0/$2/$5/$10/$20/mo`, `assumed`)**. | **`100 USDT`** (`alt5_pit_nosurv`, `$0/mo` PC only flagged separately from paid VPS); **`1,000 USDT`** (`top30_pit`); **`10,000 USDT`** (`top30_pit`). Recompute `alt5_pit_nosurv` SVA from **unconstrained `$10k` sizing** (`RT-P4-04`: Selection corrected `E_rebal=$246`, `Combined $0/mo=$246` vs truncated `$95`/`$377`, `measured`). |

- **Additional Final Diagnostics (Non-Gating, Mandatory):** Report `DSR(K_final = 1)` (= `PSR` on Final), conservative `DSR(K_nominal = 216)` using Final `var_sr_hourly` and Selection `var_sr_hourly`, `10k`/`1k`/`100` `tx` & funding breakdowns, `max_gross_exposure_hourly` (`MTM`), `p_bar_5m` fallback rates, and frozen-bar counts.

---

## 4. Honest DSR Pre-Unlock Warning (`LOW_DSR_UNVALIDATED`)

Verified independently from [research/trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) (**`2,997`** data rows = `2,511` entering + `486` `phase4_portfolio`, `0` duplicates, `0` sealed rows, `measured` [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/verification_report.md)):

| Candidate (`acct_10k_top30`, `taker_1x`, Selection) | `DSR(K_nom = 216)` | `DSR(K_w_grid = 223)` | `PSR(K = 1)` | Hurdle `SR_0_ann` (`216` / `223`) | `var_sr_hourly` | Honesty Status |
| --- | ---: | ---: | ---: | :---: | ---: | --- |
| **`P1_e6_base` (`σ = 0.12`, PRIMARY)** | **`6.36%`** | **`6.23%`** | **`89.79%`** | **`+2.5514` / `+2.5609`** | `9.542695e-05` | **`LOW_DSR_UNVALIDATED`** |
| `P2_e6_volcal_pretrain` (`σ* = 0.20`, SECONDARY) | **`6.54%`** | **`6.41%`** | **`90.06%`** | `+2.5514` / `+2.5609` | `9.542695e-05` | **`LOW_DSR_UNVALIDATED`** |

- **Sensitivity checks (`measured`, `RT-P4-05`, [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase4/red_team_review.md)):**
  - Excluding killed `E4` (`var_sr_hourly = 8.545e-05`): `DSR(216) = 8.45%` (`P1`) / `8.68%` (`P2`).
  - Restricting variance strictly to `10k taker_1x` excl. `E4` (`7.426e-05`): **`11.58%` (`P1`) / `11.87%` (`P2`)**.
  - At entering Phase 3 empirical `K_eff_all = 8.44` (`K=9`, noting Phase 3 ML returns were not persisted): `39.99%` (`P1`) / `40.57%` (`P2`).
  - Even with **zero multiple testing (`K = 1`)**, Selection `PSR` is **`89.79%` (`P1`) / `90.06%` (`P2`)** (`< 95%`!).
- **Monograph Gate Note:** **Under the monograph's own `DSR > 50%` gate (Sec 10.1), Selection alone does NOT pass `DSR > 50%` at `K_nominal = 216`.** After `216` cumulative sanitized Selection trials, there is roughly a `~6%–12%` deflated probability that `P1_e6_base` possesses a true Sharpe exceeding the maximum expected noise Sharpe.
- **Note on `DSR(216)` vs `G1` on Final:** If `P1` merely repeated `NSR = +1.159` on Final (`25,872h`) against the fixed hourly `SR_0_ann(216) = +2.5514` hurdle, `DSR(216)` would still be `0.79%` (even though `PSR(K=1)` rises to `97.77%`, `measured` arithmetic). Therefore `G1` evaluates the **pre-registered single-shot out-of-sample hypothesis `H_0: SR_final <= 0`** (`L95_1s > 0.0`) on untouched data, while `DSR(216)` remains permanently disclosed alongside it as prior selection-bias context.

### Explicit Informed Owner Decision Options (Required BEFORE Any Unlock)

| Option | Action | What It Accepts / Trades Off |
| :---: | --- | --- |
| **(A)** | **Unlock Final ONCE** (`2023-12-19 → 2026-11-30`) and run this exact frozen spec for a definitive `2.95`-yr out-of-sample verdict. | **Explicitly accepts** `DSR(216) = 6.36% < 50%` prior risk and burns the sealed Final slice **permanently** (`1` shot only). Best if owner wants an immediate historical falsification verdict. |
| **(B)** | **Keep Final SEALED** and run **`3–6` months of live paper trading** forward from **`2026-12`** onward (zero real money, real-time fills/slippage/funding logs). | Preserves Final untouched; tests real-world execution, latency, and post-2026 regime live; slower (`3–6 mo` ≈ `0.25–0.50 yr`, low statistical power). |
| **(C)** | **Stop cleanly** with conclusion: **`"no sufficiently validated edge at 100 USDT paid-VPS / conservative DSR"`**. | Zero capital/time risk. `$100 alt5_pit_nosurv` already loses across **all** paid VPS tiers (`P1 -$18.93` at `$2/mo` to `-$273.96` at `$20/mo`, `measured`). Valid, successful research outcome. |

---

## 5. Exact Single-Run Unlock Procedure & Hash Verification

**Do NOT execute any step below unless the owner explicitly signs off Option (A) in writing.**

### Step 1 — Prerequisite SHA-256 Lock Verification (ALL `7` Locks Must Match Byte-for-Byte)

Run in PowerShell before touching any Final-slice file:

```powershell
$locks = @(
  "research\phase1\phase1_preregistration.sha256",
  "research\phase2\phase2_preregistration.sha256",
  "research\phase2\phase2_round2_prereg.sha256",
  "research\phase2\phase2_round3_prereg.sha256",
  "research\phase3\phase3_preregistration.sha256",
  "research\phase4\phase4_preregistration.sha256",
  "research\phase5\final_test_spec.sha256"
)
foreach ($lf in $locks) {
  $line = (Get-Content $lf -Raw).Trim()
  $expected, $fname = $line -split '\s+', 2
  $target = Join-Path (Split-Path $lf -Parent) $fname.Trim()
  $actual = (Get-FileHash -Algorithm SHA256 $target).Hash
  if ($actual -ne $expected) { throw "HASH MISMATCH: $target ($actual != $expected)" }
  Write-Output "OK  $actual  $target"
}
```

Expected prerequisite digests (`measured` from disk):
- `phase1_preregistration.md`: `DAFD9D858B472AB5CAA08C8FB4C2F8B4747384546CC6CA1A92DAAA83E1AF9520`
- `phase2_preregistration.md`: `EE2BC90DAD5EA8085E7D9E137354BABD22412E2CD1380B5A40E6C2AFE7CD9E2B`
- `phase2_round2_prereg.md`: `5DB65C34CC875B7D2F711E5E93AA030C82BC94FDACB34DAA94196276399CAE7F`
- `phase2_round3_prereg.md`: `1EC5B253C33793C9DF311D8CE1DE122EC869A0363C3761AED201CB8F54806C65`
- `phase3_preregistration.md`: `421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C`
- `phase4_preregistration.md`: `ABFA05CBD9CB80F03EDE8E4FFFBF94B4A7FE408CBD64661236D963970EB30712`
- `final_test_spec.md`: *See [final_test_spec.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase5/final_test_spec.sha256).*

### Step 2 — Clean State, Ledger Check & Single-Run Guardrails

1. **Clean repository state:** Confirm `git status` is clean (or record exact commit hash / untracked checksum manifest) and verify `research/trials.parquet` has **exact `2,997` data rows** (`2,998` lines incl. header) and `0` existing `phase5_final*` or `slice == final` rows (`measured` entering state).
2. **Pre-run owner unlock token:** Record owner's written timestamped authorization for Option (A) acknowledging `LOW_DSR_UNVALIDATED` (`DSR(216) = 6.36%`) in `docs/DECISIONS.md` **before** unlocking `splits.py` via an explicit one-shot flag (`--unlock-final-once --owner-consent-date <YYYY-MM-DD>` — never modify default `SealedSliceError` behavior!).
3. **Dry-run data-hygiene check (metadata only where possible):** Verify Final archive checksums, `2024-10-28 20:00Z` & `AIAUSDT` frozen-bar masks, `RT-P0-01..10` & `RT-P2-01..03` compliance, and `0` NaN-filled-with-zero funding intervals **without** computing or printing any PnL/returns before the single run executes.
4. **Execute EXACTLY ONCE:** Run the frozen evaluator for `{P0_no_trade, E5_mom_plus_funding, E5_vol_matched, P1_e6_base, P2_e6_volcal_pretrain[secondary]}` × `{acct_10k_top30, acct_1k_top30, acct_100_alt5_nosurv}` × `{taker_1x, taker_2x, maker_70[info]}` with locked seeds `20260501` / `20260502`. Save immutable raw JSON + report + SHA-256 hash immediately.
5. **Append to `research/trials.parquet`:** Append all Final rows verbatim under **`phase = phase5_final_ONCE`**, **`slice = final`** using the exact `9`-metric schema (`net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running`). **Never** reset `K_nominal`, never delete or overwrite prior rows.
6. **Independent Verification (Author ≠ Verifier):** The Statistician (or non-author verifier) independently replays Final outputs from raw data, checks `conservation_err <= 1e-9`, `trade-time gross <= 1.0 + 1e-12`, all `5` pass gates (`G1`–`G5`), and `.sha256` integrity.
7. **Post-Run Lockout (NO TUNING):** Regardless of PASS or FAIL, **STOP**. Never tune parameters, swap `P1 ↔ P2`, change rebalance hour, drop sub-windows, or rerun Final with altered logic. If `P1` **FAILS** any of `G1`–`G4`, record **`"Final out-of-sample test FAILED — no deployable edge found"`** and close the research cycle cleanly.
