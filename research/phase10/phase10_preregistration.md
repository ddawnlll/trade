# Phase 10 Pre-Registration — Orthogonal Cross-Sectional Funding Carry & Basis Harvesting (`C1_carry72_cs`, `C2_carry168_cs`), Trend+Carry Combinations (`C3_ortho_n4_carry`, `C4_ortho_m10b_carry`) & Small-Account `Top-K=3` Concentration

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 10 Selection evaluation executes  
**Lock Date (UTC):** `2026-12-26` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase10/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) *(read-only entering baseline; append only after Phase 10 completes and passes all mandatory pre-run tests)*  
**Governing & Input Documents:**
- Pre-Training Trade-Loss Forensics & Orthogonal Screening: [trade_loss_forensics_pretrain.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/trade_loss_forensics_pretrain.md) (**strictly Pre-training `2021-01-01..2022-10-09 22:00Z` ONLY — zero Selection reads, zero Final reads**)
- Phase 9 Pre-Registration & Independent Verification: [phase9_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.md), [phase9_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.sha256), [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/verification_report.md)
- Split & Seal Guard Module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction Cost Module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 10 evaluates **exactly `16` locked variants** (`4` orthogonal families × `4` leverage tiers `{1×, 2×, 5×, 8×}`) — **zero** Selection peeking, **zero** hyperparameter tuning on Selection, **zero** Open Interest (`OI`) features globally, **zero** live orders/exchange keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is labeled **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No Phase 10 family clears `P10-1X` / `P10-ORTHO-GAIN` / `P10-10PCT-10K` / `P10-10PCT-100`; no tradable edge improvement found"* is a valid, successful scientific outcome. Never weaken a gate post-hoc.

---

## 1. Motivation (Strictly Pre-Training Forensics — Zero Selection Reads)

Pre-training (`2021-01-01 00:00Z .. 2022-10-09 22:00Z`) trade-loss forensics ([trade_loss_forensics_pretrain.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/trade_loss_forensics_pretrain.md), all figures `measured`) isolated four primary loss leaks in existing trend models (`E6_1x`, `N4_1x`, `E6_100_2x`):

1. **Structural LONG funding bleed:** `E6_1x` paid **`-$513.14`** net funding (`-$517.62` longs / `+$4.48` shorts); `N4_1x` paid **`-$467.02`** (`-$470.03` longs / `+$3.01` shorts). On `$100 alt5_pit_nosurv` (`E6_100_2x`), longs lost `-$11.21` vs shorts `+$25.46`.
2. **`signal_flip` whipsaw churn:** On `E6_1x`, `1,777` direct zero-crossing flips (`65.8%` of episodes) lost `-$815.09` (`WR 22.2%`, Cost `-$865.35`) vs `signal_flat` exits earning `+$2,326.76` (`WR 33.9%`). On `$100`, flips had `6.2%` WR (`-$24.79`).
3. **Vol-spike exhaustion & weak-signal churn:** Entering when `vol_exp = σ_24 / σ_720 > 1.6` lost `-$95.91` on `N4_1x` and `-$11.51` (`WR 16.7%`) on `$100 E6`. Weak signals (`|s| < 0.20`) comprised `54.8%` of `E6` episodes (`Cost -$570.54`) and `73.4%` of `N4` episodes (`Cost -$591.01`).
4. **`$100` `min_notional` dust rejection:** On `$100 alt5_pit_nosurv`, **`59.4%`** of order attempts (`1,567 / 2,637`) were rejected below Binance's `$5.05` `min_notional` floor (`sourced`: Binance USD-M Futures trading rules; `measured` rejection count).

Pre-training screening of `5` orthogonal families (`F1_xsmom`, `F3_xsrev24h`, `F4_hyst`, `F5_idio_mom`, and Carry) killed momentum/reversal/hysteresis alternatives and advanced **Cross-Sectional Funding Carry + Basis Harvesting**:
- **`Carry72_CS`** (`C1`): `+$4,374.85` (`LogG +0.2047`, `NSR +1.784`, Fund `+$1,806.11`, DD `12.11%`, Turn `26.6/yr`, **`Corr(E6) = +0.293`**, `2× LogG +0.1255`, `measured` Pre-train).
- **`Carry168_CS`** (`C2`): `+$3,592.38` (`LogG +0.1732`, `NSR +1.530`, Fund `+$1,665.12`, DD `14.27%`, Turn `16.3/yr`, **`Corr(E6) ~ +0.29`**, `2× LogG +0.1244`, `measured` Pre-train).
- **`Combo_N4_C168CS`** (`C3` pre-screen): `+$4,261.25` (`LogG +0.2003`, `NSR +1.676`, Gross SR `+2.036`, Fund `+$422.00`, DD `9.47%`, `2× LogG +0.1398`, `measured` Pre-train).
- **`$100 alt5_pit_nosurv` `Top-K=3` concentration (`Combo_TopK3`)**: cut order rejections from `1,567` (`E6_base`) / `1,191` (`Combo` no Top-K) to **`541`** (`-65.5%`), raising `5×` Pre-train net PnL to `+$154.53` (`+4.49%/mo`, `SR +1.26`, DD `35.3%`, `measured` Pre-train).

**Critical Pre-Registered Risk Hypothesis:** `2021` Pre-training exhibited elevated retail bull-market funding rates; **`2022-10 .. 2023-12` Selection had compressed/lower funding rates**. Phase 10 tests **blindly out-of-sample** whether `C1–C4` retain positive carry/diversification edge under lower-funding regimes.

---

## 2. Immutable Splits, Hard Seal, Seeds & Entering Anchors

### 2.1 Canonical Splits (from [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py))

| Slice | Role in Phase 10 | Start `open_time` (UTC, incl.) | End `open_time` (UTC, incl.) | Hourly Bars (`measured`) | Exact Timestamp Bound (ms UTC) |
| --- | --- | --- | --- | ---: | --- |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00Z` | `2020-12-31 23:00Z` | `744` | Pre-window history |
| **Canonical Pre-train** | Forensics & orthogonal screening ONLY (already completed; zero ML fitting in `C1–C3`) | `2021-01-01 00:00Z` | `2022-10-09 22:00Z` *(last valid `h=24`)* | `15,527` (`15,552` raw to `10-10 23:00Z`) | `1609459200000 .. 1665352800000` (`end 1665442800000`) |
| **Canonical Purge Gap 1 (`PG1`)** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00Z` | `2022-10-11 23:00Z` | `24` | `1665446400000 .. 1665529200000` |
| **Canonical Selection (OOS)** | **Blind OOS evaluation ONLY & `trials.parquet` append** (`14.17 mo` / `1.1807 yr`) | `2022-10-12 00:00Z` | `2023-12-16 22:00Z` *(last valid `h=24`)* | `10,343` valid `h=24` (`10,368` raw) | `1665532800000 .. 1702764000000` |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00Z` | `2023-12-18 23:00Z` | `24` | **`SEALED_CUTOFF_MS = 1702857600000`** (`2023-12-18T00:00:00Z`) |
| **Canonical Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00Z` | — | `25,872` | `>= 1702857600000` (**FORBIDDEN**) |

- **Hard seal invariant (`assert_unsealed()`):** Every loader, signal builder, evaluator, forensics script, and NautilusTrader harness **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` (`1702857600000`). Any access `>= 1702857600000` raises `SealedSliceError`.
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Under cross-coin correlation `ρ = 0.7` (`assumed`), cross-sectional `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 10,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (`alt5_pit_nosurv` zero-2026 survivorship), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, `RT-P6-07` unified `active_nf` mask, same-epoch contract isolation (`contract_epoch`), and **zero Open Interest (`OI`)** globally.

### 2.2 Immutable Phase 10 Seeds (`assumed` locked constants)

```text
SEED_P10_BOOT  = 20261011   # B = 10,000, L = 168h circular block bootstrap
SEED_P10_MC_DD = 20261012   # 10,000 paths, P(DD >= 30%, 12m) MC (base & rho=1.0)
```

- **Bootstrap & MC RNG:** `numpy.random.SeedSequence(SEED_P10_BOOT)` for all **`B = 10,000`** `168h` circular block-bootstrap CIs and paired tests; `numpy.random.SeedSequence(SEED_P10_MC_DD)` for all **`10,000`-path** `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock, `-25.0%` UTC daily-loss breaker active).
- **Zero ML randomness for `C1–C3`:** `C1_carry72_cs`, `C2_carry168_cs`, and `C3_ortho_n4_carry` are deterministic closed-form signals with **zero** trainable ML parameters. `C4_ortho_m10b_carry` consumes the frozen, locked Phase 9 3-seed mean signal and causal `risk_mult` from `signals_phase9.npz` (zero retraining, zero seed selection).

### 2.3 Verified Entering Selection Anchors (`measured` from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

| Track | Anchor Variant | Cost | Net PnL (`$`) | Ann LogG (`/yr`) | Mo Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base | `DSR` (logged `K`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `$10k top30_pit` | **`P1_e6_base`** (`1×`) | `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.28%` | `+1.1590` | `10.04%` | `0.0005` | `0.0636` *(running)* |
| `$10k top30_pit` | `P1_e6_base` (`1×`) | `taker_2x` | `+$683.84` | `+0.0560` | `+0.47%` | `+0.4686` | `14.01%` | `0.0081` | `0.0116` *(running)* |
| `$10k top30_pit` | **`N4_btcspill_s12`** (`1×`) | `taker_1x` | `+$2,691.26` | `+0.2019` | `+1.70%` | `+1.5458` | `6.83%` | `0.0000` | `0.0418` *(running)* |
| `$10k top30_pit` | `N4_btcspill_s12` (`1×`) | `taker_2x` | `+$1,664.11` | `+0.1304` | `+1.09%` | `+1.0201` | `9.51%` | `0.0002` | `0.0107` *(running)* |
| `$10k top30_pit` | `N4_btcspill_lev5x_s60` (`5×`) | `taker_1x` | `+$18,800.10` | `+0.8959` | `+7.75%` | `+1.6623` | `32.16%` | `0.7576` | `0.0547` *(running)* |
| `$10k top30_pit` | **`M10b_1m_ppo_s12`** (`1×`) | `taker_1x` | `+$2,702.75` | `+0.2026` | `+1.70%` | `+1.5564` | `6.32%` | `0.0000` | `0.0272` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_s12` (`1×`) | `taker_2x` | `+$1,785.60` | `+0.1391` | `+1.17%` | `+1.0887` | `7.71%` | `0.0001` | `0.0076` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev2x_s24` (`2×`) | `taker_1x` | `+$6,119.60` | `+0.4044` | `+3.43%` | `+1.6193` | `12.25%` | `0.0213` | `0.0318` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_1x` | `+$21,445.64` | `+0.9703` | `+8.42%` | `+1.7688` | `27.87%` | `0.7030` | `0.0456` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev8x_s96` (`8×`) | `taker_1x` | `+$40,341.75` | `+1.3689` | `+12.08%` | `+1.8104` | `39.93%` | `0.9910` | `0.0502` *(`K=570`)* |
| `$100 alt5_ns` | `P1_e6_base` (`1×`) | `taker_1x` | `+$9.41` | `+0.0762` | `+0.64%` | `+0.9989` | `6.74%` | `0.0000` | — |
| `$100 alt5_ns` | `N4_btcspill_s12` (`1×`) | `taker_1x` | `+$6.49` | `+0.0533` | `+0.45%` | `+0.7854` | `4.80%` | `0.0000` | — |
| `$100 alt5_ns` | `M10b_1m_ppo_s12` (`1×`) | `taker_1x` | `+$15.02` | `+0.1185` | `+0.99%` | `+1.7906` | `3.91%` | `0.0000` | — |
| `$100 alt5_ns` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_1x` | `+$124.95` | `+0.6866` | `+5.89%` | `+1.4173` | `27.60%` | `0.6387` | — |
| `$100 alt5_ns` | `M10b_1m_ppo_lev8x_s96` (`8×`) | `taker_1x` | `+$169.89` | `+0.8409` | `+7.26%` | `+1.3387` | `49.79%` | `0.9916` | — |

*(Note: `M10b_1m_ppo_s12` `dsr_k577 = 0.0269`, `dsr_k580 = 0.0268`, `psr_k1 = 0.9562`; `M10b_1m_ppo_lev8x_s96` suffered `-30%` 1h flash-crash `RUIN` and `P30_rho1 = 1.000`, `measured` from [verification_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/verification_report.md).)*

- **Entering `research/trials.parquet` state (independently verified, `measured`):** **`6,183` rows**, `15` columns, `0` duplicate `trial_id`s, `687` unique `(phase, variant_name, universe, account_size_usdt, slice)` configs (`633` Selection incl. `63` unsanitized `phase2_round1` + `54` Pre-training), ID range `P2R1-0001 .. P9-6183`, **`K_nominal = 570`**, **`K_audit_base = 577`** (`570 + 7` Phase 4 cal grid), **`K_audit_grid = 580`** (`577 + 3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates).

---

## 3. Locked Strategy Specifications (`4` Families × `4` Leverage Tiers = `16` Variants)

### 3.1 Shared Portfolio Simulator & Leverage Tiers (Exact Locked Engine)

All `16` Phase 10 variants execute through the locked portfolio simulator (daily `00:00Z` signal → `p_bar_5m[t+1]` fill, `720h` shrinkage covariance `lambda_cov = 0.10`, `SIGMA_ANN_FLOOR = 0.10`, [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer `kappa_b = 4.0`, `Decimal` `ROUND_FLOOR` step/notional quantization, `5.0 bps/side` VIP 0 taker + spread + vol-slip, cross-margin Tier 1 MMR `0.50%` BTC/ETH / `1.00%` alts + `50 bps` liquidation fee, `-25.0%` UTC daily-loss breaker, zero SL/TP/trailing stops). For `C4_ortho_m10b_carry`, the locked causal multiplier `m_t ∈ [0.50, 1.50]` from `signals_phase9.npz` scales target risk *before* the hard external `G_max` leverage cap.

| Tier Suffix | Label | `sigma_target` (`assumed`) | Hard `G_max` (`assumed`) | Mandate Role |
| --- | --- | ---: | ---: | --- |
| `_s12` | **`1×`** | `0.12` | `1.0` | Primary mandate (`<= 1.0×` equity) |
| `_lev2x_s24` | **`2×`** | `0.24` | `2.0` | Moderate leverage benchmark |
| `_lev5x_s60` | **`5×`** | `0.60` | `5.0` | High-leverage research tier |
| `_lev8x_s96` | **`8×`** | `0.96` | `8.0` | **Research-only `10%/mo` stress tier** |

### 3.2 Exact Closed-Form Definitions of the `4` Orthogonal Families

All rolling features are strictly **causal** (computed using only data `<= t`, zero look-ahead) and **same-epoch isolated** (reset / masked at every `contract_epoch` boundary so zero rolling state bleeds across contract relistings or redenominations). Cross-sectional demeaning and z-scoring at decision time `t` operate strictly across eligible `active_nf` coins in that universe at time `t`.

| Family ID | Exact Signal Formula (Locked, `assumed` constants) | ML Params | Causal Risk Mult | Small-Account `Top-K=3` |
| --- | --- | ---: | :---: | :---: |
| **`C1_carry72_cs`** | **`72h`** causal same-epoch rolling mean of `funding_per_h` and `premium_close` (clipped to `[-0.05, +0.05]`). Cross-sectionally demean & z-score each across eligible coins → `zf`, `zp`. Carry-harvesting orientation (short crowded positive funding/premium, long negative): `raw = -(0.65·zf + 0.35·zp)`; `s = tanh(0.8·raw)`. **Short-squeeze veto:** if `r_72h / (σ_720·sqrt(72)) > 1.5` and `s < 0`, scale `s ← 0.25·s`. | **`0`** | `1.0` | Inactive |
| **`C2_carry168_cs`** | Identical to `C1_carry72_cs`, replacing the **`72h`** rolling mean window on `funding_per_h` and `premium_close` with **`168h`** (lower turnover). Same `[-0.05, +0.05]` clip, `0.65·zf + 0.35·zp` weighting, `tanh(0.8·raw)`, and `72h` short-squeeze veto (`r_72h / (σ_720·sqrt(72)) > 1.5` scales `s < 0` by `0.25×`). | **`0`** | `1.0` | Inactive |
| **`C3_ortho_n4_carry`** | **`s = 0.50·N4_btcspill + 0.50·C2_carry168_cs`** (using locked `N4_btcspill` signal). **Small-account `Top-K=3`:** when `len(eligible) <= 5`, keep the top `3` coins ranked by `|s|` and zero the rest (activates on `$100 alt5_pit_nosurv`; inactive on `top30_pit`). | **`0`** | `1.0` | Active iff `len(eligible) <= 5` |
| **`C4_ortho_m10b_carry`** | **`s = 0.50·M10b_1m_ppo + 0.50·C2_carry168_cs`** (using locked 3-seed mean `M10b_1m_ppo` signal from `signals_phase9.npz`). **Small-account `Top-K=3`:** keep top `3` by `|s|`, zero rest when `len(eligible) <= 5` (activates on `$100 alt5_pit_nosurv`; inactive on `top30_pit`). | Locked P9 `M10b` *(zero retrain)* | `M10b` `m_t` from `signals_phase9.npz` | Active iff `len(eligible) <= 5` |

### 3.3 Exact `16` Phase 10 Variant IDs

1. `C1_carry72_cs_s12` (`1×`)  
2. `C1_carry72_cs_lev2x_s24` (`2×`)  
3. `C1_carry72_cs_lev5x_s60` (`5×`)  
4. `C1_carry72_cs_lev8x_s96` (`8×`)  
5. `C2_carry168_cs_s12` (`1×`)  
6. `C2_carry168_cs_lev2x_s24` (`2×`)  
7. `C2_carry168_cs_lev5x_s60` (`5×`)  
8. `C2_carry168_cs_lev8x_s96` (`8×`)  
9. `C3_ortho_n4_carry_s12` (`1×`)  
10. `C3_ortho_n4_carry_lev2x_s24` (`2×`)  
11. `C3_ortho_n4_carry_lev5x_s60` (`5×`)  
12. `C3_ortho_n4_carry_lev8x_s96` (`8×`)  
13. `C4_ortho_m10b_carry_s12` (`1×`)  
14. `C4_ortho_m10b_carry_lev2x_s24` (`2×`)  
15. `C4_ortho_m10b_carry_lev5x_s60` (`5×`)  
16. `C4_ortho_m10b_carry_lev8x_s96` (`8×`)  

*(Matched-leverage reference evaluations of `N4_btcspill` and `M10b_1m_ppo` required for `P10-ORTHO-GAIN` and trade-level forensics are computed strictly for comparison and are NOT double-counted into `trials.parquet`.)*

---

## 4. Mandatory Pre-Run Tests, Regime Audits & Parity Checks

All tests and audits below **MUST** execute and pass (or be disclosed in full) before accepting any Phase 10 result:

1. **Hard seal & Zero-OI:** `assert_unsealed()` (`max(open_time_ms) < 1702857600000`); `0` OI columns or references anywhere in pipeline.
2. **Strict future-perturbation causality:** Perturbing any price, funding, premium, or volume input strictly `> t` yields **`max |Δsignal(t)| == 0.0`** across `C1–C4`.
3. **Same-epoch rolling isolation:** Injecting extreme sentinel shocks in an earlier `contract_epoch` produces **`max |Δ| == 0.0`** for all `72h`/`168h` rolling `funding_per_h`, `premium_close`, and volatility features in subsequent epochs (zero bleed across `contract_epoch`).
4. **Short-squeeze veto unit test:** Verify that whenever `r_72h / (σ_720·sqrt(72)) > 1.5`, negative (short) carry signals are scaled by exactly **`0.25×`**, while positive (long) carry signals are untouched (`1.0×`).
5. **Small-account `Top-K=3` rule check:** Verify that on `alt5_pit_nosurv` (`len(eligible) <= 5`), at most `3` coins carry non-zero `C3`/`C4` signal (the exact top `3` by `|s|`), while on `top30_pit` (`len(eligible) > 5`), the `Top-K=3` filter is completely inactive (`max |Δ| == 0.0`).
6. **Trade-level Selection forensics (`E6`, `N4`, `M10b` vs `C1–C4`):** Report episode-level **Win Rate**, **Profit Factor**, **Gross Price PnL**, **Funding PnL**, **Fees+Spread+Slippage**, and **Order Rejection Rate** (`rejected / attempted`, specifically verifying whether `Top-K=3` reduces `$100` `min_notional` dust rejections on Selection).
7. **Return correlation matrix & funding-regime compression audit:** Report hourly return correlation matrix across `C1`, `C2`, `E6`, `N4`, and `M10b` on Selection, AND an explicit **`2021` (Pre-train) vs `2022-10..2023-12` (Selection) funding-regime compression audit** (mean/median/IQR/sign-fraction of annualized funding rate and cross-sectional funding dispersion across eligible coins).
8. **Portfolio conservation check:** Assert exact accounting identity (`Δequity == price_pnl - fees - slip + funding`, `< 1e-6 USDT` tolerance) on all `96` new Selection backtests.
9. **Independent NautilusTrader `1.231.0` cross-check:** Run `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`) on **both** (a) the **top Phase 10 `1×` variant** and (b) the **top non-ruined `5×` or `8×` Phase 10 variant** (`acct_10k_top30`, `p_fill`), reconciling external spread/vol-slip/funding ledgers. Parity gate: **`|Δ Net PnL| <= 5%`**.

---

## 5. Evaluation Matrix & Immutable Pass/Fail Gates

### 5.1 Evaluation Matrix (Selection OOS — Never Pool `$100` with `$10k`)

- **Tracks (`3`):** `$10,000 top30_pit` (`acct_10k_top30`), `$1,000 top30_pit` (`acct_1k_top30`), and **`$100 alt5_pit_nosurv`** (`acct_100_alt5_nosurv`, primary owner account size, zero survivorship).
- **Cost regimes (`2`):** `taker_1x` (`m = 1.0`) and `taker_2x` (`m = 2.0`).
- **Fixed VPS infra fee deductions (`assumed`):** **`$0 / $2 / $5 / $10 / $20 / month`** across exact `14.17 mo` Selection duration (`$2/mo = $28.34`).
- **Mandatory metrics per variant × track × cost:** `net_log_growth_ann`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_return_pct`, `net_sharpe`, `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m` (**base** AND **`ρ = 1.0` tail shock**, `10,000` paths, `SEED_P10_MC_DD`, `-25%` breaker active), `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `min_eq_mm_ratio`, `SOL` PnL share, `ex-SOL` & `ex-23-03` (`ex-2023-03` SVB/USDC depeg) ablations, **`-30%` 1h flash-crash stress test** (peak-gross hour, mandatory for `5×` and `8×`), **paired `168h` circular block-bootstrap (`B = 10,000`, `SEED_P10_BOOT`, `one-sided p` and `95%` CI)**, and **`DSR(K_nominal = 666)`** & **`DSR(K_audit_grid = 676)`** (also disclose `DSR(K_audit_base = 673)` and `psr_k1`).
- **Reference target equivalence:** `>= +10.0%/month` compounded = **`ann_log_growth >= 12 × ln(1.10) = 1.143722/yr`** = **`+213.84%/yr`** (`measured` arithmetic).

### 5.2 Immutable Pass/Fail Gates (Must Remain Unchanged Post-Hoc)

| Gate | Track / Tier | Mandatory Pass Criteria (ALL Required) |
| --- | --- | --- |
| **`P10-1X`** | `$10,000 top30_pit`, `1×` (`taker_1x` unless noted) | Beats **`P1_e6_base`** (`+$1,971.55`), **`N4_btcspill`** (`+$2,691.26`), **AND** **`M10b_1m_ppo_s12`** (`+$2,702.75`) on paired `168h` block-bootstrap (`B = 10,000`, `SEED_P10_BOOT`, **`p_one_sided < 0.05`**); **`P30_base < 5%`**; **`DSR(666) >= 95%` AND `DSR(676) >= 95%`**; **`ex-SOL > 0`**; **`ex-23-03 > 0`**; **`taker_2x > 0`**; **`ruin == False`** (`liquidations == 0`). |
| **`P10-ORTHO-GAIN`** | `$10,000 top30_pit`, `taker_1x`, **matched leverage** | **`C3_ortho_n4_carry`** significantly beats **`N4_btcspill`** **OR** **`C4_ortho_m10b_carry`** significantly beats **`M10b_1m_ppo`** on paired `168h` block-bootstrap (`B = 10,000`, `SEED_P10_BOOT`, **`p_one_sided < 0.05`**) at matched leverage tier (`1×`, `2×`, `5×`, or `8×`). |
| **`P10-10PCT-10K`** | `$10,000 top30_pit`, `taker_1x` (any tier) | **`monthly_comp_return_pct >= 10.0%`** (**`ann_log_growth >= 1.143722/yr`**); **`taker_2x > 0`**; **`ex-SOL > 0`**; **`ex-23-03 > 0`**; **`ruin == False`** (`liquidations == 0`). **Mandatory disclosures:** `P30_base`, `P30_rho1`, `-30%` 1h gap crash survival/breaker trigger, `DSR(666)` & `DSR(676)`. |
| **`P10-10PCT-100`** | **`$100 alt5_pit_nosurv`**, `taker_1x` (any tier) | **`monthly_comp_return_pct >= 10.0%`**; **net profit `> 0` after `$2/mo` fixed cost** (`$28.34` over `14.17 mo`); **`ex-SOL > 0`**; **`ruin == False`** (`liquidations == 0`). **Mandatory disclosures:** `P30_base`, `SOL` PnL share, `taker_2x` net result. |

---

## 6. Multiple-Testing Ledger Accounting ([trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

| Stage | Variants | Tracks | Cost Regimes | New Selection Configs | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_base` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 9)** | — | — | — | — | — | — | **`6,183`** | **`570`** | **`577`** *(+7 P4 cal)* | **`580`** *(+3 M8 shrink)* |
| **Phase 10 (`phase10_ortho_carry`)** | **`16`** (`4` families × `4` lev) | **`3`** | **`2`** | **`96`** | **`9`** | **`+864`** | **`7,047`** | **`666`** | **`673`** | **`676`** |

- **Exact projected ID range:** **`P10-6184 .. P10-7047`** (`864` rows appended strictly after all pre-run tests pass and blind Selection evaluation completes).
- **Exact `K` carryover reconciliation (`measured` entering baseline):**
  - Entering `research/trials.parquet` holds **`6,183` rows** (`P9-6183` last ID, `0` duplicates) = `687` unique configs × `9` metrics (`633` Selection configs − `63` unsanitized `phase2_round1` = **`570` sanitized Selection `net_sharpe` trials** = `K_nominal`).
  - Phase 10 adds `16` variants × `3` tracks (`$10k`, `$1k`, `$100 alt5_pit_nosurv`) × `2` cost regimes (`taker_1x`, `taker_2x`) = **`96` new Selection configs × `9` metrics = `+864` rows**:
    - Cumulative rows: `6,183 + 864 =` **`7,047`**
    - `K_nominal`: `570 + 96 =` **`666`**
    - `K_audit_base`: `577 + 96 =` **`673`** (`+7` Phase 4 Pre-training calibration grid points)
    - `K_audit_grid`: `580 + 96 =` **`676`** (`+7` Phase 4 cal + `+3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)
- **Exact `15`-column schema & `9` `metric_name` entries (unchanged):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`; metrics: `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k666`**; record `dsr_k673`, `dsr_k676`, `psr_k1`, `monthly_comp_pct`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `K_nominal_sel=666`, `K_audit_base=673`, `K_audit_grid=676` in `notes`).
- **Non-counted items:** Pre-run unit tests, trade-level forensics tables, funding-regime compression audit, correlation matrices, matched-leverage anchor replays (`N4`/`M10b`), stress tests, `ex-SOL`/`ex-23-03` ablations, and NautilusTrader parity runs are recorded in Phase 10 JSON/MD reports only (not double-counted into `trials.parquet`).

---

## 7. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever runs Phase 10 signal generation, backtests, forensics, or NautilusTrader comparisons does **not** certify their own results. Independent Statistician / Red Team verifies the SHA-256 lock below, `assert_unsealed()`, zero OI, strict future-perturbation causality (`max |Δ| == 0.0`), same-epoch rolling isolation, squeeze veto, `Top-K=3` small-account rule, `trials.parquet` (`7,047` rows, `K_nominal = 666`, `K_audit_base = 673`, `K_audit_grid = 676`), `DSR` recomputation, paired `168h` block-bootstrap (`B = 10,000`), and NautilusTrader `1.231.0` parity (`<= 5%`) on both top `1×` and top non-ruined `5×`/`8×` variant.
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is stored in [phase10_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.sha256). Any byte modification invalidates Phase 10 results until re-audited and re-locked.
