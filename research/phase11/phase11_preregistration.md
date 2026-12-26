# Phase 11 Pre-Registration — "The House" (`phase11_house_lev_asym`): Leverage-Conditioned Models, Asymmetric Stop-Loss / Chandelier Runners, Selective Abstention, CPPI Cushion & Net-Beta Capping

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 11 model training or Selection evaluation executes  
**Lock Date (UTC):** `2026-12-26` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase11/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) *(read-only entering baseline; append only after Phase 11 completes and passes all mandatory pre-run tests)*  
**Governing & Input Documents:**
- Phase 10 Pre-Registration & Report: [phase10_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.md), [phase10_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_preregistration.sha256), [phase10_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_report.md)
- Split & Seal Guard Module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction Cost Module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 11 evaluates **exactly `16` locked variants** (`4` House families × `4` leverage tiers `{1×, 2×, 3×, 5×}`) — **zero** Selection peeking during training or threshold calibration, **zero** post-hoc hyperparameter tuning on Selection, **zero** Open Interest (`OI`) features globally, **`LIVE_ORDERS_DISABLED = True`** (zero live orders, zero exchange keys), and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is explicitly labeled **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No Phase 11 variant clears `P11-HOUSE-SAFETY` / `P11-HOUSE-EDGE` / `P11-1X-PROMO` / `P11-10PCT-HOUSE`; no tradable edge found"* is a valid, successful scientific outcome. Never weaken a gate post-hoc.

---

## 1. Goal & Thesis — "The House" (`phase11_house_lev_asym`)

Prior phases (`Phase 1–10`) trained symmetric, leverage-agnostic return predictors and executed them with zero stop-loss/trailing protection, zero drawdown cushioning, and zero net-beta cap. On Selection OOS (`$10,000 top30_pit`, `taker_1x`, `measured` from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)):
- At `1×`, **`C3_ortho_n4_carry_s12`** achieved `+$3,114.11` (`+1.93%/mo`, `NSR +1.7668`, `DD 10.31%`, `P30_base 0.0002`, `DSR(666) 0.0470`) and **`C4_ortho_m10b_carry_s12`** achieved `+$3,129.39` (`+1.94%/mo`, `NSR +1.7742`, `DD 10.06%`, `P30_base 0.0000`, `DSR(666) 0.0483`).
- At `5×` and `8×`, unguarded leverage turned those same signals into high-drawdown "gambler" profiles: `M10b_1m_ppo_lev5x_s60` hit `DD 27.87%` / `P30_base 0.7030` / `P30_rho1 0.9692`; `C3_ortho_n4_carry_lev5x_s60` hit `DD 43.32%` / `P30_base 0.7330` / `P30_rho1 0.9519`; `C4_ortho_m10b_carry_lev8x_s96` hit `DD 57.29%` / `P30_base 0.9916` / `P30_rho1 0.9999`.
- Episode-level Selection forensics (`$10k 1×`, `measured` from [phase10_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase10/phase10_report.md)) showed low-to-moderate win rates (`25.2%–33.1%` for trend/combo models) with high whipsaw costs (`$813–$1,247`).

**Phase 11 Thesis ("The House"):** Rebuild both **model training** and **execution** so the system acts like the house rather than a leveraged gambler:
1. **Leverage-conditioned risk sizing:** Models explicitly ingest the target leverage tier and optimize net log-growth under tier-specific tail and margin constraints.
2. **Asymmetric stop-loss / Chandelier runner outcomes:** Hard ATR-scaled initial stops (`1R = 2.0 × ATR_24`), breakeven lock-in (`+1.0R → entry ± 0.15R`), and uncapped Chandelier trailing runners (`2.5 × ATR_24`) truncate left-tail losers while keeping right-tail winners open.
3. **Selective abstention (positive-EV-only house edge):** Trade only when expected asymmetric net R-multiple exceeds a strictly internal-`Val`-calibrated `ev_thresh` (or `|s| >= 0.25` for rule baseline); otherwise abstain in cash.
4. **CPPI drawdown cushion:** Continuously throttle portfolio risk as drawdown approaches `dd_limit = 0.22` (`floor = 0.20`), preventing ruinous compounding into losses.
5. **Net-beta exposure capping:** Bound aggregate directional exposure via `|sum(w)| <= net_cap * cppi_mult` to limit correlated crash losses across crypto perpetuals.

---

## 2. Canonical Splits, Internal Pre-Train Split, Hard Seal & Immutable Seeds

### 2.1 Canonical & Internal Splits (from [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py))

| Slice | Role in Phase 11 | Start `open_time` (UTC, incl.) | End `open_time` (UTC, incl.) | Length (`measured`) | Exact Timestamp Bound (ms UTC) |
| --- | --- | --- | --- | ---: | --- |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00Z` | `2020-12-31 23:00Z` | `744` bars | Pre-window history |
| **Canonical Pre-train** | All model training, label generation & `Val` calibration ONLY | `2021-01-01 00:00Z` | `2022-10-09 22:00Z` *(last valid `h=24`)* | `15,527` valid `h=24` bars (`15,552` raw to `10-10 23:00Z`) | `PRETRAIN_START_MS = 1609459200000` .. **`PRETRAIN_LAST_H24_MS = 1665352800000`** |
| **↳ Internal `Train`** | Model fitting ONLY (zero Selection peek) | `2021-01-01 00:00Z` | `2022-04-30 23:00Z` | `485` days (`11,640` bars) | Within Pre-train |
| **↳ Internal `Purge`** | Excluded gap matching `max_hold = 7d = 168h` barrier horizon | `2022-05-01 00:00Z` | `2022-05-07 23:00Z` | `7` full days (`168` bars) | Zero overlap with `Train` `168h` labels |
| **↳ Internal `Val`** | `ev_thresh` calibration & early stopping ONLY (zero Selection peek) | `2022-05-08 00:00Z` | `2022-10-02 22:00Z` *(see note)* | `148` days (`2022-05-08..2022-10-02`) | Assert **`max(label_end_ms) <= PRETRAIN_LAST_H24_MS`** (`1665352800000`) |
| **Canonical `PG1`** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00Z` | `2022-10-11 23:00Z` | `24` bars | `GAP1_START_MS = 1665446400000` .. `GAP1_END_MS = 1665529200000` |
| **Canonical Selection (OOS)** | **Blind OOS evaluation ONLY & `trials.parquet` append** (`14.17 mo` / `1.1807 yr`) | `2022-10-12 00:00Z` | `2023-12-16 22:00Z` *(last valid `h=24`)* | `10,343` valid `h=24` bars (`10,368` raw) | `SEL_START_MS = 1665532800000` .. `SEL_LAST_H24_MS = 1702764000000` |
| **Purge Gap 2 + Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-18 00:00Z` | — | `24` (`PG2`) + `25,872` (`Final`) bars | **`>= SEALED_CUTOFF_MS = 1702857600000`** (**FORBIDDEN**) |

- **Internal `Val` boundary precision note (`measured` arithmetic):** `2022-10-02 22:00Z + 168h = 2022-10-09 22:00:00Z = 1665352800000 == PRETRAIN_LAST_H24_MS` (`2022-10-02 23:00Z + 167h == PRETRAIN_LAST_H24_MS`, whereas `2022-10-02 23:00Z + 168h = 1665356400000 > PRETRAIN_LAST_H24_MS`). Every training and validation label sample **MUST** satisfy `label_end_ms <= PRETRAIN_LAST_H24_MS` (`1665352800000`); any bar whose `max_hold = 168h` barrier horizon extends past `PRETRAIN_LAST_H24_MS` is dropped.
- **Hard seal invariant (`assert_unsealed()`):** Every loader, feature builder, labeler, trainer, evaluator, stress test, and NautilusTrader harness **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` (`1702857600000`). Any access `>= 1702857600000` raises `SealedSliceError`.
- **Global hygiene & safety flags:** **Zero Open Interest (`OI`)** features or references globally; **`LIVE_ORDERS_DISABLED = True`** (research code and markdown docs only — no live orders, no exchange keys, no real money); inherited `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (`alt5_pit_nosurv` zero-2026 survivorship), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, `RT-P6-07` unified `active_nf` mask, and strict same-epoch contract isolation (`contract_epoch`).
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.57` independent `168h` blocks**, `measured`). Under cross-coin correlation `ρ = 0.7` (`assumed`), cross-sectional `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All confidence intervals and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 10,000`)**.

### 2.2 Immutable Phase 11 Seeds (`assumed` locked constants)

```text
SEED_P11_TORCH = 20261101   # 3 seeds: 20261101, 20261102, 20261103 (LightGBM, H3 SFT, H4 PPO)
SEED_P11_BOOT  = 20261111   # B = 10,000, L = 168h circular block bootstrap
SEED_P11_MC_DD = 20261112   # 10,000 paths, P(DD >= 30%, 12m) MC (base & rho=1.0, -25% breaker active)
```

- **ML ensemble seeds:** All learned families (`H2_house_lgbm`, `H3_house_sft`, `H4_house_ppo`) train **exactly `3` fixed seeds** (`20261101`, `20261102`, `20261103`); Selection evaluates the **equal-weight `3`-seed average** only (zero seed cherry-picking).
- **Bootstrap & MC RNG:** `numpy.random.SeedSequence(SEED_P11_BOOT)` for all **`B = 10,000`** `168h` circular block-bootstrap CIs and paired tests; `numpy.random.SeedSequence(SEED_P11_MC_DD)` for all **`10,000`-path** `P(DD >= 30%, 12m)` Monte Carlo simulations (both base and `ρ = 1.0` tail shock, `-25.0%` UTC daily-loss breaker active).

### 2.3 Verified Entering Ledger State & Selection Anchors (`measured` from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

- **Live entering [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) state (independently verified prior to lock, `measured`):**
  - Shape: **`7,047` rows × `15` columns** (`153,817` bytes, SHA-256 `13F0E042F2F1E5E33678B1F55ED0EC60B21DD476877A1755CE20A88D34FF2952`)
  - Duplicates: **`0`** duplicate `trial_id`s, **`0`** duplicate full rows
  - ID range: **`P2R1-0001 .. P10-7047`** (`783` unique configs = `729` Selection incl. `63` unsanitized `phase2_round1` + `54` Pre-train; `0` Phase 11 rows)
  - Multiple-testing counts: **`K_nominal = 666`**, **`K_audit_base = 673`** (`666 + 7` Phase 4 cal grid), **`K_audit_grid = 676`** (`673 + 3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)

| Track | Entering Anchor Variant | Cost | Net PnL (`$`) | Ann LogG (`/yr`) | Mo Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base / `ρ=1` | `DSR` (logged `K`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `$10k top30_pit` | **`P1_e6_base`** (`1×`) | `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.28%` | `+1.1590` | `10.04%` | `0.0005` / — | `0.0636` *(running)* |
| `$10k top30_pit` | `P1_e6_base` (`1×`) | `taker_2x` | `+$683.84` | `+0.0560` | `+0.47%` | `+0.4686` | `14.01%` | `0.0081` / — | `0.0116` *(running)* |
| `$10k top30_pit` | **`N4_btcspill_s12`** (`1×`) | `taker_1x` | `+$2,691.26` | `+0.2019` | `+1.70%` | `+1.5458` | `6.83%` | `0.0000` / — | `0.0418` *(running)* |
| `$10k top30_pit` | `N4_btcspill_s12` (`1×`) | `taker_2x` | `+$1,664.11` | `+0.1304` | `+1.09%` | `+1.0201` | `9.51%` | `0.0002` / — | `0.0107` *(running)* |
| `$10k top30_pit` | `N4_btcspill_lev5x_s60` (`5×`) | `taker_1x` | `+$18,800.10` | `+0.8959` | `+7.75%` | `+1.6623` | `32.16%` | `0.7576` / — | `0.0547` *(running)* |
| `$10k top30_pit` | `N4_btcspill_lev5x_s60` (`5×`) | `taker_2x` | `+$9,946.17` | `+0.5848` | `+4.99%` | `+1.1996` | `40.85%` | `0.8841` / — | `0.0177` *(running)* |
| `$10k top30_pit` | **`M10b_1m_ppo_s12`** (`1×`) | `taker_1x` | `+$2,702.75` | `+0.2026` | `+1.70%` | `+1.5564` | `6.32%` | `0.0000` / `0.0022` | `0.0272` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_s12` (`1×`) | `taker_2x` | `+$1,785.60` | `+0.1391` | `+1.17%` | `+1.0887` | `7.71%` | `0.0001` / — | `0.0076` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev2x_s24` (`2×`) | `taker_1x` | `+$6,119.60` | `+0.4044` | `+3.43%` | `+1.6193` | `12.25%` | `0.0213` / — | `0.0318` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_1x` | `+$21,445.64` | `+0.9703` | `+8.42%` | `+1.7688` | `27.87%` | `0.7030` / `0.9692` | `0.0456` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev8x_s96` (`8×`) | `taker_1x` | `+$40,341.75` | `+1.3689` | `+12.08%` | `+1.8104` | `39.93%` | `0.9910` / — | `0.0502` *(`K=570`)* |
| `$10k top30_pit` | **`C3_ortho_n4_carry_s12`** (`1×`) | `taker_1x` | `+$3,114.11` | `+0.2296` | `+1.93%` | `+1.7668` | `10.31%` | `0.0002` / `0.0005` | `0.0470` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_s12` (`1×`) | `taker_2x` | `+$2,016.21` | `+0.1556` | `+1.30%` | `+1.2159` | `11.66%` | `0.0001` / — | `0.0116` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev2x_s24` (`2×`) | `taker_1x` | `+$7,118.83` | `+0.4553` | `+3.87%` | `+1.8240` | `19.31%` | `0.0196` / `0.1331` | `0.0536` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$23,433.52` | `+1.0222` | `+8.89%` | `+1.8698` | `43.32%` | `0.7330` / `0.9519` | `0.0596` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev8x_s96` (`8×`) | `taker_1x` | `+$48,568.52` | `+1.4971` | `+13.29%` | `+1.9410` | `59.96%` | `0.9934` / `1.0000` | `0.0694` *(`K=666`)* |
| `$10k top30_pit` | **`C4_ortho_m10b_carry_s12`** (`1×`) | `taker_1x` | `+$3,129.39` | `+0.2306` | `+1.94%` | `+1.7742` | `10.06%` | `0.0000` / `0.0012` | `0.0483` *(`K=666`)* |
| `$10k top30_pit` | `C4_ortho_m10b_carry_s12` (`1×`) | `taker_2x` | `+$2,094.04` | `+0.1610` | `+1.35%` | `+1.2574` | `11.07%` | `0.0000` / — | `0.0131` *(`K=666`)* |
| `$10k top30_pit` | `C4_ortho_m10b_carry_lev2x_s24` (`2×`) | `taker_1x` | `+$7,180.11` | `+0.4583` | `+3.89%` | `+1.8336` | `19.13%` | `0.0173` / `0.1389` | `0.0552` *(`K=666`)* |
| `$10k top30_pit` | `C4_ortho_m10b_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$26,056.37` | `+1.0862` | `+9.47%` | `+1.9595` | `40.72%` | `0.7141` / `0.9570` | `0.0728` *(`K=666`)* |
| `$10k top30_pit` | `C4_ortho_m10b_carry_lev8x_s96` (`8×`) | `taker_1x` | `+$50,683.47` | `+1.5271` | `+13.57%` | `+1.9669` | `57.29%` | `0.9916` / `0.9999` | `0.0739` *(`K=666`)* |
| `$100 alt5_ns` | `P1_e6_base` (`1×`) | `taker_1x` | `+$9.41` | `+0.0762` | `+0.64%` | `+0.9989` | `6.74%` | `0.0000` / — | `0.0453` *(running)* |
| `$100 alt5_ns` | `N4_btcspill_s12` (`1×`) | `taker_1x` | `+$6.49` | `+0.0533` | `+0.45%` | `+0.7854` | `4.80%` | `0.0000` / — | `0.0056` *(running)* |
| `$100 alt5_ns` | `M10b_1m_ppo_s12` (`1×`) | `taker_1x` | `+$15.02` | `+0.1185` | `+0.99%` | `+1.7906` | `3.91%` | `0.0000` / — | `0.0475` *(running)* |
| `$100 alt5_ns` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_1x` | `+$124.95` | `+0.6866` | `+5.89%` | `+1.4173` | `27.60%` | `0.6387` / — | `0.0192` *(running)* |
| `$100 alt5_ns` | `C3_ortho_n4_carry_s12` (`1×`) | `taker_1x` | `+$7.19` | `+0.0588` | `+0.49%` | `+0.6668` | `9.26%` | `0.0002` / `0.0012` | `0.0021` *(`K=666`)* |
| `$100 alt5_ns` | `C3_ortho_n4_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$8.77` | `+0.0712` | `+0.59%` | `+0.4048` | `61.00%` | `0.8846` / — | `0.0009` *(`K=666`)* |
| `$100 alt5_ns` | `C4_ortho_m10b_carry_s12` (`1×`) | `taker_1x` | `+$10.59` | `+0.0853` | `+0.71%` | `+0.9734` | `6.40%` | `0.0000` / `0.0000` | `0.0057` *(`K=666`)* |
| `$100 alt5_ns` | `C4_ortho_m10b_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$4.48` | `+0.0371` | `+0.31%` | `+0.3482` | `59.67%` | `0.8998` / — | `0.0007` *(`K=666`)* |

*(Note: `C3_ortho_n4_carry_s12`: `dsr_k673 = 0.0467`, `dsr_k676 = 0.0466`, `psr_k1 = 0.9745`. `C4_ortho_m10b_carry_s12`: `dsr_k673 = 0.0479`, `dsr_k676 = 0.0478`, `psr_k1 = 0.9747`. `M10b_1m_ppo_s12`: `dsr_k577 = 0.0269`, `dsr_k580 = 0.0268`, `psr_k1 = 0.9562`. All `measured` from `trials.parquet`.)*

---

## 3. Locked Leverage Tiers, House Execution Layer & Strategy Specifications

### 3.1 Four Locked Leverage Tiers (`assumed` locked constants)

| Tier Suffix | Label | `sigma_target` | Hard `g_max` | `net_cap` | Net-Beta Constraint |
| --- | --- | ---: | ---: | ---: | --- |
| `_s12` | **`1×`** | `0.12` | `1.0` | `1.0` | `\|sum(w)\| <= 1.0 × cppi_mult` |
| `_lev2x_s24` | **`2×`** | `0.24` | `2.0` | `1.0` | `\|sum(w)\| <= 1.0 × cppi_mult` |
| `_lev3x_s36` | **`3×`** | `0.36` | `3.0` | `1.5` | `\|sum(w)\| <= 1.5 × cppi_mult` |
| `_lev5x_s60` | **`5×`** | `0.60` | `5.0` | `1.5` | `\|sum(w)\| <= 1.5 × cppi_mult` |

### 3.2 House Execution Layer (`StopConfig`, `assumed` locked constants)

All `16` Phase 11 variants execute inside the locked portfolio simulator (daily `00:00Z` signal → `p_bar_5m[t+1]` fill, `720h` shrinkage covariance `lambda_cov = 0.10`, `SIGMA_ANN_FLOOR = 0.10`, [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer `kappa_b = 4.0`, `Decimal` `ROUND_FLOOR` step/notional quantization, `5.0 bps/side` VIP 0 taker `sourced` [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule) + spread + vol-slip, cross-margin Tier 1 MMR `0.50%` BTC/ETH / `1.00%` alts + `50 bps` liquidation fee, `-25.0%` UTC daily-loss breaker) **augmented with the locked House Execution Layer:**

| Parameter | Locked Value | Exact Operational Definition |
| --- | --- | --- |
| **`atr_window` / `atr_min_valid`** | `24` / `18` | Causal same-epoch rolling True Range mean over `24h` (`min_periods = 18`, reset at every `contract_epoch` boundary) |
| **Initial Risk Unit (`1R`)** | `sl_atr_mult = 2.0` | `1R = 2.0 × ATR_24` computed strictly at entry bar `t` (no look-ahead) |
| **Breakeven Lock-In** | `+1.0R → entry ± 0.15R` | Once favorable excursion reaches `+1.0R`, move stop to `entry + 0.15R` (long) / `entry - 0.15R` (short) to cover round-trip costs |
| **Chandelier Trail** | `2.5 × ATR_24` | Trailing stop ratchets monotonically at `highest_high - 2.5 × ATR_24` (long) / `lowest_low + 2.5 × ATR_24` (short) |
| **Take-Profit (`tp_r_mult`)** | `None` | Uncapped runner (exits only via SL/breakeven/Chandelier trail, `max_hold = 168h` label horizon in training, signal/rebalance exit, breaker, or liquidation) |
| **Post-Stop Cooldown** | `cooldown_h = 24` | After a stop-loss/trail exit on a symbol, block re-entry on that symbol for `24` hours |
| **Pessimistic Stop Slippage** | `stressed_stop = True` | Apply **`2×` slippage** on all SL/breakeven/Chandelier trail fills (and exact conservative tie-break when stop and favorable trigger both lie inside the same bar) |
| **Gap-Through Fill Rule** | `min(open, stop)` / `max(open, stop)` | Long stop fills at **`min(bar_open, stop_price)`**; short stop fills at **`max(bar_open, stop_price)`** |
| **CPPI Drawdown Cushion** | `dd_limit = 0.22`, `floor = 0.20` | Continuous drawdown multiplier `cppi_mult` scaling target risk down toward `floor = 0.20` as peak-to-trough drawdown approaches `dd_limit = 0.22` |
| **Net-Beta Exposure Cap** | `\|sum(w)\| <= net_cap × cppi_mult` | Enforce net portfolio weight bound using tier-specific `net_cap` (`1.0` at `1×/2×`, `1.5` at `3×/5×`) scaled by `cppi_mult` |

### 3.3 Four Locked House Families (`16` Variants Total)

All `16` causal features are strictly same-epoch isolated and computed using data `<= t` only, with **zero** Open Interest (`OI`) features and **zero** coin ID embeddings.

| Family ID | Params / Compute | Exact Locked Specification (`assumed` architecture & hyperparameters) |
| --- | --- | --- |
| **`H1_house_rule`** | `0` ML params (deterministic) | **`C3_ortho_n4_carry`** (`50% N4_btcspill + 50% C2_carry168_cs`) + **selective abstention (`\|s\| < 0.25 → 0.0`)** + House Execution Layer (`StopConfig`, CPPI, net-beta cap). |
| **`H2_house_lgbm`** | `3`-seed bagged LightGBM (`20261101..20261103`) | `16` causal features + leverage tier predicting exact hourly asymmetric-barrier net **`(E[R_long], E[R_short])`** (`max_hold = 7d = 168h` barrier horizon matching `7`-day internal purge). Enters only when **`max(ev_long, ev_short) > ev_thresh`** (calibrated strictly on internal `Val`), else abstains (`0.0`). |
| **`H3_house_sft`** | `~1.01M`-param Leverage-Conditioned Asymmetric-Stop Transformer (`3` seeds on AMD RX 7800 XT GPU) | `16` causal features + **`lev_embed = Linear(3, 128)`**, **zero coin ID embedding**. Multi-task **asymmetric Huber loss (`λ_asym = 1.5` on false-positive entries)** + **BCE win probability**. Selective abstention threshold `ev_thresh` calibrated strictly on internal `Val`. |
| **`H4_house_ppo`** | `~1.02M`-param Leverage-Aware Asymmetric-Stop RL Policy (`3` seeds on AMD RX 7800 XT GPU) | Initialized from **`H3_house_sft`**, post-trained via **`HousePPO`** (`β_KL = 0.005`, `risk_mult ∈ [0.25, 1.35]`, learned abstention gate) across `{1×, 2×, 3×, 5×}` using exact precomputed intra-day asymmetric stopped returns, `2×` stressed stop costs, CPPI cushion, net-beta cap, Tier-1 MMR liquidation, and **House drawdown-constrained Kelly reward**: `log(1 + r_net) - 2.5·relu(-r_net)^2 - 0.50·relu(dd - 0.08)^2 - 0.25·(eq/mm < 2.0) - 10.0·ruin`. **Internal `Val` early-stop criterion:** `Val_LogG - 2.0 · max(0, Val_MaxDD - 0.15)`. |

### 3.4 Exact `16` Phase 11 Variant IDs

1. `H1_house_rule_s12` (`1×`)  
2. `H1_house_rule_lev2x_s24` (`2×`)  
3. `H1_house_rule_lev3x_s36` (`3×`)  
4. `H1_house_rule_lev5x_s60` (`5×`)  
5. `H2_house_lgbm_s12` (`1×`)  
6. `H2_house_lgbm_lev2x_s24` (`2×`)  
7. `H2_house_lgbm_lev3x_s36` (`3×`)  
8. `H2_house_lgbm_lev5x_s60` (`5×`)  
9. `H3_house_sft_s12` (`1×`)  
10. `H3_house_sft_lev2x_s24` (`2×`)  
11. `H3_house_sft_lev3x_s36` (`3×`)  
12. `H3_house_sft_lev5x_s60` (`5×`)  
13. `H4_house_ppo_s12` (`1×`)  
14. `H4_house_ppo_lev2x_s24` (`2×`)  
15. `H4_house_ppo_lev3x_s36` (`3×`)  
16. `H4_house_ppo_lev5x_s60` (`5×`)  

*(Matched-leverage gambler anchor evaluations of `N4_btcspill` and `M10b_1m_ppo` at `{1×, 2×, 3×, 5×}` needed for `P11-HOUSE-SAFETY` are computed strictly for comparison and are NOT double-counted into `trials.parquet`.)*

---

## 4. Mandatory Pre-Run Tests, Stress Tests & Disclosures

All tests, stress tests, and metrics below **MUST** execute and pass (or be disclosed in full) before accepting any Phase 11 result:

1. **Hard seal & Zero-OI:** `assert_unsealed()` (`max(open_time_ms) < 1702857600000`); **`0`** OI columns/references globally; `LIVE_ORDERS_DISABLED = True`.
2. **Internal label-horizon isolation:** Assert **`max(label_end_ms) <= PRETRAIN_LAST_H24_MS`** (`1665352800000`) across all `Train` and `Val` barrier labels, plus zero overlap across the `7`-day (`168h`) internal purge (`2022-05-01..2022-05-07`).
3. **Same-epoch cumsum / rolling isolation:** Inject `shock = 999` sentinel in an earlier `contract_epoch` and assert exact **`0.0`** bleed across subsequent epochs for all rolling/cumsum features and `ATR_24`.
4. **Strict future-perturbation causality:** Perturb any price, funding, premium, or volume input strictly `> t` and assert **`max |Δ| == 0.0`** across all `16` causal features, `H1` rule signals, `H2/H3/H4` inference outputs, and stop levels.
5. **Pessimistic stop tie-breaks & gap fills:** Unit-test `StopConfig` verifying (a) same-bar stop + favorable move resolves conservatively against the position, (b) long gap-through fills at `min(open, stop)` and short gap-through fills at `max(open, stop)`, (c) breakeven triggers at `+1.0R` to `entry ± 0.15R`, (d) `2×` slippage applies on SL/trail fills, and (e) `cooldown_h = 24` blocks re-entry.
6. **Dual `-30%` 1h crash stress tests (mandatory for leveraged tiers):** Report **both**:
   - **Correlated `-30%` 1h market crash** (peak-gross hour, uniform `-30%` shock across coins — used directly in `P11-HOUSE-SAFETY` and `P11-10PCT-10K` pass/fail checks), **AND**
   - **Adversarial worst-case `-30%` book crash** (every open long drops `-30%` and every open short jumps `+30%` simultaneously — mandatory disclosure).
7. **Portfolio conservation invariant:** Assert `conservation_err = |Δequity - (price_pnl - fees - slip + funding)| < 1e-6 USDT` on all `96` new Selection backtests.
8. **Mandatory House performance & diagnostic disclosures (per variant × track × cost):**
   - `Win Rate`, `Profit Factor`, `Avg Win / Avg Loss Payoff Ratio`, `Abstention %`, `SL/Trail Exit %`, `Funding PnL`, `Max DD` (`max_drawdown_pct`)
   - `P30_base` and `P30_rho1` (`10,000` paths, `SEED_P11_MC_DD`, `-25%` breaker active)
   - `DSR(762)`, `DSR(769)`, `DSR(772)`, and `psr_k1`
   - `net_log_growth_ann`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_sharpe`, `gross_sharpe`, `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `min_eq_mm_ratio`, `SOL` PnL share, `ex-SOL` & `ex-2023-03` ablations, and fixed VPS deductions (`$0 / $2 / $5 / $10 / $20 / month`, `$2/mo = $28.34` over `14.17 mo`).
9. **Independent NautilusTrader `1.231.0` cross-check:** Run `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`) on **both** (a) the **top `1×` House variant** and (b) the **top non-ruined `3×/5×` House variant** (`acct_10k_top30`), reconciling external spread/vol-slip/funding/stop ledgers. Parity gate: **`|Δ Net PnL| <= 5%`**.

---

## 5. Evaluation Matrix & Immutable Pass/Fail Gates

### 5.1 Evaluation Matrix (Selection OOS — Never Pool `$100` with `$10k`)

- **Tracks (`3`):** `$10,000 top30_pit` (`acct_10k_top30`), `$1,000 top30_pit` (`acct_1k_top30`), and **`$100 alt5_pit_nosurv`** (`acct_100_alt5_nosurv`, zero survivorship).
- **Cost regimes (`2`):** `taker_1x` (`m = 1.0`) and `taker_2x` (`m = 2.0`).
- **Reference target equivalence (`measured` arithmetic):** `>= +10.0%/month` compounded = **`ann_log_growth >= 12 × ln(1.10) = 1.143722/yr`** = **`+213.84%/yr`**.

### 5.2 Immutable Pass/Fail Gates (Must Remain Unchanged Post-Hoc)

| Gate | Track / Tier | Mandatory Pass Criteria (ALL Required) |
| --- | --- | --- |
| **`P11-HOUSE-SAFETY`** | `$10,000 top30_pit`, `taker_1x`, **any leveraged tier (`2×`, `3×`, or `5×`)** | **`P30_base < 5.0%`**; **`P30_rho1 < 15.0%`**; **survives `-30%` correlated 1h market crash (`liquidated_ruin == False`)**; **`liquidations == 0`**; **`ruin == False`**; **`taker_2x > 0`**; **`ex-SOL > 0`**; **`ex-2023-03 > 0`**; **AND** strictly **higher `net_sharpe` + lower `max_drawdown_pct`** than matched-leverage gambler anchors (**`N4_btcspill`** / **`M10b_1m_ppo`** at the same `G_max`). |
| **`P11-HOUSE-EDGE`** | `$10,000 top30_pit`, `taker_1x`, **matched leverage** | **`H2_house_lgbm`**, **`H3_house_sft`**, **OR** **`H4_house_ppo`** beats **`H1_house_rule`** on paired `168h` block-bootstrap (`B = 10,000`, `SEED_P11_BOOT`, **`p_one_sided < 0.05`**) **OR** **`H4_house_ppo`** beats **`H3_house_sft`** (**`p_one_sided < 0.05`**). |
| **`P11-1X-PROMO`** | `$10,000 top30_pit`, **`1×`**, `taker_1x` | Beats **`P1_e6_base`** (`+$1,971.55`), **`N4_btcspill`** (`+$2,691.26`), **AND** **`C3_ortho_n4_carry_s12`** (`+$3,114.11`) on paired `168h` block-bootstrap (`B = 10,000`, `SEED_P11_BOOT`, **`p_one_sided < 0.05`**); **`DSR(762) >= 95%` AND `DSR(772) >= 95%`**; **`P30_base < 5.0%`**; **`taker_2x > 0`**; **`ex-SOL > 0`**; **`ex-23-03 > 0`**; **`ruin == False`**. |
| **`P11-10PCT-HOUSE`** | **`P11-10PCT-10K`** (`$10k top30_pit`, `taker_1x`) **&** **`P11-10PCT-100`** (`$100 alt5_pit_nosurv`, `taker_1x`) | **`P11-10PCT-10K`:** `monthly_comp >= 10.0%` (`ann_log_growth >= 1.143722`), `P30_base < 5.0%`, survives `-30%` correlated 1h crash, `taker_2x > 0`, `ex-SOL > 0`, `ex-23-03 > 0`, `ruin == False`.<br>**`P11-10PCT-100`:** `monthly_comp >= 10.0%`, **net profit `> 0` after `$2/mo = $28.34`**, `P30_base < 5.0%`, `ex-SOL > 0`, `ruin == False`. |

---

## 6. Multiple-Testing Ledger Accounting ([trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

| Stage | Variants | Tracks | Cost Regimes | New Selection Configs | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_base` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 10)** | — | — | — | — | — | — | **`7,047`** | **`666`** | **`673`** *(+7 P4 cal)* | **`676`** *(+3 M8 shrink)* |
| **Phase 11 (`phase11_house_lev_asym`)** | **`16`** (`4` families × `4` lev) | **`3`** | **`2`** | **`96`** | **`9`** | **`+864`** | **`7,911`** | **`762`** | **`769`** | **`772`** |

- **Exact projected ID range:** **`P11-7048 .. P11-7911`** (`864` rows appended strictly after all pre-run tests pass and blind Selection evaluation completes).
- **Exact `K` carryover reconciliation (`measured` entering baseline + `measured` arithmetic):**
  - Entering `research/trials.parquet`: **`7,047` rows** (`P2R1-0001 .. P10-7047`, `0` duplicates, `666` sanitized Selection `net_sharpe` trials).
  - Phase 11 adds `16` variants × `3` tracks (`$10k top30_pit`, `$1k top30_pit`, `$100 alt5_pit_nosurv`) × `2` cost regimes (`taker_1x`, `taker_2x`) = **`96` new Selection configs × `9` metrics = `+864` rows**:
    - Cumulative rows: `7,047 + 864 =` **`7,911`**
    - `K_nominal`: `666 + 96 =` **`762`**
    - `K_audit_base`: `673 + 96 =` **`769`** (`+7` Phase 4 Pre-training calibration grid points)
    - `K_audit_grid`: `676 + 96 =` **`772`** (`+7` Phase 4 cal + `+3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)
- **Exact `15`-column schema & `9` `metric_name` entries (unchanged):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`; metrics: `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k762`**; record `dsr_k769`, `dsr_k772`, `psr_k1`, `monthly_comp_pct`, `win_rate`, `profit_factor`, `payoff_ratio`, `abstention_pct`, `sl_trail_exit_pct`, `funding_pnl`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `K_nominal_sel=762`, `K_audit_base=769`, `K_audit_grid=772` in `notes`).
- **Non-counted items:** Pre-run unit tests, internal `Train`/`Val` diagnostics, matched-leverage gambler anchor replays (`N4`/`M10b`), crash stress tests, `ex-SOL`/`ex-2023-03` ablations, and NautilusTrader parity runs are logged in Phase 11 JSON/MD reports only (not double-counted into `trials.parquet`).

---

## 7. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever builds features, trains `H2/H3/H4`, runs Selection backtests, or executes NautilusTrader comparisons does **not** certify their own results. An independent Statistician / Red Team verifies the SHA-256 lock below, `assert_unsealed()`, zero OI, `max(label_end_ms) <= PRETRAIN_LAST_H24_MS`, exact `0.0` same-epoch isolation (`shock = 999`), future-perturbation causality (`max |Δ| == 0.0`), pessimistic stop tie-breaks & gap fills, `trials.parquet` (`7,911` rows, `K_nominal = 762`, `K_audit_base = 769`, `K_audit_grid = 772`), `DSR(762/769/772)` recomputation, paired `168h` block-bootstrap (`B = 10,000`), `conservation_err < 1e-6 USDT`, and NautilusTrader `1.231.0` parity (`<= 5%`) on top `1×` and top non-ruined `3×/5×` House variants.
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is stored in [phase11_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase11/phase11_preregistration.sha256) in exact format `<HEX>  phase11_preregistration.md\n`. Any byte modification invalidates Phase 11 results until re-audited and re-locked.
