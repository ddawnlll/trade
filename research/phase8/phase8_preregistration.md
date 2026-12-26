# Phase 8 Pre-Registration — Calibrated Meta-Linear (`M8_lin8_cal`), Enlarged GPU Cross-Asset Temporal + Cross-Sectional Transformer (`M9a_xasset`, `M9b_xasset`) & NautilusTrader Cross-Check

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 8 GPU model training, evaluation, or NautilusTrader comparison on Phase 8 models executes  
**Lock Date (UTC):** `2026-12-26` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase8/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)  
**Governing & Input Documents:**
- Phase 7 Pre-Registration, Results & Red Team Review: [phase7_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase7/phase7_preregistration.md), [phase7_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase7/phase7_report.md), [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase7/red_team_review.md)
- Phase 8 Model Source Files (read-only lock refs): [cross_asset_mtf.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/cross_asset_mtf.py), [meta_linear.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/meta_linear.py), [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py)
- Phase 8 NautilusTrader Cross-Check Harness: [run_nautilus_comparison.py](file:///c:/Users/lgtm/Documents/trade/research/phase8/run_nautilus_comparison.py) (`nautilus_trader 1.231.0`)
- Split & Seal Guard Module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction Cost Module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 8 evaluates **exactly `9` locked variants** (`3` model families × `3` leverage tiers `{1×, 2×, 5×}`) — **zero** Selection peeking, **zero** hyperparameter tuning on Selection, **zero** seed cherry-picking, **zero** Open Interest (`OI`) features globally, **zero** live orders/exchange keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is labeled **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No Phase 8 model clears `P8-1X` / `P8-2X` / `P8-BAR-A`; no tradable edge improvement found"* is a valid, successful scientific outcome.

---

## 1. Immutable Splits, Internal Pre-Train Purge, Hard Seal, Seeds & Anchors

### 1.1 Canonical Splits & Internal Pre-Training Early-Stopping Split (Zero Selection Peek)

| Slice | Role in Phase 8 | Start `open_time` (UTC, incl.) | End `open_time` (UTC, incl.) | Daily `00:00Z` Panels (`measured`) | Hourly Bars (`measured`) | Notes |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00Z` | `2020-12-31 23:00Z` | — | `744` | Pre-window history |
| **Internal Pre-Train (`Train`)** | Fit `M8_lin8_cal` candidates, `M9a_xasset`, `M9b_xasset` (+ feature z-score scaler fit) | `2021-01-01 00:00Z` | `2022-04-30 00:00Z` | **`485`** | `11,617` | Per-horizon label purge below |
| **Internal Purge Gap** | **Excluded** between `Train` and `Val` (`48h` buffer) | `2022-05-01 00:00Z` | `2022-05-02 23:00Z` | `0` | `48` | **`internal_purge_end_ms = 1651532400000`** |
| **Internal Validation (`Val`)** | **Early stopping (`M9a`, `M9b`) & `M8` `shrinkage` selection ONLY** | `2022-05-03 00:00Z` | `2022-10-09 00:00Z` | **`160`** | `3,817` | Per-horizon purge at PG1 below |
| **Canonical Purge Gap 1 (`PG1`)** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00Z` | `2022-10-11 23:00Z` | `0` | `24` | **`pg1_purge_end_ms = 1665442800000`** (`2022-10-10 23:00Z`) |
| **Selection (OOS)** | **Blind OOS evaluation ONLY & `trials.parquet` append** (`14.17 mo` / `1.181 yr`) | `2022-10-12 00:00Z` | `2023-12-16 22:00Z` | — | `10,343` valid `h=24` (`10,368` raw) | **`61.6`** independent `168h` blocks |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00Z` | `2023-12-18 23:00Z` | — | `24` | **`SEALED_CUTOFF_MS = 1702857600000`** |
| **Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00Z` | — | — | `25,872` | `35.44 mo` / `2.953 yr` |

### 1.2 Exact Per-Horizon Label Purge Rules (Zero Internal Val & Zero Selection Leakage)

- **Hard seal invariant (`assert_unsealed()`):** Every loader, feature builder, trainer, evaluator, and NautilusTrader harness **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` (`1702857600000` = `2023-12-18 00:00:00Z`). Any access `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **`M9a_xasset` multi-horizon targets (`H = {1, 3, 7, 14}d` = `{24, 72, 168, 336}h`):** Per [cross_asset_mtf.py `compute_multihorizon_targets_4h`](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/cross_asset_mtf.py#L149-L185), target `(di, hi)` is **masked out (`mask = False`, `target = NaN`)** whenever `int(panel.ts_ms[t + h]) + 3_600_000 > purge_end_ms`.
  - **Internal `Train` (`purge_end_ms = 1651532400000`, `2022-05-02T23:00:00Z`):**
    - `H = 1d` (`24h`): effective last valid decision day **`2022-04-30 00:00Z`** (`485` days, `measured`).
    - `H = 3d` (`72h`): effective last valid decision day **`2022-04-29 00:00Z`** (`484` days, `measured`).
    - `H = 7d` (`168h`): effective last valid decision day **`2022-04-25 00:00Z`** (`480` days, `measured`).
    - `H = 14d` (`336h`): effective last valid decision day **`2022-04-18 00:00Z`** (`473` days, `measured`).
    - **Zero** `Train` labels extend past `2022-05-02 23:00Z` (`0` overlap with `Val` starting `2022-05-03 00:00Z`).
  - **Internal `Val` (`purge_end_ms = 1665442800000`, `2022-10-10T23:00:00Z`):**
    - `H = 1d` (`24h`): effective last valid decision day **`2022-10-09 00:00Z`** (`160` days, `measured`).
    - `H = 3d` (`72h`): effective last valid decision day **`2022-10-07 00:00Z`** (`158` days, `measured`).
    - `H = 7d` (`168h`): effective last valid decision day **`2022-10-03 00:00Z`** (`154` days, `measured`).
    - `H = 14d` (`336h`): effective last valid decision day **`2022-09-26 00:00Z`** (`147` days, `measured`).
    - **Zero** `Val` labels extend past `2022-10-10 23:00Z` (`0` overlap with `PG1` `2022-10-11` or `Selection >= 2022-10-12 00:00Z`).
- **`M8_lin8_cal` & `M9b_xasset` `24h` targets (`label_end_ms = ts[t+24] + 5m`):**
  - `Train` last day `2022-04-30 00:00Z` → `label_end_ms = 2022-05-01T00:05:00Z <= 2022-05-02T23:00:00Z` (`485` days, `measured`; `0` overlap with `Val`).
  - `Val` last day `2022-10-09 00:00Z` → `label_end_ms = 2022-10-10T00:05:00Z <= 2022-10-10T23:00:00Z` (`160` days, `measured`; `0` overlap with `PG1`/`Selection`).
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Under assumed cross-coin correlation `ρ = 0.7`, `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arith.). All CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 10,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (`alt5_pit_nosurv` zero-2026 survivorship), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, `RT-P6-02` (`s_ofi_z` centered Pre-train mean in `[-0.15, +0.15]`), `RT-P6-07` unified `active_nf` mask, and **zero Open Interest (`OI`)** globally.

### 1.3 Immutable Phase 8 Seeds (`assumed` locked constants)

```text
SEEDS_P8_TORCH = (20260801, 20260802, 20260803)
SEED_P8_BOOT   = 20260811
SEED_P8_MC_DD  = 20260812
```

- **3-seed ensemble rule:** For `M9a_xasset` and `M9b_xasset`, the traded signal is the **unweighted arithmetic mean across all 3 seeds** computed *before* portfolio construction (zero seed cherry-picking). Reports **MUST** disclose individual seed `min`, `max`, and `std` of Selection `acct_10k_top30` `taker_1x` `net_sharpe` and `ann_log_growth`.
- **Bootstrap & MC RNG:** `numpy.random.SeedSequence(SEED_P8_BOOT)` for all **`B = 10,000`** `168h` circular block-bootstrap CIs and paired tests; `numpy.random.SeedSequence(SEED_P8_MC_DD)` for all **`10,000`-path** `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock, `-25%` daily-loss breaker active).
- **Hardware execution:** Real GPU execution (AMD Radeon RX 7800 XT via ROCm/CUDA or honest fallback logged via [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py)). Never fake GPU usage. Log exact `torch_version`, `hip_version`/`cuda_version`, `device_name`, `peak_vram_mb`, and real GPU vs CPU forward+backward step benchmark (`ms/step`).

### 1.4 Verified Entering Selection Anchors (`acct_10k_top30` unless noted, `measured` from `research/trials.parquet`)

| Anchor ID | Role | Track / Cost | Net PnL ($) | Ann LogG (`/yr`) | Net SR | Max DD (`%`) | `P30` Base |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`P1_e6_base`** | Primary `1×` baseline | `10k top30` / `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.1590` | `10.04%` | `0.0005` |
| `P1_e6_base` | `1×` stress | `10k top30` / `taker_2x` | `+$683.84` | `+0.0560` | `+0.4686` | — | — |
| `P1_e6_base` | `1×` owner acct | `100 alt5` / `taker_1x` | `+$9.41` | `+0.0762` | `+0.9989` | `6.74%` | `0.0000` |
| **`N4_btcspill_s12`** | Primary `1×` spillover | `10k top30` / `taker_1x` | `+$2,691.26` | `+0.2019` | `+1.5458` | `6.83%` | `0.0000` |
| `N4_btcspill_s12` | `1×` stress | `10k top30` / `taker_2x` | `+$1,664.11` | `+0.1304` | `+1.0201` | — | — |
| `N4_btcspill_s12` | `1×` owner acct | `100 alt5` / `taker_1x` | `+$6.49` | `+0.0533` | `+0.7854` | `4.80%` | `0.0000` |
| **`L1_e6_lev2x_s24`** | `2×` baseline | `10k top30` / `taker_1x` | `+$4,326.03` | `+0.3045` | `+1.2255` | `18.98%` | `0.1014` |
| `L1_e6_lev2x_s24` | `2×` stress | `10k top30` / `taker_2x` | `+$1,432.82` | `+0.1134` | `+0.5432` | — | — |
| **`S1_e6btc_lev2x_s24`** | `2×` **`POST_HOC`** ref | `10k top30` / `taker_1x` | `+$5,681.90` | `+0.3811` | `+1.5204` | `13.55%` | `0.0298` |
| `S1_e6btc_lev2x_s24` | `2×` **`POST_HOC`** stress | `10k top30` / `taker_2x` | `+$3,072.82` | `+0.2269` | `+0.9583` | — | — |
| **`N4_btcspill_lev5x_s60`** | `5×` spillover | `10k top30` / `taker_1x` | `+$18,800.10` | `+0.8959` | `+1.6623` | `32.16%` | `0.7576` |
| `N4_btcspill_lev5x_s60` | `5×` stress | `10k top30` / `taker_2x` | `+$9,946.17` | `+0.5848` | `+1.1996` | — | — |
| **`S1_e6btc_lev5x_s60`** | `5×` **`POST_HOC`** ref | `10k top30` / `taker_1x` | `+$19,409.00` | `+0.9136` | `+1.6784` | `31.49%` | `0.7794` |
| `S1_e6btc_lev5x_s60` | `5×` **`POST_HOC`** stress | `10k top30` / `taker_2x` | `+$9,487.04` | `+0.5651` | `+1.1651` | — | — |
| `M5_lin8_s12` | Phase 7 linear ref | `10k top30` / `taker_1x` | `+$1,943.73` | `+0.1504` | `+1.1500` | `9.79%` | `0.0005` |
| `M6a_dmtf_pre_s12` | Phase 7 Stage 1 ref | `10k top30` / `taker_1x` | `-$349.75` | `-0.0302` | `-0.1661` | `15.46%` | `0.0117` |
| `M6b_dmtf_pt_s12` | Phase 7 Stage 2 ref | `10k top30` / `taker_1x` | `+$1,660.18` | `+0.1301` | `+1.0157` | `12.78%` | `0.0023` |
| `M6c_dmtf_cont_s12` | Phase 7 Stage 3 ref | `10k top30` / `taker_1x` | `+$1,677.87` | `+0.1314` | `+1.0252` | `12.54%` | `0.0014` |

- **Entering `trials.parquet` state (`measured`):** **`5,049` data rows**, `15` columns, `561` unique `(phase, variant_name, universe, account_size_usdt, slice)` configs (`507` Selection configs incl. `63` unsanitized `phase2_round1` + `54` Pre-training configs), **`K_nominal = 444`** (sanitized Selection `net_sharpe` count), **`K_audit_grid = 451`** (`444 + 7` Phase 4 Pre-training calibration grid points).

---

## 2. Locked Model Specifications (`3` Families × `3` Leverage Tiers = `9` Variants)

### 2.1 Shared Portfolio Simulator & Leverage Tiers (Exact Phase 4B / 6 / 7 Engine)

All `9` Phase 8 variants execute through the exact locked Phase 4B/6/7 simulator (daily `00:00Z` signal → `p_bar_5m[t+1]` fill, `720h` shrinkage covariance `lambda_cov = 0.10`, `SIGMA_ANN_FLOOR = 0.10`, [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer `kappa_b = 4.0`, `Decimal` `ROUND_FLOOR` step/notional quantization, `5.0 bps/side` VIP 0 taker + spread + vol-slip, cross-margin Tier 1 MMR `0.50%` BTC/ETH / `1.00%` alts + `50 bps` liquidation fee, `-25.0%` UTC daily-loss breaker, zero SL/TP/trailing stops):
- **`1×` tier (`_s12`):** `sigma_target = 0.12`, `G_max = 1.0` (primary mandate `<= 1.0×` equity).
- **`2×` tier (`_lev2x_s24`):** `sigma_target = 0.24`, `G_max = 2.0`.
- **`5×` tier (`_lev5x_s60`):** `sigma_target = 0.60`, `G_max = 5.0` (research-only leverage tier).

### 2.2 `CrossAssetTradingTransformer` Exact Parameter Audit (`measured`, [cross_asset_mtf.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/cross_asset_mtf.py))

| Component | Locked Specification | Params / Seed (`measured`) |
| --- | --- | ---: |
| `input_proj` | `Linear(12, 64)` (zero coin ID embedding) | **`832`** |
| `pos_enc` | Fixed sinusoidal PE `(1, 64, 64)` (non-trainable buffer) | **`0`** |
| `temporal_encoder` | `3` × `TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, dropout=0.20, activation='gelu', batch_first=True, norm_first=True)` + causal mask (`is_causal=True`, `L = 64d`) | **`149,952`** |
| `temporal_norm` | `LayerNorm(64)` | **`128`** |
| `cross_encoder` | `2` × `TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, dropout=0.20, activation='gelu', batch_first=True, norm_first=True)` across active coins at day `t` only (`src_key_padding_mask = ~active_mask`, all-masked row guard) | **`99,968`** |
| `final_norm` | `LayerNorm(64)` | **`128`** |
| **Shared backbone subtotal** | **`input_proj + temporal_encoder + temporal_norm + cross_encoder + final_norm`** | **`251,008`** |
| `M9a` head (`multi_horizon`) | `Linear(64, 4)` (`H = {1, 3, 7, 14}` days) | **`260`** → Total **`251,268`** |
| `M9b` head (`scalar`) | Zero-init `Linear(64, 1)` residual over `M8_lin8_cal` | **`65`** → Total **`251,073`** |

### 2.3 Exact Model & Training Specs (Zero TBDs)

| Model Family | Params | Inputs & Features | Training Data & Objective | Hyperparameters & Selection Rule | Signal Output → Engine |
| --- | ---: | --- | --- | --- | --- |
| **`M8_lin8_cal`** | **`8`** *(zero intercept)* | Exact `8` bounded core factors `f_1..f_8 ∈ [-1, +1]` (same as Phase 7 `M5_lin8`; exclude rows with any `NaN` in `f_1..f_8`) | Train strictly on internal Pre-train `Train` (`2021-01-01..2022-04-30`, `485` contiguous days). Objective: `VolNorm`-aligned direct `L_log` (`m_cost=2.0, eps_c=1e-4, lambda_var=0.5, daily_sigma_target=0.12/sqrt(365), g_max=1.0`) **`+ shrinkage * ||w - w_E6||_2^2`**. | `epochs=30`, `AdamW(lr=2e-2, wd=0.0)`, grad clip `1.0`, `init w_E6 = [1,0,...,0]`. **Select best `shrinkage` from `{0.0005, 0.002, 0.005, 0.02}` (`4` candidates) strictly on internal `Val` (`2022-05-03..2022-10-09`) `VolNorm` `L_log` loss ONLY (NO Selection peek).** Frozen on Selection. | `s_M8 = tanh(sum_{k=1..8} w_k * f_k)` |
| **`M9a_xasset`** | **`251,268`/seed** (`3` seeds) | `12` standardized daily `00:00Z` features (`L = 64d`, `F = 12`, z-score scaler fit strictly on internal `Train` `top30_pit` valid rows, clip `[-5,+5]`, `NaN -> 0.0` post-std, drop query slots with `> 3` missing features, `max_slots = 30`) | `3`-seed ensemble (`SEEDS_P8_TORCH`). Train on internal `Train` (`purge_end_ms = 2022-05-02 23:00Z`); early stop on internal `Val` (`purge_end_ms = 2022-10-10 23:00Z`). Multi-horizon **`H = {1, 3, 7, 14}d`** vol-normalized `p_bar_5m` log-return target (`clip[-10, +10]`), masked **`HuberLoss(delta=1.0)`**. Frozen on Selection. | `max_epochs=35`, `patience=6` (tol `1e-5`), `batch_size=16`, `AdamW(lr=5e-4, wd=3e-2)`, `CosineAnnealingLR(eta_min=0.05*lr)`, grad clip `1.0`. | `s_M9a = mean_seed[tanh(0.15*y1 + 0.25*y3 + 0.30*y7 + 0.30*y14)]` |
| **`M9b_xasset`** | **`251,073`/seed** (`3` seeds) | Same `12` standardized daily features (`L = 64d`, `F = 12`, `max_slots = 30`) + frozen `s_M8` baseline | `3`-seed ensemble (`SEEDS_P8_TORCH`). Initialized from same-seed **`M9a` backbone** + **zero-init `scalar` head `(W, b) = (0, 0)`** (step-0 `≡ M8_lin8_cal`). Train on contiguous **`32`-day** chronological chunks in internal `Train`; record epoch-0 `Val` loss and early stop on contiguous internal `Val` (`160` days). Objective: differentiable `VolNorm`-aligned **`L_log`** (`m_cost=2.0, eps_c=1e-4, lambda_var=0.5`) **`+ beta_res * mean((0.50*tanh(raw))^2)`** with **`beta_res = 0.05`**. Frozen on Selection. | `max_epochs=20`, `patience=5` (tol `1e-6`), `chunk_len=32`, `AdamW(lr=2e-4, wd=3e-2)`, grad clip `1.0`, `beta_res=0.05`. | `s_M9b = mean_seed[clip(s_M8 + 0.50*tanh(raw), -1, 1)]` |

### 2.4 Exact `9` Phase 8 Variant IDs

1. `M8_lin8_cal_s12` (`1×`)  
2. `M8_lin8_cal_lev2x_s24` (`2×`)  
3. `M8_lin8_cal_lev5x_s60` (`5×`)  
4. `M9a_xasset_s12` (`1×`, 3-seed mean)  
5. `M9a_xasset_lev2x_s24` (`2×`, 3-seed mean)  
6. `M9a_xasset_lev5x_s60` (`5×`, 3-seed mean)  
7. `M9b_xasset_s12` (`1×`, 3-seed mean)  
8. `M9b_xasset_lev2x_s24` (`2×`, 3-seed mean)  
9. `M9b_xasset_lev5x_s60` (`5×`, 3-seed mean)

---

## 3. Mandatory Pre-Run Architectural, Integrity & Parity Tests

All tests below **MUST** `PASS` before accepting any Phase 8 result:

1. **Hard seal & Zero-OI:** `assert_unsealed()` (`max(open_time_ms) < 1702857600000`); `0` OI columns or references.
2. **Exact parameter counts:** Assert `M9a_xasset == 251,268` and `M9b_xasset == 251,073` (`M8_lin8_cal == 8`).
3. **Strict temporal causality:** Perturbing any input timestep strictly `> t` yields **`max |Δout(t)| == 0.0`**.
4. **Strict coin permutation equivariance:** Applying any permutation `π` to coin slots `(x[:, π], active_mask[:, π])` produces **`max |out(π(x)) - π(out(x))| < 1e-5`**.
5. **Strict `active_mask` padding invariance & all-masked batch safety:** Arbitrarily mutating padded slots (`~active_mask`) changes active-coin outputs by **`max |Δ| < 1e-5`**; an all-`False` batch row produces finite zero outputs (zero `NaN`/`Inf` softmax).
6. **Step-0 residual identity:** Before gradient step `1`, **`M9b_xasset == M8_lin8_cal`** across all valid `Val` coin-days with **`max |Δ| == 0.0`** for all `3` seeds.
7. **Per-horizon internal purge & contiguous chunk assertions:** Verify `M9a` `Train` max `ts[t+h]+1h <= 1651532400000`, `Val` max `ts[t+h]+1h <= 1665442800000`, and `M9b` `Train` chunks & `Val` window have `100%` consecutive `1d` spacing (`np.all(np.diff(idx) == 1)`).
8. **Real GPU execution & honest timing telemetry:** Record active device (`AMD Radeon RX 7800 XT` via ROCm/CUDA or honest fallback if unavailable), `peak_vram_mb`, and real GPU vs CPU forward+backward step benchmark (`ms/step`) using [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py).
9. **Independent NautilusTrader `1.231.0` cross-check:** Run `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`) on the **top Phase 8 `1×` model** (`acct_10k_top30`, `p_fill`), reconciling external spread/vol-slip/funding ledgers. Parity gate: **`|Δ Net PnL| <= 5%` OR `<= $2.00`**.

---

## 4. Evaluation Matrix & Immutable Pass/Fail Gates

### 4.1 Evaluation Matrix (Selection OOS — Never Pool `$100` with `$10k`)

- **Tracks (`3`):** `$10,000 top30_pit` (`acct_10k_top30`), `$1,000 top30_pit` (`acct_1k_top30`), and **`$100 alt5_pit_nosurv`** (`acct_100_alt5_nosurv`, primary owner account size, zero survivorship).
- **Cost regimes (`2`):** `taker_1x` (`m = 1.0`) and `taker_2x` (`m = 2.0`).
- **Fixed VPS infra fee deductions (`assumed`):** **`$0 / $2 / $5 / $10 / $20 / month`** across exact `14.17 mo` Selection duration (`$2/mo = $28.34`).
- **Mandatory metrics per variant × track × cost:** `net_log_growth_ann`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_return_pct`, `net_sharpe`, `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m` (**base** AND **`ρ = 1.0` tail shock**, `10,000` paths, `SEED_P8_MC_DD`, `25%` breaker active), `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `min_eq_mm_ratio`, `ex-SOL` & `ex-23-03` (`ex-2023-03` SVB/USDC depeg) ablations, **`-30%` 1h flash-crash stress test** (peak-gross hour, mandatory for `5×` disclosure), **paired `168h` circular block-bootstrap (`B = 10,000`, `SEED_P8_BOOT`, `one-sided p` and `95%` CI)**, individual seed dispersion (`min`/`max`/`std` for `M9a`/`M9b`), and **`DSR(K_nominal = 498)`** & **`DSR(K_audit_grid = 508)`** (also report `DSR(K = 505)` for Phase 7 formula continuity, plus `psr_k1`).

### 4.2 Immutable Pass/Fail Gates (Must Remain Unchanged Post-Hoc)

| Gate | Track / Tier | Mandatory Pass Criteria (ALL Required) |
| --- | --- | --- |
| **`P8-1X`** | `$10,000 top30_pit`, `1×` (`taker_1x` unless noted) | Beats **`P1_e6_base`** (`+$1,971.55`, `LogG +0.1524`, `NSR +1.1590`) **AND** beats **`N4_btcspill_s12`** (`+$2,691.26`, `LogG +0.2019`, `NSR +1.5458`) on paired `168h` block-bootstrap (`B = 10,000`, **`p_one_sided < 0.05`**); **`P30_base < 5%`**; **`DSR(K_nominal = 498) >= 95%` AND `DSR(K_audit_grid = 508) >= 95%`**; positive `ex-SOL` (`LogG > 0`); positive `ex-23-03` (`LogG > 0`); positive at `taker_2x` (`LogG > 0`); `ruin == False` (`liquidations == 0`). |
| **`P8-2X`** | `$10,000 top30_pit`, `2×` (`taker_1x` unless noted) | Beats **`L1_e6_lev2x_s24`** (`+$4,326.03`, `LogG +0.3045`, `NSR +1.2255`) **AND** **`S1_e6btc_lev2x_s24`** (`+$5,681.90`, `LogG +0.3811`, `NSR +1.5204`; note `S1` is `POST_HOC` reference only); **`P30_base < 5%`** *(expected likely breach at `2×` — report honestly, never waive!)*; **`DSR(K_nominal = 498) >= 95%` AND `DSR(K_audit_grid = 508) >= 95%`**; positive `ex-SOL` & `ex-23-03`; positive at `taker_2x`; `ruin == False` (`liquidations == 0`). |
| **`P8-5X`** | `$10,000 top30_pit`, `5×` (research-only) | Beats **`N4_btcspill_lev5x_s60`** (`+$18,800.10`, `LogG +0.8959`, `NSR +1.6623`) **AND** **`S1_e6btc_lev5x_s60`** (`+$19,409.00`, `LogG +0.9136`, `NSR +1.6784`; `S1` `POST_HOC` ref). **Mandatory risk disclosure:** `P30_base`, `P30_rho1`, `-30%` 1h flash-crash survival & `-25%` daily breaker trigger, `liquidations`, `ruin`, `min_eq_mm_ratio`, `taker_2x` net result. (Research-only; never replaces `<= 1×` primary mandate.) |
| **`P8-BAR-A`** | **`$100 alt5_pit_nosurv`** (owner acct) | Positive net profit **after `$2/mo` fixed infra fee** (`$28.34` over `14.17 mo` Selection); **`ex-SOL > 0`**; **`P30_base < 5%`**; `ruin == False` (`liquidations == 0`). |

---

## 5. Multiple-Testing Ledger Accounting (`research/trials.parquet`)

| Stage | Variants | Tracks | Cost Regimes | New Selection Configs | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 7)** | — | — | — | — | — | — | **`5,049`** | **`444`** | **`451`** *(+7 P4 cal)* |
| **Phase 8 (`phase8_xasset_gpu`)** | **`9`** (`3` models × `3` lev) | **`3`** | **`2`** | **`54`** | **`9`** | **`+486`** | **`5,535`** | **`498`** | **`505`** *(base)* / **`508`** *(+3 M8 shrink)* |

- **Exact `K_nominal` / `K_audit_grid` reconciliation (`measured`):**
  - Entering `research/trials.parquet` holds `5,049` rows = `561` unique configs × `9` metrics (`507` Selection configs − `63` unsanitized `phase2_round1` configs = **`444` sanitized Selection `net_sharpe` trials** = `K_nominal`).
  - Phase 7 added `15` variants × `3` tracks × `2` costs = `90` configs (`+810` rows: `4,239 → 5,049`; `K_nominal: 354 → 444`; `K_audit_grid: 361 → 451`).
  - Phase 8 adds **`9` variants × `3` tracks × `2` costs = `54` configs** (`+486` rows: **`5,049 → 5,535`**; **`K_nominal: 444 → 498`**).
  - `K_audit_grid` carryover from Phase 4's `7` Pre-training calibration grid points: `451 + 54 =` **`505`** (base formula matching Phase 7). Adding the **`3` unselected `M8_lin8_cal` internal-Validation `shrinkage` candidates** from `{0.0005, 0.002, 0.005, 0.02}` (the `4th` selected candidate is already counted inside the `54` configs) yields **`K_audit_grid = 508`**. Phase 8 **MUST** report **`DSR(K_nominal = 498)`** and **`DSR(K_audit_grid = 508)`** as primary DSR metrics (plus `DSR(K = 505)` for continuity).
- **Exact `15`-column schema & `9` `metric_name` entries (unchanged from Phase 7):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`; metrics: `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k498`**; record `dsr_k505`, `dsr_k508`, `psr_k1`, `monthly_comp_pct`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `m8_selected_shrinkage`, `seed_min_sr`, `seed_max_sr`, `K_nominal_sel=498`, `K_audit_base=505`, `K_audit_grid=508` in `notes`).
- **Non-counted items:** Pre-run unit tests, internal `Train`/`Val` diagnostics, stress tests, `ex-SOL`/`ex-23-03` ablations, GPU/CPU benchmarks, and NautilusTrader parity runs are recorded in Phase 8 JSON/MD reports only (not double-counted into `trials.parquet`).

---

## 6. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever runs Phase 8 GPU training, backtests, or NautilusTrader comparison does **not** certify their own results. Independent Statistician / Red Team verifies the SHA-256 lock below, `assert_unsealed()`, `0` OI columns, per-horizon internal purge bounds, `M9a/M9b` parameter/causality/equivariance/padding/step-0 tests, `trials.parquet` (`5,535` rows, `K_nominal = 498`, `K_audit_grid = 508`), `DSR` recomputation, paired `168h` block-bootstrap (`B = 10,000`), and NautilusTrader `1.231.0` parity (`<= 5%` or `<= $2.00`).
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is stored in [phase8_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_preregistration.sha256). Any byte modification invalidates Phase 8 results until re-audited and re-locked.
