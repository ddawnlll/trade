# Phase 9 Pre-Registration — `~1.01M`-Parameter `LargeCrossAssetTradingTransformer` with SFT Warm-Start (`M10a_1m_sft`), On-Policy `PPO` (`M10b_1m_ppo`) & Critic-Free `GRPO` (`M10c_1m_grpo`)

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 9 model code executes, trains, or evaluates  
**Lock Date (UTC):** `2026-12-26` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase9/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) *(read-only entering baseline; append only after Phase 9 completes and passes pre-run tests)*  
**Governing & Input Documents:**
- Phase 9 Literature Memo: [arxiv_rl_posttrain_memo.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/arxiv_rl_posttrain_memo.md) (ArXiv anchors: [`2512.23773`](https://arxiv.org/abs/2512.23773), [`2502.11433`](https://arxiv.org/abs/2502.11433), [`2502.07393`](https://arxiv.org/abs/2502.07393), [`2011.09607`](https://arxiv.org/abs/2011.09607), [`2112.08534`](https://arxiv.org/abs/2112.08534), [`2412.12516`](https://arxiv.org/abs/2412.12516), [`1904.04912`](https://arxiv.org/abs/1904.04912))
- Phase 8 Pre-Registration & Entering Ledger: [phase8_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_preregistration.md), [phase8_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_preregistration.sha256)
- Split & Seal Guard Module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction Cost Module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))
- Device Telemetry Module: [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py)

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 9 evaluates **exactly `12` locked variants** (`3` model families × `4` leverage tiers `{1×, 2×, 5×, 8×}`) — **zero** Selection peeking, **zero** hyperparameter tuning on Selection, **zero** seed cherry-picking, **zero** Open Interest (`OI`) features globally, **zero** live orders/exchange keys, and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is labeled **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No Phase 9 model clears `P9-1X` / `P9-RL-GAIN` / `P9-10PCT-10K` / `P9-10PCT-100`; no tradable edge improvement found"* is a valid, successful scientific outcome. Never weaken a gate post-hoc.

---

## 1. Immutable Splits, Internal Pre-Train Purge, Hard Seal, Seeds & Entering Anchors

### 1.1 Canonical Splits & Internal Pre-Training Early-Stopping Split (Zero Selection Peek)

| Slice | Role in Phase 9 | Start `open_time` (UTC, incl.) | End `open_time` (UTC, incl.) | Daily `00:00Z` Panels (`measured`) | Hourly Bars (`measured`) | Exact Timestamp Bound (ms UTC) |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00Z` | `2020-12-31 23:00Z` | — | `744` | Pre-window history |
| **Internal Pre-Train (`Train`)** | Fit `M10a_1m_sft` (Stage 1a/1b), `M10b_1m_ppo`, `M10c_1m_grpo` (+ scaler fit) | `2021-01-01 00:00Z` | `2022-04-30 00:00Z` | **`485`** | `11,617` | `1609459200000 .. 1651276800000` |
| **Internal Purge Gap** | **Excluded** between `Train` and `Val` (`48h` buffer) | `2022-05-01 00:00Z` | `2022-05-02 23:00Z` | `0` | `48` | **`internal_purge_end_ms = 1651532400000`** (`2022-05-02T23:00:00Z`) |
| **Internal Validation (`Val`)** | **Early stopping (`M10a`) & checkpoint selection (`M10b`, `M10c`) ONLY** | `2022-05-03 00:00Z` | `2022-10-09 00:00Z` | **`160`** | `3,817` | `1651536000000 .. 1665273600000` |
| **Canonical Purge Gap 1 (`PG1`)** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00Z` | `2022-10-11 23:00Z` | `0` | `24` | **`pg1_purge_end_ms = 1665442800000`** (`2022-10-10T23:00:00Z`) |
| **Canonical Selection (OOS)** | **Blind OOS evaluation ONLY & `trials.parquet` append** (`14.17 mo` / `1.1807 yr`) | `2022-10-12 00:00Z` | `2023-12-16 22:00Z` | — | `10,343` valid `h=24` (`10,368` raw) | `1665532800000 .. 1702764000000` |
| **Purge Gap 2** | **Excluded + SEALED** | `2023-12-18 00:00Z` | `2023-12-18 23:00Z` | — | `24` | **`SEALED_CUTOFF_MS = 1702857600000`** (`2023-12-18T00:00:00Z`) |
| **Canonical Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-19 00:00Z` | — | — | `25,872` | `>= 1702857600000` (FORBIDDEN) |

### 1.2 Exact Per-Horizon Label Purge, Leakage Guard & Effective Sample Size

- **Hard seal invariant (`assert_unsealed()`):** Every loader, feature builder, environment, trainer, evaluator, and NautilusTrader harness **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` (`1702857600000` = `2023-12-18T00:00:00Z`). Any access `>= 1702857600000` **MUST** raise `SealedSliceError`.
- **Stage 1a (`M10a_1m_sft` multi-horizon `H = {1, 3, 7, 14}d` = `{24, 72, 168, 336}h`):** Mask target `(di, hi)` out (`mask = False`, `target = NaN`) whenever `int(panel.ts_ms[t + h]) + 3_600_000 > purge_end_ms`:
  - Internal `Train` (`purge_end_ms = 1651532400000`, `2022-05-02T23:00:00Z`): effective last valid decision days are `2022-04-30` (`H=1d`, `485d`), `2022-04-29` (`H=3d`, `484d`), `2022-04-25` (`H=7d`, `480d`), `2022-04-18` (`H=14d`, `473d`) (`measured` inherited from Phase 8). Zero overlap with `Val >= 2022-05-03 00:00Z`.
  - Internal `Val` (`purge_end_ms = 1665442800000`, `2022-10-10T23:00:00Z`): effective last valid decision days are `2022-10-09` (`H=1d`, `160d`), `2022-10-07` (`H=3d`, `158d`), `2022-10-03` (`H=7d`, `154d`), `2022-09-26` (`H=14d`, `147d`) (`measured` inherited from Phase 8). Zero overlap with `PG1` or `Selection >= 2022-10-12 00:00Z`.
- **Stage 1b (`M10a_1m_sft` residual) & Stage 2 (`M10b_1m_ppo`, `M10c_1m_grpo`) `24h` step targets (`label_end_ms = ts[t+24] + 5m`):**
  - `Train` last day `2022-04-30 00:00Z` → `label_end_ms = 2022-05-01T00:05:00Z <= 1651532400000` (`485` days, `measured`; `0` overlap with `Val`).
  - `Val` last day `2022-10-09 00:00Z` → `label_end_ms = 2022-10-10T00:05:00Z <= 1665442800000` (`160` days, `measured`; `0` overlap with `PG1`/`Selection`).
- **Locked `M8_lin8_cal` baseline:** Reuse the frozen Phase 8 `M8_lin8_cal` coefficients (`shrinkage = 0.0005` selected strictly on internal `Val` in Phase 8, `measured` from `trials.parquet` notes) with **zero** re-tuning on Selection.
- **Effective sample size disclosure:** Selection has `10,343` nominal hourly bars (**`61.6` independent `168h` blocks**, `measured`). Under cross-coin correlation `ρ = 0.7` (`assumed`), cross-sectional `N_eff = 30 / (1 + 29 × 0.7) = 1.41` (`measured` arithmetic). All CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 10,000`)**.
- **Inherited hygiene:** `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (`alt5_pit_nosurv` zero-2026 survivorship), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, `RT-P6-02` (`s_ofi_z` centered Pre-train mean in `[-0.15, +0.15]`), `RT-P6-07` unified `active_nf` mask, and **zero Open Interest (`OI`)** globally.

### 1.3 Immutable Phase 9 Seeds (`assumed` locked constants)

```text
SEEDS_P9_TORCH = (20260901, 20260902, 20260903)
SEED_P9_BOOT   = 20260911   # B = 10,000, L = 168h circular block bootstrap
SEED_P9_MC_DD  = 20260912   # 10,000 paths, P(DD >= 30%, 12m) MC (base & rho=1.0)
```

- **3-seed ensemble rule:** For `M10a_1m_sft`, `M10b_1m_ppo`, and `M10c_1m_grpo`, the evaluated signal (and causal RL risk multiplier `m_t` for `M10b`/`M10c`) is the **unweighted arithmetic mean across all `3` seeds** computed *before* portfolio construction (zero seed cherry-picking). Reports **MUST** disclose individual seed `min`, `max`, and `std` of Selection `acct_10k_top30` `taker_1x` `net_sharpe` and `ann_log_growth`.
- **Bootstrap & MC RNG:** `numpy.random.SeedSequence(SEED_P9_BOOT)` for all **`B = 10,000`** `168h` circular block-bootstrap CIs and paired tests; `numpy.random.SeedSequence(SEED_P9_MC_DD)` for all **`10,000`-path** `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock, `-25%` UTC daily-loss breaker active).
- **Hardware execution:** Real GPU execution on **AMD Radeon RX 7800 XT** via ROCm/CUDA or honest fallback logged via [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py). Log exact `torch_version`, `hip_version`/`cuda_version`, `device_name`, `peak_vram_mb`, and real GPU vs CPU forward+backward step benchmark (`ms/step`).

### 1.4 Verified Entering Selection Anchors (`acct_10k_top30`, `measured` from `research/trials.parquet`)

| Anchor ID | Role | Cost Regime | Net PnL ($) | Ann LogG (`/yr`) | Monthly Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base | `DSR` (`K=498`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`P1_e6_base`** | Primary `1×` baseline | `taker_1x` | `+$1,971.55` | `+0.1524` | `+1.28%` | `+1.1590` | `10.04%` | `0.0005` | — |
| `P1_e6_base` | `1×` stress | `taker_2x` | `+$683.84` | `+0.0560` | `+0.47%` | `+0.4686` | — | — | — |
| **`N4_btcspill_s12`** | Primary `1×` spillover | `taker_1x` | `+$2,691.26` | `+0.2019` | `+1.70%` | `+1.5458` | `6.83%` | `0.0000` | — |
| `N4_btcspill_s12` | `1×` stress | `taker_2x` | `+$1,664.11` | `+0.1304` | `+1.09%` | `+1.0201` | — | — | — |
| **`M8_lin8_cal_s12`** | Phase 8 residual base (`1×`) | `taker_1x` | `+$2,267.46` | `+0.1731` | `+1.45%` | `+1.3405` | `6.95%` | `0.0000` | `0.0215` |
| `M8_lin8_cal_s12` | Phase 8 residual base (`1×`) | `taker_2x` | `+$1,333.71` | `+0.1060` | — | `+0.8456` | `9.11%` | `0.0008` | `0.0053` |
| **`M9b_xasset_s12`** | Phase 8 Transformer ref (`1×`) | `taker_1x` | `+$2,608.07` | `+0.1963` | `+1.65%` | `+1.5112` | `6.50%` | `0.0000` | `0.0330` |
| `M9b_xasset_s12` | Phase 8 Transformer ref (`1×`) | `taker_2x` | `+$1,667.68` | `+0.1306` | `+1.09%` | `+1.0271` | `7.87%` | `0.0000` | `0.0091` |
| `M9b_xasset_lev2x_s24` | Phase 8 Transformer ref (`2×`) | `taker_1x` | `+$5,804.76` | `+0.3877` | `+3.28%` | `+1.5566` | `12.92%` | `0.0221` | `0.0368` |
| `M9b_xasset_lev5x_s60` | Phase 8 Transformer ref (`5×`) | `taker_1x` | `+$20,788.20` | `+0.9524` | `+8.26%` | `+1.7386` | `27.91%` | `0.7210` | `0.0562` |
| `M9b_xasset_lev5x_s60` | Phase 8 Transformer ref (`5×`) | `taker_2x` | `+$12,096.81` | `+0.6715` | `+5.76%` | `+1.3233` | `32.08%` | `0.8477` | `0.0207` |
| `M9b_xasset_s12` (`$100 alt5`) | Phase 8 owner acct (`1×`) | `taker_1x` | `+$14.30` | `+0.1132` | — | `+1.7374` | `4.15%` | `0.0000` | — |
| `M9b_xasset_lev5x_s60` (`$100 alt5`) | Phase 8 owner acct (`5×`) | `taker_1x` | `+$96.05` | `+0.5702` | — | `+1.2289` | `30.54%` | `0.7069` | — |

*(Note: `P1_e6_base` and `N4_btcspill_s12` `Monthly Comp (%)` computed as `(exp(ann_log_growth / 12) - 1) × 100` from `trials.parquet` `net_log_growth_ann`; `M8`/`M9b` values read directly from `trials.parquet` `notes`.)*

- **Entering `trials.parquet` state (`measured`):** **`5,535` data rows**, `15` columns, `615` unique `(phase, variant_name, universe, account_size_usdt, slice)` configs (`561` Selection configs incl. `63` unsanitized `phase2_round1` + `54` Pre-training configs), last ID **`P8-5535`**, **`K_nominal = 498`** (sanitized Selection `net_sharpe` count), **`K_audit_base = 505`** (`498 + 7` Phase 4 Pre-training calibration grid), **`K_audit_grid = 508`** (`505 + 3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates).

---

## 2. Locked Model Specifications (`3` Families × `4` Leverage Tiers = `12` Variants)

### 2.1 Shared Portfolio Simulator & Leverage Tiers (Exact Phase 4B / 6 / 7 / 8 Engine)

All `12` Phase 9 variants execute through the locked portfolio simulator (daily `00:00Z` signal → `p_bar_5m[t+1]` fill, `720h` shrinkage covariance `lambda_cov = 0.10`, `SIGMA_ANN_FLOOR = 0.10`, [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer `kappa_b = 4.0`, `Decimal` `ROUND_FLOOR` step/notional quantization, `5.0 bps/side` VIP 0 taker + spread + vol-slip, cross-margin Tier 1 MMR `0.50%` BTC/ETH / `1.00%` alts + `50 bps` liquidation fee, `-25.0%` UTC daily-loss breaker, zero SL/TP/trailing stops). For `M10b`/`M10c`, the learned causal multiplier `m_t ∈ [0.50, 1.50]` scales target risk *before* the hard external `G_max` leverage cap.

| Tier Suffix | Label | `sigma_target` (`assumed`) | Hard `G_max` (`assumed`) | Mandate Role |
| --- | --- | ---: | ---: | --- |
| `_s12` | **`1×`** | `0.12` | `1.0` | Primary mandate (`<= 1.0×` equity) |
| `_lev2x_s24` | **`2×`** | `0.24` | `2.0` | Moderate leverage benchmark |
| `_lev5x_s60` | **`5×`** | `0.60` | `5.0` | High-leverage research tier |
| `_lev8x_s96` | **`8×`** | `0.96` | `8.0` | **Research-only `10%/mo` stress tier** |

### 2.2 `LargeCrossAssetTradingTransformer` Exact Parameter Audit (`measured` arithmetic)

Hyperparameters: `d_model = 128`, `n_heads = 4`, `d_ff = 512`, `3` temporal causal + `2` cross-asset layers, `dropout = 0.25`, `activation = "gelu"`, `batch_first = True`, `norm_first = True`, `L = 64d`, `F = 12`, **zero coin ID embedding** (strictly permutation-equivariant across coins).

| Component | Exact Layer / Formula | Params / Seed (`measured` arith.) | Notes |
| --- | --- | ---: | --- |
| `input_proj` | `Linear(12, 128)` (`12×128 + 128`) | **`1,664`** | Zero coin ID embedding |
| `pos_enc` | Fixed sinusoidal PE `(1, 64, 128)` | **`0`** | Non-trainable buffer |
| Single `TransformerEncoderLayer` | MHA `4×(128×128 + 128) = 66,048` + FFN `(128×512 + 512) + (512×128 + 128) = 131,712` + 2×LN `4×128 = 512` | **`198,272`** | Pre-LN (`norm_first=True`) |
| `temporal_encoder` | `3 × 198,272` (`is_causal=True`, `L=64d`) | **`594,816`** | *Corrects memo typo (`595,200`, `+128/layer`)* |
| `cross_encoder` | `2 × 198,272` (`src_key_padding_mask=~active_mask`, all-masked row guard) | **`396,544`** | *Corrects memo typo (`396,800`, `+128/layer`)* |
| `temporal_norm` + `final_norm` | `LayerNorm(128)` (`256`) + `LayerNorm(128)` (`256`) | **`512`** | Final encoder norms |
| **Shared backbone subtotal** | **`1,664 + 991,360 + 512`** | **`993,536`** | Identical across SFT / PPO / GRPO |
| **SFT Stage 1a head** (`multi_horizon`) | `Linear(128, 4)` (`128×4 + 4`, `H={1,3,7,14}d`) | **`516`** | **Total SFT Stage 1a = `994,052`** |
| **SFT Stage 1b head** (`residual scalar`) | Zero-init `Linear(128, 1)` (`128×1 + 1`) | **`129`** | **Total SFT Stage 1b = `993,665`** |
| RL `state_proj` | Zero-init `Linear(3, 128)` (`3×128 + 128`) | **`512`** | Causal state `(w_prev_i, dd_t, port_vol_ratio_t)` |
| RL `actor_head` | Zero-init `Linear(128, 1)` (`128×1 + 1`) | **`129`** | Residual signal mean `μ_i` over `M10a` |
| RL `actor_log_std` | Learnable scalar `log_std` | **`1`** | Gaussian exploration std `σ` |
| RL `risk_mult_head` | `Sequential(Linear(128, 64), GELU, Linear(64, 1))` (`8,256 + 65`) | **`8,321`** | Final layer zero-init → `m_t = 1.0` at step 0; bounded `m_t ∈ [0.50, 1.50]` |
| RL `critic_head` | `Sequential(Linear(128, 64), GELU, Linear(64, 1))` (`8,256 + 65`) | **`8,321`** | Used by `PPO`; detached/unused in critic-free `GRPO` |
| **RL heads subtotal** | **`512 + 129 + 1 + 8,321 + 8,321`** | **`17,284`** | **Total RL = `993,536 + 17,284 = 1,010,820`** |

*(Exact totals verified: **`994,052`** SFT multi-horizon pretrain params/seed; **`993,665`** SFT Stage 1b residual params/seed; **`1,010,820`** RL Actor-Critic params/seed.)*

### 2.3 Exact Model, Environment & Training Specifications

| Model Family | Params / Seed | Training Objective & Environment | Key Locked Hyperparameters & Selection Rule | Output → Portfolio Engine |
| --- | ---: | --- | --- | --- |
| **`M10a_1m_sft`** *(Frozen `π_ref`)* | `994,052` (1a) → `993,665` (1b) | **Stage 1a:** Multi-horizon `H = {1, 3, 7, 14}d` vol-normalized `p_bar_5m` log-return targets (`clip[-10,+10]`), masked `HuberLoss(delta=1.0)` on internal `Train`, early stop on internal `Val`. **Stage 1b:** Backbone initialized from same-seed Stage 1a + zero-init residual head over locked `M8_lin8_cal`; differentiable `VolNorm`-aligned **`L_log`** (`m_cost = 2.0`, `β_res = 0.05`) on contiguous **`32d`** `Train` chunks, early stop on internal `Val`. | `3` seeds (`SEEDS_P9_TORCH`). Stage 1a: `L=64d, F=12`, z-score scaler fit strictly on `Train` `top30_pit`, clip `[-5,+5]`, `NaN->0.0` post-std, drop query slots with `>3` missing features. Stage 1b step-0 `≡ M8_lin8_cal`. Frozen `M10a_1m_sft` is immutable KL reference `π_ref`. | `s_M10a = mean_seed[clip(s_M8 + 0.50*tanh(raw), -1, 1)]`, `m_t = 1.0` |
| **`M10b_1m_ppo`** *(On-Policy Clipped `PPO`)* | **`1,010,820`** | Initialized from same-seed `M10a_1m_sft` (`state_proj`, `actor_head`, `risk_mult_head` final layer zero-init → step-0 `≡ M10a`, `m_t = 1.0`). Runs in `CryptoPerpTradingEnv` (`VolNorm` sizing, `κ_b = 4.0` buffer, `5 bps/side` VIP 0 taker + spread + vol-slip, settled 24h funding, Tier 1 cross-margin liquidation ruin `-10.0` terminal penalty). Risk-sensitive reward: **`r_t = log(1 + r_net_t) - 0.25·max(0, dd_t - 0.10) - 2.0·max(0, -r_net_t)^2`**. | Clipped **`PPO`**: **`ε = 0.20`**, GAE **`γ = 0.99, λ = 0.95`**, **`c_val = 0.5`**, **`c_ent = 0.005`**, **`β_KL = 0.05`** vs frozen `M10a` `π_ref`. Contiguous **`64d`** `Train` trajectories. **Best checkpoint selected strictly on deterministic internal `Val` score `LogG - 1.5·MaxDD`.** Frozen on Selection. | `mean_seed` signal `s_M10b` + causal `m_t ∈ [0.50, 1.50]` (capped by hard `G_max`) |
| **`M10c_1m_grpo`** *(Critic-Free `GRPO`)* | **`1,010,820`** *(critic unused)* | Same initialization (`≡ M10a`, `m_t = 1.0` at step 0) and exact same `CryptoPerpTradingEnv`. **`G = 8` parallel stochastic rollouts** per `64d` `Train` episode. Episode return: **`R(τ) = LogG(τ) - 1.5·MaxDD(τ) - 10.0·Ruin(τ)`**. Group-normalized advantage: **`A_g = (R_g - μ_G) / (σ_G + 1e-6)`** (critic-free; `critic_head` detached/unused). | Clipped surrogate **`ε = 0.20`**, **`β_KL = 0.05`** vs frozen `M10a` `π_ref`, `G = 8` rollouts per `64d` episode. **Best checkpoint selected strictly on deterministic internal `Val` score `LogG - 1.5·MaxDD`.** Frozen on Selection. | `mean_seed` signal `s_M10c` + causal `m_t ∈ [0.50, 1.50]` (capped by hard `G_max`) |

### 2.4 Exact `12` Phase 9 Variant IDs

1. `M10a_1m_sft_s12` (`1×`, 3-seed mean)  
2. `M10a_1m_sft_lev2x_s24` (`2×`, 3-seed mean)  
3. `M10a_1m_sft_lev5x_s60` (`5×`, 3-seed mean)  
4. `M10a_1m_sft_lev8x_s96` (`8×`, 3-seed mean, research-only stress tier)  
5. `M10b_1m_ppo_s12` (`1×`, 3-seed mean)  
6. `M10b_1m_ppo_lev2x_s24` (`2×`, 3-seed mean)  
7. `M10b_1m_ppo_lev5x_s60` (`5×`, 3-seed mean)  
8. `M10b_1m_ppo_lev8x_s96` (`8×`, 3-seed mean, research-only stress tier)  
9. `M10c_1m_grpo_s12` (`1×`, 3-seed mean)  
10. `M10c_1m_grpo_lev2x_s24` (`2×`, 3-seed mean)  
11. `M10c_1m_grpo_lev5x_s60` (`5×`, 3-seed mean)  
12. `M10c_1m_grpo_lev8x_s96` (`8×`, 3-seed mean, research-only stress tier)  

---

## 3. Mandatory Pre-Run Architectural, Environment, RL & Parity Tests

All tests below **MUST** `PASS` before accepting any Phase 9 result:

1. **Hard seal & Zero-OI:** `assert_unsealed()` (`max(open_time_ms) < 1702857600000`); `0` OI columns or references anywhere in pipeline.
2. **Exact parameter counts:** Assert Stage 1a SFT `== 994,052`, Stage 1b residual SFT `== 993,665`, and RL (`M10b_1m_ppo` / `M10c_1m_grpo`) `== 1,010,820` per seed.
3. **Cross-day & intra-sequence temporal causality:** Perturbing any input timestep strictly `> t` (within the `64d` window or cross-day) yields **`max |Δout(t)| == 0.0`**.
4. **Coin permutation equivariance:** Applying any permutation `π` across coin slots `(x[:, π], active_mask[:, π], state[:, π])` produces **`max |out(π(x)) - π(out(x))| < 1e-5`**.
5. **`active_mask` padding invariance:** Arbitrarily mutating padded slots (`~active_mask`) changes active-coin outputs by **`max |Δ| < 1e-5`**.
6. **All-masked batch safety:** Passing an all-`False` `active_mask` batch row produces finite zero outputs (zero `NaN` / `Inf` from softmax).
7. **Step-0 identities:** Before gradient step `1`, Stage 1b **`M10a_1m_sft == M8_lin8_cal`** (`max |Δ| == 0.0`), and RL **`M10b_1m_ppo` / `M10c_1m_grpo == M10a_1m_sft`** with **`m_t == 1.0`** (`max |Δ| == 0.0`) across all valid `Val` coin-days and all `3` seeds.
8. **`CryptoPerpTradingEnv` conservation check:** Verify exact accounting of VIP 0 taker fees (`5 bps/side`), spread/vol-slip, settled 24h funding, `VolNorm` + `κ_b = 4.0` buffer sizing, equity identity (`Δequity == price_pnl - fees - slip + funding`), and Tier 1 MMR liquidation ruin trigger (`-10.0` terminal penalty).
9. **1-step `PPO` & `GRPO` GPU finite gradient + KL check:** Verify 1 forward+backward update on GPU yields exact finite losses/gradients (zero `NaN`/`Inf`), non-zero actor/multiplier gradients, **`KL(π_0 || π_ref) == 0.0`** at step 0, and `critic_head` detached/zero-grad in `GRPO`.
10. **Real AMD Radeon RX 7800 XT GPU vs CPU benchmark:** Log active device (`device_name`, `torch_version`, `hip_version`/`cuda_version`, `peak_vram_mb`) and real GPU vs CPU forward+backward step benchmark (`ms/step`) via [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py). Never fake GPU usage.
11. **Independent NautilusTrader `1.231.0` cross-check:** Run `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`) on **both** (a) the **top Phase 9 `1×` model** and (b) the **top non-ruined high-leverage (`5×` or `8×`) Phase 9 model** (`acct_10k_top30`, `p_fill`), reconciling external spread/vol-slip/funding ledgers. Parity gate: **`|Δ Net PnL| <= 5%`**.

---

## 4. Evaluation Matrix & Immutable Pass/Fail Gates

### 4.1 Evaluation Matrix (Selection OOS — Never Pool `$100` with `$10k`)

- **Tracks (`3`):** `$10,000 top30_pit` (`acct_10k_top30`), `$1,000 top30_pit` (`acct_1k_top30`), and **`$100 alt5_pit_nosurv`** (`acct_100_alt5_nosurv`, primary owner account size, zero survivorship).
- **Cost regimes (`2`):** `taker_1x` (`m = 1.0`) and `taker_2x` (`m = 2.0`).
- **Fixed VPS infra fee deductions (`assumed`):** **`$0 / $2 / $5 / $10 / $20 / month`** across exact `14.17 mo` Selection duration (`$2/mo = $28.34`).
- **Mandatory metrics per variant × track × cost:** `net_log_growth_ann`, `monthly_comp_return_pct`, `net_pnl_usdt`, `net_return_pct`, `net_sharpe`, `gross_sharpe`, `max_drawdown_pct`, `p_dd30_12m` (**base** AND **`ρ = 1.0` tail shock**, `10,000` paths, `SEED_P9_MC_DD`, `-25%` breaker active), `liquidations`, `ruin`, `breaker_trips`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `min_eq_mm_ratio`, `SOL` PnL share, `ex-SOL` & `ex-23-03` (`ex-2023-03` SVB/USDC depeg) ablations, **`-30%` 1h flash-crash stress test** (peak-gross hour, mandatory for `5×` and `8×`), **paired `168h` circular block-bootstrap (`B = 10,000`, `SEED_P9_BOOT`, `one-sided p` and `95%` CI)**, individual seed dispersion (`min`/`max`/`std`), and **`DSR(K_nominal = 570)`** & **`DSR(K_audit_grid = 580)`** (also disclose `DSR(K_audit_base = 577)` and `psr_k1`).
- **Reference target equivalence:** `>= +10.0%/month` compounded = **`ann_log_growth >= 12 × ln(1.10) = 1.143722/yr`** = **`+213.84%/yr`** (`measured` arithmetic).

### 4.2 Immutable Pass/Fail Gates (Must Remain Unchanged Post-Hoc)

| Gate | Track / Tier | Mandatory Pass Criteria (ALL Required) |
| --- | --- | --- |
| **`P9-1X`** | `$10,000 top30_pit`, `1×` (`taker_1x` unless noted) | Beats **`P1_e6_base`** (`+$1,971.55`, `LogG +0.1524`, `NSR +1.1590`), **`N4_btcspill_s12`** (`+$2,691.26`, `LogG +0.2019`, `NSR +1.5458`), **AND** **`M9b_xasset_s12`** (`+$2,608.07`, `LogG +0.1963`, `NSR +1.5112`) on paired `168h` block-bootstrap (`B = 10,000`, **`p_one_sided < 0.05`**); **`P30_base < 5%`**; **`DSR(570) >= 95%` AND `DSR(580) >= 95%`**; **`ex-SOL > 0`**; **`ex-23-03 > 0`**; **`taker_2x > 0`**; **`ruin == False`** (`liquidations == 0`). |
| **`P9-RL-GAIN`** | `$10,000 top30_pit`, `taker_1x`, **matched leverage** | **`M10b_1m_ppo`** OR **`M10c_1m_grpo`** beats **`M10a_1m_sft`** on paired `168h` block-bootstrap (`B = 10,000`, **`p_one_sided < 0.05`**) at the **exact same leverage tier** (`1×`, `2×`, `5×`, or `8×`). |
| **`P9-10PCT-10K`** | `$10,000 top30_pit`, `taker_1x` (any tier) | **`monthly_comp_return_pct >= 10.0%`** (**`ann_log_growth >= 1.14372/yr`**); **`taker_2x > 0`**; **`ex-SOL > 0`**; **`ex-23-03 > 0`**; **`ruin == False`** (`liquidations == 0`). **Mandatory disclosures:** `P30_base`, `P30_rho1`, `-30%` 1h flash-crash survival/breaker trigger, `DSR(570)` & `DSR(580)`. |
| **`P9-10PCT-100`** | **`$100 alt5_pit_nosurv`**, `taker_1x` (any tier) | **`monthly_comp_return_pct >= 10.0%`**; **net profit `> 0` after `$2/mo` fixed cost** (`$28.34` over `14.17 mo`); **`ex-SOL > 0`**; **`ruin == False`** (`liquidations == 0`). **Mandatory disclosures:** `P30_base`, `SOL` PnL share, `taker_2x` net result. |

---

## 5. Multiple-Testing Ledger Accounting (`research/trials.parquet`)

| Stage | Variants | Tracks | Cost Regimes | New Selection Configs | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_base` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 8)** | — | — | — | — | — | — | **`5,535`** | **`498`** | **`505`** *(+7 P4 cal)* | **`508`** *(+3 M8 shrink)* |
| **Phase 9 (`phase9_rl_posttrain`)** | **`12`** (`3` models × `4` lev) | **`3`** | **`2`** | **`72`** | **`9`** | **`+648`** | **`6,183`** | **`570`** | **`577`** | **`580`** |

- **Exact ID range projected:** **`P9-5536 .. P9-6183`** (`648` rows appended strictly after all pre-run tests pass and blind Selection evaluation completes).
- **Exact `K` carryover reconciliation (`measured` entering baseline):**
  - Entering `research/trials.parquet` holds **`5,535` rows** (`P8-5535` last ID) = `615` unique configs × `9` metrics (`561` Selection configs − `63` unsanitized `phase2_round1` = **`498` sanitized Selection `net_sharpe` trials** = `K_nominal`).
  - Phase 9 adds `12` variants × `3` tracks (`$10k`, `$1k`, `$100 alt5_pit_nosurv`) × `2` cost regimes (`taker_1x`, `taker_2x`) = **`72` new configs × `9` metrics = `+648` rows**:
    - Cumulative rows: `5,535 + 648 =` **`6,183`**
    - `K_nominal`: `498 + 72 =` **`570`**
    - `K_audit_base`: `505 + 72 =` **`577`** (`+7` Phase 4 Pre-training calibration grid points)
    - `K_audit_grid`: `508 + 72 =` **`580`** (`+7` Phase 4 cal + `+3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)
- **Exact `15`-column schema & `9` `metric_name` entries (unchanged):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`; metrics: `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k570`**; record `dsr_k577`, `dsr_k580`, `psr_k1`, `monthly_comp_pct`, `liquidations`, `ruin`, `breaker_trips`, `p_dd30_tail_rho1`, `seed_min_sr`, `seed_max_sr`, `seed_std_sr`, `K_nominal_sel=570`, `K_audit_base=577`, `K_audit_grid=580` in `notes`).
- **Non-counted items:** Pre-run unit tests, internal `Train`/`Val` checkpoint selection curves, stress tests, `ex-SOL`/`ex-23-03` ablations, GPU/CPU benchmarks, and NautilusTrader parity runs are recorded in Phase 9 JSON/MD reports only (not double-counted into `trials.parquet`).

---

## 6. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever runs Phase 9 training, RL rollouts, backtests, or NautilusTrader comparisons does **not** certify their own results. Independent Statistician / Red Team verifies the SHA-256 lock below, `assert_unsealed()`, zero OI, exact parameter counts (`994,052` / `993,665` / `1,010,820`), causality/equivariance/padding/step-0/env/1-step-KL tests, `trials.parquet` (`6,183` rows, `K_nominal = 570`, `K_audit_base = 577`, `K_audit_grid = 580`), `DSR` recomputation, paired `168h` block-bootstrap (`B = 10,000`), and NautilusTrader `1.231.0` parity (`<= 5%`) on both top `1×` and top non-ruined high-leverage (`5×` or `8×`) models.
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is stored in [phase9_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.sha256). Any byte modification invalidates Phase 9 results until re-audited and re-locked.
