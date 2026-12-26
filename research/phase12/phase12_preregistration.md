# Phase 12 Pre-Registration — `C3 + H4_house_ppo` (`phase12_c3_house_ppo`): Causal Walk-Forward Post-Train Updates, Stochastic Interval/Band Post-Training, Bounded Directional Refinement, Catastrophe Stops & Deadband CPPI

**Document Owner:** Statistician  
**Status:** **LOCKED** **before** any Phase 12 model training or Selection evaluation executes  
**Lock Date (UTC):** `2026-12-26` (`measured` session date)  
**Target Workspace Artifacts:** `research/phase12/` + [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) *(read-only entering baseline; append only after Phase 12 completes and passes all mandatory pre-run tests)*  
**Governing & Input Documents:**
- Phase 11 Pre-Registration, Report & Red Team Review: [phase11_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/phase11_preregistration.md), [phase11_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/phase11_report.md), [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/red_team_review.md)
- Split & Seal Guard Module: [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py)
- Transaction Cost Module: [costs.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/costs.py) (`VIP0_TAKER_FEE = 0.0005`, `sourced`: [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule))

**Parsimony, Determinism & Zero-Curve-Fitting Mandate:** Phase 12 evaluates **exactly `16` locked variants** (`4` families × `4` leverage tiers `{1×, 2×, 5×, 7×}`) — **zero** human Selection peeking or Selection-driven architecture/hyperparameter tuning; `K2/K3/K4` perform only the pre-registered **causal walk-forward post-train updates** on matured labels (Sec 3.5), **zero** post-hoc hyperparameter tuning on Selection, **zero** Open Interest (`OI`) features globally, **`LIVE_ORDERS_DISABLED = True`** (research code and markdown docs only — no live orders, no exchange keys, no real money), and **zero** reads of Purge Gap 2 / Final (`>= 2023-12-18 00:00:00Z`). Every numeric value is explicitly labeled **`measured`**, **`sourced (<url>)`**, or **`assumed`**. *"No Phase 12 variant clears `P12-GOAL-9` / `P12-10PCT-10K` / `P12-10PCT-100` / `P12-PPO-GAIN` / `P12-HOUSE-SAFE`; no tradable edge found"* is a valid, successful scientific outcome. Never weaken a gate post-hoc.

---

## 1. Goal & Quantitative Architecture (`phase12_c3_house_ppo`)

Phase 11 (`phase11_house_lev_asym`, `measured` in [phase11_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/phase11_report.md) & [red_team_review.md](file:///c:/Users/lgtm/Documents/trade/research/phase11/red_team_review.md)) established three decisive empirical facts on Selection OOS (`$10,000 top30_pit`, `taker_1x`):
1. **Tight stop / Chandelier whipsaw trap (`RT-P11-07`):** Adding `SL = 2.0×ATR_24`, `BE = 1.0R`, and `2.5×ATR_24` Chandelier trail destroyed `C3_ortho_n4_carry_s12` (`+$3,114.11` → `-$492.50`, `Δ = -$3,606.61`, `measured`). Exact decomposition isolated `BE=1R + 2.5×ATR_24` Chandelier trail as **`-$2,918.20`** (`SL` exits `2,134 → 8,785`, turnover `101.7×/yr`). Widening `SL` to `10×ATR_24` recovered `+$1,951.24` (`measured` ablation).
2. **Broken PPO risk head & eval validity peek (`RT-P11-01`, `RT-P11-02`):** In Phase 11, `H4_house_ppo`'s `risk_mult_head` received exact **`0.0` gradient** (`rm_H4 === 1.000000`), `2/3` seeds reverted to zero-init (`best_iter = 0`), and `env_t_eval` masked Selection rollouts using `max_hold_h = 168` (`t+6d` validity peek).
3. **Unstopped `C3` strength vs leveraged tail risk:** `C3_ortho_n4_carry` (`50% N4_btcspill + 50% C2_carry168`, zero ML, Red Team Code `CLEAR`) delivered `+$3,114.11` (`+1.93%/mo`, `NSR +1.7668`, `DD 10.31%`) at `1×`, `+$23,433.52` (`+8.89%/mo`, `NSR +1.8698`, `DD 43.32%`, `P30_base 0.7330`) at `5×`, and `+$48,568.52` (`+13.29%/mo`, `NSR +1.9410`, `DD 59.96%`, `P30_base 0.9934`) at `8×` (`measured` from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)).

**Phase 12 Architecture & Thesis:** Combine **`C3_ortho_n4_carry`** (`50% N4 + 50% C2_carry168`, zero ML, Red Team Code `CLEAR`) with a repaired **`H4_house_ppo`** (`~1.01M`-param leverage-conditioned GPU PPO with **stochastic policy gradients on ALL action heads**, catastrophe stop-loss, net-beta cap, and deadband CPPI), initial Pre-train post-training followed by **causal 30-day walk-forward post-train updates on matured labels** (Sec 3.5) of the dynamic execution intervals/bands:
- **`risk_mult_t ∈ [0.40, 1.45]`** (`assumed` locked bounds)
- **`band_mult_t ∈ [0.50, 2.00]`** (`assumed` locked bounds; scales no-trade buffer `kappa_b_eff = 4.0 * clip(band_mult_t, 0.50, 2.00)`)
- **`sl_atr_mult_t ∈ [6.0, 14.0]`** (`assumed` locked bounds; catastrophe stop only, **no** breakeven lock-in, **no** Chandelier trail)

plus **bounded directional refinement around `C3`** (`K3/K4`: `scale_i ∈ [0.75, 1.25]`, `res_i ∈ [-0.25, +0.25]`, `assumed` locked bounds), to pursue **`~10%/mo`** while preventing correlated **`-30%`** crash liquidation ruin and eliminating Phase 11's tight `2×ATR_24` / Chandelier whipsaw trap.

---

## 2. Canonical Splits, Internal Pre-Train Split, Hard Seal & Immutable Seeds

### 2.1 Canonical & Internal Splits (from [splits.py](file:///c:/Users/lgtm/Documents/trade/research/pipeline/splits.py))

| Slice | Role in Phase 12 | Start `open_time` (UTC, incl.) | End `open_time` (UTC, incl.) | Length (`measured`) | Exact Timestamp Bound (ms UTC) |
| --- | --- | --- | --- | ---: | --- |
| **Warmup** | Causal rolling history only (no PnL/stats) | `2020-12-01 00:00Z` | `2020-12-31 23:00Z` | `744` bars | Pre-window history |
| **Canonical Pre-train** | Initial model training, RL rollouts & `Val` checkpoint selection ONLY (`K2/K3/K4` later update causally via Sec 3.5) | `2021-01-01 00:00Z` | `2022-10-09 22:00Z` *(last valid `h=24`)* | `15,527` valid `h=24` bars (`15,552` raw to `10-10 23:00Z`) | `PRETRAIN_START_MS = 1609459200000` .. **`PRETRAIN_LAST_H24_MS = 1665352800000`** |
| **↳ Internal `Train`** | Initial PPO training ONLY (**zero** Selection peek) | `2021-01-01 00:00Z` | `2022-04-30 23:00Z` | `485` days (`11,640` bars) | Within Pre-train |
| **↳ Internal `Purge`** | Excluded gap exceeding `24h` RL horizon | `2022-05-01 00:00Z` | `2022-05-03 23:00Z` | `3` full days (`72` bars) | Zero overlap with `24h` RL labels |
| **↳ Internal `Val`** | Initial early stopping & checkpoint selection ONLY (**zero** Selection peek) | `2022-05-04 00:00Z` | `2022-10-08 22:00Z` *(last valid `h=24`)* | `158` days (`2022-05-04..2022-10-08`) | Assert **`max(label_end_ts_ms[val_days]) <= PRETRAIN_LAST_H24_MS`** (`1665352800000`) |
| **Canonical `PG1`** | Excluded (`24h` gap + `25h` open-time buffer, `RT-P0-05`) | `2022-10-11 00:00Z` | `2022-10-11 23:00Z` | `24` bars | `GAP1_START_MS = 1665446400000` .. `GAP1_END_MS = 1665529200000` |
| **Canonical Selection (OOS)** | **Blind causal walk-forward OOS evaluation & `trials.parquet` append** (`14.17 mo` / `1.1807 yr`); `K2/K3/K4` update ONLY on matured labels before each update (Sec 3.5) | `2022-10-12 00:00Z` | `2023-12-16 22:00Z` *(last valid `h=24`)* | `10,343` valid `h=24` bars (`10,368` raw) | `SEL_START_MS = 1665532800000` .. `SEL_LAST_H24_MS = 1702764000000` |
| **Purge Gap 2 + Final (50%)** | **STRICTLY SEALED** (zero plots, zero return/alpha stats, zero debugging) | `2023-12-18 00:00Z` | — | `24` (`PG2`) + `25,872` (`Final`) bars | **`>= SEALED_CUTOFF_MS = 1702857600000`** (**FORBIDDEN**) |

- **Internal `Val` boundary precision check (`measured` arithmetic):** `2022-10-08 22:00:00Z + 24h = 2022-10-09 22:00:00Z = 1665352800000 == PRETRAIN_LAST_H24_MS` (whereas `2022-10-08 23:00:00Z + 24h = 1665356400000 > PRETRAIN_LAST_H24_MS`). Every `Train` and `Val` rollout day **MUST** satisfy `label_end_ts_ms <= PRETRAIN_LAST_H24_MS` (`1665352800000`).
- **Hard seal invariant (`assert_unsealed()`):** Every loader, feature builder, RL environment, trainer, evaluator, stress test, and NautilusTrader harness **MUST** assert `max(open_time_ms) < SEALED_CUTOFF_MS` (`1702857600000`). Any access `>= 1702857600000` raises `SealedSliceError`.
- **Global hygiene & safety flags:** **Zero Open Interest (`OI`)** features or references globally; **`LIVE_ORDERS_DISABLED = True`** (research code and markdown docs only — no live orders, no exchange keys, no real money); inherited `RT-P2-01` (`2022-03` monthly universe restored), `RT-P2-02` (zero look-ahead perturbation), `RT-P2-03` (`alt5_pit_nosurv` zero-2026 survivorship), `ARBUSDT 2023-09-19T15:00Z` `p_bar_5m` fix, `RT-P6-07` unified `active_nf` mask, same-epoch `contract_epoch` isolation (`shock = 1e15 → 0.0` bleed verified in `RT-P11-10`), and content-hashed carry cache invalidation (`RT-P10-02` fixed).
- **Effective sample size disclosure:** Selection contains `10,343` nominal hourly bars (**`61.57` independent `168h` blocks**, `measured` arithmetic). Under cross-coin correlation `ρ = 0.7` (`assumed`), cross-sectional effective breadth is **`N_eff = 30 / (1 + 29 × 0.7) = 1.41`** (`measured` arithmetic). All CIs and paired tests resample jointly across all coins in **`168h` circular blocks (`B = 10,000`)**.

### 2.2 Immutable Phase 12 Seeds (`assumed` locked constants)

```text
SEEDS_P12      = (20261201, 20261202, 20261203)   # 3 fixed GPU PPO seeds (initial Pre-train + causal walk-forward for K2/K3/K4)
SEED_P12_BOOT  = 20261211                          # B = 10,000, L = 168h circular block bootstrap
SEED_P12_MC_DD = 20261212                          # 10,000 paths, P(DD >= 30%, 12m) MC (base & rho=1.0)
```

- **ML ensemble seeds:** `K2_c3_intervals_ppo`, `K3_c3_full_ppo`, and `K4_c3_full_ppo_nocppi` train **exactly `3` fixed seeds** (`20261201`, `20261202`, `20261203`); Selection evaluates the **equal-weight `3`-seed average** only (zero seed cherry-picking).
- **Bootstrap & MC RNG:** `numpy.random.SeedSequence(SEED_P12_BOOT)` for all **`B = 10,000`** `168h` circular block-bootstrap CIs and paired tests; `numpy.random.SeedSequence(SEED_P12_MC_DD)` for all **`10,000`-path** `P(DD >= 30%, 12m)` Monte Carlo simulations (base and `ρ = 1.0` tail shock, `-25.0%` UTC daily-loss breaker active).

### 2.3 Verified Entering Ledger State & Selection Anchors (`measured` from [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

- **Live entering [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet) state (independently verified prior to lock, `measured`):**
  - Shape: **`7,911` rows × `15` columns** (`172,259` bytes, SHA-256 `07C045D1CBF78D5AA066FB8A439ECD58F9CC9478E6EA9189547EFB7B3CB6C8FE`)
  - Duplicates: **`0`** duplicate `trial_id`s, **`0`** duplicate full rows
  - ID range: **`P2R1-0001 .. P11-7911`** (`879` unique `(phase, slice, variant_name, universe, account_size_usdt)` configs = `825` Selection incl. `63` unsanitized `phase2_round1` + `54` Pre-train; `864` Phase 11 rows `P11-7048..P11-7911`, all `LOW_DSR_UNVALIDATED`; `0` Phase 12 rows)
  - Multiple-testing counts: **`K_nominal = 762`**, **`K_audit_base = 769`** (`762 + 7` Phase 4 cal grid), **`K_audit_grid = 772`** (`769 + 3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)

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
| `$10k top30_pit` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_2x` | `+$12,598.25` | `+0.6905` | `+5.92%` | `+1.3534` | `32.91%` | `0.8356` / `0.9865` | `0.0162` *(`K=570`)* |
| `$10k top30_pit` | `M10b_1m_ppo_lev8x_s96` (`8×`) | `taker_1x` | `+$40,341.75` | `+1.3689` | `+12.08%` | `+1.8104` | `39.93%` | `0.9910` / — | `0.0502` *(`K=570`)* |
| `$10k top30_pit` | **`C3_ortho_n4_carry_s12`** (`1×`) | `taker_1x` | `+$3,114.11` | `+0.2296` | `+1.93%` | `+1.7668` | `10.31%` | `0.0002` / `0.0005` | `0.0470` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_s12` (`1×`) | `taker_2x` | `+$2,016.21` | `+0.1556` | `+1.30%` | `+1.2159` | `11.66%` | `0.0001` / — | `0.0116` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev2x_s24` (`2×`) | `taker_1x` | `+$7,118.83` | `+0.4553` | `+3.87%` | `+1.8240` | `19.31%` | `0.0196` / `0.1331` | `0.0536` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$23,433.52` | `+1.0222` | `+8.89%` | `+1.8698` | `43.32%` | `0.7330` / `0.9519` | `0.0596` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev5x_s60` (`5×`) | `taker_2x` | `+$12,880.00` | `+0.7010` | `+6.02%` | `+1.3837` | `46.74%` | `0.8484` / `0.9827` | `0.0185` *(`K=666`)* |
| `$10k top30_pit` | `C3_ortho_n4_carry_lev8x_s96` (`8×`) | `taker_1x` | `+$48,568.52` | `+1.4971` | `+13.29%` | `+1.9410` | `59.96%` | `0.9934` / `1.0000` | `0.0694` *(`K=666`)* |
| `$10k top30_pit` | **`H1_house_rule_s12`** (`1×`) | `taker_1x` | `-$492.50` | `-0.0428` | `-0.36%` | `-0.5689` | `8.56%` | `0.0000` / `0.0048` | `0.0000` *(`K=762`)* |
| `$10k top30_pit` | `H1_house_rule_s12` (`1×`) | `taker_2x` | `-$1,517.33` | `-0.1394` | `-1.15%` | `-2.5822` | `16.36%` | `0.0000` / `0.0087` | `0.0000` *(`K=762`)* |
| `$10k top30_pit` | `H1_house_rule_lev2x_s24` (`2×`) | `taker_1x` | `-$886.71` | `-0.0786` | `-0.65%` | `-0.6489` | `14.29%` | `0.0055` / `0.3082` | `0.0000` *(`K=762`)* |
| `$10k top30_pit` | `H1_house_rule_lev3x_s36` (`3×`) | `taker_1x` | `-$1,095.56` | `-0.0983` | `-0.82%` | `-0.6613` | `17.76%` | `0.0339` / `0.5425` | `0.0000` *(`K=762`)* |
| `$10k top30_pit` | `H1_house_rule_lev5x_s60` (`5×`) | `taker_1x` | `-$1,206.26` | `-0.1089` | `-0.90%` | `-0.5625` | `22.33%` | `0.1165` / `0.7178` | `0.0000` *(`K=762`)* |
| `$10k top30_pit` | **`H2_house_lgbm_s12`** (`1×`) | `taker_1x` | `+$138.55` | `+0.0117` | `+0.10%` | `+0.8539` | `1.15%` | `0.0000` / `0.0000` | `0.0007` *(`K=762`)* |
| `$10k top30_pit` | `H2_house_lgbm_s12` (`1×`) | `taker_2x` | `+$86.91` | `+0.0073` | `+0.06%` | `+0.5341` | `1.23%` | `0.0000` / `0.0000` | `0.0003` *(`K=762`)* |
| `$10k top30_pit` | `H2_house_lgbm_lev2x_s24` (`2×`) | `taker_1x` | `+$78.78` | `+0.0066` | `+0.06%` | `+0.3026` | `2.13%` | `0.0000` / `0.0000` | `0.0001` *(`K=762`)* |
| `$10k top30_pit` | `H2_house_lgbm_lev3x_s36` (`3×`) | `taker_1x` | `+$103.66` | `+0.0087` | `+0.07%` | `+0.2773` | `3.14%` | `0.0000` / `0.0000` | `0.0001` *(`K=762`)* |
| `$10k top30_pit` | `H2_house_lgbm_lev5x_s60` (`5×`) | `taker_1x` | `+$135.10` | `+0.0114` | `+0.09%` | `+0.2393` | `5.02%` | `0.0000` / `0.0000` | `0.0001` *(`K=762`)* |
| `$10k top30_pit` | `H2_house_lgbm_lev5x_s60` (`5×`) | `taker_2x` | `-$103.97` | `-0.0089` | `-0.07%` | `-0.1353` | `5.37%` | `0.0000` / `0.0000` | `0.0000` *(`K=762`)* |
| `$100 alt5_ns` | `P1_e6_base` (`1×`) | `taker_1x` | `+$9.41` | `+0.0762` | `+0.64%` | `+0.9989` | `6.74%` | `0.0000` / — | `0.0453` *(running)* |
| `$100 alt5_ns` | `N4_btcspill_s12` (`1×`) | `taker_1x` | `+$6.49` | `+0.0533` | `+0.45%` | `+0.7854` | `4.80%` | `0.0000` / — | `0.0056` *(running)* |
| `$100 alt5_ns` | `M10b_1m_ppo_s12` (`1×`) | `taker_1x` | `+$15.02` | `+0.1185` | `+0.99%` | `+1.7906` | `3.91%` | `0.0000` / `0.0000` | `0.0475` *(`K=570`)* |
| `$100 alt5_ns` | `M10b_1m_ppo_lev5x_s60` (`5×`) | `taker_1x` | `+$124.95` | `+0.6866` | `+5.89%` | `+1.4173` | `27.60%` | `0.6387` / — | `0.0192` *(`K=570`)* |
| `$100 alt5_ns` | `C3_ortho_n4_carry_s12` (`1×`) | `taker_1x` | `+$7.19` | `+0.0588` | `+0.49%` | `+0.6668` | `9.26%` | `0.0002` / `0.0012` | `0.0021` *(`K=666`)* |
| `$100 alt5_ns` | `C3_ortho_n4_carry_lev5x_s60` (`5×`) | `taker_1x` | `+$8.77` | `+0.0712` | `+0.59%` | `+0.4048` | `61.00%` | `0.8846` / — | `0.0009` *(`K=666`)* |
| `$100 alt5_ns` | `H1_house_rule_s12` (`1×`) | `taker_1x` | `+$0.47` | `+0.0040` | `+0.03%` | `+0.1022` | `5.98%` | `0.0000` / `0.0000` | `0.0001` *(`K=762`)* |
| `$100 alt5_ns` | `H1_house_rule_lev5x_s60` (`5×`) | `taker_1x` | `-$11.76` | `-0.1060` | `-0.88%` | `-0.5680` | `20.92%` | `0.0619` / `0.6155` | `0.0000` *(`K=762`)* |
| `$100 alt5_ns` | `H2_house_lgbm_s12` (`1×`) | `taker_1x` | `+$1.29` | `+0.0108` | `+0.09%` | `+1.5882` | `0.22%` | `0.0000` / `0.0000` | `0.0009` *(`K=762`)* |
| `$100 alt5_ns` | `H2_house_lgbm_lev5x_s60` (`5×`) | `taker_1x` | `+$4.56` | `+0.0378` | `+0.32%` | `+0.6924` | `5.61%` | `0.0000` / `0.0000` | `0.0008` *(`K=762`)* |

*(Note: `H2_house_lgbm_s12` carries Red Team `BLOCKING` finding `RT-P11-04`: `105.8%` of its `$10k 1×` PnL originated from a single `$20 min_notional` / cooldown artifact on `ETCUSDT 2023-03-12`; `ex-2023-03 < 0` on all 4 tiers. `C3_ortho_n4_carry_s12`: `dsr_k673 = 0.0467`, `dsr_k676 = 0.0466`, `psr_k1 = 0.9745`. `H1_house_rule_s12`: `dsr_k769 = 0.0000`, `dsr_k772 = 0.0000`, `psr_k1 = 0.2702`. `H2_house_lgbm_s12`: `dsr_k769 = 0.0007`, `dsr_k772 = 0.0007`, `psr_k1 = 0.8357`. All `measured` from `trials.parquet`.)*

---

## 3. Locked Leverage Tiers, House Execution Layer & Strategy Specifications

### 3.1 Four Locked Leverage Tiers (`assumed` locked constants)

| Tier Suffix | Label | `sigma_target` | Hard `g_max` | `net_cap` | Correlated `-30%` 1h Crash Bound (`measured` arithmetic) |
| --- | --- | ---: | ---: | ---: | --- |
| `_s12` | **`1×`** | `0.12` | `1.0` | `1.0` | `eq_after >= 1 - 1.0 × 0.30 = 0.70` *(zero correlated ruin)* |
| `_lev2x_s24` | **`2×`** | `0.24` | `2.0` | `1.5` | `eq_after >= 1 - 1.5 × 0.30 = 0.55` *(zero correlated ruin)* |
| `_lev5x_s60` | **`5×`** | `0.60` | `5.0` | `2.2` | `eq_after >= 1 - 2.2 × 0.30 = 0.34` *(zero correlated ruin)* |
| `_lev7x_s84` | **`7×`** | `0.84` | `7.0` | `2.2` | **`eq_after >= 1 - 2.2 × 0.30 = 0.34`** *(zero correlated ruin)* |

*(Note: Pre-cost/funding uniform `-30%` correlated market shock against `|sum(w)| <= net_cap` yields `Δeq/eq = -0.30 × sum(w) >= -0.66` at `net_cap = 2.2`, preserving `eq_after >= 0.34` before MMR/fees/slippage; full cross-margin MMR liquidation check is executed explicitly on peak-gross hours.)*

### 3.2 House Execution Layer — Deadband CPPI + Catastrophe Stop, NO Chandelier Whipsaw (`assumed` locked constants)

All `16` Phase 12 variants execute inside the locked portfolio simulator (daily `00:00Z` signal → `p_bar_5m[t+1]` fill, `720h` shrinkage covariance `lambda_cov = 0.10`, `SIGMA_ANN_FLOOR = 0.10`, [`1204.6488`](https://arxiv.org/abs/1204.6488) buffer `kappa_b = 4.0`, `Decimal` `ROUND_FLOOR` step/notional quantization, `5.0 bps/side` VIP 0 taker `sourced` [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule) + spread + vol-slip, cross-margin Tier 1 MMR `0.50%` BTC/ETH / `1.00%` alts + `50 bps` liquidation fee, `-25.0%` UTC daily-loss breaker) **with the redesigned Phase 12 House Execution Layer:**

| Parameter | Locked Value | Exact Operational Definition |
| --- | --- | --- |
| **`atr_window` / `atr_min_valid`** | `24` / `18` | Causal same-epoch rolling True Range mean over `24h` (`min_periods = 18`, reset at every `contract_epoch` boundary) |
| **Catastrophe Stop (`sl_atr_mult`)** | **`10.0`** static (`K1`); **`[6.0, 14.0]`** dynamic via RL (`K2/K3/K4`) | Wide catastrophe stop only (`sl_atr_mult_t × ATR_24`); eliminates Phase 11 `2×ATR_24` whipsaw |
| **Breakeven Lock-In (`breakeven_r`)** | **`99.0`** *(disabled)* | Effectively disabled so winners are not shaken out into taker costs |
| **Chandelier Trail (`trail_atr_mult`)** | **`99.0`** *(disabled)* | Effectively disabled (fixes Phase 11 `RT-P11-07`, `-$2,918.20` whipsaw loss) |
| **Post-Stop Cooldown** | `cooldown_h = 24` | After a catastrophe stop exit on a symbol, block re-entry on that symbol for `24` hours |
| **Pessimistic Stop Slippage** | `stressed_stop = True` | Apply **`2×` slippage** on all catastrophe stop fills |
| **Gap-Through Fill Rule** | `min(open, stop)` / `max(open, stop)` | Long stop fills at **`min(bar_open, stop_price)`**; short stop fills at **`max(bar_open, stop_price)`** |
| **Net-Beta Exposure Cap** | `net_cap` per tier | `1.0` (`1×`), `1.5` (`2×`), `2.2` (`5×`), `2.2` (`7×`) |
| **Deadband CPPI (`K1/K2/K3`)** | **`dd_start = 0.08`, `cppi_dd_limit = 0.35`, `cppi_floor = 0.35`** | Deadband: `cppi_mult = 1.0` while `DD <= 0.08`, ramping smoothly down to `floor = 0.35` at `DD >= 0.35`. **Disabled on `K4`:** `cppi_floor = 1.0, cppi_dd_limit = 0.99` |
| **Dynamic No-Trade Buffer** | **`kappa_b_eff = 4.0 * clip(band_mult_t, 0.50, 2.00)`** | Static `kappa_b_eff = 4.0` on `K1`; RL-controlled `[2.0, 8.0]` on `K2/K3/K4` |

### 3.3 Four Locked Phase 12 Families (`16` Variants Total)

All causal features are strictly same-epoch isolated and computed using data `<= t` only, with **zero** Open Interest (`OI`) features and **zero** coin ID embeddings. All `K2/K3/K4` PPO policies use **stochastic sampling & policy gradients on ALL action heads** (`a_coin`, `risk_mult`, `band_mult`, `sl_atr_mult`, directly fixing `RT-P11-01`).

| Family ID | Params / Compute | Exact Locked Specification (`assumed` architecture & hyperparameters) |
| --- | --- | --- |
| **`K1_c3_house_static`** | `0` ML params (deterministic) | **`C3_ortho_n4_carry`** (`50% N4_btcspill + 50% C2_carry168`) + static **`SL = 10×ATR_24`** (`breakeven_r = 99.0`, `trail_atr_mult = 99.0`) + **`24h` cooldown** + **deadband CPPI (`0.08 / 0.35 / 0.35`)** + **`net_cap`** (`kappa_b_eff = 4.0`). |
| **`K2_c3_intervals_ppo`** | `~1.01M`-param GPU RL (`3` seeds `20261201..20261203`) | **`C3` direction locked `100%`**; RL initially post-trains and then causally walk-forward post-trains (Sec 3.5) **ONLY** the **`3` stochastic interval/risk heads** `(risk_mult_t ∈ [0.40, 1.45], band_mult_t ∈ [0.50, 2.00], sl_atr_mult_t ∈ [6.0, 14.0])` across `{1×, 2×, 5×, 7×}` (`β_KL = 0.008`, deadband CPPI `0.08 / 0.35 / 0.35`, `net_cap`). |
| **`K3_c3_full_ppo`** | `~1.01M`-param GPU RL (`3` seeds `20261201..20261203`) | **Full `C3 + H4_house_ppo` combination** — RL initially post-trains and then causally walk-forward post-trains (Sec 3.5) **BOTH** bounded coin refinement around `C3` (**`scale_i ∈ [0.75, 1.25]`**, **`res_i ∈ [-0.25, +0.25]`**) **AND** all **`3` stochastic interval heads** `(risk_mult_t ∈ [0.40, 1.45], band_mult_t ∈ [0.50, 2.00], sl_atr_mult_t ∈ [6.0, 14.0])` across `{1×, 2×, 5×, 7×}` (`β_KL = 0.008`, deadband CPPI `0.08 / 0.35 / 0.35`, `net_cap`). |
| **`K4_c3_full_ppo_nocppi`** | `~1.01M`-param GPU RL (`3` seeds `20261201..20261203`) | Same trained **`K3`** policy and same causal walk-forward updates + dynamic `(risk_mult_t, band_mult_t, sl_atr_mult_t)` + `net_cap`, **without external CPPI dampening** (`cppi_floor = 1.0, cppi_dd_limit = 0.99`). |

### 3.4 Exact `16` Phase 12 Variant IDs

1. `K1_c3_house_static_s12` (`1×`)  
2. `K1_c3_house_static_lev2x_s24` (`2×`)  
3. `K1_c3_house_static_lev5x_s60` (`5×`)  
4. `K1_c3_house_static_lev7x_s84` (`7×`)  
5. `K2_c3_intervals_ppo_s12` (`1×`)  
6. `K2_c3_intervals_ppo_lev2x_s24` (`2×`)  
7. `K2_c3_intervals_ppo_lev5x_s60` (`5×`)  
8. `K2_c3_intervals_ppo_lev7x_s84` (`7×`)  
9. `K3_c3_full_ppo_s12` (`1×`)  
10. `K3_c3_full_ppo_lev2x_s24` (`2×`)  
11. `K3_c3_full_ppo_lev5x_s60` (`5×`)  
12. `K3_c3_full_ppo_lev7x_s84` (`7×`)  
13. `K4_c3_full_ppo_nocppi_s12` (`1×`)  
14. `K4_c3_full_ppo_nocppi_lev2x_s24` (`2×`)  
15. `K4_c3_full_ppo_nocppi_lev5x_s60` (`5×`)  
16. `K4_c3_full_ppo_nocppi_lev7x_s84` (`7×`)  

*(Matched-leverage anchor evaluations of `N4_btcspill` and `C3_ortho_n4_carry` at `{1×, 2×, 5×, 7×}` needed for `P12-PPO-GAIN` and `P12-HOUSE-SAFE` are computed strictly for comparison and are NOT double-counted into `trials.parquet`.)*

### 3.5 Locked Causal Walk-Forward Post-Train Update Protocol (`K2/K3/K4`)

This implements the owner's explicit requirement to update the model/policy walk-forward with post-training on newly matured data:

| Locked Parameter | Value | Exact Definition |
| --- | --- | --- |
| **Update cadence** | **`WALK_UPDATE_EVERY_DAYS = 30`** | For `k = 1, 2, ...`, update before generating the first Selection daily signal at or after `sel_start_ts + k × 30d`; only update dates strictly inside Selection (`<= sel_end`) execute (at most `14`). |
| **Trailing window** | **`WALK_WINDOW_DAYS = 180`** | Eligible matured day rows must also satisfy `day_ts_ms >= update_ts - 180d`. |
| **Holdout / train split** | **`WALK_HOLDOUT_DAYS = 14`** | Within the eligible matured window, the latest `14` matured day rows by timestamp are the causal holdout; all earlier eligible rows are the update train pool. |
| **Maturity embargo** | **`WALK_EMBARGO_HOURS = 24`** | Day `d` is eligible only if `label_end_ts_ms[d] >= 0`, `label_end_ts_ms[d] + 24h <= update_ts`, and the label is from `Pre-train ∪ Selection` only (`< SEALED_CUTOFF_MS`). No label or feature after `update_ts` is ever read by an update. |
| **PPO update** | **`1` iteration/update, `1` PPO epoch, `64`-day chunk** | Starting from current seed policy; `lr = 5e-5`, `beta_kl = 0.008` vs frozen pre-update policy snapshot, `clip_eps = 0.20`, `gamma = 0.99`, `gae_lambda = 0.95`, `rm_std = 0.10`, `bm_std = 0.12`, `sl_std = 0.60`; `K2` updates only `(rm, bm, sl)` (no coin sampling), `K3` updates coin refinement + all `3` interval heads. Environment: `C3HousePPOEnv` with `max_hold_h = 24`, `use_cppi = True`, `net_cap`; `K4` shares the resulting `K3` walk-forward policy but executes without external CPPI. |
| **Causal accept/revert gate** | **Holdout score strictly improves** | Deterministic multi-tier holdout score `S = mean_{tier ∈ {1×,2×,5×,7×}} [ logg_tier - 1.5 × max(0, maxDD_tier - 0.22) ]` on the `14` holdout days. Accept candidate weights iff `S_new > S_old` (strict); otherwise discard candidate and keep the old weights. |
| **Determinism** | **Seed-derived RNG per update** | Update `k` (1-based) for seed `s`: NumPy `default_rng(s + 10,000 × k)`, `torch.manual_seed(s + 20,000 × k)`; step order, batch order, and accepted/reverted weights are logged in `train_meta.json` and replayable bit-for-bit. |
| **Artifacts** | Initial + final walk-forward checkpoints | Save initial Pre-train checkpoint and final post-Selection-walk checkpoint per seed/family; `signals_phase12.npz` stores the causal signal/interval series actually used by Selection evaluation. |

**Interpretation of results:** Selection OOS is the return series produced by this pre-registered causal online strategy (initial Pre-train model + periodic walk-forward updates on matured data). No engineer may inspect Selection metrics to alter the cadence, window, architecture, seeds, gates, or variants; those are locked before training. A miss is reported honestly; the primary owner target is `>= +9.0%/month` net compounded on `$10,000 top30_pit` `taker_1x` with the hard risk criteria in `P12-GOAL-9` (Sec 5.2), with `>= +10.0%/month` as stretch.

---

## 4. Mandatory Pre-Run Checks, Diagnostics & Parity Verification

All checks below **MUST** execute and pass (or be disclosed in full) before accepting any Phase 12 result:

1. **Hard seal & Zero-OI:** `assert_unsealed()` (`max(open_time_ms) < 1702857600000`); **`0`** OI columns/references globally; `LIVE_ORDERS_DISABLED = True`.
2. **Internal `Val` label-end isolation:** Assert **`max(label_end_ts_ms[val_days]) <= PRETRAIN_LAST_H24_MS`** (`1665352800000`) and zero overlap across the **`3`-day internal purge (`2022-05-01..2022-05-03`)**.
3. **Zero `RT-P11-02` future-validity peek & walk-forward maturity:** Assert exact **`max_hold_h = 24`** for ALL RL evaluation rollouts (decoupled from any longer horizon; zero peeking into `t+6d` data validity); assert for every walk-forward update `max(label_end_ts_ms[train_pool ∪ holdout] + 24h) <= update_ts`, `train_pool ∩ holdout = ∅`, `holdout` is the latest `14` matured rows, and every read timestamp `< SEALED_CUTOFF_MS`.
4. **Nonzero PPO gradients on ALL `4` action heads (closes `RT-P11-01`):** Unit-test and assert strictly nonzero finite autograd norms (`> 0`) on **`a_coin`**, **`risk_mult`**, **`band_mult`**, and **`sl_atr_mult`** during PPO backward pass (plus non-degenerate rollout std on Selection/Val for trained heads; note `a_coin` frozen on `K2` only during forward application while verified differentiable in the shared policy architecture).
5. **Exact conservation invariant:** Assert `conservation_err = |Δequity - (price_pnl - fees - slip + funding)| < 1e-6 USDT` across all `96` new Selection backtests.
6. **Inherited Red Team hygiene disclosures:** Explicitly note/verify `PaperTradingEngine` `NotImplementedError` guard for Phase 11/12 families (`RT-P11-03`), `HouseCryptoPerpEnv.step()` entry-cost accounting on stopped entries/flips (`RT-P11-05`), `t_entry+1` intrabar stop ordering / stale-`entry_px` partial rebalance counts (`RT-P11-08`), and dual `-30%` 1h crash stress tests (both **correlated `-30%`** uniform market crash and **adversarial worst-case `-30%`** book crash).
7. **NautilusTrader `1.231.0` parity:** Run `nautilus_trader.backtest.engine.BacktestEngine` (`CryptoPerpetual`, `OmsType.NETTING`, `AccountType.MARGIN`, `MakerTakerFeeModel`, `LeveragedMarginModel`) on **both** (a) the **top `1×` Phase 12 variant** and (b) the **top non-ruined `5×/7×` Phase 12 variant** (`$10k top30_pit`, `p_fill`, incl. intrabar stops). Parity gate: **`|Δ Net PnL| <= 5%`**. Explicitly disclose counts of any overridden bar prices and substituted stop-hour funding (`RT-P11-09` transparency).
8. **Mandatory disclosures (per variant × track × cost):** `monthly_comp_return_pct`, `ann_log_growth`, `net_pnl_usdt`, `net_sharpe`, `gross_sharpe`, `max_drawdown_pct` (`Max DD`), `P30_base` / `P30_rho1` (`10,000` paths, `SEED_P12_MC_DD`), correlated & adversarial `-30%` 1h crash results, `liquidations`, `ruin`, `breaker_trips`, `stop_exits`, `avg_cppi`, `mean/std` of `(risk_mult_t, band_mult_t, sl_atr_mult_t)`, walk-forward update count / accepted / reverted (per seed), `turnover_rt_per_yr`, `avg_cost_bps_rt`, `funding_pnl`, `ex-SOL`, `ex-2023-03`, `$2/mo` (`$28.34` over `14.17 mo`) VPS net, **`DSR(858)` / `DSR(865)` / `DSR(868)`**, and `psr_k1`.

---

## 5. Evaluation Matrix & Immutable Pass/Fail Gates

### 5.1 Evaluation Matrix (Selection OOS — Never Pool `$100` with `$10k`)

- **Tracks (`3`):** `$10,000 top30_pit` (`acct_10k_top30`), `$1,000 top30_pit` (`acct_1k_top30`), and **`$100 alt5_pit_nosurv`** (`acct_100_alt5_nosurv`, zero survivorship).
- **Cost regimes (`2`):** `taker_1x` (`m = 1.0`) and `taker_2x` (`m = 2.0`).
- **Reference target equivalence (`measured` arithmetic):** `>= +10.0%/month` compounded = **`ann_log_growth >= 12 × ln(1.10) = 1.143722/yr`** = **`+213.84%/yr`**; owner primary threshold `>= +9.0%/month` compounded = **`12 × ln(1.09) = 1.034132/yr`**. Over `10,343` hourly bars (`14.17 mo` at `730h/mo`, `measured` arithmetic), `$2/mo` VPS = **`$28.34`**. If no variant reaches `>= 9.0%/month` under all hard risk criteria, the report must identify the closest safe candidate and the exact failing criterion without weakening gates.

### 5.2 Immutable Pass/Fail Gates (Must Remain Unchanged Post-Hoc)

| Gate | Track / Tier | Mandatory Pass Criteria (ALL Required) |
| --- | --- | --- |
| **`P12-GOAL-9`** *(owner primary target)* | `$10k top30_pit`, `taker_1x`, **any tier** | `monthly_comp_return_pct >= 9.0%` (`ann_log_growth >= 1.034132`), `P30_base < 5.0%`, `correlated_ruin == False`, `liquidations == 0`, `ruin == False`, `taker_2x > 0`, `ex-SOL > 0`, `ex-2023-03 > 0`. *(Closest safe candidate reported if FAIL.)* |
| **`P12-10PCT-10K`** *(stretch)* | `$10k top30_pit`, `taker_1x`, **any tier** | `monthly_comp_return_pct >= 10.0%` (`ann_log_growth >= 1.143722`), `correlated_ruin == False`, `liquidations == 0`, `ruin == False`, `taker_2x > 0`, `ex-SOL > 0`, `ex-2023-03 > 0`. *(Mandatory disclosures: `Max DD`, `P30 base / rho1`, adversarial `-30%` crash, `DSR(858/865/868)`.)* |
| **`P12-10PCT-100`** | `$100 alt5_pit_nosurv`, `taker_1x`, **any tier** | `monthly_comp_return_pct >= 10.0%`, net profit **`> 0` after `$2/mo` (`$28.34`)**, `ex-SOL > 0`, `ruin == False`. |
| **`P12-PPO-GAIN`** | `$10k top30_pit`, `taker_1x`, **matched leverage** | `K2`, `K3`, or `K4` beats **`K1_c3_house_static`** (or matched raw **`C3`**) on paired **`168h` block-bootstrap** (`B = 10,000`, `SEED_P12_BOOT`, **`p_one_sided < 0.05`**). |
| **`P12-HOUSE-SAFE`** | `$10k top30_pit`, `taker_1x`, **`2× / 5× / 7×`** | `P30_base < 5.0%`, `correlated_ruin == False`, `liquidations == 0`, `taker_2x > 0`, `ex-SOL > 0`, `ex-2023-03 > 0`, and **`net_sharpe > matched N4`**. |

---

## 6. Multiple-Testing Ledger Accounting ([trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet))

| Stage | Variants | Tracks | Cost Regimes | New Selection Configs | Metrics / Config | Rows Appended | Cumulative Rows | `K_nominal` | `K_audit_base` | `K_audit_grid` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Entering (end of Phase 11)** | — | — | — | — | — | — | **`7,911`** | **`762`** | **`769`** *(+7 P4 cal)* | **`772`** *(+3 M8 shrink)* |
| **Phase 12 (`phase12_c3_house_ppo`)** | **`16`** (`4` families × `4` lev) | **`3`** | **`2`** | **`96`** | **`9`** | **`+864`** | **`8,775`** | **`858`** | **`865`** | **`868`** |

- **Exact projected ID range:** **`P12-7912 .. P12-8775`** (`864` rows appended strictly after all mandatory checks pass and blind Selection evaluation completes).
- **Exact `K` carryover reconciliation (`measured` entering baseline + `measured` arithmetic):**
  - Entering `research/trials.parquet`: **`7,911` rows** (`P2R1-0001 .. P11-7911`, `0` duplicates, `762` sanitized Selection `net_sharpe` trials).
  - Phase 12 adds `16` variants × `3` tracks × `2` cost regimes = **`96` new Selection configs × `9` metrics = `+864` rows**:
    - Cumulative rows: `7,911 + 864 =` **`8,775`**
    - `K_nominal`: `762 + 96 =` **`858`**
    - `K_audit_base`: `769 + 96 =` **`865`** (`+7` Phase 4 Pre-training calibration grid points)
    - `K_audit_grid`: `772 + 96 =` **`868`** (`+7` Phase 4 cal + `+3` unselected Phase 8 `M8_lin8_cal` shrinkage candidates)
- **Exact `15`-column schema & `9` `metric_name` entries (unchanged):** `trial_id`, `phase`, `date_utc`, `author`, `variant_name`, `universe`, `account_size_usdt`, `slice`, `metric_name`, `metric_value`, `ci_low`, `ci_high`, `status`, `notes`, `code_ref`; metrics: `net_log_growth_ann`, `net_sharpe`, `gross_sharpe`, `net_pnl_usdt`, `max_drawdown_pct`, `p_dd30_12m`, `turnover_rt_per_yr`, `avg_cost_bps_rt`, `dsr_running` (stores **`dsr_k858`**; log `dsr_k865`, `dsr_k868`, `psr_k1`, `monthly_comp_pct`, `stop_exits`, `avg_cppi`, `liquidations`, `ruin`, `p_dd30_tail_rho1`, `K_nominal_sel=858`, `K_audit_base=865`, `K_audit_grid=868` in `notes`).
- **Non-counted items:** Pre-run unit tests, internal `Train`/`Val` diagnostics, causal walk-forward update logs (`train_meta.json`), matched-leverage anchor replays (`N4`/`C3`), crash stress tests, `ex-SOL`/`ex-2023-03` ablations, and NautilusTrader parity runs are logged in Phase 12 JSON/MD reports only (not double-counted into `trials.parquet`).

---

## 7. Independent Verification & SHA-256 Lock

1. **Author ≠ Verifier:** Whoever implements, trains `K2/K3/K4`, runs Selection backtests, or executes NautilusTrader comparisons does **not** certify their own results. An independent Statistician / Red Team verifies the SHA-256 lock below, `assert_unsealed()`, zero OI, `max(label_end_ts_ms[val_days]) <= PRETRAIN_LAST_H24_MS`, exact `max_hold_h = 24` eval rollouts (zero `RT-P11-02` peek), **walk-forward update maturity/embargo and train∩holdout disjointness on every update from `train_meta.json`**, nonzero PPO gradients on all `4` action heads (`a_coin`, `risk_mult`, `band_mult`, `sl_atr_mult`), `trials.parquet` (`8,775` rows, `P12-7912..P12-8775`, `K_nominal = 858`, `K_audit_base = 865`, `K_audit_grid = 868`), `DSR(858/865/868)` recomputation, paired `168h` block-bootstrap (`B = 10,000`), `conservation_err < 1e-6 USDT`, and NautilusTrader `1.231.0` parity (`<= 5%`) on top `1×` and top non-ruined `5×/7×` Phase 12 variants.
2. **SHA-256 Lock:** The exact uppercase hex SHA-256 digest of this file is stored in [phase12_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase12/phase12_preregistration.sha256) in exact format `<HEX>  phase12_preregistration.md\n`. Any byte modification invalidates Phase 12 results until re-audited and re-locked.
