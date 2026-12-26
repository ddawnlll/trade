# Phase 9 Independent Red Team Audit — `~1.01M`-Param `LargeCrossAssetTradingTransformer` (SFT → PPO & GRPO)

- **Audit Date (UTC):** `2026-12-26` (`measured` session date)
- **Auditor:** Independent Red Teamer (strict isolation: `research/round1/*` and `docs/DECISIONS.md` **NOT** read; zero reads/stats on sealed Final slice `>= 1702857600000`)
- **Targets Audited:**
  - [rl_env.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/rl_env.py)
  - [large_rl_transformer.py](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/large_rl_transformer.py)
  - [run_phase9_rl_gpu.py](file:///c:/Users/lgtm/Documents/trade/research/phase9/run_phase9_rl_gpu.py)
  - [nautilus_bridge.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/nautilus_bridge.py)
  - [test_phase9_large_rl.py](file:///c:/Users/lgtm/Documents/trade/tests/test_phase9_large_rl.py)
  - [phase9_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.md), [phase9_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_results.json), [phase9_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_report.md), [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet)

## Executive Verdict

- **Code / Integrity Verdict:** **`BLOCKED`** — **`2` `BLOCKING` code bugs** (`RT-P9-01`, `RT-P9-02`) and **`2` `NON-BLOCKING` code/modeling defects** (`RT-P9-03`, `RT-P9-04`).
  - *Severity note:* Both `BLOCKING` bugs are verified, reproducible look-ahead/state-corruption bugs inside the RL environment & Stage 1b loss. Their realized distortion on Selection PnL is currently masked **only** because tight KL anchoring kept RL nearly frozen at `M10a`/`M8` (`state_proj` `||W|| <= 0.00397`, `m_t ∈ [0.99901, 1.00110]`). They MUST be fixed before trusting RL environment training or relaxing KL.
- **Promotion / Final-Slice Verdict:** **`DO NOT PROMOTE` / `FINAL SLICE REMAINS SEALED`** — **`4` `NON-BLOCKING` scientific honesty findings** (`RT-P9-05..08`). `0/3` pass `P9-1X`, `0/8` pass `P9-RL-GAIN`, `0/12` pass `P9-10PCT-100`, max `DSR(570/580) = 5.02%/4.96%`, and the `P9-10PCT-10K` `8×` passes carry catastrophic `-11.58%` to `-11.71%` 1h total-liquidation ruin risk (`P30_base = 99.1%–99.3%`, `P30_rho1 = 100.0%`).

---

## 1. Code & Integrity Findings

### `RT-P9-01` [`BLOCKING`] — 24h Future-NaN Look-Ahead Mask in `_build_env_tensors` (`large_rl_transformer.py:219`)

- **Location:** [large_rl_transformer.py:219-225](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/large_rl_transformer.py#L219-L225)
- **Bug:** `_build_env_tensors` constructs the environment's `valid_mask` (`vm`) as:
  ```python
  ok = np.isfinite(sb_s) & np.isfinite(sa_s) & (sa_s > 0.0) & np.isfinite(r_s) & np.isfinite(f_s)
  vm[bi, vs] = ok
  ```
  where `r_s = ret_24h[di, syms]` (`log(p_fill[t+24] / p_fill[t])`) and `f_s = fund_24h[di, syms]` (settled funding over `(t, t+24]`). On day `di`, `CryptoPerpTradingEnv.step(ti, ...)` multiplies `w_tgt`, `w_exec`, `price_r`, and `fund_drag` by `vm[ti]`, so the environment **knows 24 hours in advance** which active coins will hit a delisting, halt, frozen bar, or `contract_epoch` exit before `t+24` and zeroes their weights *before* the day starts.
- **Concrete Measurement (`measured`):**
  - `Train`: **`70 / 13,821`** active coin-days (**`0.506%`**) dropped 24h in advance.
  - `Val`: **`28 / 4,721`** active coin-days (**`0.593%`**) dropped 24h in advance.
  - `Selection`: **`92 / 12,773`** active coin-days (**`0.720%`**) dropped 24h in advance.
  - Verified concrete counterexamples: `2022-10-31 00:00Z BCHUSDT` (`ep[t]=0 -> ep[t+24]=-1`, `p1=nan`, `in_t30[t]=True -> in_t30[t+24]=False`), `2022-10-31 00:00Z HNTUSDT`, `2022-11-30 00:00Z ENSUSDT`.
- **Nuance on `rollout_deterministic_signals` causality:** Step ordering in `rollout_deterministic_signals` (`large_rl_transformer.py:276-290`) IS causal w.r.t. `ret_24h[ti]` (`state` comes from `ti-1`, model outputs `sig`/`rm` for day `di`, then `env.step(ti)` consumes `r24[ti]`), and `sig_out[di]` writes `m[ti]` (not `vm[ti]`). However, `state_feats` (`w_prev`, `dd`, `port_vol_ratio`) fed into day `di+1` and all Stage 1b/PPO/GRPO training & validation rewards are contaminated by the future-NaN `vm` mask.
- **Fix Required:** Split `vm` into (a) causal entry mask `entry_valid[t]` (known at `t 00:00Z`, zero dependence on `t+24`) and (b) outcome settlement mask for `price_r`/`fund_drag` (forced mark/delisting exit penalty instead of silent ex-ante skipping).

### `RT-P9-02` [`BLOCKING`] — Slot-Index Permutation Corruption Across Days (`rl_env.py:127-141`, `large_rl_transformer.py:203,377,585,787`)

- **Location:** [rl_env.py:127-141](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/rl_env.py#L127-L141), [cross_asset_mtf.py:219](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/cross_asset_mtf.py#L219), [meta_linear.py:55](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/meta_linear.py#L55)
- **Bug:** `build_day_cross_section_batch` packs each day's active symbols into slots `0..k-1` sorted by `np.flatnonzero(...)`. Whenever any earlier-sorted coin enters/exits `top30` or crosses `missing_count > 3`, **all subsequent coins shift slot indices**. Both `CryptoPerpTradingEnv` (`self.w_prev`, buffer trigger `|w_tgt - w_prev|`, turnover `|w_exec - w_prev|`, and `state_feats[:, :, 0]`) and Stage 1b `volnorm_llog_loss` (`da = a[1:] - a[:-1]`) index positions by **slot `0..29`**, NOT by **symbol ID**.
- **Concrete Measurement (`measured`):**
  - `Train`: **`22 / 484`** transitions (**`4.5%`**), **`438 / 13,791`** active coin-days (**`3.2%`**) have a *different coin* in the same slot as `t-1`.
  - `Val`: **`8 / 159`** transitions (**`5.0%`**), **`157 / 4,691`** active coin-days (**`3.3%`**) shifted.
  - `Selection`: **`22 / 430`** transitions (**`5.1%`**), **`470 / 12,743`** active coin-days (**`3.7%`**) shifted.
  - Phantom daily turnover inflation (gross=`1.0` `M8` signals): full-slice mean `Train 0.3662` vs `0.3610` (`1.01×`), `Sel 0.4232` vs `0.4176` (`1.01×`); **on the `22` `Train` shift days: mean `0.8753` vs `0.7607` (`1.15×`), worst day `2021-03-03`: `1.3110` vs `0.5518` (`+0.7592` phantom turnover = `2.38×`)**.
- **Fix Required:** Maintain `w_prev` (and `da`) keyed by canonical `symbol_idx` (shape `(G, N_universe)`), scattering/gathering through `idxb[t]` inside `env.step`, `get_state_features`, and `volnorm_llog_loss`. Add a unit test with slot reordering across consecutive days.

### `RT-P9-03` [`NON-BLOCKING`] — `CryptoPerpTradingEnv` Fidelity Mismatches vs Real `BacktestEngine`

- **Location:** [rl_env.py:55,117-152](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/rl_env.py#L55-L152) vs [sizing.py:30-44](file:///c:/Users/lgtm/Documents/trade/src/trade/portfolio/sizing.py#L30-L44)
- **Measured divergences:**
  1. **Davis-Norman buffer formula inverted in `sigma_target`:** `rl_env.py:125` divides by `sigma_tgt_eff`, whereas real `sizing.py:43` multiplies by `sigma_target ** (2/3)`. At `1×`, `c_rt = 25 bps` (`measured`):
     - `30` coins (`w_i = 1/30`): `rl_env delta = 0.025619` (`76.9%` of slot) vs real `0.004403` (`13.2%`) → **`5.82×` oversized buffer**.
     - `5` coins (`w_i = 0.20`): `rl_env delta = 0.046553` vs real `0.026415` → **`1.76×` oversized buffer**.
  2. **Diagonal-only risk norm:** `rl_env.py:117` omits the `720h` shrinkage covariance (`lambda_cov = 0.10`) used in `BacktestEngine`.
  3. **MMR default:** `rollout_deterministic_signals`, `train_m10b_ppo`, and `train_m10c_grpo` never pass `mmr_vec`, so `BTCUSDT`/`ETHUSDT` get `0.010` (`2×` conservative) instead of `0.005`.
  4. **Missing risk/exec mechanics:** No intra-bar `low`/`high` worst-case wick liquidation check (single 24h close-to-close return only), no `-25%` daily loss breaker, no `p_bar_5m` rounding/`LOT_SIZE`/`minNotional`.
  5. **`1×`-only RL training:** `M10b`/`M10c` train and roll out `rm_t` solely at `g_max = 1.0`, then apply that `1×` `rm_t` unchanged to `2×/5×/8×`.
  - *(Verified correct in `rl_env.py`: funding sign `price_r - fund_drag` matches `backtest.py` `bar_price_pnl - bar_funding_drag`; `expm1(r24)` correctly converts log return to simple return; `eq_post = 1.0 + net_r_raw <= mm_req` is dimensionally consistent.)*

### `RT-P9-04` [`NON-BLOCKING`] — PPO/GRPO Eval-vs-Train Dropout Mismatch & Minor Spec Notes

- **Dropout mismatch (`large_rl_transformer.py:661,697,834,857`):** Rollout collects `old_lp_buf` under `model.eval()` (`dropout = 0.0`), while updates compute `new_lp` under `model.train()` (`dropout = 0.25`). Measured on GPU at identical step-0 weights (`m10a_seed20260901.pt`, `B=16, N=30`): `mean|ratio - 1| = 0.0061`, `max|ratio - 1| = 0.0176`, `ratio ∈ [0.982, 1.010]`, phantom **`KL = 0.00217`** — *larger* than `M10b` seed `20260901`'s `best_iter = 1` logged `kl = 0.00167`.
- **Stage 1b parameter count:** Code instantiates full `1,010,820`-param `rl_actor_critic` model and freezes RL/critic heads (`993,665` *trainable* params, matching prereg intent; `1,010,820` total allocated).
- **`GRPO` `critic_head` (`8,321` params):** Confirmed truly unused & zero-drift in `AdamW` (`||GRPO - SFT||_2 = 0.00000` on `critic_head`, `1,002,499` active params), though `forward_heads` still evaluates it unnecessarily.
- **Test coverage gap ([test_phase9_large_rl.py](file:///c:/Users/lgtm/Documents/trade/tests/test_phase9_large_rl.py)):** All `5/5` tests pass (`measured`), but none verify zero `critic_head` grad in `GRPO`, step-0 `KL == 0.0`, or slot-reordering invariance in `CryptoPerpTradingEnv`.

---

## 2. RL Value-Add Audit (`M10b_PPO` / `M10c_GRPO` vs `M10a_SFT`, `M9b`, `M8`, `N4`)

### 2.1 Signal & Return Correlations (`Selection top30_pit`, `n = 12,773` coin-days, `measured`)

| Pair | Signal Pearson `r` | `mean \|Δ\|` | `max \|Δ\|` | Sign Flip Rate | Hourly Return `r` (`1×`, `$10k`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M10b_PPO` vs `M10a_SFT` | **`+0.999950`** | `0.00712` | `0.02139` | **`0.51%`** | **`+0.999376`** |
| `M10c_GRPO` vs `M10a_SFT` | **`+0.999961`** | `0.01288` | `0.02644` | **`0.80%`** | **`+0.998677`** |
| `M10b_PPO` vs `M10c_GRPO` | **`+0.999945`** | `0.00655` | `0.02181` | **`0.34%`** | **`+0.999730`** |
| `M10b_PPO` vs `M9b_xasset` | `+0.997484` | `0.01410` | `0.78825` | `1.17%` | `+0.998601` |
| `M10b_PPO` vs `M8_lin8_cal` | `+0.996428` | `0.03927` | `0.80840` | `3.44%` | `+0.983971` |
| `M10c_GRPO` vs `M8_lin8_cal` | `+0.996818` | — | — | — | `+0.982210` |
| `M10b_PPO` vs `N4_btcspill` | — | — | — | — | `+0.943757` |

### 2.2 `RT-P9-05` [`NON-BLOCKING`] — RL Stayed Pinned to `π_ref`; `risk_mult` `m_t` Stuck at `1.000`

- **`risk_mult` `m_t` barely moved (`measured` on Selection days, allowed `[0.50, 1.50]`):**
  - `M10b_PPO`: `mean = 1.000478`, `std = 0.000301`, `[0.999084, 1.001105]` (**total range `0.002021` = `0.20%` of `[0.50, 1.50]`**).
  - `M10c_GRPO`: `mean = 0.999559`, `std = 0.000152`, `[0.999009, 0.999982]` (**total range `0.000973` = `0.10%` of `[0.50, 1.50]`**).
- **Checkpoint weight deltas vs `M10a` (seed `20260901`, `measured`):**
  - `risk_mult_head.2`: `M10b ||w|| = 0.000787, b = -0.000100`; `M10c ||w|| = 0.001013, b = +0.000090`.
  - `actor_head`: `||PPO-SFT|| = 0.00098`, `||GRPO-SFT|| = 0.00196`.
  - `actor_log_std`: `M10a = -1.60000`, `M10b = -1.59990`, `M10c = -1.60021`.
  - `M10b` seed `20260901` peaked at **`best_iter = 1`** (`1/18` iters beat `iter0`, `kl = 0.00167`). `M10b` seed `20260903` beat `iter0` in `6/18` iters; `M10c` seed `20260903` in `4/18`.
- **Paired `168h` block-bootstrap (`B = 10,000`, `seed = 20260911`, `measured`) — `0/8` pass `P9-RL-GAIN`, `0/3` pass `P9-1X`:**

| Comparison (`$10k top30_pit`, `taker_1x`) | `Δ Ann LogG` | `95% CI` | `p_one_sided` | Gate |
| --- | ---: | :---: | ---: | :---: |
| `M10b_s12 - M10a_s12` | `+0.00173` | `[-0.00528, +0.00870]` | `0.3141` *(JSON `0.3087`)* | `FAIL` |
| `M10c_s12 - M10a_s12` | `+0.00068` | `[-0.00946, +0.01036]` | `0.4453` *(JSON `0.4459`)* | `FAIL` |
| `M10b_s12 - M9b_xasset` | `+0.00634` | `[-0.00615, +0.01909]` | `0.1650` | `FAIL` |
| `M10b_s12 - M8_lin8_cal` | `+0.02953` | `[-0.01342, +0.07884]` | `0.0964` | — |
| `M10b_s12 - N4_btcspill` | `+0.00077` | `[-0.08619, +0.08449]` | `0.4906` | `FAIL` |
| `M10c_s12 - N4_btcspill` | `-0.00029` | `[-0.08907, +0.08546]` | `0.5035` | `FAIL` |
| `M10b_2x - M10a_2x` *(JSON)* | — | `[-0.01234, +0.01962]` | `0.3419` | `FAIL` |
| `M10c_2x - M10a_2x` *(JSON)* | — | `[-0.03078, +0.01355]` | `0.7760` | `FAIL` |
| `M10b_5x - M10a_5x` *(JSON)* | — | `[-0.05593, +0.03958]` | `0.6025` | `FAIL` |
| `M10c_5x - M10a_5x` *(JSON)* | — | `[-0.08005, +0.03963]` | `0.7327` | `FAIL` |
| `M10b_8x - M10a_8x` *(JSON)* | — | `[-0.05576, +0.08235]` | `0.3421` | `FAIL` |
| `M10c_8x - M10a_8x` *(JSON)* | — | `[-0.10943, +0.07958]` | `0.6139` | `FAIL` |

*(Conclusion: RL post-training did NOT learn a distinct trading policy. `M10b` and `M10c` are functionally a `0.007–0.013` L1 perturbation on top of `M10a_SFT`, itself `r = 0.9967` with `M8_lin8_cal` and statistically indistinguishable from `N4_btcspill`.)*

---

## 3. `>= +10%/month` Reality Audit (`8×` Tier & `$100 alt5_pit_nosurv`)

### 3.1 `RT-P9-06` [`NON-BLOCKING`] — `$10k` `8×` Tier Achieves `+11.81%–+12.08%/mo` Only With Catastrophic Liquidation Risk & Low DSR

| Variant (`$10k top30_pit`) | Net PnL (`1×`) | Mo Comp (`1×`) | Max DD (`1×` / `2×`) | `P30` Base / `ρ=1` | `peak_gross` | `-25%` Breaker Bypass Gap | **Total Liq Ruin Gap** (Alt `1%` / BTC `0.5%` MMR) | `taker_2x` PnL / LogG | `DSR(570/577/580)` |
| --- | ---: | ---: | :---: | :---: | ---: | ---: | :---: | ---: | :---: |
| `M10a_1m_sft_lev8x_s96` | `+$39,498.95` | `+11.95%` | `40.49%` / `46.65%` | `0.993` / `1.000` | **`7.981×`** | `-3.13%` | **`-11.65%` / `-12.09%`** | `+$19,654.30` / `+0.9207` | `4.88%/4.83%/4.81%` |
| `M10b_1m_ppo_lev8x_s96` | `+$40,341.75` | `+12.08%` | `39.93%` / `47.42%` | `0.991` / `1.000` | **`7.940×`** | `-3.15%` | **`-11.71%` / `-12.16%`** | `+$19,902.02` / `+0.9277` | `5.02%/4.97%/4.96%` |
| `M10c_1m_grpo_lev8x_s96` | `+$38,657.61` | `+11.81%` | `40.15%` / `49.35%` | `0.992` / `1.000` | **`8.022×`** | `-3.12%` | **`-11.58%` / `-12.03%`** | `+$18,149.58` / `+0.8765` | `4.74%/4.70%/4.68%` |

*(Arithmetic for cross-margin ruin gap: $1 - g x \le g(1 - x)\cdot\text{MMR} \implies x_{\text{liq}} = \frac{1 - g\cdot\text{MMR}}{g(1 - \text{MMR})}$; zero-equity hits at $-1/g = -12.47\%$ to $-12.59\%$. Note `taker_2x` cuts `8×` return below `+10%/mo` (`LogG = +0.8765..+0.9277 < 1.14372`) and pushes `P30_base = 0.998, P30_rho1 = 1.000`. `$1k top30_pit` `8×` mirrors `$10k`: `+$3,773..+$4,042`, `P30 = 0.991–0.992 / 1.000`.)*

- **`M10b_1m_ppo_lev8x_s96` cost drag (`measured`):** `price = +$51,223.01`, `funding = -$963.99`, `fees = $3,995.61`, `spread = $1,089.38`, `slippage = $4,832.28`, `turnover = 178.5 RT/yr`, `avg_cost = 24.82 bps RT`, `consErr = $3.64e-11`. Total friction = `$10,881.26` (`21.2%` of gross price PnL at `1×`; `~42.5%` at `2×`).
- **Multiple-testing verdict:** Maximum `DSR` across ALL `12` variants is **`5.02%` (`K=570`) / `4.97%` (`K=577`) / `4.96%` (`K=580`)** — roughly **`19×` below** the `95%` prereg threshold.

### 3.2 `RT-P9-07` [`NON-BLOCKING`] — `$100 alt5_pit_nosurv` Fails `< +10%/mo` Across All `12` Variants & Is Dominated by `SOLUSDT`

- Coverage check (`measured`): `2,155 / 2,155` (`100%`) active `alt5_pit_nosurv` coin-days are inside `top30_daily`; `2,108 / 2,155` (`97.82%`) have finite signals for `M8`, `M10a`, `M10b`, and `M10c` (zero slot-truncation loss on `alt5`).

| Variant (`$100 alt5_pit_nosurv`, `14.17 mo`) | Net PnL (`1×`) | Mo Comp | Max DD | `P30` Base / `ρ=1` | `ex-SOL` LogG (`~SOL` share) | `$2/mo` Net | `$5/mo` Net | Rejected Orders | `10%/mo` |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `M10a_1m_sft_s12` | `+$13.64` | `+0.91%` | `4.04%` | `0.000 / 0.000` | `+0.037` (`~65.4%`) | **`-$14.70`** | **`-$57.20`** | `74.7%` | `FAIL` |
| `M10b_1m_ppo_s12` | `+$15.02` | `+0.99%` | `3.91%` | `0.000 / 0.000` | `+0.042` (`~65.0%`) | **`-$13.32`** | **`-$55.82`** | `74.5%` | `FAIL` |
| `M10c_1m_grpo_s12` | `+$13.23` | `+0.88%` | `4.52%` | `0.000 / 0.000` | `+0.032` (`~69.5%`) | **`-$15.10`** | **`-$57.61`** | `75.0%` | `FAIL` |
| `M10b_1m_ppo_lev5x_s60` | `+$124.95` | `+5.89%` | `27.60%` | `0.639 / 0.919` | `+0.241` (`~64.9%`) | `+$96.62` | `+$54.11` | `12.2%` | `FAIL` |
| `M10a_1m_sft_lev8x_s96` | `+$169.55` | `+7.25%` | `49.56%` | `0.991 / 1.000` | `+0.158` (`~81.2%`) | `+$141.21` | `+$98.70` | `9.6%` | `FAIL` |
| `M10b_1m_ppo_lev8x_s96` | `+$169.89` | `+7.26%` | `49.79%` | `0.992 / 1.000` | `+0.196` (`~76.7%`) | `+$141.55` | `+$99.05` | `8.5%` | `FAIL` |
| `M10c_1m_grpo_lev8x_s96` | `+$181.86` | `+7.59%` | `48.51%` | `0.990 / 1.000` | `+0.195` (`~77.8%`) | `+$153.52` | `+$111.02` | `8.3%` | `FAIL` |

*(At `8×`, `maxG` on `$100` is `3.97×–4.03×`, still `2.41–2.75 pp/mo` short of `+10%/mo`, with **`76.7%–81.2%`** of log growth coming from a single coin — `SOLUSDT` — and **`48.5%–49.8%` DD**.)*

---

## 4. Verification of Ledger, Hard Seal, Params & NautilusTrader Cross-Checks

### `RT-P9-08` [`NON-BLOCKING`] — NautilusTrader `1.231.0` Cross-Check Scope Limitation

- `M10b_1m_ppo_s12`: Custom `+$2,702.7517` vs NT `+$2,702.8889` (`Δ = +$0.1372`, **`0.005%`**, `7,796/7,796` fills, fee `Δ = $0.0000`) → `PASS`.
- `M10b_1m_ppo_lev8x_s96`: Custom `+$40,341.7534` vs NT `+$40,342.8577` (`Δ = +$1.1043`, **`0.003%`**, `4,512/4,512` fills, fee `Δ = +$0.0004`) → `PASS`.
- **Caveat:** As in Phase 8 (`nautilus_bridge.py:488-491`), NT replays a precomputed order schedule on flat `(px,px,px,px)` bars with `2×` margin headroom, `allow_cash_borrowing=True`, and external spread/slip/funding ledgers. It rigorously verifies matching/netting/fee/PnL accounting, **not** independent signal causality, sizing, intra-bar liquidation, or the `-25%` breaker.

### Verified Passing Controls (`measured`)

| Control | Result | Evidence |
| --- | :---: | --- |
| Prereg SHA-256 Lock | `PASS` | `3ED6CEA4AD22304DB2AD69AF3CDE4E8A3530AAD8E97BC94C94C2127E58272FC3` (exact match) |
| Hard Seal (`< 1702857600000`) | `PASS` | `panel max = 1702854000000` (`-1.0h`), `signals_phase9.npz max = 1702771200000` (`2023-12-17 00:00Z`), `labels max_end = 1702771500000` (`2023-12-17 00:05Z`) |
| Zero Open Interest (`OI`) | `PASS` | `0` OI fields on `MarketPanel` |
| Exact Parameter Counts | `PASS` | Backbone `993,536`, SFT `multi_horizon = 994,052`, RL `actor_critic = 1,010,820` (`critic_head = 8,321` unused in GRPO → `1,002,499` active) |
| `trials.parquet` Integrity | `PASS` | `6,183` rows, `15` cols, `6,183` unique IDs (`P9-5536..P9-6183`, `+648` rows = `72` configs × `9` metrics), `0` dupes, `0` non-finite |
| `K` & `DSR` Recomputation | `PASS` | `K_nominal = 570`, `K_audit_base = 577`, `K_audit_grid = 580`, `var_sr_h = 1.30758589e-04`; recomputed `M10b_s12` `(2.72%, 2.69%, 2.68%)`, `M10b_8x` `(5.02%, 4.97%, 4.96%)`, `M10c_8x` `(4.74%, 4.70%, 4.68%)` — exact match to JSON |
| Unit Tests & Hardware | `PASS` | `tests/test_phase9_large_rl.py`: `5/5` passed; real `AMD Radeon RX 7800 XT` (`torch 2.9.1+rocm7.2.1`, `hip=7.2.53211-158bd99533`, `208.62×` per-sample speedup) |

---

## 5. Summary Table

| ID | Severity | Category | One-Line Quantitative Finding (`measured`) |
| --- | :---: | --- | --- |
| `RT-P9-01` | **`BLOCKING`** | Code / Leakage | `_build_env_tensors` (`large_rl_transformer.py:219`) masks `vm` by future `t+24` `ret_24h`/`fund_24h` finiteness: drops `70/13,821` (`0.506%`) Train, `28/4,721` (`0.593%`) Val, `92/12,773` (`0.720%`) Sel coin-days 24h early. |
| `RT-P9-02` | **`BLOCKING`** | Code / State Bug | `CryptoPerpTradingEnv` & Stage 1b `volnorm_llog_loss` track `w_prev`/turnover by **slot `0..29`**, not symbol ID: `22/484` Train (`3.2%` coin-days), `8/159` Val (`3.3%`), `22/430` Sel (`3.7%`) shift; shift-day turnover `1.15×` (`2.38×` worst day `2021-03-03`). |
| `RT-P9-03` | `NON-BLOCKING` | Code / Env Fidelity | `rl_env.py` buffer `5.82×` oversized (`1×` 30-coin: `0.0256` vs `0.0044`), diagonal-only vol norm, BTC/ETH `MMR=0.010` default, no wick liq/breaker/rounding, `1×`-only RL training reused at `2×/5×/8×`. |
| `RT-P9-04` | `NON-BLOCKING` | Code / RL Optim | `eval()` rollout vs `train()` (`drop=0.25`) update creates step-0 `max\|ratio-1\|=0.0176`, phantom `KL=0.00217` (> `M10b` s1 `best_iter=1` `kl=0.00167`). GRPO `critic_head` zero-grad/zero-drift (`0.00000`) verified. |
| `RT-P9-05` | `NON-BLOCKING` | Scientific | `corr(PPO,SFT)=+0.999950`, `corr(GRPO,SFT)=+0.999961`, `corr(PPO,M8)=+0.996428`; `m_t` stuck at `1.000` (`[0.99901, 1.00110]`); `0/8` pass `P9-RL-GAIN`, `0/3` pass `P9-1X`. |
| `RT-P9-06` | `NON-BLOCKING` | Scientific | `8×` `$10k` hits `+11.81%..+12.08%/mo` only with `peakG=7.94×–8.02×`, `-11.58%..–11.71%` 1h total-liquidation ruin, `P30=99.1%–99.3%/100.0%`, `2×` cost `<10%/mo`, `DSR(570/580)=4.74%–5.02%/4.68%–4.96%`. |
| `RT-P9-07` | `NON-BLOCKING` | Scientific | `$100 alt5_pit_nosurv`: `0/12` pass `P9-10PCT-100` (best `+7.59%/mo`, `DD=48.5%`, `~77.8%` `SOL`); `1×` rejects `74.5%–75.0%` orders and loses `-$13.32..-$15.10` after `$2/mo`. |
| `RT-P9-08` | `NON-BLOCKING` | Audit Scope | NT `1.231.0` matches within `0.003%–0.005%` (`Δ<=$1.10`, fee `Δ<=$0.0004`), but replays a precomputed schedule on flat bars with external spread/slip/funding ledgers. |
