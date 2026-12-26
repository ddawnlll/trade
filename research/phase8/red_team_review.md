# Phase 8 & Step 2 `src/trade/` Independent Red Team Review

- **Reviewer:** Independent Red Teamer (strict isolation: `research/round1/*` and `docs/DECISIONS.md` **NOT** read; zero reads/stats on sealed slice `>= 1702857600000`).
- **Date (UTC):** `2026-12-26` (`measured` session date)
- **Code / Integrity Verdict:** **`CLEAR`** (`0` code/integrity `BLOCKING` bugs; `9` findings `RT-P8-01..09`, all `NON-BLOCKING` code/integrity or scientific-honesty conclusions).
- **Promotion / Deployment / Final-Slice Unlock Verdict:** **`BLOCKED` / `DO NOT PROMOTE`** (scientific conclusions: `0/3` pass `P8-1X`, `0/3` pass `P8-2X`, max `DSR(498/508) = 5.62%/5.54%`, `M9b` adds no statistically significant alpha over `M8`/`S1`/`N4` at `1×`/`2×`, `M9b_2x` `P8-BAR-A` is `89.2%` `SOLUSDT`, and all `5×` models liquidate to `$0.00` on a `-30%` 1h flash crash).

---

## 1. Mandatory Integrity, Seal, Determinism & Ledger Checks (`measured`)

| Check | Result | Concrete Evidence (`measured`) |
| :--- | :---: | :--- |
| Prereg SHA-256 lock | **PASS** | `7576E1CDCB4373DEE2A6CD8D32C68CC139964B9FE0A0FC1A022569C73CFEE14B` matches [phase8_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_preregistration.sha256) and [phase8_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase8/phase8_results.json). |
| Hard seal (`< 1702857600000`) | **PASS** | `panel.ts_ms.max() = 1702854000000`, `signals_phase8.npz` `max_day_ts_ms = 1702771200000` (`2023-12-17 00:00Z`), `scaler_daily12_p8.json` `fit_end_ms = 1651276800000` (`2022-04-30 00:00Z`). |
| Zero-OI & live-order safety | **PASS** | Static scan of `src/trade/**/*.py` and `research/phase8/*.py`: `0` OI columns/features (assertion guards only), `0` `POST`/`PUT`/`DELETE`/`PATCH`/`X-MBX-APIKEY`/`hmac` calls. |
| Internal purge & per-horizon bounds | **PASS** | `M8`/`M9b` actual `p_bar_5m` close (`t+24+1h05m`): `Train = 2022-05-01 01:05Z <= 2022-05-02 23:00Z`, `Val = 2022-10-10 01:05Z <= 2022-10-10 23:00Z`. `M9a` `H={24,72,168,336}h`: `Train` `end+1h` max `2022-05-02 01:00Z` (`485, 484, 480, 473` days), `Val` `end+1h` max `2022-10-10 01:00Z` (`160, 158, 154, 147` days) — `22h` safety margin (`21h55m` including `+5m`). |
| `trials.parquet` & `DSR` recomputation | **PASS** | `(5535, 15)`, `0` duplicate `trial_id`s, `486` Phase 8 rows (`18` variants × `3` tracks = `54` `selection` configs), `K_nominal = 498` (`444+54`), `K_audit_base = 505`, `K_audit_grid = 508`. `var_sr_hourly = 1.244829789125e-04` (`diff = 0.000e+00`). Exact `DSR(498/508)` match (`M8_1x: 0.021523/0.021173`, `M9b_1x: 0.033029/0.032528`, `M9b_5x: 0.056176/0.055406`). |
| Step 2 pytest regression suite | **PASS** | `35 passed` in `73s` (`tests/test_phase8_bugfixes.py`, `test_phase8_cross_asset.py`, `test_nautilus_bridge.py`, `test_paper_engine.py`, `test_backtest_parity.py`, `test_splits_and_seal.py`). |
| Real GPU execution ([device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py)) | **PASS** | Honestly runs on `AMD Radeon RX 7800 XT` (`torch 2.9.1+rocm7.2.1`, `hip 7.2.53211-158bd99533`, `cuda:0`, `15.98 GB` VRAM). CPU `5031.3 ms/step` vs GPU `46.0 ms/step` (`109.29×`, peak VRAM `830.5 MB`). |

---

## 2. Adversarial Findings (`RT-P8-01..09`)

### `RT-P8-01` (`NON-BLOCKING` code / **Scientific Honesty**) — `M9b_xasset` Is `99.88%` `M8_lin8_cal` and Statistically Indistinguishable from `M8`, `S1`, and `N4` at `1×`/`2×`
- **Signal decomposition (`measured`, `n = 12,773` common valid Selection `top30_pit` `00:00Z` coin-days):**
  - Pairwise Pearson `r`: `corr(M9b, M8) = +0.9988`, `corr(M9b, S1) = +0.9707`, `corr(M9b, N4) = +0.9490`, `corr(M9b, E6) = +0.9130`, `corr(M9b, ETH) = +0.8725`, `corr(M9b, BTC) = +0.8641`, `corr(M9b, M9a) = +0.6003`.
  - Residual `M9b - M8`: `mean = -0.02997`, `std = 0.02127`, `max|res| = 0.05627`, `mean|res| = 0.03417`, **`rel_L2 = 0.08273` (`8.27%`)**. All `3` seeds learn nearly the same tiny negative shift (`pairwise seed corr = +0.8625 to +0.9336`), explaining the modest turnover reduction (`1×: 27.2 → 25.7 RT/yr`, `5×: 122.4 → 114.5 RT/yr`) and tight seed `SR` dispersion (`std = 0.0202`).
- **Paired `168h` circular block-bootstrap (`measured`, `$10k top30_pit taker_1x`, `B = 10,000`, `SEED_P8_BOOT = 20260811`):**
  - `M9b_1x - M8_1x`: `ΔLogG CI [-0.0116, +0.0648]`, `p_one_sided(LogG) = 0.1060`, `p_one_sided(NSR) = 0.1048` (**NOT significant**).
  - `M9b_1x - S1_1x`: `ΔLogG CI [-0.0836, +0.0746]`, `p = 0.5312` (`M9b` **loses**: `+$2,608.07 / NSR +1.5112` vs `+$2,659.55 / +1.5200`).
  - `M9b_1x - N4_1x`: `ΔLogG CI [-0.0848, +0.0762]`, `p = 0.5596` (`M9b` **loses**: `+$2,608.07` vs `+$2,691.27 / +1.5458`).
  - `M9b_2x - M8_2x`: `p = 0.1354`; `M9b_2x - S1_2x`: `p = 0.4633`.
  - `M9b_5x - M8_5x`: `p = 0.0397` (`ΔLogG CI [-0.0168, +0.3655]`), **but** `M9b_5x - S1_5x` `p = 0.4184` and `M9b_5x - N4_5x` `p = 0.3857`.
- **Conclusion:** The `251k`-param cross-asset Transformer does **not** demonstrate independent cross-asset alpha beyond the `8`-param `M8_lin8_cal` or naive `0.65·E6 + 0.35·BTC` (`S1`).

### `RT-P8-02` (`NON-BLOCKING` code / **Scientific Honesty**) — Severe Overparameterization (`517.7` params/day), Early-Stop Collapse & Low `DSR(498/508)`
- **Parameter-to-sample ratio (`measured`):** `M9a` (`251,268` params) / `M9b` (`251,073` params) trained on `485` days (`14,471` valid `top30_pit` coin-days) = **`517.7` params/day** and **`17.35` params/coin-day**.
- **`M9a` overfits immediately (`measured`):** `best_epoch = 2/8, 1/7, 2/8`, `val_loss` diverges `0.3619..0.3646 → 0.3998..0.4502`. Selection `10k 1×` seed `NSR`: `-0.9115, -0.4574, +0.7823` (`std = 0.8767`); ensemble `-$1,202.70 / NSR -0.7624` (`5× -$5,882.12 / DD 62.47%`).
- **`M9b` small val gain (`measured`):** `best_epoch = 6/11, 5/10, 6/11`, `val_loss` moves only `-0.000697 → -0.000831..-0.000802` (`Δ ≈ -0.00011..-0.00013`) under `beta_res = 0.05`.
- **Multiple testing (`measured`):** Max `DSR(K_nominal=498 / K_audit_grid=508)` is **`5.62% / 5.54%`** (`M9b_5x`); at `1×`: `M9b = 3.30% / 3.25%`, `M8 = 2.15% / 2.12%`, `M9a = 0.00% / 0.00%` — all far below `95%`. `0/3` pass `P8-1X` or `P8-2X`.

### `RT-P8-03` (`NON-BLOCKING` code / **Scientific Honesty**) — `$100 alt5_pit_nosurv` `M9b_xasset_lev2x_s24` (`P8-BAR-A PASS`) Is `89.2%` `SOLUSDT` and Fails `$5/mo` & `taker_2x + $2/mo`
- **Fragility breakdown (`measured`, `14.17 mo` Selection):**
  - Raw `taker_1x`: `+$31.67` (`LogG +0.2330`, `NSR +1.2583`, `DD 11.71%`, `803` trades, `690` rejected orders = `46.2%`, `avg_gross = 0.317×`, `max_gross = 0.975×`).
  - Fixed VPS cost tiers (`assumed`): `$0/mo: +$31.67`, **`$2/mo: +$3.33`**, **`$5/mo: -$39.17`**, **`$10/mo: -$110.02`**, **`$20/mo: -$251.70`**.
  - `taker_2x` stress: `+$21.21` raw → **`-$7.12`** after `$2/mo`.
  - **`SOLUSDT` concentration:** `ex-SOLUSDT = +$3.43` (`LogG +0.0285`, `NSR +0.2447`) → **`SOLUSDT` = `+$28.24` (`89.2%` of total PnL)**; `ex-SOLUSDT` after `$2/mo` = **`-$24.91`**.
  - Temporal: `2023-10` alone = **`+14.20%`**; `2023-03` = **`-0.62%`** (`ex-2023-03 = +$32.50`).

### `RT-P8-04` (`NON-BLOCKING` code / **Risk Conclusion**) — Instantaneous `-30%` 1h Flash Crash Liquidates ALL `5×` Variants to `$0.00`
- **Exact analytical shock at peak observed gross (`measured`, `mmr_alt = 1.0%`, `-25%` breaker bypassed):**
  - `M8_lin8_cal_lev5x_s60`: `peak_gross = 5.2744×` → shock `-158.23%`, raw equity **`-58.23%`** vs MM `3.69%` → **LIQUIDATED (`$0.00`)**; `P30_base = 80.88%`, `P30_rho1 = 98.38%`.
  - `M9a_xasset_lev5x_s60`: `peak_gross = 4.7429×` → shock `-142.29%`, raw equity **`-42.29%`** vs MM `3.32%` → **LIQUIDATED (`$0.00`)**; `P30_base = 99.50%`, `P30_rho1 = 99.74%`.
  - `M9b_xasset_lev5x_s60`: `peak_gross = 4.9444×` → shock `-148.33%`, raw equity **`-48.33%`** vs MM `3.46%` → **LIQUIDATED (`$0.00`)**; `P30_base = 72.10%`, `P30_rho1 = 96.52%`.

### `RT-P8-05` (`NON-BLOCKING` code / **Verification Scope**) — NautilusTrader `1.231.0` Cross-Check Is Replay-Circular & Partial, and the `+$161.49` `bar_close` Gap Is Apples-to-Oranges
- **Code audit of [nautilus_bridge.py](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/nautilus_bridge.py):**
  - **(a) Precomputed schedule (`L194-415`):** `_build_rebalance_schedule()` duplicates the custom `BacktestEngine` loop to generate static `(ts_ns, g) -> target_qty` orders; `_NautilusReplayStrategy.on_bar()` replays them blindly.
  - **(b) Flat OHLC & vol cap (`L489-494`):** Feeds `Bar(bt, px, px, px, px, min(vol, 1e9))`, eliminating intra-bar high/low paths and volume realism.
  - **(c) External ledgers & margin bypass (`L167-177, 456-468, 538-539`):** Spread+vol-slip (`extra_costs_by_ts`) is copied verbatim from `_build_rebalance_schedule`; funding rates/ref prices are injected externally (multiplied by Nautilus's `net_position`). Venue uses `default_leverage = ceil(g_max * 2.0)` and `allow_cash_borrowing=True`, preventing liquidation checks.
  - **(d) `p_fill` vs `bar_close` `+$161.49` (`8.191%`) gap:** `bar_close` fills Nautilus at `panel.close[t, g]` while comparing against `CustomBacktestEngine` filled at `panel.p_fill[t, g]` (`p_bar_5m`). Selection `top30_pit` `00:00Z` `p_fill` vs `close` differs by `mean = +0.73 bps`, `std = 24.07 bps`, `mean|abs| = 14.62 bps`, `p95|abs| = 46.24 bps` (`measured`). All `5/5` same-fill (`p_fill`) rows pass within `<= $0.57` (`<= 0.014%`) and `fee_diff <= $0.0003`.
  - *Note:* `0` symbols hit the `base_cur=USDT` fallback (`nautilus_bridge.py:84`).
- **Verification Scope Matrix:**
  - **Genuinely verified by NautilusTrader:** order matching & `OmsType.NETTING` netting, realized/unrealized PnL arithmetic (`Δ <= $0.57`), exact `0.0005` VIP 0 taker fees (`Δ <= $0.0003`), Binance `size_increment`/`min_notional` acceptance (`4,809–9,571` fills).
  - **NOT independently verified:** signal generation, covariance/`VolNorm` sizing, `Decimal` rounding logic, spread/vol-slippage modeling, perpetual funding settlement, intra-bar liquidation/MMR ruin, `-25%` daily-loss breaker.

### `RT-P8-06` (`NON-BLOCKING`) — Residual Edge Cases in Step 2 `src/trade/` Fixes
- **(a) [rounding.py:191-215](file:///c:/Users/lgtm/Documents/trade/src/trade/portfolio/rounding.py#L191-L215) (`RT-SRC-13` partial):** When two coins tie at `max_not`, `n_drop` falls back to `Decimal("1")` per loop. Reproducer: `[500, 500] -> $100` (`step=0.001, px=1.0`) still takes **`2.782s`** (`measured`). `min_valid_order_usdt(0.0, spec)` raises `decimal.DivisionByZero` instead of `ValueError`.
- **(b) [backtest.py:173-186](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/backtest.py#L173-L186) (`RT-SRC-12` partial):** Step 1 intra-bar liquidation drops non-contiguous held coins from `q_tmp`, understating `mm_adv`. Reproducer (`eq=1.90`, A drops `100→99.5`, B non-contiguous at `100`): full `MM=2.00 (liq=True)` vs dropped-B `MM=0.99 (liq=False)`.
- **(c) [paper.py:258-269, 360-367](file:///c:/Users/lgtm/Documents/trade/src/trade/engine/paper.py#L258-L269) (`RT-SRC-09` partial):** Funding uses *current* `cur_marks[sym]` instead of historical mark at `fundingTime`; `LIQUIDATE` charges stressed taker+spread+slip (`20.50 bps` at `σ=0.01` on `SOLUSDT`) **plus** `liq_clearance_fee` (`50.00 bps`) = **`70.50 bps`** vs `backtest.py` `50.00 bps`, and omits `ruin`/`bankruptcy_shortfall_usdt`.
- **(d) [breaker.py:66-70](file:///c:/Users/lgtm/Documents/trade/src/trade/risk/breaker.py#L66-L70) (`RT-P7-01` edge case):** Rollover crash (`23:00Z → 00:00Z -40%`) **is fixed** (`halted=True`), but a `23:00Z` `-40%` trip with `manual_reset_required=False` still unlocks `1h` later at `00:00Z` (`h23=True, h_next00=False`). Prior benign items `RT-SRC-10` ([costs.py](file:///c:/Users/lgtm/Documents/trade/src/trade/risk/costs.py) vs [panel.py](file:///c:/Users/lgtm/Documents/trade/src/trade/data/panel.py) half-spread mismatch) and `RT-SRC-15` (`transformer.py` cache-key collision on same-shape/same-boundary GC reuse) remain documented.

### `RT-P8-07` (`NON-BLOCKING`) — `M8_lin8_cal` Hit Lower Shrinkage Grid Edge & Slight Val-Mask Difference
- Selected `shrinkage = 0.0005` is the **lower boundary** of `{0.0005, 0.002, 0.005, 0.02}` (`Val L_log: -0.000690` vs `-0.000356/-0.000349/-0.000348`), moving weights to `0.682·s_E6 + 0.308·s_BTC_E6 + 0.240·s_ETH_E6 - 0.178·s_ofi_z + 0.185·s_vol_regime + ...`. Slight `M8 val_loss (-0.0006905)` vs `M9b val_loss_epoch0 (-0.0006972)` (`Δ = 6.7e-6`) arises because `M9b` drops slots with `> 3` missing features while `_eval_m8_val_loss` does not.

### `RT-P8-08` (`NON-BLOCKING`) — GPU Determinism Flags Disabled & Nautilus Report Overall-Gate Label
- Neither [device.py](file:///c:/Users/lgtm/Documents/trade/src/trade/device.py) nor [run_phase8_gpu_models.py](file:///c:/Users/lgtm/Documents/trade/research/phase8/run_phase8_gpu_models.py) enables `torch.use_deterministic_algorithms(True)` or `torch.backends.cudnn.deterministic = True` (`both False`, `measured`).
- [nautilus_comparison_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase8/nautilus_comparison_report.md) prints `Overall 5% Parity Gate: FAIL` solely because the apples-to-oranges `bar_close` row (`+8.19%`) is pooled with the `5/5` passing `p_fill` rows (`<= 0.014%`).

### `RT-P8-09` (`NON-BLOCKING`) — `M9a` Multi-Horizon Purge Guard Omits `+5m` `p_bar_5m` Offset
- `compute_multihorizon_targets_4h` ([cross_asset_mtf.py:173](file:///c:/Users/lgtm/Documents/trade/src/trade/signals/cross_asset_mtf.py#L173)) checks `ts_ms[te] + 3_600_000 > purge_end_ms`, omitting the `+5m` close of `p_bar_5m`. Actual margin is `21h55m` on both `Train` and `Val` (`0` leak).

---

## 3. Verdict & Recommendations
- **Code / Integrity:** **`CLEAR`** (`0` blocking code/integrity defects).
- **Research / Capital Allocation:** Retain Phase 8 as an honest **null/marginal result** (`LOW_DSR_UNVALIDATED`, `max DSR(498/508) = 5.62%/5.54%`). Do **NOT** promote `M9b` over `N4`/`S1`/`P1`, do **NOT** trade `5×` leverage (`-30%` gap ruin), and do **NOT** unlock the sealed Final slice (`>= 2023-12-18 00:00Z`) on Phase 8 results.
