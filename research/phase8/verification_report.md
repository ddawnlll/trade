# Phase 8 Independent Verification Report (Council Statistician)

- **Verifier:** Statistician (*author ≠ verifier*)
- **Date (UTC):** `2026-12-26` (`measured`)
- **Verification Script:** [verify_phase8.py](file:///c:/Users/lgtm/Documents/trade/research/phase8/verify_phase8.py) (`exit 0`, `48.4s`)
- **Result:** **`33 PASS / 0 FAIL / 2 WARN`** (`35` automated checks, `measured`)
- **Final Slice Status:** **STRICTLY SEALED** (`max(open_time_ms) = 1702854000000 < 1702857600000`, `0` reads of Purge Gap 2 / Final)
- **Mutations Check:** Zero modifications to `research/trials.parquet`, `phase8_preregistration.*`, `phase8_results.json`, or any `src/` file.

---

## 1. Check Summary (`33 PASS / 0 FAIL / 2 WARN`)

| Group | Checks | Status | Key Measured Results |
| --- | ---: | :---: | --- |
| **1. Prereg SHA-256 Lock** | `1a` | **PASS** | `phase8_preregistration.md`, `.sha256`, and `phase8_results.json` all exact-match `7576E1CDCB4373DEE2A6CD8D32C68CC139964B9FE0A0FC1A022569C73CFEE14B` (`measured`). |
| **2. Hard Seal & Zero-OI** | `2a–2b` | **PASS** | `hourly_panel.parquet` max `1702854000000`, `MarketPanel` max `1702854000000`, `signals_phase8.npz` max `1702771200000` (`< 1702857600000`); `0` OI fields in parquet/panel/NPZ (`measured`). |
| **3. Checkpoints & Params** | `3a–3c` | **PASS** | `m9a_seed2026080{1,2,3}.pt`: **`251,268`** params each, all finite; `m9b_seed2026080{1,2,3}.pt`: **`251,073`** params each, all finite (`head max |w| = 0.0054..0.0070`); `m8_lin8_cal.json`: **`8`** finite weights, `selected_shrinkage = 0.0005` matches argmin of 4 Val candidates (`val_loss = -0.000690`, `measured`). |
| **4. GPU Arch Invariants** | `4a–4e` | **PASS** | Re-verified on `cuda:0` (`AMD Radeon RX 7800 XT`, `torch 2.9.1+rocm7.2.1`): cross-day causality **`0.000e+00`**, intra-seq causal mask **`0.000e+00`**, coin permutation equivariance **`2.235e-07`** (`< 1e-5`), `active_mask` padding invariance **`0.000e+00`**, all-masked finite zero **`True`**, `M9b` zero-init residual identity **`0.000e+00`**; loaded trained `m9b_seed20260801.pt` causality **`0.000e+00`**, perm **`7.451e-09`** (`measured`). |
| **5. Purge, Scaler & NPZ** | `5a–5d` | **PASS** | `Train = 485d (..2022-04-30)`, `24h` `lbl_max = 1651363500000 <= 1651532400000`; `Val = 160d (2022-05-03..2022-10-09)`, `lbl_max = 1665360300000 <= 1665442800000`; contiguous `True`. Multi-horizon valid days `H={1,3,7,14}d`: Train **`[485, 484, 480, 473]`**, Val **`[160, 158, 154, 147]`** (`purge_ok=True`). `scaler_daily12_p8.json` `fit_end_ms = 1651276800000 <= 1651276800000`, `max|ΔMean| = 0.000e+00`, `max|ΔStd| = 0.000e+00`. `signals_phase8.npz` `(1112, 136)` in `[-1, 1]`, 3-seed mean err **`0.000e+00`**, raw `M8` weights signal err **`1.190e-07`** (`measured`). |
| **6. Independent Replay** | `6a–6e` | **PASS** | `54/54` JSON Selection rows `max_cons_err = 9.391e-11 USDT`. All `7` independent `BacktestEngine` replays from `signals_phase8.npz` hit **`|Δ PnL| = $0.000000`** (`< $0.05`) and `cons <= 7.46e-11 USDT` (`< 1e-6`). Raw `m8_lin8_cal.json` weights replay `|Δ| = $0.000004`. `M9b_xasset_lev2x_s24` `$100 alt5_pit_nosurv` `ex-SOL = +0.028532` (exact) & net after `$2/mo` (`$28.3370`) **`+$3.3320`** (exact). `M9b` 3-seed `1×` `$10k` SR `[1.5201, 1.4820, 1.5125]`, `max_err = 0.00e+00` (`measured`). |
| **7. `trials.parquet` & `K`** | `7a–7b` | **PASS** | Exact **`5,535`** rows, `15` cols, `0` duplicate `trial_id`, **`486`** `phase8_xasset_gpu` rows (`P8-5050..P8-5535`), `0` NaNs, `max|pq - json| = 0.00e+00`. **`K_ent = 444`**, **`K_nom = 498`**, **`K_audit_base = 505`**, **`K_audit_grid = 508`**. `var_sr_hourly = 1.2448297891e-04` (`|Δ| = 0.00e+00`; `SR0_ann = 3.1864 / 3.1907 / 3.1926`, `measured`). |
| **8. Independent `DSR`** | `8a` | **PASS** | Zero-author-import `scipy.stats` BLP(2014) skew/kurt recomputation matches published `DSR(498/505/508)` and `PSR(1)` to **`max|Δ| = 0.00e+00`** (`< 1e-4`) on `M9b` `1×`, `2×`, and `5×` (`measured`). |
| **9. NautilusTrader Parity** | `9a–9b` | **PASS / WARN** | `5/5` `p_fill` cases in `nautilus_comparison.json` + `top_1x_nautilus_check` (`M9b_xasset_s12`, `0.006%`, `Δ=+$0.16`) all **`<= 0.014%`** (`<< 5%`); reconciliation arithmetic `max_err = $0.0001`. **`WARN 9b`**: `p1_e6` `bar_close` control row is **`+8.19%` (`+$161.49`, `parity_ok_5pct=false`)** — expected non-parity because `bar_close` intentionally differs from `p_fill` (`measured`). |
| **10. Gate Outcomes** | `10a–10b` | **PASS / WARN** | **`0` gate mismatches** across all `9` variants × `{P8-1X, P8-2X, P8-5X, P8-BAR-A}`. **`WARN 10b`**: `M9b_xasset_lev2x_s24` `$100 alt5_pit_nosurv` `P8-BAR-A` PASS margin is thin (`+$3.33` after `$2/mo`, `ex-SOL = +0.029`, `DSR(498) = 1.77%`), and `M9b_xasset_lev5x_s60` suffers **`P30 = 72.1% / ρ=1 96.5%`** and **`-30%` 1h gap liquidation/ruin** (`measured`). |

---

## 2. Independent Replay & `DSR(498/505/508)` Table (`taker_1x`, Selection OOS `14.17 mo`)

| Variant | Track | Replayed PnL (`$`) | `|Δ|` (`$`) | Ann LogG | Net SR | Max DD | `ex-SOL` | `DSR(498 / 505 / 508)` | `PSR(1)` | Skew / Pearson Kurt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `M8_lin8_cal_s12` | `$10k top30` | `+$2,267.4559` | `0.000000` | `+0.1731` | `+1.3405` | `6.95%` | `+0.171` | `2.15% / — / 2.12%` | — | — |
| `M9a_xasset_s12` | `$10k top30` | `-$1,202.6964` | `0.000000` | `-0.1085` | `-0.7624` | `16.01%` | `-0.100` | `0.00% / — / 0.00%` | — | — |
| `M9b_xasset_s12` | `$10k top30` | `+$2,608.0698` | `0.000000` | `+0.1963` | `+1.5112` | `6.50%` | `+0.188` | **`3.30% / 3.27% / 3.25%`** | `95.14%` | `+1.350 / 38.56` |
| `M9b_xasset_lev2x_s24` | `$10k top30` | `+$5,804.7636` | `0.000000` | `+0.3877` | `+1.5566` | `12.92%` | `+0.371` | **`3.68% / 3.64% / 3.63%`** | `95.62%` | `+1.355 / 38.17` |
| `M9b_xasset_lev5x_s60` | `$10k top30` | `+$20,788.1952` | `0.000000` | `+0.9524` | `+1.7386` | `27.91%` | `+0.921` | **`5.62% / 5.56% / 5.54%`** | `97.17%` | `+1.139 / 33.78` |
| `M9b_xasset_s12` | `$100 alt5_ns` | `+$14.3020` | `0.000000` | — | `+1.7374` | `4.15%` | `+0.030` | — | — | — |
| `M9b_xasset_lev2x_s24` | `$100 alt5_ns` | `+$31.6690` | `0.000000` | `+0.2330` | `+1.2583` | `11.71%` | `+0.029` | `1.77% / — / 1.74%` | — | — |

All numbers `measured`; `Selection` covers `10,343` valid `h=24` hourly bars (`61.6` independent `168h` blocks, `N_eff = 1.41` across `30` coins at assumed `ρ = 0.7`).

---

## 3. Criterion-by-Criterion Gate Diagnosis

### `P8-1X` (`M9b_xasset_s12`, `$10k top30_pit`, `1×`) → **`FAIL`**
- Beats `P1_e6_base` (`+$1,971.55`): **PASS** (`+$2,608.07`, `Δ = +$636.52`).
- Beats `N4_btcspill_s12` (`+$2,691.26`): **FAIL** (`+$2,608.07`, `Δ = -$83.19`).
- Paired `168h` block boot (`B = 10,000`): **FAIL** (`p_vs_P1 = 0.2501`, `95% CI ΔLogG [-0.0733, +0.1723]`; `p_vs_N4 = 0.5550`, `95% CI ΔLogG [-0.0876, +0.0737]`).
- `P30_base < 5%`: **PASS** (`0.00%`; `ρ=1`: `0.43%`).
- `DSR(498) >= 95%` & `DSR(508) >= 95%`: **FAIL** (`3.30% / 3.25%` vs `95%`, `SR0_ann = 3.1864 / 3.1926`).
- `ex-SOL > 0`, `ex-23-03 > 0`, `taker_2x > 0`, `ruin == False`: **PASS** (`+0.1881`, `+0.2016`, `+$1,667.68 / LogG +0.1306`, `False`).

### `P8-2X` (`M9b_xasset_lev2x_s24`, `$10k top30_pit`, `2×`) → **`FAIL`**
- Beats `L1` (`+$4,326.03`) & `S1_2x` (`+$5,681.90`, `POST_HOC`): **PASS** (`+$5,804.76`).
- `P30_base < 5%`: **PASS** (`2.21%`; *note `ρ = 1.0` tail shock `P30_rho1 = 24.58%`*).
- `DSR(498) >= 95%` & `DSR(508) >= 95%`: **FAIL** (`3.68% / 3.63% << 95%`). *(Informational paired bootstrap: `p_vs_L1 = 0.2545`, `CI [-0.1478, +0.3356]`; `p_vs_S1_2x = 0.4619`, `CI [-0.1526, +0.1616]`.)*
- `ex-SOL > 0`, `ex-23-03 > 0`, `taker_2x > 0`, `ruin == False`: **PASS** (`+0.3712`, `+0.3989`, `+$3,669.02 / LogG +0.2647`, `False`).

### `P8-5X` (`M9b_xasset_lev5x_s60`, `$10k top30_pit`, `5×`, **research-only**) → **`PASS_BEATS_BENCHMARKS_RESEARCH_ONLY`**
- Beats `N4_5x` (`+$18,800.10`) & `S1_5x` (`+$19,409.00`, `POST_HOC`): **PASS** (`+$20,788.20`).
- **Mandatory risk disclosure:** `P30_base = 72.10%`, `P30_rho1 = 96.52%`, `-30%` 1h flash-crash **LIQUIDATION/RUIN** (`peak_gross = 4.9444×`, `eq_after = 0.00`), `min_eq_mm_ratio = 20.66×`, `taker_2x = +$12,096.81` (`LogG = +0.6715`), `DSR(498/508) = 5.62% / 5.54%`, `p_vs_N4_5x = 0.3967`, `p_vs_S1_5x = 0.4216`. Does **not** replace `<= 1×` primary mandate.

### `P8-BAR-A` (`$100 alt5_pit_nosurv`, owner acct) → **`1/9 PASS` (`M9b_xasset_lev2x_s24` ONLY)**
- **True pre-registered PASS:** Net PnL `+$31.67` − `$2/mo` (`14.1685 mo × $2 = $28.34`) = **`+$3.33 > 0`**; `ex-SOL = +0.0285 > 0`; `P30_base = 0.41% < 5%` (`P30_rho1 = 4.40%`); `ruin = False` (`liquidations = 0`); `taker_2x = +$21.21`.
- **Statistical caveat:** Passing margin is razor-thin (`$0.24/mo` after `$2/mo`; **`-$39.17` at `$5/mo`**; `ex-SOL` only `+0.0285/yr`), and `DSR(498/508) = 1.77% / 1.74% << 95%` (`LOW_DSR_UNVALIDATED`).

---

## 4. NautilusTrader `1.231.0` Parity Verification

| Case | Fill Mode | Custom Net (`$`) | NT Reconciled (`$`) | `Δ` (`$`) | `Δ %` | Gate (`<= 5%`) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `p1_e6` `$10k top30` | `p_fill` | `+$1,971.55` | `+$1,971.72` | `+$0.17` | `0.008%` | **PASS** |
| `p1_e6` `$100 alt5_ns` | `p_fill` | `+$9.41` | `+$9.41` | `+$0.00` | `0.014%` | **PASS** |
| `n4_btcspill` `$10k top30` | `p_fill` | `+$2,691.27` | `+$2,691.30` | `+$0.02` | `0.001%` | **PASS** |
| `n4_btcspill_5x` `$10k top30` | `p_fill` | `+$18,800.28` | `+$18,799.71` | `-$0.57` | `0.003%` | **PASS** |
| `s1_e6_btc` `$10k top30` | `p_fill` | `+$2,659.55` | `+$2,659.62` | `+$0.07` | `0.003%` | **PASS** |
| **`M9b_xasset_s12` `$10k top30`** | `p_fill` | **`+$2,608.07`** | **`+$2,608.23`** | **`+$0.16`** | **`0.006%`** | **PASS** |
| `p1_e6` `$10k top30` *(control)* | `bar_close` | `+$1,971.55` | `+$2,133.04` | `+$161.49` | `8.191%` | *Expected non-parity* |

Reconciliation arithmetic (`price_pnl - fees - spr_slip + funding`) exact within `$0.0001` across all `7` records (`measured`).

---

## 5. Verdict

Phase 8 implementation, GPU execution (`109.29×` speedup on `AMD Radeon RX 7800 XT`), purge isolation, multiple-testing ledger (`5,049 → 5,535`, `K = 498 / 505 / 508`), `DSR` accounting, and NautilusTrader `1.231.0` `p_fill` parity are **independently verified (`33 PASS / 0 FAIL / 2 WARN`)**. Economically, `M9b_xasset` shows modest, low-seed-variance (`std SR = 0.020`) improvement over `M8_lin8_cal` and `P1_e6_base` (while standalone `M9a_xasset` fails), **yet zero Phase 8 models clear `P8-1X` or `P8-2X`** because `DSR <= 5.62% << 95%` on `14.17 mo` Selection (`61.6` independent `168h` blocks) and all paired bootstrap `95%` CIs span zero. All models remain **`LOW_DSR_UNVALIDATED`**. The Final 50% slice remains **strictly sealed**.
