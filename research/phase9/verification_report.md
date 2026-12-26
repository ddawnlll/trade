# Phase 9 Independent Verification Report (`verify_phase9.py`)

- **Verifier:** Statistician (*author ≠ verifier*)
- **Verification Date (UTC):** `2026-12-26` (`measured` session date)
- **Verification Script:** [verify_phase9.py](file:///c:/Users/lgtm/Documents/trade/research/phase9/verify_phase9.py) (`exit 0`, `26.9s` `measured`)
- **Locked Pre-Registration:** [phase9_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.md) / [phase9_preregistration.sha256](file:///c:/Users/lgtm/Documents/trade/research/phase9/phase9_preregistration.sha256)
- **Result Summary:** **`38 PASS / 0 FAIL / 2 WARN`** (`40` checks, `measured`)
- **Hard Rules Verified:** Zero modifications to `src/`, `research/trials.parquet`, `phase9_preregistration.*`, or `phase9_results.json`; zero sealed reads; zero OI fields; zero live orders/keys; zero plot files.

---

## 1. Executive Summary & Scientific Verdict

All Phase 9 code, checkpoints, GPU architecture invariants, Selection backtest replays, multiple-testing ledger rows (`trials.parquet`), `DSR`/`PSR` computations, `nautilus_trader` `1.231.0` parity checks, and immutable gate verdicts **reproduce exactly** (`0` `FAIL`s, `max |ΔPnL| = $0.000000`, `max |ΔDSR| = 0.000e+00`, `max |Δtrials| = 0.000e+00` `measured`).

**Scientific conclusion:** Phase 9 **does NOT validate any statistically significant trading edge or RL gain** on the `14.17 mo` (`10,343` nominal hourly bars; **`61.6`** independent `168h` blocks, `measured`; `N_eff = 1.41` at `ρ = 0.7` `assumed`) Selection slice:
- **`P9-1X`: `0/3 PASS`** (`M10a`/`M10b`/`M10c` `1×` fail paired `168h` block-bootstrap `p < 0.05` vs `P1`/`N4`/`M9b` AND fail `DSR(570/580) >= 95%`, peaking at `2.72%`/`2.68%` `measured`).
- **`P9-RL-GAIN`: `0/8 PASS`** (`M10b` PPO and `M10c` GRPO never beat matched-leverage `M10a` SFT at `p_one_sided < 0.05`; best `p_one_sided = 0.3087` published / `0.3054` independent `measured`).
- **`P9-10PCT-10K`: `3/12` arithmetic `PASS` (`8×` research-only tier ONLY)** — **high-severity risk warning (`WARN 10c`)**: `M10a/b/c_lev8x_s96` achieve `+11.81%..+12.08%/mo`, `taker_2x > 0`, `ex-SOL > 0`, `ex-23-03 > 0`, and `ruin=False` historically, **but** carry `MaxDD = 39.93%–40.49%`, `P(DD>=30%, 12m) = 99.1%–99.3%` base / **`100.0%`** at `ρ = 1.0`, **`-30%` 1h flash-crash RUIN (`liquidated_ruin=True`)**, and `DSR(570/580) = 4.74%–5.02% / 4.68%–4.96%` (`LOW_DSR_UNVALIDATED`, `measured`).
- **`P9-10PCT-100`: `0/12 PASS`** on the owner's `$100 alt5_pit_nosurv` track (max `+7.59%/mo` at `8×`, `M10c_1m_grpo_lev8x_s96`, `measured`).

---

## 2. Check-by-Check Audit Table (`measured`)

| Category | Check IDs | Status | Key Measured Result |
| --- | --- | :---: | --- |
| **Prereg SHA-256 Lock** | `1a` | `PASS` | `phase9_preregistration.md`, `.sha256`, expected constant, and `phase9_results.json` all exact-match **`3ED6CEA4AD22304DB2AD69AF3CDE4E8A3530AAD8E97BC94C94C2127E58272FC3`** (`measured`). |
| **Hard Seal, Zero-OI, Zero-Plots** | `2a–2c` | `PASS` | `hourly_panel.parquet` & `MarketPanel` `max(open_time_ms) = 1702854000000`, `signals_phase9.npz` `max(day_ts_ms) = 1702771200000` (all `< 1702857600000`, `SEALED_CUTOFF_MS`); `0` OI columns/fields; `0` plot files (`measured`). |
| **Checkpoints (`9/9` `.pt`)** | `3_m10a/b/c` | `PASS` | All `9` checkpoints (`m10a/b/c_seed{20260901,20260902,20260903}.pt`) load strictly into `LargeCrossAssetTradingTransformer(head_type="rl_actor_critic")` with exact **`1,010,820`** params each, all tensors finite (`measured`). `m10a` has `rm=0.0000`, `st=0.0000` (untrained RL state/multiplier heads); `m10b`/`m10c` have tiny head magnitudes (`rm` max `0.0001–0.0009`, `st` max `0.0001–0.0013` `measured`). |
| **GPU Arch Invariants (`cuda:0`)** | `4a–4h` | `PASS` | Active device `cuda:0` **`AMD Radeon RX 7800 XT`** (`torch 2.9.1+rocm7.2.1`, `hip 7.2.53211-158bd99533`). Cross-day causality **`0.000e+00`**; intra-seq causal mask (`t_cut=31`) **`0.000e+00`**; coin permutation equivariance **`2.086e-07`** (`< 1e-5`); `active_mask` padding invariance **`0.000e+00`**; all-masked row finite zero (`0.000e+00`); step-0 zero-init RL head identity (`max|mu|=0.0`, `max|rm-1|=0.0`, `state_d=0.0`). Loaded `m10b`/`m10c` `seed20260901` ckpts: cross-day **`0.0`**, perm **`1.49e-08`**, `rm ∈ [0.9993, 1.0001]` (`measured`). |
| **Purge & NPZ Integrity** | `5a–5b` | `PASS` | `Train = 485d` (`max label_end_ms = 1651363500000 <= 1651532400000`), `Val = 160d` (`max label_end_ms = 1665360300000 <= 1665442800000`). `signals_phase9.npz` `(1112, 136)` in `[-0.897, +0.917]`, unweighted 3-seed mean diff **`0.0e+00`** (`sig` and `rm`), `rm ∈ [0.9990, 1.0011]` (`measured`). |
| **RL Policy Movement Diag** | `5c` | **`WARN`** | Causal risk multiplier barely moves from `1.0`: `max|rm - 1.0|_sel = 0.00110` (`M10b: [0.9991, 1.0011]`, `M10c: [0.9990, 1.0000]`). Signals remain tightly correlated with frozen Phase 8 `M8_lin8_cal`: `r = 0.9967` (`M10a`), `0.9964` (`M10b`), `0.9968` (`M10c`) (`measured`). |
| **Conservation & PnL Replays** | `6a–6b_8` | `PASS` | All `72` JSON Selection rows have `max conservation_err_usdt = 1.382e-10` (`< 1e-6`). All **`8/8`** independent `BacktestEngine` replays (`taker_1x`, Selection) match `phase9_results.json` with **`|ΔPnL| = $0.000000`** (`< $0.05`) and `cons <= 1.382e-10` (`measured`). |
| **`trials.parquet` Integrity** | `7a–7d` | `PASS` | Exact shape **`(6183, 15)`**, canonical columns, `0` duplicate `trial_id`, `648` Phase 9 rows **`P9-5536..P9-6183`** (`72` configs × `9` metrics, `0` NaNs). **`K_prior = 498`**, **`K_nominal = 570`**, **`K_audit_base = 577`**, **`K_audit_grid = 580`**. Exact parity vs `phase9_results.json` **`max_pq_err = 0.000e+00`**. Recomputed `var_sr_hourly = 1.307585890726e-04` (`|Δ| = 0.000e+00`; `SR0_ann = 3.3089 / 3.3128 / 3.3144` at `K = 570 / 577 / 580` `measured`). |
| **Indep `scipy.stats` DSR/PSR** | `8` (`4` models) | `PASS` | Independent Bailey & López de Prado (2014) skew/kurt `DSR(570/577/580)` & `PSR(1)` match `phase9_results.json` with **`max|Δ| = 0.000e+00`** (`< 1e-4`) on all 4 audited variants (Table 3 below, `measured`). |
| **NautilusTrader `1.231.0` Checks** | `9` (`2` models) | `PASS` | `M10b_1m_ppo_s12`: custom `$+2,702.75` vs NT `$+2,702.89` (**`0.005%`** `<= 5%`, `7,796` trades, `rec_err=$0.0001`, `rp_err=$0.0000`). `M10b_1m_ppo_lev8x_s96`: custom `$+40,341.75` vs NT `$+40,342.86` (**`0.003%`** `<= 5%`, `4,512` trades, `rec_err=$0.0001`, `rp_err=$0.0000`) (`measured`). |
| **Gates & Block Bootstrap** | `10a–10b` | `PASS` | **`0` gate mismatches** across all `12` variants (`P9-1X: 0/3`, `P9-RL-GAIN: 0/8`, `P9-10PCT-10K: 3/12`, `P9-10PCT-100: 0/12`). Independent `B=10,000`, `L=168h` circular block bootstrap on `M10b_1m_ppo_s12`: `p_vs_M10a = 0.3054` (pub `0.3087`), `p_vs_P1 = 0.2169` (pub `0.2130`), `p_vs_N4 = 0.4857` (pub `0.4882`), `p_vs_M9b = 0.1671` (pub `0.1641`) (`measured`). |
| **`8×` Tail-Risk Disclosure** | `10c` | **`WARN`** | All 3 arithmetic `P9-10PCT-10K` `PASS` results are `8×` leverage-only with `P30_base = 0.991–0.993`, `P30_rho1 = 1.000`, `MaxDD = 39.93%–40.49%`, **`-30%` 1h flash-crash RUIN**, and `DSR(570) = 4.74%–5.02%` (`measured`). |

---

## 3. Independently Verified Key Backtest & `DSR` Metrics (`Selection`, `taker_1x`, `measured`)

| Track | Variant | Replay Net PnL (`\|Δ\|`) | Mo Comp | Ann LogG | Net SR | Max DD | `P30` Base / `ρ=1` | `ex-SOL` | `DSR(570/577/580)` | `PSR(1)` | `skew` / `kurtP` | `-30%` Gap | `$2/mo` Net |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: |
| `$10k top30` | `M10a_1m_sft_s12` | **`$+2,676.78`** (`$0.000000`) | `+1.69%` | `+0.2009` | `+1.5437` | `6.41%` | `0.000/0.004` | `+0.1930` | `2.63%/2.61%/2.60%` | `95.49%` | — | `SURV` | `$+2,648.44` |
| `$10k top30` | `M10b_1m_ppo_s12` | **`$+2,702.75`** (`$0.000000`) | `+1.70%` | `+0.2026` | `+1.5564` | `6.32%` | `0.000/0.002` | `+0.1938` | **`2.72%/2.69%/2.68%`** | `95.62%` | `+1.35 / 38.55` | `SURV` | `$+2,674.41` |
| `$10k top30` | `M10b_1m_ppo_lev5x_s60` | **`$+21,445.64`** (`$0.000000`) | `+8.42%` | `+0.9703` | `+1.7688` | `27.87%` | `0.703/0.969` | `+0.9284` | **`4.56%/4.52%/4.50%`** | `97.38%` | `+1.13 / 33.11` | **`RUIN`** | `$+21,417.30` |
| `$10k top30` | `M10b_1m_ppo_lev8x_s96` | **`$+40,341.75`** (`$0.000000`) | `+12.08%` | `+1.3689` | `+1.8104` | `39.93%` | `0.991/1.000` | `+1.2905` | **`5.02%/4.97%/4.96%`** | `97.64%` | `+1.08 / 32.22` | **`RUIN`** | `$+40,313.42` |
| `$10k top30` | `M10c_1m_grpo_s12` | **`$+2,686.95`** (`$0.000000`) | `+1.69%` | `+0.2016` | `+1.5495` | `6.24%` | `0.000/0.004` | `+0.1889` | `2.67%/2.65%/2.64%` | `95.55%` | — | `SURV` | `$+2,658.62` |
| `$10k top30` | `M10c_1m_grpo_lev8x_s96` | **`$+38,657.61`** (`$0.000000`) | `+11.81%` | `+1.3401` | `+1.7848` | `40.15%` | `0.992/1.000` | `+1.2494` | **`4.74%/4.70%/4.68%`** | `97.48%` | `+1.06 / 31.67` | **`RUIN`** | `$+38,629.27` |
| `$100 alt5_ns` | `M10b_1m_ppo_lev5x_s60` | **`$+124.95`** (`$0.000000`) | `+5.89%` | `+0.6866` | `+1.4173` | `27.60%` | `0.639/0.919` | `+0.2409` | `1.92%/1.90%/1.89%` | `93.97%` | — | `SURV` | `$+96.62` |
| `$100 alt5_ns` | `M10c_1m_grpo_lev8x_s96` | **`$+181.86`** (`$0.000000`) | `+7.59%` | `+0.8776` | `+1.3780` | `48.51%` | `0.990/1.000` | `+0.1949` | `1.73%/1.71%/1.70%` | `93.43%` | — | **`RUIN`** | `$+153.52` |

*(Fees: `5.0 bps/side` VIP 0 taker `sourced` [binance.com/en/fee/feeSchedule](https://www.binance.com/en/fee/feeSchedule); VPS `$2/mo = $28.34` over `14.17 mo` `assumed`; `skew`/`kurtP` reported from independent `scipy.stats` replay on the 4 audited DSR variants.)*

---

## 4. Warnings & Honest Caveats (Non-Blocking for Integrity, Blocking for Live Claims)

1. **`WARN 5c` — Near-Zero RL Adaptation:** Under `β_KL = 0.05` and zero-initialized RL heads (`m10b`/`m10c`), the learned risk multiplier `m_t` stays within **`[0.9990, 1.0011]`** across Selection, and `M10a/b/c` signals correlate **`r = 0.9964–0.9968`** with frozen Phase 8 `M8_lin8_cal`. Phase 9's tiny point-estimate gain over `M9b_xasset_s12` (`+$2,702.75` vs `+$2,608.07` at `1×`) is statistically indistinguishable from noise (`p_vs_M9b = 0.1671` `measured`).
2. **`WARN 10c` — `8×` Research-Only Ruin Risk:** Passing `P9-10PCT-10K` arithmetically at `8×` reflects **pure volatility/leverage scaling**, not improved edge. All three `8×` variants have `P(DD>=30%, 12m) >= 99.1%` base (`100.0%` at `ρ = 1.0`), `min_eq_mm_ratio = 12.46×–12.65×`, and **liquidate to ruin** under a `-30%` 1h flash crash (`measured`).
3. **Multiple-Testing Horizon:** At `K_nominal = 570` (`SR_0_ann = 3.3089` `measured`), `14.17 mo` of Selection data cannot certify `DSR >= 95%` for any Sharpe near `1.5–1.8`. All Phase 9 variants remain **`LOW_DSR_UNVALIDATED`**.

---

## 5. Exact Rerun Command

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .venv\Scripts\python.exe research/phase9/verify_phase9.py
```
