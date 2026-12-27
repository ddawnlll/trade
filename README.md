# `trade` — Binance USDT-M Perpetuals Research & Read-Only Paper-Trading Engine

A clean, modular Python (`>= 3.12`) package turning our multi-phase quantitative research into runnable, tested source code under [`src/trade/`](src/trade).

> **Safety Boundary — Read Only / Research Only**
> - **ZERO live order placement**, **ZERO exchange API keys**, **ZERO HMAC signing**, **ZERO real money**.
> - `LIVE_ORDERS_DISABLED = True` is enforced in code and verified by an AST visitor test ([`tests/test_paper_engine.py`](tests/test_paper_engine.py)) checking zero write HTTP calls, zero env/secret reads, zero order routes, and zero OI.
> - [`BinancePublicClient`](src/trade/data/binance_public.py) allows unauthenticated HTTP `GET` requests to a strict whitelist of public market-data routes only.
> - **Final 50% slice (`>= 2023-12-18 00:00:00Z`) remains strictly sealed** via fail-closed `assert_unsealed()`.
> - **Zero Open Interest (`OI`)** is used anywhere in this package.

---

![Python](https://img.shields.io/badge/Python-%3E%3D3.12-3776AB?logo=python&logoColor=white)
![Live orders](https://img.shields.io/badge/live%20orders-DISABLED-c0392b)
![API keys](https://img.shields.io/badge/API%20keys-NONE-c0392b)
![Final slice](https://img.shields.io/badge/final%20slice-SEALED-34495e)
![Research](https://img.shields.io/badge/status-research%20only-2e8b57)

**Contents:** [Progress by phase](#research-progress-by-phase-phase-012) · [Installation](#installation) · [Package layout](#package-layout) · [CLI usage](#cli-usage) · [Verified parity](#verified-backtest-parity-10000-usdt-top30_pit-selection-2022-10-12--2023-12-16-taker_1x) · [Repository contents](#repository-contents--what-is-not-included) · [Honest caveats](#honest-research-caveats)

---

## Research progress by phase (Phase 0–12)

Every phase below was pre-registered, run on the **unsealed Selection slice only**, independently verified (`research/phase*/verification_report.md`), and red-teamed. **“Complete” means the phase’s research protocol finished — it does not mean a strategy was promoted.** Several phases are valid negative results (gates failed honestly, recorded as such).

```mermaid
flowchart LR
    P0["P0 Census & seal<br/>✔ 26 PASS"] --> P1["P1 Synthetic proofs<br/>✔ PASS"]
    P1 --> P2["P2 Edge discovery<br/>E6 anchor"]
    P2 --> P3["P3 Tabular ML<br/>Gate 3A FAIL/STOP"]
    P3 --> P4["P4 Portfolio P0–P5<br/>LOW_DSR"]
    P4 --> P4b["P4b Leverage & stops<br/>0/7 promotion"]
    P4b --> P6["P6 N1–N4 + T1–T4<br/>0/16 at BAR-A"]
    P6 --> P7["P7 Daily MTF M5/M6<br/>0 pass gates"]
    P7 --> P8["P8 Cross-asset GPU<br/>+ Nautilus ✔"]
    P8 --> P9["P9 Large RL M10<br/>PPO/GRPO"]
    P9 --> P10["P10 Carry C1–C4<br/>DSR 4.7% best"]
    P10 --> P11["P11 House H1–H4<br/>no promotion"]
    P11 --> P12["P12 Hybrid K1–K4<br/>GOAL-9 MISS"]
    P4b -.-> P5["P5 Final-test spec<br/>🔒 STRICTLY SEALED"]
```

![Research progress by phase: Phase 0 to Phase 12 (+4b), with Phase 5 sealed](docs/assets/phase_progress.png)

| Phase | Focus | Independent verification | Honest outcome |
| --- | --- | --- | --- |
| **0** | Data-integrity census, symbol universe, seal attestation | `26 PASS / 0 FAIL / 1 INFO` | Seal PASS, `0` leaks into Purge Gap 2 / Final |
| **1** | Synthetic pipeline proofs (no-signal & planted-signal) | Overall `PASS`; `62/62` pytest reproduction | Pipeline causality & accounting proven on synthetic data |
| **2** | Real-data edge discovery, Rounds 1–3 | Core `35/36 PASS`; `1` strict provenance FAIL (`RT-P2-*` drift, documented) | Low-turnover `E6` TSMOM emerges as the anchor edge |
| **3** | Tabular ML benchmarks `M0–M4` | `32 PASS / 0 FAIL / 0 WARN` | **Gate 3A FAIL (`0/4`) → STOP**; keep `E6`, do not proceed as planned |
| **4** | Portfolio construction `P0–P5`, 5 stress tests | `26 PASS / 0 FAIL / 1 WARN` | All candidates `DSR < 7%` → `LOW_DSR_UNVALIDATED`; Final stays locked |
| **4b** | Leveraged `E6`, asymmetric R:R stops, real MMR liquidation | `30 PASS / 0 FAIL / 1 WARN` | Risk-safe promotion Bar B: `0/7` on both accounts (negative result) |
| **5** | Final-test freeze specification & owner-unlock protocol | Frozen / pre-registered (`SHA-256` locked) | **Final slice (`>= 2023-12-18`) STRICTLY SEALED — never evaluated** |
| **6** | New orthogonal edges `N1–N4` (6A) + causal Transformer `T1–T4` (6B) | `28 PASS / 0 FAIL / 1 WARN` | `0/16` clear `+10%/mo` BAR-A; max `DSR(K=306) = 5.47%` |
| **7** | Daily 00:00Z multi-timeframe `M5_lin8`, `M6a–c`, post-hoc `S1` blend + stress suite | `26 PASS / 0 FAIL / 2 WARN` | Numerically exact, but `0` blind-OOS models pass `P7` promotion gates |
| **8** | Enlarged GPU cross-asset Transformer (`~251k` params), `M8/M9`, NautilusTrader cross-check | `33 PASS / 0 FAIL / 2 WARN` | Independent Nautilus parity established (see chart below) |
| **9** | `~1.01M`-param large cross-asset Transformer, SFT → PPO & GRPO on RX 7800 XT | `38 PASS / 0 FAIL / 2 WARN` | GPU RL at scale (`M10a–c`); honest DSR/risk verdicts in report |
| **10** | Orthogonal cross-sectional funding carry `C1–C4`, Trend+Carry | `24 PASS / 0 FAIL / 4 WARN` | Best candidate `C3`: `DSR = 4.70%` (`1×`) — still `LOW_DSR_UNVALIDATED` |
| **11** | “House” leverage-aware asymmetric stops `H1–H4` | `16 PASS / 0 FAIL / 5 WARN` | Promotion gates `0/12, 0/4, 0/16` — tight intrabar stops destroy the edge |
| **12** | `C3 + H4` hybrid `K1–K4` + causal 30-day walk-forward PPO | `13 PASS / 0 FAIL / 0 WARN` | **`P12-GOAL-9` MISS** for all 16 variants; closest hard-safe `K2` at `+3.91%/mo`, `DSR = 2.41%` |
| **13** | Trade-episode meta-labeling on `K1` (logreg/HistGBM abstention gate) | `10 PASS / 0 FAIL / 1 WARN` | **KILL both** at preregistered Val gate (AUC≈0.51, Spearman≤0 / degenerate gate); no Selection look |
| **14** | Tick order-flow event-study (1m taker flow + bookTicker subtest) + `~9.4M` looped Transformer SFT/PPO on Modal L40S | `6 PASS` (14A) + `13 PASS` (Looped) | All tick hyps **KILL** at cost gate; Looped pretrain Huber `0.343–0.349` (gate pass) but Selection `+1.47%/mo` 1× vs K1 `+1.99%/mo` (−26%); `+10%/mo` safe target **MISS** |
| **15** | K1 v2: leverage-scaled CPPI brake, wide band + sliced rebalance + size slippage, funding-adaptive carry, K1 paper mode, spot-perp basis | `13 PASS / 0 FAIL` | Brake gate passes **only at 2×** (cap); chosen `k1v2_adaptive_carry_2x` Selection `+3.54%/mo`; basis arb **KILL** at taker costs; final slice remains sealed |

![Independent verification checks per phase (PASS / WARN / FAIL)](docs/assets/phase_verification.png)

> Charts are generated by [`docs/make_readme_charts.py`](docs/make_readme_charts.py) from the phase reports/verification tallies and the verified tables below — re-run it to regenerate every PNG/SVG under [`docs/assets/`](docs/assets/). Across all phases: **no** strategy reaches `DSR >= 95%`, the final slice was never opened, and no live orders/API keys were ever used (see [Honest caveats](#honest-research-caveats)).

---

## Installation

From the repository root using the existing `.venv` (Windows PowerShell):

```powershell
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```

---

## Package Layout

```text
src/trade/
├── __init__.py          # Public API exports & LIVE_ORDERS_DISABLED flag
├── __main__.py          # Enables `python -m trade`
├── cli.py               # CLI: backtest, verify-parity, verify-nautilus, check-exchange, paper-step
├── config.py            # Frozen configs & 90 strategy presets (P1, L3, N4, S1, M5, M6a-c, T4, M8, M9a-b, M10a-c, C1-C4, H1-H4, K1-K4)
├── device.py            # Honest ROCm/CUDA/DirectML/CPU resolver & Transformer GPU benchmark
├── model.py             # Unified model facade re-exporting all signal classes
├── data/
│   ├── splits.py        # Canonical UTC split boundaries & fail-closed seal guard
│   ├── panel.py         # Unsealed hourly panel loader (PIT universes, zero OI)
│   └── binance_public.py# Read-only HTTP GET public Binance Futures client
├── risk/
│   ├── costs.py         # Binance VIP 0 fees, tier spread/slippage, fixed infra drag
│   ├── breaker.py       # External 25% UTC daily-loss circuit breaker (rollover-safe)
│   ├── stops.py         # Asymmetric SL, Chandelier trail, CPPI cushion & net-beta cap (Phase 11)
│   └── margin.py        # Tier 1 cross-margin MMR & liquidation check
├── portfolio/
│   ├── covariance.py    # Pairwise-safe 720h shrinkage covariance (lambda=0.10)
│   ├── sizing.py        # VolNorm sizing & Davis-Norman no-trade buffer
│   └── rounding.py      # Exact Decimal ROUND_FLOOR quantization & G_max cap
├── signals/
│   ├── base.py          # SignalOutput & SignalModel protocol
│   ├── factors.py       # 12 causal daily 00:00Z features (demeaned OFI, prem slope)
│   ├── e6_tsmom.py      # E6 {72,168,336,720}h tanh TSMOM
│   ├── n4_btcspill.py   # N4 BTC->altcoin spillover + S1 0.65*E6+0.35*s_BTC blend
│   ├── meta_linear.py   # M5_lin8 8-param zero-intercept VolNorm L_log policy
│   ├── daily_mtf.py     # Daily L=32d Momentum-Transformer (M6a/M6b/M6c, contiguous)
│   ├── cross_asset_mtf.py # Enlarged ~251k-param GPU Cross-Asset Transformer (M9a/M9b, L=64d)
│   ├── large_rl_transformer.py # ~1.01M-param GPU SFT/PPO/GRPO Transformer (M10a-c)
│   ├── carry_ortho.py   # Orthogonal Cross-Sectional Funding Carry & Trend+Carry (C1-C4)
│   ├── house_features.py # 16 causal daily features for Phase 11 House models (zero OI)
│   ├── house_rl_transformer.py # ~1.01M-param GPU leverage-conditioned SFT/PPO House (H1-H4)
│   ├── c3_house_ppo.py  # Phase 12 C3 + H4 hybrid + causal walk-forward PPO intervals (K1-K4)
│   ├── looped_transformer.py # ~9.4M-param recurrent-loop cross-asset Transformer (Phase 14, Modal L40S)
│   └── meta_gate.py     # Phase 13 learned episode-abstention gate wrapper (K1-gated presets)
│   └── transformer.py   # CausalTradingTransformer (GELU) & T4 checkpoint loader
└── engine/
    ├── metrics.py       # PnL, log growth, Sharpe, DD, MC P30, tail_mask, shortfall conservation
    ├── backtest.py      # Deterministic causal hourly simulator (daily 00:00Z rebal + risk_mult)
    ├── rl_env.py        # Batched GPU CryptoPerpTradingEnv (symbol-ID tracked, causal obs_mask)
    ├── house_rl_env.py  # Multi-leverage asymmetric-stop GPU RL env w/ CPPI & net cap (Phase 11)
    ├── nautilus_bridge.py # Independent NautilusTrader 1.231.0 replay cross-check bridge
    └── paper.py         # Read-only shadow/paper engine (idempotent + funding accrual)

tests/                   # Unit, causality, security, parity & offline paper tests
```

*Note:* `T4ResidualSignal._ensure_features()` lazily imports `research.pipeline.transformer_model.build_features_22` and expects the default Phase 6B checkpoint (`research/phase6/checkpoints/t4_residual.pt`) and scaler (`scaler_pretrain.json`) when running `t4_xf_res` / `t4_xf_res_5x` from the repository root.

---

## CLI Usage

```powershell
# 1. Verify exact parity against locked research benchmarks (5/5 PASS)
.venv\Scripts\python.exe -m trade verify-parity

# 1b. Cross-check custom backtest against NautilusTrader 1.231.0 (0.00-0.01% p_fill parity)
.venv\Scripts\python.exe -m trade verify-nautilus --strategy p1_e6 --account 10000

# 2. Run unsealed backtest (defaults: p1_e6, $100 alt5_pit_nosurv, Selection slice)
.venv\Scripts\python.exe -m trade backtest --strategy m9b_xasset --account 10000
.venv\Scripts\python.exe -m trade backtest --strategy n4_btcspill_5x --account 10000 --cost-mult 1.0

# 3. Read-only live Binance exchangeInfo & minNotional check (zero API keys)
.venv\Scripts\python.exe -m trade check-exchange --account 100

# 4. Read-only live dry-run paper-trading evaluation (closed 1h bars only)
.venv\Scripts\python.exe -m trade paper-step --strategy p1_e6 --account 100 --dry-run

# 5. Run full test suite (package + Phase 1 regression tests)
.venv\Scripts\python.exe -m pytest -q tests/ research/phase1/
```

---

## Verified Backtest Parity (`10,000 USDT`, `top30_pit`, Selection `2022-10-12 → 2023-12-16`, `taker_1x`)

| Preset | Actual Net PnL | Target Benchmark | `|Diff|` | Conservation Err | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| `p1_e6` (`1×`, `σ=0.12`) | `+$1,971.55` | `+$1,971.55` | `$0.0013` | `4.14e-11` | `PASS` |
| `l3_e6_5x` (`5×`, `σ=0.60`) | `+$11,887.18` | `+$11,887.13` | `$0.0472` | `1.00e-10` | `PASS` |
| `n4_btcspill` (`1×`) | `+$2,691.27` | `+$2,691.26` | `$0.0149` | `3.64e-12` | `PASS` |
| `n4_btcspill_5x` (`5×`) | `+$18,800.28` | `+$18,800.10` | `$0.1776` | `9.09e-11` | `PASS` |
| `t4_xf_res` (`1×`) | `+$2,174.57` | `+$2,174.42` | `$0.1478` | `1.96e-11` | `PASS` |

![Verified backtest parity — net PnL by preset](docs/assets/verified_parity_pnl.png)

### NautilusTrader `1.231.0` Cross-Check (`p_fill` mode, `Fees Δ = $0.0000`)

| Preset | Account / Universe | Custom PnL | Nautilus Reconciled PnL | `Δ` (`%`) | Fills | Status |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `p1_e6` | `$10k` / `top30_pit` | `+$1,971.55` | `+$1,971.72` | `+$0.17` (`0.008%`) | `9,571` | `PASS` |
| `p1_e6` | `$100` / `alt5_pit_nosurv` | `+$9.41` | `+$9.41` | `+$0.00` (`0.01%`) | — | `PASS` |
| `n4_btcspill` (`1×`) | `$10k` / `top30_pit` | `+$2,691.27` | `+$2,691.30` | `+$0.02` (`0.00%`) | — | `PASS` |
| `n4_btcspill_5x` (`5×`) | `$10k` / `top30_pit` | `+$18,800.28` | `+$18,799.71` | `-$0.57` (`0.00%`) | — | `PASS` |
| `s1_e6_btc` (`1×`) | `$10k` / `top30_pit` | `+$2,659.55` | `+$2,659.62` | `+$0.07` (`0.00%`) | — | `PASS` |
| `m9b_xasset` (`1×`, GPU) | `$10k` / `top30_pit` | `+$2,608.07` | `+$2,608.23` | `+$0.16` (`0.006%`) | `7,811` | `PASS` |
| `m10b_1m_ppo` (`1×`, GPU RL) | `$10k` / `top30_pit` | `+$2,702.75` | `+$2,702.89` | `+$0.14` (`0.005%`) | `7,796` | `PASS` |
| `m10b_1m_ppo_8x` (`8×`, GPU RL) | `$10k` / `top30_pit` | `+$40,341.75` | `+$40,342.86` | `+$1.10` (`0.003%`) | `4,512` | `PASS` |
| `c4_ortho_m10b_carry` (`1×`, Carry+RL) | `$10k` / `top30_pit` | `+$3,129.39` | `+$3,129.17` | `-$0.22` (`0.007%`) | `8,302` | `PASS` |
| `c4_ortho_m10b_carry_8x` (`8×`, Carry+RL) | `$10k` / `top30_pit` | `+$50,683.47` | `+$50,677.72` | `-$5.76` (`0.011%`) | `4,577` | `PASS` |
| `h2_house_lgbm` (`1×`, House Stops) | `$10k` / `top30_pit` | `+$138.55` | `+$138.55` | `-$0.01` (`0.006%`) | `422` | `PASS` |
| `h2_house_lgbm_5x` (`5×`, House Stops) | `$10k` / `top30_pit` | `+$135.10` | `+$135.02` | `-$0.08` (`0.060%`) | `420` | `PASS` |

*Scope note:* NautilusTrader independently verifies order matching, `OmsType.NETTING`, position accounting, realized/unrealized PnL, and `0.0005` VIP 0 taker commissions (`MakerTakerFeeModel`). Signal generation, spread/vol-slippage, funding settlement, liquidation/MMR, and the `-25%` daily breaker are reconciled from our custom engine. Naive `bar_close` fills on `p1_e6` were `+$161.49` (`+8.19%`) higher than `p_fill` (`p_bar_5m`).

![NautilusTrader cross-check — PnL difference vs custom engine (%)](docs/assets/nautilus_delta.png)

### GPU Support (AMD Radeon RX 7800 XT, ROCm `7.2.1`)

- Installed `torch==2.9.1+rocm7.2.1` (`hip 7.2.53211-158bd99533`) via `pip` inside `.venv` (`uv` rejected `rocm_sdk_core-7.2.1`'s `amdclang++` entry point).
- Measured Transformer forward+backward step benchmark (`B=16, N=30, L=64, d=64`): CPU `5,031.3 ms/step` vs `cuda:0` `46.0 ms/step` (**`109.29×` speedup**, `830.5 MB` peak VRAM); `~1.01M`-param `LargeCrossAssetTradingTransformer`: **`208.6×` per-sample speedup** (`73.9 ms` `B=16,N=30` vs CPU `2,056.0 ms` `B=4,N=16`, `1,346.3 MB` peak VRAM).
- Full test suite: **`192 passed, 0 failed`** (`tests/` + `research/phase1/`, incl. `RT-P9-01..04` & `RT-P11-01/03/05` regressions).

![Transformer step time: CPU vs GPU](docs/assets/gpu_speedup.png)

---

## Repository contents & what is NOT included

**Included:** `src/trade/` (installable package), `tests/`, `docs/` (design, decisions, evidence, red-team reports + `docs/assets/` charts), `research/phase0/` … `research/phase12/` (pre-registrations, runnable phase scripts, reports, JSON results), `research/pipeline/`, `pyproject.toml`, and this README.

**Deliberately excluded by [`.gitignore`](.gitignore)** (local-only, regenerable — never commit these):

- `.venv/`, `.pi/`, `.pytest_cache/`, `__pycache__/` and other tool caches
- `data/cache/` (Binance public-archive downloads, ~573 MB of `.zip` files) and all `*.parquet` datasets — including the 140.75 MB `data/unsealed_panel/hourly_panel.parquet` (GitHub rejects files > 100 MB); rebuild panels with `research/phase2/build_unsealed_dataset.py`
- Model artefacts: `**/checkpoints/`, `*.pt`, `*.npz`, `**/eval_cache/` (~121 MB) — retrain with the per-phase `run_phase*.py` scripts
- Logs (`*.log`), secrets (`.env*`, `*.pem`, `*.key` — there are none in this project by design), and the local root `doc.pdf`

---

## Reproducing charts & tests

```powershell
# Regenerate every README chart (PNG + SVG under docs/assets/)
.venv\Scripts\python.exe docs\make_readme_charts.py

# Package test suite
.venv\Scripts\python.exe -m pytest -q tests/

# Exact parity vs locked research benchmarks (5/5 PASS)
.venv\Scripts\python.exe -m trade verify-parity
```

---

## License

No `LICENSE` file is included yet — all rights are reserved by the author. The code and research reports are published publicly for inspection and reproducibility; please contact the repository owner before reusing them.


---

## Honest Research Caveats

- **No profit is promised.** Across **`8,775` ledger rows (`K_nominal = 858`, `K_audit_base = 865`, `K_audit_grid = 868`)**, **NO** strategy achieves `DSR >= 95%` (**`LOW_DSR_UNVALIDATED`**): Phase 10's best unstopped Trend+Carry model `C3_ortho_n4_carry` (`0` ML params) sits at `DSR(666/676) = 4.70%/4.66%` (`1×`) and `6.94%/6.87%` (`8×`); Phase 11's tight-stop House models (`H1–H4`) all failed promotion; Phase 12's closest hard-safe adaptive candidate `K2_c3_intervals_ppo_lev2x_s24` reached `+3.91%/mo` but `DSR(858)=2.41%` and PPO gain vs C3/K1 is not significant.
- **Tight intrabar stops (`2×ATR_24`) destroy crypto Trend+Carry edge:** Adding `BE + 2.5×ATR_24` Chandelier + `24h` cooldown flipped `C3_1x` (`+$3,114.11`) to `H1_1x` (`-$492.50`, `2,068` stop-outs); control risk via low portfolio leverage (`1×–2×`), CPPI cushion, and net-beta cap instead of tight intrabar stops.
- **`5×–8×` unstopped presets carry catastrophic gap & drawdown risk:** `12m` `P(DD >= 30%)` is `70%–99%`, and a `-30%` instantaneous adverse gap at peak gross liquidates all `5×–8×` unstopped models to `$0.00` (`-100%` ruin) before the `-25%` daily breaker can fire.
- **`100 USDT` account constraints:** No strategy clears `>= +10%/mo` on `$100 alt5_pit_nosurv` without catastrophic risk (`M10c_8x` `+7.59%/mo`, `DD 48.5%`, `P30 99%/100%`); `M9b_xasset_lev2x_s24` earned `+$3.33` after `$2/mo` (`89.2%` from `SOLUSDT`).
- **Phase 12 `K1–K4` (C3 + H4 hybrid + causal 30-day walk-forward PPO):** `P12-GOAL-9` (>= +9.0%/mo compounded with `P30_base < 5%`, positive `taker_2x` / `ex-SOL` / `ex-2023-03`, no correlated ruin/liquidation) is **MISS** for all 16 locked variants. `K4` no-CPPI `5×/7×` reaches `+8.97%/+12.10%/mo` only with `P30=0.665/0.959` and adversarial `-30%` crash ruin. Final slice remains strictly sealed; do not promote.
- **Phase 13/14 (Modal L40S, 2026-12-26):** meta-labeling **KILL** at Val gate (AUC≈0.51); all tick order-flow hypotheses **KILL** at taker-cost gate (tercile net −10…−15 bps; aggTrades daily subtest also negative); ~9.4M looped Transformer pretrain Huber improved to `0.343–0.349` (gate pass) but Selection `+1.47%/mo` 1× trails K1 `+1.99%/mo` by −26%, RL gain ≈0. Realized ledger: **+4 traded rows → `K_nominal=862`** (appendix parquet `research/phase14/trials_phase13_14_appendix.parquet`, 6 rows incl. killed-at-Val screens; main `trials.parquet` absent in this checkout). Modal billed cost today ≈ $0.48 metered / $0.00 billed after credits (`modal billing`). `+10%/mo` safe target **MISS**; do not promote. A frozen C3/K1 candidate package (candidate card + SHA freeze manifest + deterministic rerun verify 9/9 PASS + owner decision package) is prepared under `research/phase_final_candidate/` — the sealed Final slice was **not** opened. **Phase 15 (K1 v2)** then superseded it on Selection: leverage-capped 2× (`k1v2_adaptive_carry_2x`, +3.54%/mo, cost share 19.6%, paper live tracking started) — see `docs/OZET.md`.
- Live `paper-step` supports `p1_e6`, `n4_btcspill`, `s1_e6_btc`, `k1_c3_house_static` (K1), and `k1v2_adaptive_carry` (K1 v2) (and their `2×/5×` counterparts); all other ML/RL/Carry/House presets (`t4_xf_res`, `m5_*`, `m6*`, `m8_*`, `m9*`, `m10*`, `c1–c4`, `h1–h4`, `k2–k4`, `meta13_*`, `looped10m_*`) raise `NotImplementedError` in `paper-step` and are for `backtest` / `verify-parity`.
- **Phase 16 (2026-12-27, Modal CPU):** Full 1,078-day Pretrain+Selection code parity verified for `k1_c3_house_static_2x` and `k1v2_adaptive_carry_2x` (max weight diff `6.93e-13`, max qty diff `0.0` stepSize, 0 sign flips, 0 single-sided); seal gate enforces first live step `>= 2027-01-04 01:05 UTC` and `startTime >= 2026-12-01 00:00 UTC`; Modal Binance `/fapi/v1/exchangeInfo` returned HTTP 451 geo-block so local `launchd` plist (`research/phase16/com.trade.phase16.paper.plist`) was staged; independent `nautilus_trader==1.231.0` fill replay passed (`0.0076%` / `0.0063%` ≤ `0.1%`, `test_nautilus_bridge.py` 1/1 no skips); spot-long/perp-short funding cash-and-carry closed as **KILL** on frozen Selection (`H14_M10` 1× Sharpe `0.683 < 1.0`, 2× net `-3.55% ≤ 0%`). No winner declared between K1 2× and K1 v2 2× (v2 is positioned as a lower-cost alternative); Final slice remains sealed. See `research/phase16/DECISION.md` (`verify_phase16.py`: 10/10 PASS).
- **Phase 17 (2026-12-27, Modal CPU):** Expanded dev panel `data/panel_v3/` (`2020-07-01 – 2024-12-31`, warmup `2020-01 – 2020-06`, `.CHECKSUM` verified, `missing klines_5m: 0`) with double-locked `split_version="v3"` (`>= 2025-01-01` strictly sealed; `2023-12-18..2024-12-31` unlocked only after SHA-256 prereg lock `a3deb4a8...`). Single-look **2024 exam** (`2023-12-18 – 2024-12-31`, 10k USDT): K1 2× `+$3,100.01` (`+2.18%/mo`, SR `1.142`, DD `18.29%`, 2× `+$1,111.02`) and K1 v2 2× `+$4,978.11` (`+3.29%/mo`, SR `1.692`, DD `12.91%`, 2× `+$3,760.13`), both in the *"destekliyor"* band. **K1 v3 12-arm walk-forward (`2022–2024`):** **KILL** — Gate 1 failed (`v3` stitched SR `1.4674` beat K1 `1.3270` but missed frozen K1 v2 `1.4880` by `−0.0206`; `v3−K1` 90% CI `[−0.1093, +0.3538]`). Candidate remains **`K1 2×` (`k1_c3_house_static_2x`)**, verified on `nautilus_trader==1.231.0` (`0.0076%` ≤ `0.1%`, 0 fee diff); single-candidate `research/phase17/FINAL_TEST_PACKAGE.md` ready (**Final `2025-01-02 – 2026-11-30` NOT opened**). Paper late-run bugfix verified (`01:05` vs `10:00 UTC` identical; 431d stateful replay max daily equity diff K1 `1.55%`, v2 `0.92%` ≤ `2%`); `com.trade.paperdaily` archived and replaced by `com.trade.phase16.paper` (`04:05 TRT` / `01:05 UTC`, first step gated `>= 2027-01-04`). Modal spend `~$0.18` (`$10` cap); see `research/phase17/DECISION.md`.
