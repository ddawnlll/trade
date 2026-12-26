# Phase 2 Independent Red Team Review (Strict Isolation)

- **Reviewer:** Independent Red Teamer (strict isolation: **did NOT read** `research/round1/*` or `docs/DECISIONS.md`)
- **Review Date (UTC):** `2026-12-25` (`measured` session date)
- **Scope:** [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py), `unsealed_data_audit.md`, `dataset_integrity_check.md`, Phase 2 Rounds 1–3 pre-registrations + `.sha256` locks, `run_phase2_edges.py`, `run_phase2_round2.py`, `run_phase2_round3.py`, Round 1–3 reports & JSONs, [trials.parquet](file:///c:/Users/lgtm/Documents/trade/research/trials.parquet), and `data/unsealed_panel/` (strictly `< 2023-12-18 00:00:00Z`).
- **Scratch Audit Script & Output:** `C:\Users\lgtm\.gemini\antigravity\brain\a2624eb0-1e37-49e0-93ed-76be7b053018\scratch\rt_phase2_audit.py` & `rt_phase2_audit.json` (zero edits to author files).
- **Number-Labeling Convention:** Every numeric value is tagged **`measured`**, **`sourced (<url>)`**, or **`assumed`**.

---

## Executive Verdict

- **Findings:** **`4 BLOCKING`** (`RT-P2-01`..`RT-P2-04`) / **`4 NON-BLOCKING`** (`RT-P2-05`..`RT-P2-08`)
- **Phase 2 Close Verdict:** **`HOLD`** — Do **NOT** close Phase 2 or promote `E6_tsmom_volnorm_12` as a validated edge until `RT-P2-01`..`RT-P2-03` are fixed (or disproved quantitatively) and `RT-P2-04` explicitly locks `E6` as an **unvalidated, low-DSR (`0.1172`, `K=117`) research candidate** with zero statistical significance claim.

---

## Blocking Objections (`4`)

### `RT-P2-01` — `BLOCKING`: `2022-03` Monthly Universe Corruption (`10` Core Top-30 & `3/5` `alt5_pit` Coins Falsely Evicted)
- **Target:** [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py#L290-L355), `data/unsealed_panel/monthly_universe.parquet`, `dataset_manifest.json`
- **Mechanism:** `build_monthly_universe()` reads **only** `S3_CACHE_ROOT / "klines" / sym / "1d"`, omitting the `PRETRAIN_GAP_WINDOWS` daily patches (`2022-02-26..28`) that `assemble_panel()` later merges via `_load_symbol_1h_with_patch()`. Binance Vision's `2022-02` `1d` zip is truncated at `2022-02-25` alphabetically from `FILUSDT` through `ZILUSDT`, causing **`47`** high-QV coins (`dataset_manifest.json` `excluded_recency_high_qv["2022-03"]`, `measured`) to falsely fail `passes_recency_3d` (`k <= 3d`).
- **Concrete Counterexample (`measured`):**
  - `2022-02` top-15 included **`#3 FTMUSDT ($54.2B)`**, **`#4 LUNAUSDT ($41.0B)`**, **`#6 NEARUSDT ($30.7B)`**, **`#8 SOLUSDT ($29.5B)`**, **`#10 SANDUSDT ($22.5B)`**.
  - **`2022-03`** falsely evicted **`10`** core top-30 coins present in **both** `2022-02` and `2022-04`: `FILUSDT`, `FTMUSDT`, `LRCUSDT`, `LTCUSDT`, `LUNAUSDT`, `MANAUSDT`, `NEARUSDT`, `SANDUSDT`, `SOLUSDT`, `XRPUSDT` (`33.3%` of `top30_pit`!) and replaced them with `11` phantom entrants (`ALGOUSDT`, `ALICEUSDT`, `BANDUSDT`, `BCHUSDT`, `EGLDUSDT`, `ENJUSDT`, `NEOUSDT`, `THETAUSDT`, `TLMUSDT`, `UNIUSDT`, `XTZUSDT`).
  - **`alt5_pit` in `2022-03`** falsely lost **`3/5` (`60.0%`)** slots (`FTMUSDT`, `LUNAUSDT`, `SOLUSDT`), admitting `GALAUSDT`, `1000SHIBUSDT`, `MATICUSDT` instead.
- **Scope Note:** `2022-03` is inside **Pre-training** (Selection starts `2022-10-12`, unaffected). Still **BLOCKING** for Phase 2 close because `monthly_universe.parquet` feeds Phase 3 walk-forward/combined diagnostics.
- **Required Fix:** Merge daily `1h`→`1d` patches for `PRETRAIN_GAP_WINDOWS` inside `build_monthly_universe()` (matching `_load_true_1d_epochs()`), rebuild `data/unsealed_panel/`, and re-verify `2022-03` top-30/alt-5.

### `RT-P2-02` — `BLOCKING`: Latent 1-Bar Look-Ahead in `can_hold_next_*` (Fails Perturbation Test)
- **Target:** [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py#L595-L612), [run_phase2_round2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round2.py#L401-L407), [run_phase2_round3.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round3.py#L183)
- **Mechanism:** `next_bar_ok[:-1]` checks **`present[t+1]`**, **`~is_frozen[t+1]`**, **`contract_epoch[t+1] == contract_epoch[t]`**, **`p_fill[t+1]`**, and **`tradable[t+1]`** at bar `t` close — and `simulate_edge_r2` / `simulate_edge_r3` use `can_hold_all[t, g]` both inside `e_idxs` eligibility and `forced_close_set`!
- **Concrete Failing Perturbation Test (`measured`, `acct_10k_top30`, `E6_tsmom_volnorm_12`):**
  - Freezing all coins at `t_mid = 2023-04-30T01:00Z` (strictly *after* rebalance `t_mid - 1 = 2023-04-30T00:00Z` closes!) changes bar `t_mid - 1` net return from **`+0.0007255`** → **`-0.0004265`** (**`Δ = 0.001152 != 0.0`** — FAIL!).
  - Freezing at non-rebalance `t_shock = 2023-04-30T00:00Z` changes `t_shock - 1` return by **`Δ = 0.002088 != 0.0`** (strictly zero diff before `t_shock - 1`: `0.0`).
  - Price/funding `2.5×` shock at `t_shock` gives **`max_diff = 0.0`** strictly before `t_shock - 1` (confirming **zero** signal/price/funding look-ahead elsewhere!).
- **Historical Impact Ablation (`measured`):** Disabling `t+1` peeks across Pre-training & Selection (`10k`, `E6`/`E9`/`E9b`) yields **`Δ = $0.00` (`ΔNSR = 0.000`)** on all `6` runs — because only `2` non-universe forced closes occurred (`LUNAUSDT 2022-05-12 15:00Z`, `$0.0085` notional, `0.008 → 0.008`; `COCOSUSDT 2023-05-25 09:00Z`, `$35.21` notional, `1.454 → 1.454`), both with identical `p_fill[t] == p_fill[t+1]`.
- **Why Still `BLOCKING`:** Any hard look-ahead perturbation failure (`Δ = 0.001152`) cannot be waved through into Phase 3 / Final. In a real/Final-slice halt or delisting where bar `t+1` gaps down or halts without fill liquidity, `can_hold_next` lets the bot exit 1h early at `p_fill[t]`.
- **Required Fix:** Decouple trade decisions at bar `t` (using strictly `<= t` data + deterministic month-end universe boundary) from realized `t → t+1` halt/gap liquidation handling.

### `RT-P2-03` — `BLOCKING`: Live `2026-12-24` Metadata Survivorship & Asymmetric Proxy Bias in `alt5_pit`
- **Target:** [build_unsealed_dataset.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/build_unsealed_dataset.py#L270-L315), `data/unsealed_panel/monthly_universe.parquet`
- **Mechanism:** `alt5_pit` (`100 USDT` track) filters `2021–2023` universe membership using **live `2026-12-24` `exchange_info.json` prices & lot steps**, while giving every delisted symbol absent from live metadata `smallest_valid_order_usdt = 5.0, lot_step = 0.0` (`delisted_proxy_5usdt`), which **automatically passes** `alt5_feasible = True`.
- **Concrete Counterexample (`measured`):**
  - **`12` surviving liquid non-majors** were retroactively **banned** from `alt5_pit` (`44` top-7 coin-months lost!): `BNBUSDT` (`36m`, `$9.36`), `LINKUSDT` (`35m`, `$20.07`), `LTCUSDT` (`34m`, `$20.01`), `AVAXUSDT` (`30m`, `$6.01`), `ETCUSDT` (`28m`, `$20.00`), `BCHUSDT` (`17m`, `$20.11`), `NEARUSDT` (`16m`, `$6.75`), `AAVEUSDT` (`13m`, `$9.50`), `UNIUSDT` (`11m`, `$8.96`), `ICPUSDT` (`6m`, `$5.92`), `TRBUSDT` (`6m`, `$6.18`), `YFIUSDT` (`4m`, `$5.82`). Note `2023-01`: `#4 BNB` and `#6 LTC` excluded, letting `#9 MATICUSDT` (`delisted_proxy_5usdt`) into `alt5_pit`!
  - **`37/180` (`20.56%`) of `alt5_pit` slots** (`10` delisted coins: `BLZ, EOS, FTM, LINA, LUNA, MATIC, PERP, SXP, UNFI, WAVES`) and **`172/1,080` (`15.93%`) of `top30_pit` slots** (`34` delisted coins) rely on `delisted_proxy_5usdt` (`lot_step = 0.0`!).
- **Required Fix:** Treat `alt5_pit` `$100` backtest as **non-canonical / survivorship-contaminated metadata** until historical `exchangeInfo` or symmetric conservative proxy rules (e.g., identical price-based `minNotional` proxy without leaking Dec 2026 delisting status) are applied — and stop citing `$100 alt5_pit` `+$13.02` as live-deployable evidence.

### `RT-P2-04` — `BLOCKING`: Overfitting, Concentration, Timing Luck & Failed Multiple-Testing (`DSR(K=117) = 0.1172`)
- **Targets:** `E6_tsmom_volnorm_12`, `E9_e6_weekly_rebal`, `E9b_e6_slow_horizons` across Selection & Pre-training (`phase2_round2_results.json`, `phase2_round3_results.json`)
- **1. Failed Multiple-Testing / DSR (`measured`, Selection `acct_10k_top30`, `taker_1x`, `T = 10,343h` ≈ `61.57` `168h` blocks):**
  - `var_sr_emp = 8.5979e-5` → hurdle `SR_0_ann(K=117) = +2.2437`. (Null IID `var = 1/(T-1) = 9.6693e-5` is even harsher!)

  | Variant | Skew | Ex. Kurt | `PSR (K=1)` | `DSR (K_eff=3.83)` | `DSR (K_eff=6.05)` | `DSR (K=12)` | **`DSR (K=117, emp)`** | `DSR (K=117, null)` |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `E6_tsmom_volnorm_12` | `+1.4481` | `33.14` | `0.8979` | `0.6060` | `0.5132` | `0.3769` | **`0.1172`** | `0.0905` |
  | `E9b_e6_slow_horizons` | `+1.5582` | `39.25` | `0.8176` | `0.4632` | `0.3716` | `0.2502` | **`0.0609`** | `0.0449` |
  | `E9_e6_weekly_rebal` | `+0.7124` | `27.35` | `0.6653` | `0.2855` | `0.2116` | `0.1260` | **`0.0220`** | `0.0153` |

  *(Note: Round 2 reported `E6 DSR(K=99) = 0.1068`; using R3's slightly lower `var_sr_emp` lifts `E6 DSR(K=117)` to `0.1172`. Neither approaches `0.95`, and even **`PSR(K=1)`** is `< 0.90`!)*

- **2. Severe Single-Coin & Single-Month Concentration / Jackknife (`measured`):**

  | Run | Total Net ($) | `ex_top1` ($) | `ex_top3` ($) | `ex_top5` ($) | Top-3 Share | Top-1 Coin / Top Month | `delisted_proxy` Share |
  | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
  | `E6` Pretrain `10k` | `+$2,746.08` | `+$2,409.79` | `+$1,804.61` | `+$1,206.51` | `34.28%` | `BTC +$336` / `2022-01 +$819` (`29.8%`); **`LUNA +$300` (`10.9%`)** | **`+$894.68` (`32.58%`)** |
  | `E6` Selection `10k` | `+$1,969.45` | `+$1,646.91` | `+$1,123.75` | `+$695.67` | `42.94%` | `BTC +$323` / **`2023-01 +$934.56` (`47.45%`!)** | **`+$597.55` (`30.34%`)** |
  | `E9` Selection `10k` | `+$538.56` | `+$246.47` | **`-$121.74`** | **`-$414.17`** | **`122.60%`** | `BNB +$292` / **`2023-01 +$457.91` (`85.02%`!)** | `+$211.61` (`39.29%`) |
  | `E9b` Selection `10k` | `+$1,326.19` | `+$1,047.26` | `+$595.34` | `+$222.08` | `55.11%` | `BTC +$279` / **`2023-01 +$843.27` (`63.59%`!)** | **`+$689.92` (`52.02%`)** |
  | **`E6` Sel `$100 alt5`** | **`+$13.02`** | **`-$3.75`** | **`-$7.28`** | **`-$8.59`** | **`155.95%`** | **`SOLUSDT +$16.77` (`128.84%`!)** | `+$0.02` (`0.13%`) |
  | `E6` Pre `$100 alt5` | `+$17.11` | `+$9.82` | `+$2.55` | `-$3.06` | `85.07%` | `XRP +$7.29` / **`2022-05 +$7.01` (`41.0%`)** | `+$2.74` (`16.04%`, `LUNA +$3.89`) |

  - **`E6` Selection `$100 alt5` (`+$13.02`) is a single-coin outlier (`SOLUSDT = +$16.77`); ex-`SOLUSDT`, it LOSES `-$3.75`!**
  - **`E6` Selection `10k` funding income (`+$102.93`)** is **`> 100%` explained by three altcoin squeezes (`LINA +$53.31`, `SXP +$41.54`, `BLZ +$32.54` = `+$127.40`, `123.8%`)**!

- **3. Extreme Rebalance-Weekday Luck on `E9` (`measured`, `acct_10k_top30`, `taker_1x`):**

  | Weekday (`00:00Z`) | Pretrain Net ($) | Pretrain NSR | Selection Net ($) | Selection NSR |
  | --- | ---: | ---: | ---: | ---: |
  | **Mon (locked R3)** | `+$4,307.18` | `+1.645` | `+$538.56` | `+0.392` |
  | Tue | `+$2,141.06` | `+0.933` | `+$427.28` | `+0.324` |
  | Wed | **`+$1,286.35`** | **`+0.608`** | `+$410.31` | `+0.315` |
  | Thu | `+$2,426.83` | `+1.083` | `+$760.33` | `+0.514` |
  | Fri | `+$3,329.59` | `+1.386` | **`+$1,355.29`** | **`+0.836`** |
  | Sat | `+$4,629.69` | `+1.802` | **`+$41.22`** | **`+0.094`** |
  | Sun | **`+$5,369.26`** | **`+2.000`** | `+$1,076.31` | `+0.675` |

  **Spread across rebalance days:** **`4.2×` (`ΔNSR = 1.39`)** on Pre-training and **`32.9×` (`ΔNSR = 0.74`)** on Selection — proving `E9`'s apparent Pre-training dominance (`+1.65` vs `E6 +1.15`) and Selection collapse (`+0.39` vs `E6 +1.16`) are heavily contaminated by rebalance-day timing variance!

- **4. `3×` / `5×` Cost Stress Failure (`measured`, Selection `E6`, `RT-P0-06`):**

  | Mult | `10k` Net ($) | `10k` NSR | `10k` RT bps | `$100 alt5` Net ($) | `$100 alt5` NSR |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | `1×` | `+$1,969.45` | `+1.159` | `25.13` | `+$13.02` | `+1.150` |
  | `2×` | `+$681.92` | `+0.468` | `50.29` | `+$7.85` | `+0.737` |
  | **`3×`** | **`-$482.78`** | **`-0.226`** | `75.53` | `+$1.26` | `+0.162` |
  | **`5×`** | **`-$2,472.61`** | **`-1.601`** | `126.09` | **`-$10.25`** | **`-0.975`** |

- **Required Action:** Classify `E6_tsmom_volnorm_12` strictly as **unvalidated low-DSR research candidate (`DSR=0.1172`)** entering Phase 3. Never claim significance or deployability.

---

## Non-Blocking Objections & Verified Checks (`4`)

### `RT-P2-05` — `NON-BLOCKING`: Passive Gross Drift Above `1.0×` Equity (`1.027–1.080×`)
- Trade-time gross ratio is strictly capped (`<= 1.000000` on `E6`/`E9`/`E9b`, `measured`).
- Between rebalances, mark-to-market drift breaches `1.0×` equity (`measured`, Selection `10k`, `taker_1x`):
  - `E6`: `max = 1.0266×` (`85`h `> 1.0×`, `0`h `> 1.03×`).
  - `E9`: `max = 1.0493×` (`77`h `> 1.0×`, `49`h `> 1.03×`).
  - `E9b`: `max = 1.0787×` (`42`h `> 1.0×`, `12`h `> 1.03×`).
  - Across all R2/R3 JSON rows (incl. `E7`/`E8`): max `1.049560` (R2) and `1.080074` (R3).
- **Recommendation:** Add an explicit passive-drift cap trigger (e.g., trim to `0.95×` if `gross / equity > 1.02×`) in Phase 4 live spec.

### `RT-P2-06` — `NON-BLOCKING`: `8` Unpatched Corrupted `1h` `volume` Bars (Sep–Nov 2023) & `ARBUSDT` Patch Verified
- **`ARBUSDT 2023-09-19 15:00Z` verified patched** in `hourly_panel.parquet` (`p_bar_5m = 0.8451 == open_next_1h`, `pbar_anomaly_patched = True`, `corrupt_pbar_replaced_count = 0` in R2/R3, `measured`).
- All `8` remaining `1h` `volume` corruption bars (`ARBUSDT/NMRUSDT 2023-09-19 16:00Z`, `CRVUSDT/SUIUSDT 2023-09-20 13:00Z`, `TRBUSDT/UNFIUSDT 2023-09-21 07:00Z`, `DOTUSDT/XRPUSDT 2023-11-14 11:00Z`) have **zero impact** on `E6`, `E6b`, `E7`, `E8`, `E9`, `E9b` (none read `1h` `volume`/`quote_volume`; only killed R1 `E4` did).
- **Recommendation:** Mask/repair those `8` bars before any Phase 3+ ML/volume feature consumes them.

### `RT-P2-07` — `NON-BLOCKING`: Cost Model Omits Instantaneous L2 Impact & Lagged-Vol Blind Spot
- Applied `taker_1x` costs *do* scale with `sigma_720` (`measured` median RT liq/mid: `26.33/28.33 bps` calm `2023-10` → `43.98/45.98 bps` `2021-05` crash → `41.59/43.59 bps` `2022-05` LUNA crash), so `25.13 bps` RT average is NOT fixed-flat.
- However, `sigma_720` (30d lagged) misses *instantaneous* crash spread spikes and L2 depth sweeps (`RT-P0-06`), and `p_bar_5m` carries `3.91 bps` mean abs / `13.43 bps` p95 abs timing noise vs `mean(1m close)` (`measured`, `dataset_manifest.json`). As shown in `RT-P2-04`, `E6` turns negative at `3×` (`75.53 bps` RT).

### `RT-P2-08` — `NON-BLOCKING`: Clean Audits Verified + Minor Hygiene Notes
- **SHA-256 locks:** `3/3` match verbatim (`phase2_preregistration.md` `EE2BC90D...`, `phase2_round2_prereg.md` `5DB65C34...`, `phase2_round3_prereg.md` `1EC5B253...`, `measured`).
- **Sealed-slice compliance:** `0` rows `>= 2023-12-18 00:00:00Z` in `hourly_panel.parquet` (`max = 2023-12-17T23:00:00Z`), `warmup_2020_12.parquet`, or `monthly_universe.parquet`; `0` `2024–2026` note leaks in `trials.parquet` (`measured`).
- **`trials.parquet` integrity:** `2,106` total rows (`567` raw R1 + `567` sanitized R1 + `324` R2 pre + `324` R2 sel + `162` R3 pre + `162` R3 sel), `0` duplicate IDs, **`117`** unique sanitized Selection configs (`measured`).
- **Execution & funding alignment:** `p_bar_5m[2022-05-10 00:00Z]` matches raw `5m` bar `open_time = 01:00Z` (`diff = 0.0`, `measured`); raw S3 `LINAUSDT 2023-06-02 08:00Z` matches panel (`-0.007541`, `Δ = +6 ms`, `measured`); `bar_funding_drag = qty * mark_close * f_rate` (`+` = long pays, short receives); `max |conservation_error_usdt| = 0.0` across all R1–R3 JSONs (`measured`).
- **`FTTUSDT`:** Ranked `#99–#127` (`2022-07..11`), never entered `top30_pit` or `alt5_pit` (`0` FTT PnL, `measured`).
- **Hygiene:** `w_ideal_exec` stays stale on un-traded kept coins in `run_phase2_round2.py` (producing negative `rounding_drag_usdt = -$96.49` on `E6` `10k` / `-$10.47` on `$100 alt5`). `var_sr_hourly` in `DSR` includes catastrophic killed `E4` (`taker_2x SR -2.92`), though IID null `var = 1/(T-1)` gives an even stricter `E6 DSR = 0.0905`.
