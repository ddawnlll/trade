# Round 1 — Portfolio & Execution Engineer Assessment

**Date:** 2026-12-24 · **Snapshot:** Binance USDS-M `fapi/v1/exchangeInfo`, `ticker/24hr`, `bookTicker` at `2026-12-24T17:24:03.892Z` (`measured`)  
**Primary constraint:** `ACCOUNT_SIZE_USDT = 100` (`sourced: owner`), gross exposure `<= 1x` equity (no leverage), VIP 0 taker base case (`0.0500%`/side = `0.1000%` RT, `sourced: https://www.binance.com/en/fee/feeSchedule`), 20% annual vol target (`assumed: MONOGRAPH.md Sec 5.3`), 30/20/50 split (final 50% sealed).

---

## Executive Verdict

**#1 Failure Mode:** **Account-scale arithmetic impossibility — fixed infrastructure costs + exchange `MIN_NOTIONAL` / `stepSize` quantization under `m_t` vol targeting mathematically guarantee negative expected log growth at `100 USDT` (no leverage), even with a strong trading edge.**

Secondary structural killers: (a) **training-to-live universe mismatch** (the 30-coin backtest includes `BTCUSDT`/`ETHUSDT`, which are unexecutable on `$100` at `<= 1x` equity, forcing live trading into wider-spread `$5`-minN altcoins); (b) **uncontrolled slow drawdowns** (`P(30% DD in 12m)` violates `< 5%` whenever true net `SR <= 0.5`, while the `25%` daily-loss breaker is a `-23.9σ` event that almost never fires).

**Cheapest Test (run time: ~2 seconds, zero GPU, zero historical data download):** Fetch live `fapi/v1/exchangeInfo` + `bookTicker` and run the deterministic order-rounding & fixed-cost gate against the monograph's `1/N`, `m_t`, and `b_t` equations across `100`, `1,000`, and `10,000 USDT` — immediately confirming exact rejection rates, quantization dead-zones, and break-even Sharpe ratios before spending a single hour training a Transformer.

---

## 1. Fixed Costs vs Expected Log Growth (`100` vs `1,000` vs `10,000 USDT`)

Assumptions: annual vol `σ = 20.0%` (`assumed: MONOGRAPH.md Sec 5.3`), pre-VPS annual simple return `r_pre = exp(SR·σ − 0.5σ²) − 1`, net simple return `r_net = r_pre − VPS/E`, net log growth `g_net = ln(1 + r_net)`. VPS tiers (`$4/mo = $48/yr`, `$6/mo = $72/yr`, `$12/mo = $144/yr`) are `assumed` typical entry-level cloud VPS costs (zero API subscription fee `assumed` for public/trading Binance REST/WS).

### Annual Net Return (Simple %, Log Growth `g`, and USDT) — Post-Fee/Spread/Slippage/Funding

| Account | True Net `SR` | Pre-VPS (`r_pre` / `g` / USDT) | `$4/mo` (`$48/yr`) | `$6/mo` (`$72/yr`) | `$12/mo` (`$144/yr`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`100`** | `0.0` | `-1.98%` / `-2.00%` / `-$1.98` | `-50.0%` / `-69.3%` / `-$49.98` | `-74.0%` / `-134.6%` / `-$73.98` | `-146.0%` / `RUIN` / `-$145.98` |
| **`100`** | `0.5`* | `+8.33%` / `+8.00%` / `+$8.33` | `-39.7%` / `-50.5%` / `-$39.67` | `-63.7%` / `-101.3%` / `-$63.67` | `-135.7%` / `RUIN` / `-$135.67` |
| **`100`** | `1.0` | `+19.72%` / `+18.00%` / `+$19.72` | `-28.3%` / `-33.2%` / `-$28.28` | `-52.3%` / `-74.0%` / `-$52.28` | `-124.3%` / `RUIN` / `-$124.28` |
| **`100`** | `1.5`** | `+32.31%` / `+28.00%` / `+$32.31` | `-15.7%` / `-17.1%` / `-$15.69` | `-39.7%` / `-50.6%` / `-$39.69` | `-111.7%` / `RUIN` / `-$111.69` |
| **`100`** | `2.0` | `+46.23%` / `+38.00%` / `+$46.23` | `-1.8%` / `-1.8%` / `-$1.77` | `-25.8%` / `-29.8%` / `-$25.77` | `-97.8%` / `-380.4%` / `-$97.77` |
| **`1,000`** | `0.5` | `+8.33%` / `+8.00%` / `+$83.29` | `+3.5%` / `+3.5%` / `+$35.29` | `+1.1%` / `+1.1%` / `+$11.29` | `-6.1%` / `-6.3%` / `-$60.71` |
| **`1,000`** | `1.0` | `+19.72%` / `+18.00%` / `+$197.22` | `+14.9%` / `+13.9%` / `+$149.22` | `+12.5%` / `+11.8%` / `+$125.22` | `+5.3%` / `+5.2%` / `+$53.22` |
| **`1,000`** | `1.5` | `+32.31%` / `+28.00%` / `+$323.13` | `+27.5%` / `+24.3%` / `+$275.13` | `+25.1%` / `+22.4%` / `+$251.13` | `+17.9%` / `+16.5%` / `+$179.13` |
| **`10,000`** | `0.5` | `+8.33%` / `+8.00%` / `+$832.87` | `+7.8%` / `+7.6%` / `+$784.87` | `+7.6%` / `+7.3%` / `+$760.87` | `+6.9%` / `+6.7%` / `+$688.87` |
| **`10,000`** | `1.0` | `+19.72%` / `+18.00%` / `+$1,972.17` | `+19.2%` / `+17.6%` / `+$1,924.17` | `+19.0%` / `+17.4%` / `+$1,900.17` | `+18.3%` / `+16.8%` / `+$1,828.17` |
| **`10,000`** | `1.5` | `+32.31%` / `+28.00%` / `+$3,231.30` | `+31.8%` / `+27.6%` / `+$3,183.30` | `+31.6%` / `+27.5%` / `+$3,159.30` | `+30.9%` / `+26.9%` / `+$3,087.30` |

*\*`SR = 0.5` ≈ Borrageiro et al. (2021) benchmark (`0.52` IR) cited in `MONOGRAPH.md` Sec 3 (`sourced`). \*\*`SR = 1.5` ≈ monograph Sec 10.3 planning target (`assumed`).*

**Break-even Sharpe on `100 USDT` (`σ = 20%`, computed):**
- `$0/mo` (home PC / free tier — introduces uptime, IP-block, and missed-exit risk): **`SR = 0.10`** (`assumed` zero monetary host cost).
- `$4/mo` VPS (`$48/yr`): **`SR = 2.06` net of all trading costs.**
- `$6/mo` VPS (`$72/yr`): **`SR = 2.81` net of all trading costs.**

**Minimum account to keep fixed VPS cost `<= 5%/yr` of equity (`computed` from `assumed` VPS tiers):** `$960` (`$4/mo`), `$1,440` (`$6/mo`), `$2,880` (`$12/mo`). For `<= 2%/yr`: `$2,400`, `$3,600`, `$7,200`.

---

## 2. Live Binance `exchangeInfo` Limits vs `100 USDT` (`<= 1x` Equity)

All numbers below are **`measured`** from Binance USDS-M `fapi/v1/exchangeInfo` (517 active `USDT-M PERPETUAL` `TRADING` contracts), `ticker/24hr`, and `bookTicker` at `2026-12-24T17:24:03.892Z`:

| Rank (24h Vol) | Symbol | Mid (USDT) | Spread (bp) | `MIN_NOTIONAL` | `LOT_SIZE` `minQty` / `stepSize` | `minQty` (USDT) | `step` (USDT) | Effective Min (USDT) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `BTCUSDT` | `49,782` | `0.02` | `$50` | `0.001` / `0.001` | `$49.78` | `$49.782` | **`$50.00`** |
| 2 | `ETHUSDT` | `1,582.4` | `0.06` | `$20` | `0.001` / `0.001` | `$1.58` | `$1.582` | **`$20.00`** |
| 3 | `ZECUSDT` | `773.75` | `0.13` | `$5` | `0.001` / `0.001` | `$0.77` | `$0.774` | `$5.00` |
| 4 | `SOLUSDT` | `61.325` | `1.63` | `$5` | `0.01` / `0.01` | `$0.61` | `$0.613` | `$5.00` |
| 5 | `XRPUSDT` | `0.81285` | `1.23` | `$5` | `0.1` / `0.1` | `$0.08` | `$0.081` | `$5.00` |
| 10 | `HOMEUSDT` | `0.0085735` | `1.17` | `$5` | `1` / `1` | `$0.01` | `$0.009` | `$5.00` |
| 11 | `DOGEUSDT` | `0.050725` | `1.97` | `$5` | `1` / `1` | `$0.05` | `$0.051` | `$5.00` |
| 12 | `ENAUSDT` | `0.13206` | `0.76` | `$5` | `1` / `1` | `$0.13` | `$0.132` | `$5.00` |
| 14 | `STRKUSDT` | `0.067505` | `1.48` | `$5` | `0.1` / `0.1` | `$0.01` | `$0.007` | `$5.00` |
| 15 | `BNBUSDT` | `468.82` | `0.21` | `$5` | `0.01` / `0.01` | `$4.69` | **`$4.688`** | `$5.00` |
| 24 | `ADAUSDT` | `0.13205` | **`7.57`** | `$5` | `1` / `1` | `$0.13` | `$0.132` | `$5.00` |
| 27 | `UNIUSDT` | `4.4835` | `2.23` | `$5` | `1` / `1` | `$4.48` | **`$4.483`** | `$5.00` |
| 28 | `LINKUSDT` | `7.9995` | `1.25` | `$20` | `0.01` / `0.01` | `$0.08` | `$0.080` | **`$20.00`** |
| 33 | `AVAXUSDT` | `6.0275` | `1.66` | `$5` | `1` / `1` | `$6.03` | **`$6.027`** | **`$6.03`** |
| 34 | `LTCUSDT` | `42.375` | `2.36` | `$20` | `0.001` / `0.001` | `$0.04` | `$0.042` | **`$20.00`** |
| 35 | `AAVEUSDT` | `95.05` | `2.10` | `$5` | `0.1` / `0.1` | `$9.51` | **`$9.505`** | **`$9.51`** |

*(For the 5 checked symbols `BTC/ETH/SOL/XRP/DOGE`, `MARKET_LOT_SIZE.stepSize` and `minQty` equal `LOT_SIZE` — `measured`.)*

**Top-30 COIN summary (`measured`):**
- **`30 / 30` coins** have `effMin >= $5.00 > $3.33` (`100 / 30`). The monograph's 30-coin equal-slot rule (`a_i = 1/N`) **places ZERO executable entry orders on `100 USDT` without leverage**.
- **`BTCUSDT` (`$50`) cannot fit a 3-coin (`$33.33` slot) or 5-coin (`$20.00` slot) `100 USDT` portfolio without leverage.** `ETHUSDT` (`$20`) fits a 5-coin slot only at `|a| = 1.00` (zero room for `m_t`).
- **Coarse step sizes destroy continuous sizing** on `$20` slots: `BNBUSDT` step = `23.4%` of slot; `UNIUSDT` = `22.4%`; `ETHUSDT` = `7.9%`; `NEARUSDT` (`$2.25`) = `11.3%`.
- **Spread dispersion:** min `0.02 bp` (`BTCUSDT`), median **`1.63 bp`**, max **`7.57 bp`** (`ADAUSDT`). On top of `10.0 bp` RT VIP 0 taker fee (`sourced`) and `assumed` `2.0 bp/side` (`4.0 bp` RT) slippage:
  - Liquid median RT cost ≈ `10.0 + 1.63 + 4.0 = 15.63 bp` (`0.156%`, vs monograph's `0.10%` `assumed` baseline — **+56% higher**).
  - Wide alt (`ADAUSDT`) RT cost ≈ `10.0 + 7.57 + 4.0 = 21.57 bp` (`0.216%` — **2.16x** monograph baseline).

---

## 3. Interaction of `m_t` (20% Vol Target), No-Trade Band `b_t`, and Order Rounding

Under `MONOGRAPH.md` Sec 5.3, `m_t` enforces `(1/N) sqrt(a^T Σ a) <= σ_target` where `σ_target = 20%/yr = 0.2137%/hr = 1.047%/day` (`assumed`, converted via `√8760` and `√365`). Using illustrative crypto annualized volatility `60%` and average pairwise correlation `ρ = 0.70` (`assumed`):
- `N = 30`: portfolio vol `= 50.6%` → `m_t = 2.53` → typical gross exposure **`0.396x`** → `$100` target order = **`$1.32`** (**blocked 100% of the time**).
- `N = 5`: portfolio vol `= 52.3%` → `m_t = 2.62` → typical gross exposure **`0.382x`** → `$100` target order = **`$7.65`** (**only 53% above `$5` `MIN_NOTIONAL`**).
- `N = 3`: portfolio vol `= 53.7%` → `m_t = 2.68` → typical gross exposure **`0.373x`** → `$100` target order = **`$12.42`**.
- High-vol regime (`vol = 80%, ρ = 0.85`, `assumed`): `N = 5` drops to `0.267x` → **`$5.33`/order** — essentially frozen at Binance's `$5` floor.

**Execution deadlock on `b_t` vs `MIN_NOTIONAL`:** On `100 USDT` (`N = 5`, `$20` slot), any **entry or increase** `|Δa_t| < $5/$20 = 0.25` (25% of full slot, or **65% of the typical `0.382` vol-targeted position!**) is **rejected by Binance**. Thus the exchange imposes an artificial dead-zone `b_exch = 0.25`, overriding the monograph's optimal band `b_t = c_t / (m_t γ s_t² H)`. Rounding *down* turns small rebalances and entries into `$0`; rounding *up* to `$5` silently breaks the `m_t` vol target and biases sizing upward.

### Smallest Viable Account by Portfolio Structure (`computed` from live `measured` `exchangeInfo`, assuming `|a| ≈ 0.38` at 20% vol target)

| Configuration | Open at `|a|=1.0` | Open at vol-target `|a|=0.38` | Rebalance `|Δa|=0.25` passes `minN` | Rebalance `|Δa|=0.10` passes `minN` | `1 step <= 5%` of `0.38` pos |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30-coin top-30 (incl. BTC `$50`) | `$1,500` | `$3,947` | `$6,000` | `$15,000` | `$78,600` |
| 30-coin alt-only (`$5` minN, BNB `$4.69` step) | `$150` | `$395` | `$600` | `$1,500` | `$7,405` |
| 5-coin top-5 (incl. BTC `$50`, ETH `$20`) | `$250` | `$658` | `$1,000` | `$2,500` | `$13,100` |
| 5-coin `$5`-minN (`ZEC/SOL/XRP/DOGE/ENA`) | `$25` | `$66` | `$100` | `$250` | `$203` |
| 5-coin low-step (`XRP/DOGE/STRK/ENA/HOME`)* | `$25` | `$66` | **`$100`** | `$250` | `$35` |
| 3-coin low-step (`XRP/DOGE/ENA`)* | `$15` | `$39` | **`$60`** | `$150` | `$21` |
| 1-coin `BTCUSDT` only | `$50` | `$132` | `$200` | `$500` | `$2,620` |

*\*Pre-registered selection rule (never past profit): top 3–5 active `COIN` perps ranked by 30d quote volume subject to `effMin <= $5.00`, `step_usd <= $0.15`, and `spread_bps <= 2.5` (snapshot example only; re-evaluate strictly pre-registered).*

**Verdict for `100 USDT`:** **Plainly, the monograph's 30-coin system and any `BTC`/`ETH` live portfolio DO NOT FIT `100 USDT` without leverage.** Only a **3–5 coin `$5`-minN low-step altcoin subset** can even submit orders at `<= 1x` equity — and **even that subset fails economically** if paid VPS costs apply (Section 1), while suffering wider spreads (`0.76–1.97 bp` vs BTC `0.02 bp`) and a `b_exch = 0.25` rebalance dead-zone (`N = 5`).

---

## 4. `25%` Daily-Loss Breaker vs `P(30% DD in 12m) < 5%`

Monte Carlo simulation (`20,000` paths × `365` days, `σ = 20%/yr` = `1.047%/day`, zero cost/slippage/vol-lag beyond stated `SR`, `computed` in Python with `seed=42`):

| True Net `SR` | Normal: `P(30% DD/12m)` | Normal: `P(day ≤ -25%)` | Student-t (`df=4`): `P(30% DD/12m)` | Student-t (`df=4`): `P(day ≤ -25%)` | Normal med / p95 MDD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0` | **`15.12%`** (FAIL) | `0.0000%` | **`14.16%`** (FAIL) | `0.0550%` | `20.4%` / `36.4%` |
| `0.5` | **`7.16%`** (FAIL) | `0.0000%` | **`7.05%`** (FAIL) | `0.0500%` | `17.1%` / `31.9%` |
| `1.0` | `2.97%` (PASS) | `0.0000%` | `2.82%` (PASS) | `0.0600%` | `15.0%` / `27.5%` |
| `1.5` | `0.88%` (PASS) | `0.0000%` | `1.10%` (PASS) | `0.0550%` | `13.2%` / `23.9%` |
| `2.0` | `0.28%` (PASS) | `0.0000%` | `0.46%` (PASS) | `0.0350%` | `11.8%` / `21.0%` |

- **Disconnect:** At `1.047%` daily vol, a `-25%` daily loss is **`-23.9σ`**. It triggers `< 0.06%/yr` even under `df=4` fat tails — it protects against software bugs or instantaneous unhedged crashes, **not** the multi-month slow bleed that produces a `30%` drawdown.
- **Hidden vol cap:** To satisfy `P(30% DD in 12m) < 5%` under Normal returns (`5,000`-path scan, `computed`), annual vol must stay `<= 15%` at `SR = 0.0` (`~0.29x` gross → **`$5.80`/order** on `100 USDT`, `N = 5` — 16% above `$5` `MIN_NOTIONAL`!), `<= 18%` at `SR = 0.5` (`~0.34x`), `<= 22%` at `SR = 1.0`. Worse, if live `m_t` lags a crypto vol spike, realized DD breaches 30% far faster than i.i.d. models predict.

---

## 5. Cheapest Falsification Test

Before training any ML model, run a **single ~2-second script** on public live Binance endpoints + synthetic random-walk `a_t` targets (zero historical archive, zero GPU):
1. Pull live `exchangeInfo`, `ticker/24hr`, and `bookTicker` for the top 30 active `COIN` USDT-M perpetuals.
2. Simulate `10,000` hourly steps of `a_t` scaled by `m_t` (`σ_target = 20%` and `15%`), applying **real** `MIN_NOTIONAL`, `LOT_SIZE`/`MARKET_LOT_SIZE` `stepSize` truncation, VIP 0 taker fee (`0.05%/side`), live half-spread, and `2 bp` slippage, minus fixed VPS cost (`$0` vs `$4/mo`).
3. **Kill/pivot thresholds:**
   - Reject `100 USDT` 30-coin or BTC/ETH live execution if `> 0%` of baseline `1/N` orders are below `effMin` (`already triggered: 30/30 fail for N=30; BTC/ETH fail for N=5`).
   - Require `>= 90%` of non-zero target rebalances `|Δa_t| >= 0.15` to clear `effMin` with `<= 5%` rounding error.
   - Require realistic `SR = 0.5–1.0` net log growth minus fixed hosting cost to remain **strictly positive** — which immediately establishes **`~$1,000–$1,500+`** (with VPS) or **zero-cost paper trading until capital scales** as the minimum viable economic threshold.

---

## Label Summary
- **`measured`**: Binance `fapi/v1/exchangeInfo`, `ticker/24hr`, `bookTicker`, `serverTime` (`2026-12-24T17:24:03.892Z`), 517 active perps, top-30 filters & spreads.
- **`sourced`**: VIP 0 fee `0.0200%` maker / `0.0500%` taker (https://www.binance.com/en/fee/feeSchedule); Borrageiro et al. `0.52` IR (`MONOGRAPH.md` Sec 3); owner inputs (`100 USDT`, `<= 1x`, 3–5 coins, `P(30% DD)<5%`, `25%` daily breaker).
- **`assumed`**: VPS costs (`$4/$6/$12`/mo), slippage (`2 bp/side`), representative crypto vol/correlation (`60%`/`80%`, `ρ=0.50–0.85`), monograph starting `σ_target = 20%`, planning `SR = 1.5`. All table totals/probabilities are **computed** deterministically from the labeled inputs.
