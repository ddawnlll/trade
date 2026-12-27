# Phase 15 Step 4 Pre-Registration — Funding-Duyarlı Carry Kuralı

**Status:** LOCKED before any Step-4 Selection evaluation · **Lock date (UTC):** 2026-12-27
**Teşhis:** Carry Selection'da brüt kazancının ~%60'ını maliyete veriyor (Sharpe 0,35) ama payı sabit %50; trend+carry 30 günlük blokların 4/14'ünde birlikte kaybediyor.

## Kilitli kural (tek kural)
`fund_mag(t)` = o günkü evrendeki coinlerin 168s rolling ortalama funding_per_h değerlerinin mutlak ortalaması × 24 (günlük büyüklük, causal).
- `fund_mag(t) >= thr` ise carry ağırlığı **0,75**, değilse **0,50** (baz). Trend ağırlığı = 1 − w_carry.
- Eşikler Pretrain dağılımından (647 gün, bu koşudan önce ölçüldü): **p50 = 0,000406**, **p75 = 0,000957** (ondalık/gün).
- Varyantlar: **A1** thr=p50, **A2** thr=p75 (ikisi de boost 0,75). Baz: sabit 0,50 (Step 3 V2 ile birebir aynı sinyal/execution).

## Taban konfigürasyon
Step 3 seçimi: 2×, kappa_b=12, exec_slice_frac=0,5, CPPI kapalı, net_cap=1,5, K1 stopları. Sinyal modeli `src/trade/signals/carry_ortho.py:AdaptiveCarryTrendSignal` (yeni).

## Seçim kuralı (Selection'a bakmadan önce)
Pretrain'de A1/A2'den **Sharpe'ı bazdan yüksek** olanlar arasından ann_log_growth'u maksimize eden seçilir; hiçbiri baz Sharpe'ı geçemezse kural reddedilir (baz kalır, Selection koşulmaz).
Seçilen (varsa) Selection'da **bir kez** koşulur (1 traded satır).

## Bitti kriteri (Adım 4)
Pretrain Sharpe > baz **ve** Selection ann_log_growth ≥ Step 3 V2 Selection ann_log_growth (`phase15_step3_results.json:selection.chosen_taker1x`). İkisi birden tutmazsa kural kill edilir ve v2'ye girmez.
