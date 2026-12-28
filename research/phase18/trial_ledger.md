# Phase 18 — Deneme defteri (trial ledger)

Her `run_round` çağrısı **bir denemedir** (bkz. `lgbm.py` ve
`run_lgbm_rounds.py`). Kod deneme sayısını JSON çıktısına yazar; bu defter o
sayının insan-okur kopyasıdır. Yeni deneme eklenirse buraya ve JSON'a birlikte
işlenir; silme/azaltma yoktur.

## Issue #9 — LightGBM kıyası (2026-12-28)

| # | Deneme | Kol | Tur (sınama yılı) | Deneme türü | Sonuç (1x Sharpe) |
|---|---|---|---|---|---|
| 1 | `no_oi_r1` | OI kapalı | 1 (2022) | lgbm_run_round | -2.2454 |
| 2 | `no_oi_r2` | OI kapalı | 2 (2023) | lgbm_run_round | -0.1801 |
| 3 | `no_oi_r3` | OI kapalı | 3 (2024) | lgbm_run_round | -1.0570 |
| 4 | `with_oi_r1` | OI açık | 1 (2022) | lgbm_run_round | -1.9587 |
| 5 | `with_oi_r2` | OI açık | 2 (2023) | lgbm_run_round | +0.3949 |
| 6 | `with_oi_r3` | OI açık | 3 (2024) | lgbm_run_round | -1.4081 |

- Toplam deneme: **6** (`lgbm_results.json` → `n_trials=6`); toplam LightGBM
  fit'i: **18** (her denemede 3 seed: 11, 12, 13; `n_lgbm_fits=18`).
- Sıfırıncı deneme (sayacı artırmaz): donmuş K1 v2 baseline aynı panel üzerinde
  yeniden koşıldı; birleşik Sharpe 1.4880458191662016 (1x) / 1.1688686800909127
  (2x maliyet) — Phase 17 referansıyla birebir. Bkz. `k1v2_baseline_2022_2024.json`.
- Sızıntı düzeltmesi koşudan önce yapıldı ve eski küpler silindi; hatalı
  attachment ile hiçbir deneme kaydedilmedi (bkz. `lgbm_results.json` →
  `branches.*.rounds.*.detail` ve testler
  `test_minute_day_attachment_is_next_day`,
  `test_oi_daily_attachment_is_next_day_real_store`).
