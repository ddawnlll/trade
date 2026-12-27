# Phase 17 Deneme Defteri (`trial_ledger.md`)

**Kümülatif DSR deneme sayısı tahmini:** `862` (Phase 0–14) + `20` (Phase 15) + `6` (Phase 16 cash-and-carry) + `12` (Phase 17 v3 kolları) = **`900`**.

| # | Zaman (UTC) | İşlem / Koşu | Dönem | Tür | Not |
|---|---|---|---|---|---|
| 1 | 2026-12-27T14:35:47Z | `phase17_preregistration.md` SHA-256 | — | Ön kayıt kilidi | `a3deb4a8...` — 2024 verisi açılmadan önce |
| 2 | 2026-12-27T15:06Z | `modal_app.py --stage smoke` | Eski Selection + v3 örtüşme | Doğrulama | K1 2×=6967,8518, v2 2×=6379,5972; 2022-10..2023-09 örtüşme <%1 |
| 3 | 2026-12-27T15:12Z | `modal_app.py --stage exam_2024` | `2023-12-18..2024-12-31` + `2020 H2` | **Tek seferlik sınav** | K1 2× SR=1,142, v2 2× SR=1,692 (ikisi de "destekliyor") |
| 4 | 2026-12-27T15:15Z | `modal_app.py --stage walkforward` | 12 kol × 7 pencere (84 iş) | Yıl yıl ilerleyen test | `train_r1→S_E2_on`, `train_r2→V2_E2_on`, `train_r3→V2_E2_on`, `full_dev→V2_E2_on` |
| 5 | 2026-12-27 | `modal_app.py --stage ex_best_coin` | 2022–2024 birleşik | Sağlamlık testi | `SOLUSDT` tamamen çıkarılarak v3 |
| 6 | 2026-12-27 | `modal_app.py --stage nautilus` | Eski Selection (`K1 2×`) | Bağımsız motor | `nautilus_trader==1.231.0` fill yeniden oynatma |
