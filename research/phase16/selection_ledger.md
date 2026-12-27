# Phase 16 Selection Access Ledger

Her Selection dilimi (2022-10-12 00:00 UTC – 2023-12-17 23:00 UTC) erişimi bu deftere kaydedilir.
Final dilimi (2023-12-18 00:00 UTC – 2026-11-30 23:59 UTC) kesinlikle mühürlüdür ve hiçbir aşamada açılmaz.

| # | Zaman (UTC) | İşlem / Betik | Kapsam | Amaç / Tür |
|---|---|---|---|---|
| 1 | 2026-12-27T09:35Z | `modal_app.py --stage smoke` | Selection (K1 2x, K1 v2 2x) | Sonucu bilinen donmuş ayarların tekrar-üretim doğrulaması (yeni parametre seçimi yok) |
| 2 | 2026-12-27T09:37Z | `modal_app.py --stage parity` | Selection 431 gün (K1 2x, K1 v2 2x) | Yalnızca kod paritesi (sinyal/ağırlık/miktar karşılaştırması; performans raporlanmaz) |
| 3 | 2026-12-27T09:37Z | `modal_app.py --stage nautilus` | Selection (donmuş K1 2x, K1 v2 2x, P1 E6) | Bağımsız motor (`nautilus_trader==1.231.0`) fill yeniden oynatma doğrulaması |
| 4 | 2026-12-27T09:38Z | `modal_app.py --stage cash_carry_selection --arm H14_M10 --mix 0.30` | Selection (donmuş tek kol `H14_M10`, tek oran `w_cc=0,30`) | Funding cash-and-carry tek seferlik nihai Selection değerlendirmesi |
