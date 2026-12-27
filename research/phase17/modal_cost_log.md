# Phase 17 Modal Cost Log

Toplam bütçe limiti: **10,00 USD** (tahmini toplam 8,00 USD'yi geçerse kullanıcıya sorulur).
Hesaplama birimi: CPU-only (`cpu=2` → `~0,000044 USD/konteyner-sn`; `cpu=4, mem=16GiB` → `~0,000088 USD/konteyner-sn`).

| Aşama | Zaman (UTC) | Tahmini Maliyet | Gerçekleşen Süre (Duvar / ~k-sn) | Gerçekleşen Tahmini Maliyet (USD) | Kümülatif (USD) | Not |
|---|---|---:|---|---:|---:|---|
| build_v3 #1 (1d dl + tek konteyner) | 2026-12-27T14:43–14:53Z | ~0,08 USD | 600 sn / ~900 k-sn | 0,040 | 0,040 | 9.548 `1d` zip `.CHECKSUM` OK; FUSE darboğazı iptal edildi |
| build_v3 #2 (paralel okuma + stream dl) | 2026-12-27T14:53–14:56Z | ~0,06 USD | 182 sn / ~950 k-sn | 0,042 | 0,082 | 10.506 stream zip `.CHECKSUM` OK + evren kuruldu |
| assemble_v3 #1 (strftime hatası) | 2026-12-27T14:56Z | ~0,01 USD | 19 sn / ~180 k-sn | 0,008 | 0,090 | `.dt.strftime` düzeltildi |
| assemble_v3 #2 (18 paralel konteyner) | 2026-12-27T14:57–15:05Z | ~0,08 USD | 507 sn / ~850 k-sn | 0,037 | 0,127 | `1.460.321` satır + `89.132` ısınma; RSS 1486 MiB |
| smoke | 2026-12-27T15:06Z | ~0,002 USD | 44 sn / 31 sn (RSS 4376 MiB) | 0,001 | 0,128 | Eski hedefler PASS; `2023-10..12` 4 yeni coin bulundu |
| patch_2022_gaps | 2026-12-27T15:08–15:10Z | ~0,008 USD | 157 sn / 157 sn | 0,007 | 0,135 | 600 günlük `1d` yama; `2022-03` 10 coin + `2022-05` `LTCUSDT` |
| exam_2024 | 2026-12-27T15:11–15:12Z | ~0,004 USD | 80 sn / 80 sn | 0,004 | 0,139 | K1 2× SR 1,142; v2 2× SR 1,692 (tek bakış) |
| walkforward (84 iş, starmap) | 2026-12-27T15:12–15:15Z | ~0,05 USD | 165 sn / ~850 k-sn | 0,037 | 0,176 | 12 kol × 7 pencere × {1x, 2x} |
| ex_best_coin (`SOLUSDT` hariç) | 2026-12-27T15:15–15:16Z | ~0,002 USD | 33 sn / 33 sn | 0,001 | 0,177 | +$13.911,11 (+%139,11), SR 1,341 |
| nautilus (`k1_c3_house_static_2x`) | 2026-12-27T15:16–15:17Z | ~0,006 USD | 122 sn / 111 sn (RSS 2812 MiB) | 0,005 | 0,182 | `1.231.0` PASS: %0,0076 PnL farkı, 0,00 fee farkı |

**Toplam tahmini Modal harcaması:** **~0,18 USD** (10,00 USD bütçenin %1,8'i; 8,00 USD eşiğinin çok altında). Boşta çalışan Modal uygulaması yoktur.
