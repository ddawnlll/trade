# Phase 16 Modal Cost Log

Toplam bütçe limiti: **10,00 USD** (tahmini toplam 8,00 USD'yi geçerse kullanıcıya sorulur).
Hesaplama birimi: CPU-only (`cpu=2`, `memory=8192` MiB), Modal CPU birim maliyeti ~0,0000131 USD/vCPU-sn + ~0,00000222 USD/GiB-sn ≈ **0,000044 USD/konteyner-sn** (~0,16 USD/konteyner-saat).

| Aşama | Zaman (UTC) | Tahmini Süre / Maliyet | Gerçekleşen Süre (Duvar / Konteyner) | Gerçekleşen Tahmini Maliyet (USD) | Kümülatif (USD) | Not |
|---|---|---|---|---:|---:|---|
| smoke | 2026-12-27T09:36Z | ~30 sn / ~0,002 USD | 15,0 sn / 15,0 sn (RSS 2153 MiB) | 0,0007 | 0,0007 | PASS: K1 2x=6967,8518 (Δ=0,0018), v2 2x=6379,5972 (Δ=0,0028) |
| check_binance_access | 2026-12-27T09:36Z | ~5 sn / ~0,0002 USD | 0,02 sn / ~5 sn | 0,0002 | 0,0009 | HTTP 451 bölge engeli kanıtlandı; cron kurulmadı |
| cash_carry_pretrain (starmap 12) | 2026-12-27T09:37Z | ~240 k-sn / ~0,011 USD | 25 sn / ~180 k-sn | 0,0080 | 0,0089 | 6 kol × {1x, 2x}; kazanan `H14_M10` (Sharpe 5,036) |
| cash_carry_selection (starmap 2) | 2026-12-27T09:38Z | ~40 k-sn / ~0,002 USD | 16 sn / ~30 k-sn | 0,0013 | 0,0102 | Tek bakış `H14_M10` → KILL (1x Sharpe 0,683; 2x -%3,55) |
| parity #1 (starmap 38) | 2026-12-27T09:38Z | ~400 k-sn / ~0,018 USD | 87 sn / ~480 k-sn | 0,0211 | 0,0313 | 34/38 geçti; 4 parçada 2s/4s fonlama bayatlama farkı bulundu |
| nautilus #1 (anahtar hatası) | 2026-12-27T09:40Z | ~180 sn / ~0,008 USD | 220 sn / 220 sn | 0,0097 | 0,0410 | `KeyError` (rapor anahtarı düzeltildi) |
| parity #2 (starmap 38, düzeltilmiş) | 2026-12-27T09:42Z | ~480 k-sn / ~0,021 USD | 84 sn / ~460 k-sn | 0,0202 | 0,0612 | **38/38 GEÇTİ:** 64.170 çift, maks. ağırlık Δ=`6,93e-13`, miktar Δ=`0,0` |
| nautilus #2 (1.231.0) | 2026-12-27T09:43Z | ~180 sn / ~0,008 USD | 153,2 sn / 153,2 sn (RSS 2808 MiB) | 0,0067 | 0,0679 | **GEÇTİ:** pytest 1/1 (0 atlama), K1 Δ=%0,0076, v2 Δ=%0,0063 |

**Toplam tahmini Modal harcaması:** **~0,07 USD** (10,00 USD bütçenin %0,7'si; 8,00 USD eşiğinin çok altında). Boşta çalışan Modal uygulaması yoktur.
