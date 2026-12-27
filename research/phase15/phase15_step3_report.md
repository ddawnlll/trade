# Phase 15 Step 3 Report — Bant Genişletme, Parçalı Rebalance, Emir-Büyüklüğü Kayması

**Prereg:** `phase15_step3_preregistration.md` (SHA-256 `9D100346…`, koşu öncesi kilitli) · **Sonuç JSON:** `phase15_step3_results.json`
**Taban:** Step 2 seçimi (2×, CPPI kapalı). Src değişiklikleri: `config.py` (`exec_slice_frac`, `CostConfig.size_slip_*`), `risk/costs.py` (büyüklük kayması, coef=0'da birebir eski model), `portfolio/sizing.py` (`apply_exec_slice`), `engine/backtest.py` (dilime zorunlu çıkışlar dahil değil; maliyet çağrılarına notional).

## Pretrain ekranı (2× taban)
| Varyant | %/ay | Sharpe | P30 | Toplam maliyet | Maliyet payı* |
|---|---:|---:|---:|---:|---:|
| V0 baz (κ4, slice1) | +%3,09 | 1,58 | %3,36 | $3.546 | %30,9 |
| V1 bant (κ12) | +%3,26 | 1,65 | %2,50 | $3.262 | %27,5 |
| **V2 bant+parça (κ12, %50 dilim) — SEÇİLDİ** | +%3,32 | 1,76 | %1,55 | $2.160 | **%19,5** |
| V3 +büyüklük kayması (coef=1) | +%3,32 | 1,76 | %1,56 | $2.175 | %19,6 |

\*Maliyet payı = (fees+spread+slip) / price_pnl.

## Selection (seçilen tek bakış + taker_2x stres senaryoları)
| Koşu | %/ay | Sharpe | Maliyet | Maliyet payı |
|---|---:|---:|---:|---:|
| V2 taker_1x (seçilen) | +%3,52 | 1,74 | $1.233 | **%19,6** |
| V2 taker_2x stres | +%2,78 | 1,41 | $2.337 | %39,8 |
| V0 taker_1x | +%3,92 | 1,84 | $2.219 | %27,8 |
| V0 taker_2x stres | +%2,67 | 1,30 | $4.054 | %56,2 |

## Yorum
- **Maliyet hedefi tuttu:** Seçilen konfigürasyonda maliyet payı %27,8 → %19,6 (pretrain'de %30,9 → %19,5); taker_2x altında kâr korundu (+%2,78/ay) ve stres altında V0'ı geçti (+%2,67). Bitti kriteri sağlandı.
- **Dürüst takas:** Taker_1x brütünde V2, V0'ın gerisinde (+%3,52 vs +%3,92) — dilimleme toparlanma girişlerini geciktiriyor. Kazanç maliyet sigortası olarak geldi: maliyetler iki katına çıkarsa V2 daha dayanıklı.
- **Büyüklük kayması (V3) fark yaratmadı:** coef=1 ile maliyet yalnızca +$15 (share %19,5→%19,6) — $10k hesapta emir büyüklükleri referansın ($100k) çok altında olduğu için model bu ölçekte etkisiz; mekanizma src'de duruyor (büyük hesapta/asimetrik ölçekte devreye girer), V2'ye dahil edilmedi.
- Bant doyumu: κ12'de buffer çarpanı sizing clip'i (0,40) tavanına dayanıyor; κ4→12 genişlemesi pratikte ~1,9× bant demek.

**Adım 3 bitti sayılması:** Maliyet payı düştü ✓, taker_2x'te kâr kaldı ✓. Devam tabanı: V2 (κ12, dilim %50, CPPI kapalı, 2×).
