# Phase 17 — K1 v3 Yıl Yıl İlerleyen Test Raporu (12 Kol)

**Tarih (UTC):** 2026-12-27 · **Ön kayıt SHA-256:** `a3deb4a85e463edd234ac30001d1c98164556625436db9493b1fed14d24ec0b0`
**Ham çıktı:** `research/phase17/walkforward_raw_results.json` · **Nihai Karar:** **v3 KILL** (Final test adayı: **K1 2×**, `k1_c3_house_static_2x`)

> **Veri hijyeni uyarısı:** 2021–2023 dönemi önceki fazlarda çok kullanıldı; 2024 ise bu fazın Aşama 2 sınavında görüldü. Bu yıl yıl ilerleyen test "temiz dış-örneklem kanıt" diye sunulmaz.

## Başarısız Kapılar (Önce Bunlar)
- **Kapı 1 — BAŞARISIZ:** Birleşik sınama (2022–2024) Sharpe'ı K1 2×'ten **ve** K1 v2 2×'ten yüksek olmalıydı.
  - Gerçekleşen: **v3 `1,4674`** > K1 2× `1,3270`, **ancak < K1 v2 2× `1,4880`** (**−0,0206 eksik**).
- **Bootstrap anlamlılığı:** 14 günlük bloklu eşleştirilmiş bootstrap (B=2.000, seed=20261227) ile `v3 − K1` Sharpe farkı **`+0,1404`**, %90 güven aralığı **`[−0,1093, +0,3538]`** (sıfırı içeriyor).
- Ön kayıt kuralı gereği tek bir kapı dahi tutmadığı için **v3 KILL** ile kapatıldı; yeni kol denenmedi. Final test paketi adayı **`K1 2×`** kaldı.

## 1. Tüm 6 Ön Kayıtlı Kapının Özeti
| # | Kapı | Ölçülen Değer | Durum |
|---:|---|---|---|
| 1 | Birleşik sınama Sharpe'ı > K1 ve > v2 | v3 `1,4674` vs K1 `1,3270`, **v2 `1,4880`** | **BAŞARISIZ** |
| 2 | Üç yılın en az ikisinde Sharpe > K1 | 2022: `0,724 < 0,909`, 2023: `2,157 > 1,952`, 2024: `1,472 > 1,018` (**2/3**) | GEÇTİ |
| 3 | Birleşik Max DD ≤ K1 ve Aylık getiri ≥ K1 | DD `%17,33 ≤ %18,23` ve Aylık `+%2,71 ≥ +%2,54` | GEÇTİ |
| 4 | P30 < %5, 2× maliyet getiri > 0, likidasyon = 0 | P30 `%1,27`, 2× `+%107,96`, Liq `0` | GEÇTİ |
| 5 | En çok kazandıran coin (`SOLUSDT`) çıkarılınca birleşik getiri > 0 | **+$13.911,11 (+%139,11)**, SR `1,341` | GEÇTİ |
| 6 | Son v3 ayarı K1 veya v2'nin aynısı değil | `V2_E2_on` ≠ `F_E1_off`, ≠ `V2_E2_off` | GEÇTİ |

## 2. Zorunlu Kol Paritesi (Izgara Öncesi)
- `F_E1_off` vs `k1_c3_house_static_2x` (eski Selection): `6967,8518` vs `6967,8518` (`Δ = 0,0`) — **GEÇTİ**
- `V2_E2_off` vs `k1v2_adaptive_carry_2x` (eski Selection): `6379,5972` vs `6379,5972` (`Δ = 0,0`) — **GEÇTİ**

## 3. Yıl Yıl Seçimler ve Birleşik Sınama (2022–2024, Her Yıl Nakitle Başlar)
**S-modu `fund_mag` dilimleri (yalnızca ilgili eğitim penceresinden):**
- `train_r1` (`2020-07..2021-12-24`): q25=`0,000442`, q75=`0,001505` (542 gün) → **Seçilen: `S_E2_on`** (`SR=2,986`, `TO=24,85`)
- `train_r2` (`2020-07..2022-12-24`): q25=`0,000296`, q75=`0,000954` (907 gün) → **Seçilen: `V2_E2_on`** (`SR=2,036`, `TO=24,72`, 0,10 eşitlik kuralıyla en düşük devir)
- `train_r3` (`2020-07..2023-12-24`): q25=`0,000290`, q75=`0,000805` (1.272 gün) → **Seçilen: `V2_E2_on`** (`SR=2,065`, `TO=27,27`, 0,10 eşitlik kuralıyla en düşük devir)
- `full_dev` (`2020-07..2024-12-31`): q25=`0,000288`, q75=`0,000762` (1.645 gün) → **Son v3 ayarı: `V2_E2_on`** (`SR=1,947`, `TO=27,47`)

| Strateji | 1× Sharpe | Aylık Bileşik | 1× Birleşik Getiri | Max DD | P30 | 2× Birleşik Getiri / SR | 2022 SR | 2023 SR | 2024 SR | Liq | DSR (K=900) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| v3 (yıl yıl) | 1,4674 | +%2,71 | +%161,75 | **%17,33** | **%1,27** | +%107,96 / 1,144 | 0,724 | **2,157** | 1,472 | 0 | %24,73 |
| K1 2× (`F_E1_off`) | 1,3270 | +%2,54 | +%147,03 | %18,23 | %2,55 | +%61,33 / 0,778 | **0,909** | 1,952 | 1,018 | 0 | %17,85 |
| **K1 v2 2× (`V2_E2_off`)** | **1,4880** | **+%2,86** | **+%176,26** | %19,35 | %1,34 | **+%117,99 / 1,169** | 0,826 | 2,100 | **1,490** | 0 | — |

## 4. Tüm 12 Kol — Tüm Geliştirme Dönemi (`2020-07-01` – `2024-12-31`)
| Kol | 1× Sharpe | 1× Aylık | Max DD | P30 | Devir (rt/yıl) | 2× Sharpe | 2× AnnLogG | Uygun |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `S_E2_on` | 1,987 | +%3,77 | %17,69 | %0,34 | 27,54 | 1,658 | +0,366 | Evet |
| `S_E2_off` | 1,960 | +%3,91 | %18,00 | %0,68 | 28,81 | 1,629 | +0,377 | Evet |
| `V2_E2_on` *(son seçim)* | 1,947 | +%3,68 | %19,67 | %0,42 | 27,47 | 1,636 | +0,360 | Evet |
| `V2_E2_off` *(K1 v2)* | 1,923 | +%3,81 | %19,70 | %0,65 | 28,72 | 1,607 | +0,371 | Evet |
| `V2_E1_on` | 1,846 | +%3,47 | %18,03 | %0,97 | 43,7 | 1,286 | +0,270 | Evet |
| `F_E2_on` | 1,820 | +%3,45 | %19,88 | %0,46 | 26,6 | 1,515 | +0,334 | Evet |
| `F_E2_off` | 1,781 | +%3,53 | %19,76 | %0,82 | 27,9 | 1,476 | +0,340 | Evet |
| `V2_E1_off` | 1,771 | +%3,47 | %18,27 | %1,51 | 45,1 | 1,187 | +0,255 | Evet |
| `S_E1_on` | 1,769 | +%3,32 | %18,50 | %1,14 | 42,2 | 1,214 | +0,252 | Evet |
| `F_E1_on` | 1,692 | +%3,20 | %18,02 | %1,05 | 42,7 | 1,151 | +0,241 | Evet |
| `S_E1_off` | 1,690 | +%3,30 | %18,87 | %1,90 | 43,6 | 1,116 | +0,237 | Evet |
| `F_E1_off` *(K1 2×)* | 1,620 | +%3,19 | %18,27 | %1,72 | 44,0 | 1,059 | +0,227 | Evet |

## 5. Dürüst Ek Gözlem (Kuralı Değiştirmez)
Kural gereği v3 KILL olmuş ve Final paketi adayı **K1 2×** kalmıştır. Bununla birlikte veriler açıkça şunu göstermektedir:
- **E2 işlem paketi** (`kappa_b=12`, `%50` dilim, CPPI kapalı) tüm carry ve vol kombinasyonlarında E1'den üstün çıkmış, devir hızını ~44'ten ~27'ye düşürerek 2× maliyet altında getiriyi neredeyse ikiye katlamıştır (`+%118` vs `+%61`).
- Donmuş **K1 v2 2× (`V2_E2_off`)**, hem 2024 sınavında (`SR 1,692` vs `1,142`) hem de 2022–2024 birleşik testte (`SR 1,488` vs `1,327`) K1 2×'in önündedir; bu nedenle `com.trade.phase16.paper` altında **K1 2× ve K1 v2 2×'in yan yana canlı paper takibi** özellikle değerlidir.
