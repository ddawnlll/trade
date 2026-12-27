# Phase 16 Funding Toplama (Cash-and-Carry) Araştırma Raporu

**Tarih:** 2026-12-27 · **Ön kayıt:** `cash_carry_preregistration.md` (SHA-256: `a90b0d87...`) · **Nihai Karar:** **KILL**

## Başarısız Kapılar (Selection Tek Bakış — `H14_M10`, `w_cc = 0,30`)
1. **Tek başına net Sharpe ≥ 1,00 kapısı BAŞARISIZ:** Selection `cost_mult=1,0` net Sharpe = **`0,683`** (net getiri `+%0,35`, Max DD `%1,64`, 0 likidasyon).
2. **2× maliyette net getiri > %0 kapısı BAŞARISIZ:** Selection `cost_mult=2,0` net getiri = **`-%3,55`** (Sharpe `−3,882`, Max DD `%3,79`).
3. **Bootstrap anlamlılığı:** 14 günlük bloklu eşleştirilmiş bootstrap (B=2.000, seed=20261227) ile karışım − K1 2× Sharpe farkı `+0,0067`, %90 güven aralığı **`[−0,0100, +0,0188]`** (sıfırı içeriyor).

Ön kayıt kuralı gereği şartlardan ikisi tutmadığı için strateji **KILL** ile kapatıldı; yeni eşik veya varyant denenmedi.

## 1. Veri Kapsamı ve Mühür Doğrulaması
- **Spot verisi:** `data/cache/spot1h/` altındaki 1.050 aylık zip dosyası `spot_cache_manifest.sha256` ile hash'lendi ve `spot_panel_unsealed.parquet` (755.737 satır) olarak derlendi.
- **Mühür:** Maksimum zaman damgası `1702854000000` (`2023-12-17T23:00:00Z` < `2023-12-18T00:00:00Z`). Final dilimine hiçbir erişim yok.
- **Eksik spot çiftleri:** `top30_pit` içindeki 1.080 coin-ay çiftinin 1.050'si kapsandı (%97,2). Eksik 30 coin-ay yalnızca `1000`-ön ekli perp sembollerinden oluşuyor (`1000SHIBUSDT`, `1000PEPEUSDT`, `1000LUNCUSDT`, `1000FLOKIUSDT`); sıfır getiriyle doldurulmadı, evren dışı bırakıldı.
- **Muhasebe ve birim testleri (`tests/test_phase16_cash_carry.py`):** 4/4 GEÇTİ (iki bacak muhasebesi, fonlama işareti, `t+1` gecikmeli işlem, gelecekten veri sızmaması, mühür kesimi, PnL mutabakat hatası `< 1e-10 USDT`).

## 2. Pretrain 6-Kol Izgarası (`cash_carry_pretrain_results.json`)
| Kol | Tutma (gün) | `m` | 1× Sharpe | 1× Net Getiri | 1× Max DD | 2× Sharpe | 2× Net Getiri | Likidasyon | Mutabakat Hatası | Pretrain Kapısı |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `H7_M10` | 7 | 1,0 | 4,851 | +%18,46 | %3,67 | 1,590 | +%6,64 | 0 | `4,73e-11` | GEÇTİ |
| `H7_M15` | 7 | 1,5 | 4,796 | +%17,71 | %3,26 | 1,642 | +%6,50 | 0 | `6,91e-11` | GEÇTİ |
| **`H14_M10`** | **14** | **1,0** | **5,036** | **+%19,23** | **%3,52** | **1,854** | **+%7,72** | **0** | **`1,27e-11`** | **SEÇİLDİ** |
| `H14_M15` | 14 | 1,5 | 4,944 | +%18,75 | %3,66 | 1,696 | +%7,05 | 0 | `1,27e-11` | GEÇTİ |
| `H30_M10` | 30 | 1,0 | 3,128 | +%12,42 | %6,46 | −1,305 | −%5,85 | 0 | `6,91e-11` | ELENDİ (2× ≤ 0) |
| `H30_M15` | 30 | 1,5 | 3,941 | +%15,44 | %4,17 | −0,083 | −%0,42 | 0 | `1,20e-10` | ELENDİ (2× ≤ 0) |

**Pretrain karışım oranı seçimi (`H14_M10` + K1 2×, günlük korelasyon `0,0990`):**
- K1 2× tek başına: Sharpe `1,5558`, Max DD `%16,44`, Net `%83,14`
- `w_cc = 0,10`: Sharpe `1,6008`, Max DD `%14,90`
- `w_cc = 0,20`: Sharpe `1,6567`, Max DD `%13,35`
- **`w_cc = 0,30` (SEÇİLDİ):** Sharpe **`1,7280`**, Max DD **`%11,77`**

## 3. Selection Tek Bakış Sonuçları (`cash_carry_selection_eval.json`)
| Metrik / Kapı | Değer | Eşik | Durum |
|---|---|---|---|
| `H14_M10` 1× Net Sharpe | **0,683** | ≥ 1,00 | **BAŞARISIZ** |
| `H14_M10` 2× Maliyet Net Getiri | **−%3,55** | > %0 | **BAŞARISIZ** |
| K1 2× ile günlük korelasyon | −0,154 | < 0,30 | GEÇTİ |
| Karışım (%70 K1 2× + %30 `H14_M10`) Sharpe | 1,8041 (K1: 1,7974) | > K1 | GEÇTİ |
| Karışım Max DD | %10,19 (K1: %14,28) | < K1 | GEÇTİ |
| Karışım P30 (12 ay) | %0,04 (K1: %1,35) | < %5 | GEÇTİ |
| Bootstrap Sharpe farkı %90 GA (14g blok) | +0,0067 [`−0,0100`, `+0,0188`] | Sıfırı dışlamalı | Sıfırı içeriyor |

## 4. Ekonomik Yorum
Pretrain (2021–2022) yüksek boğa piyasası fonlaması içerdiği için 14 günlük spot-al/perp-sat stratejisi net `+%19,23` (Sharpe `5,04`) üretti. Selection (2022-10 – 2023-12) ise sıkışık ve düşük fonlamalı ayı/yatay rejimdi: 1× maliyette (spot 24 bp + perp ~18 bp gidiş-dönüş) fonlama geliri maliyeti ancak karşılayabildi (`+%0,35`), 2× maliyette ise `-%3,55` zarar yazdı. Korelasyon (`−0,154`) ve DD düşüşü gerçek olsa da, tek başına pozitif maliyet-dayanıklı getiri şartı sağlanmadığı için kural gereği **KILL** kararı verildi.
