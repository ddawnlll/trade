# Phase 17 — 2024 Tek Seferlik Sınav Raporu (Donmuş K1 2× ve K1 v2 2×)

**Tarih (UTC):** 2026-12-27 · **Ön kayıt SHA-256:** `a3deb4a85e463edd234ac30001d1c98164556625436db9493b1fed14d24ec0b0` (`2026-12-27T14:35:47Z`, 2024 verisi açılmadan önce kilitlendi)
**Ham çıktı:** `research/phase17/exam_2024_results.json` · **Durum:** Tek seferlik koşu tamamlandı, değiştirilmez.

> **Önceden yazılmış yorum bandı:** Sharpe ≥ 1,0 → **"destekliyor"** · 0,0 ≤ Sharpe < 1,0 → "zayıf" · Sharpe < 0,0 → "başarısız".

## 1. Ana Sonuçlar (`2023-12-18 00:00Z` – `2024-12-31 23:00Z`, 10.000 USDT, `top30_pit`)
| Strateji | 1× Net PnL | Aylık Bileşik | 1× Sharpe (14g Blok %90 GA) | Max DD | P30 (12 ay) | Maliyet (Mutlak Brüt Payı) | 2× Maliyet Net / Sharpe | En İyi Coin Çıkarılınca (1×) | Likidasyon | Yorum Bandı |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| **K1 2×** (`k1_c3_house_static_2x`) | **+$3.100,01 (+%31,00)** | **+%2,18** | **1,142** [`−0,317`, `+2,264`] | %18,29 | %3,20 | $1.514,52 (%32,82) | +$1.111,02 / 0,532 | +$2.521,29 (`BNBUSDT` hariç, SR 0,964) | 0 | **destekliyor** |
| **K1 v2 2×** (`k1v2_adaptive_carry_2x`) | **+$4.978,11 (+%49,78)** | **+%3,29** | **1,692** [`+0,312`, `+2,733`] | **%12,91** | **%0,31** | **$1.025,19 (%17,08)** | **+$3.760,13 / 1,361** | **+$3.741,01** (`BNBUSDT` hariç, SR 1,345) | 0 | **destekliyor** |

*Not:* K1 2×'in 14 günlük bloklu bootstrap %90 aralığı sıfırı içerirken (`[−0,317, +2,264]`), K1 v2 2×'in %90 aralığı (`[+0,312, +2,733]`) sıfırın tamamen üzerindedir. Her iki strateji de daha önce hiç görülmemiş 2024 döneminde 1× ve 2× maliyette pozitif getiri, 0 likidasyon ve P30 < %5 sağlamıştır. En çok kazandıran coin (`BNBUSDT`) tamamen evrenden çıkarıldığında dahi ikisi de güçlü biçimde pozitiftir.

## 2. Aylık Getiri Dökümü (2024 Sınavı, 1× Maliyet)
| Ay | K1 2× | K1 v2 2× | Fark (v2 − K1) |
|---|---:|---:|---:|
| 2023-12 *(336s)* | +%5,18 | +%5,26 | +0,08 pp |
| 2024-01 | −%7,72 | −%4,52 | +3,20 pp |
| 2024-02 | +%10,84 | +%11,07 | +0,23 pp |
| 2024-03 | +%5,30 | +%5,65 | +0,35 pp |
| 2024-04 | +%3,28 | +%5,72 | +2,44 pp |
| 2024-05 | −%6,02 | −%5,41 | +0,61 pp |
| 2024-06 | +%5,27 | +%4,68 | −0,59 pp |
| 2024-07 | +%2,60 | +%1,57 | −1,03 pp |
| 2024-08 | +%0,26 | +%0,43 | +0,17 pp |
| 2024-09 | +%0,57 | +%3,31 | +2,74 pp |
| 2024-10 | −%7,65 | −%6,03 | +1,62 pp |
| 2024-11 | +%13,58 | +%17,24 | +3,66 pp |
| 2024-12 | +%4,28 | +%4,48 | +0,20 pp |

## 3. Temmuz–Aralık 2020 *(AZ COİNLİ DÖNEM UYARISI)*
> **Uyarı:** `2020-07` ayında 24, `2020-08` ayında 25 uygun coin vardır (30'dan azdır; modern coinlerle doldurulmamıştır). Bu dönem ilk kez görülmüş olup düşük çeşitlendirme nedeniyle ayrı değerlendirilmelidir.

| Strateji | 1× Net PnL | Aylık Bileşik | 1× Sharpe (14g Blok %90 GA) | Max DD | P30 | Maliyet (Payı) | 2× Net / Sharpe | En İyi Coin Çıkarılınca | Yorum Bandı |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| K1 2× | +$3.309,54 (+%33,10) | +%4,84 | 2,156 [`+0,281`, `+3,952`] | %10,16 | %0,34 | $953,96 (%22,37) | +$2.293,46 / 1,595 | +$2.229,21 (`BTCUSDT` hariç) | destekliyor |
| K1 v2 2× | +$2.998,99 (+%29,99) | +%4,43 | 2,041 [`+0,266`, `+3,595`] | %8,93 | %0,23 | $617,89 (%17,08) | +$2.308,07 / 1,642 | +$1.883,39 (`BTCUSDT` hariç) | destekliyor |

## 4. Teknik Not
Modal uzak dönüş nesnesinde bir `numpy.float64` değeri yerelde `numpy` kurulu olmadığı için deserialize edilemedi; ancak `run_exam_2024` Modal volume üzerinde `exam_2024_results.json` dosyasını zaten başarıyla yazıp commit etmişti. Dosya doğrudan `modal volume get` ile indirildi; 2024 sınavı **hiçbir şekilde ikinci kez koşulmadı**.
