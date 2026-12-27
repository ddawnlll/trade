# Phase 15 Step 6 Pre-Registration — Spot-Perp Baz Arbitrajı

**Status:** LOCKED before any spot-basis Selection evaluation · **Lock date (UTC):** 2026-12-27
**Teşhis:** Trend ve carry birlikte kaybedebiliyor; gerçekten bağımsız kaynak lazım. Spot-perp baz (perp primi) bu adaydır.

## Veri (kilitli)
- Spot 1h klines (Binance Vision `data/spot/monthly/klines/{SYM}/1h/`), yalnızca `monthly_universe.parquet`'teki **top30_pit üye (sembol, ay) çiftleri** (1080 çift), unsealed pencere (≤2023-12 ayı; okuyucu ≥2023-12-18 satırlarını düşürür).
- Perp tarafı: mevcut rebuilt panel (`panel.close`, `funding_per_h`, tier spread).
- Baz: `basis_t = perp_close_t / spot_close_t − 1` (saatlik, hizalı barlarda).

## Strateji (kilitli tanım)
- Baz z-skoru: rolling 168h baz ortalaması/standart sapması (causal, aynı sembolün geçmişi).
- Günlük 00:00Z'de sinyal: z ≥ +thr → **kısa perp + uzun spot** (prim daralması beklentisi); z ≤ −thr → **uzun perp + kısa spot**; arada düz. Eşik ızgarası: thr ∈ {1,0; 1,5; 2,0}.
- Bacak getirileri 24s: spot bacağı ±spot_return, perp bacağı ∓perp_return; perp fonlama bacağı perp pozisyon işaretine göre panel `funding_per_h` toplamından.
- Maliyetler: spot taker %0,10/yan + perp %0,05/yan + spot half-spread 2bp + perp half-spread (panel tier, günlük ortalama) — pozisyon değişiminde birim notional üzerinden.

## Seçim ve kapılar (kilitli)
- Eşik **Pretrain'de** seçilir (Sharpe maksimizasyonu, maliyet sonrası).
- **ADVANCE kapısı:** Seçilen eşikte (i) maliyet-sonrası Sharpe ≥ 1 (seçim dönemi raporlanır; pretrain seçimiyle birlikte), (ii) K1 saatlik getirileriyle korelasyon < 0,60.
- İkisi de sağlanmazsa aday **KILL** edilir ve kanıtla kapatılır (spot indirme genişletilmez).
- Selection'a tek bakış: seçilen tek eşik konfigürasyonu.

## Bütçe
Selection'da bu adımda en fazla 1 traded satır (seçilen eşik). Toplam yeni traded ≤8 goal bütçesi korunur (kullanılan: Step 2'de 3 + Step 3'te 1 + Step 4'te 1 = 5; kalan 3).
