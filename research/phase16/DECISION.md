# Phase 16 Karar Özeti (DECISION)

**Tarih:** 2026-12-27 · **Doğrulama:** `verify_phase16.py` · **Final Dilimi:** **MÜHÜRLÜ** (`2023-12-18 – 2026-11-30`)

## Başarısız Kapılar (Önce Bunlar)
1. **Funding toplama (cash-and-carry) stratejisi — KILL:** Pretrain kazananı `H14_M10` (14 gün tutma, `m=1,0`, `w_cc=0,30`), tek seferlik donmuş Selection bakışında iki zorunlu kapıdan kaldı:
   - Tek başına 1× net Sharpe = **`0,683`** (eşik `≥ 1,00` — **BAŞARISIZ**; net getiri `+%0,35`).
   - 2× maliyette net getiri = **`-%3,55`** (eşik `> %0` — **BAŞARISIZ**).
   - 14 günlük bloklu eşleştirilmiş bootstrap ile karışım − K1 2× Sharpe farkı `+0,0067`, %90 GA `[−0,0100, +0,0188]` (sıfırı içeriyor). Kural gereği yeni eşik veya varyant denenmedi.
2. **Modal paper cron erişimi — HTTP 451 Bölge Engeli:** Modal konteynerinden `GET https://fapi.binance.com/fapi/v1/exchangeInfo` isteği Binance tarafından `HTTP 451` ile reddedildi (`binance_access_check.json`). Bölge engeli aşılmaya çalışılmadı; Modal cron kurulmadı. Yerel `launchd` dosyası (`research/phase16/com.trade.phase16.paper.plist`) hazırlandı ve kurulum için kullanıcı onayını bekliyor.

## Geçen Kapılar ve Teslimatlar
- **Paper kod paritesi (GEÇTİ):** `k1_c3_house_static_2x` izin listesine eklendi; 0,49'luk sinyal farkı ve 7 yön tersliğinin kök nedenleri (saatlik fonlama ileri-doldurma + `1,5 × interval_h` bayatlama sınırı, adaptif `w_carry` evreni, boşluk toleransı, tier spread/kayma ve stop/CPPI sırası) giderildi. Açık dönemlerin **tüm 1.078 uygun 00:00 UTC barında** (64.170 coin-gün çifti) her iki strateji için maks. ağırlık farkı **`6,93e-13`** (≤ `1e-6`), maks. miktar farkı **`0,0` stepSize**, yön farkı **`0`**, tek taraflı sembol **`0`**.
- **Mühür kapısı ve arşiv (GEÇTİ):** Eski 27 Aralık paper kaydı silinmeden `data/paper/archive_2026-12-27/` altına arşivlendi. Kod `2027-01-04 01:05 UTC` öncesi her canlı adımı reddeder (`ref_ms` `01:00 UTC`'ye sabitlenir; tüm canlı sorgular `startTime >= 2026-12-01 00:00 UTC` ile sınırlıdır). İlk canlı adım henüz atılmamıştır; 4 Ocak öncesi canlı dry-run yapılmamıştır.
- **Bağımsız motor — NautilusTrader 1.231.0 (GEÇTİ):** Modal CPU imajında `tests/test_nautilus_bridge.py` atlanmadan geçti (`1 passed, 0 skipped`). K1 2× (7.279 fill) PnL farkı **`%0,0076`** (`6967,85` vs `6967,32` USDT), K1 v2 2× (5.505 fill) PnL farkı **`%0,0063`** (`6379,60` vs `6379,19` USDT) — ikisi de `≤ %0,1` kapısının çok altında; komisyon farkı **`0,00 USDT`**.
- **Modal bütçesi:** Toplam harcama **~0,07 USD** (limit 10,00 USD); boşta çalışan uygulama yok.

## Bağlayıcı Beyanlar
- **K1 2× ile K1 v2 2× arasında kazanan ilan edilmemiştir.** K1 v2 "daha düşük maliyetli alternatif" olarak konumlanır; iki strateji 4 Ocak 2027'den itibaren paper'da yan yana izlenecek ve **3 ay dolmadan yorumlanmayacaktır**.
- **Funding cash-and-carry kaynağı KILL ile kapanmıştır.**
- **Final dilimi (`2023-12-18 – 2026-11-30`) mühürlüdür; Final'i açma kararı yalnızca kullanıcıya aittir.**
- **Kullanıcı onayı beklenen tek eylem:** Hazır yerel `launchd` dosyasının (`research/phase16/com.trade.phase16.paper.plist`) `~/Library/LaunchAgents/` altına kopyalanıp yüklenmesi.
