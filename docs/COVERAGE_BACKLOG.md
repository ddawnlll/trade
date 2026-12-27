# Coverage backlog (issue taslakları)

Ölçüm: 27 Aralık 2026, `src/trade` satır coverage'ı **%65** (6.898 satırın 2.382'si hiç çalışmıyor). Tüm testler geçti; eksik artefakt veya `nautilus_trader` nedeniyle 5 atlama var.

**Güncelleme (27 Aralık 2026):** 1–7. maddelerin testleri yazıldı (`tests/test_coverage_*.py`), 1. maddedeki funding hatası düzeltildi (`FUNDING_FETCH_LIMIT = 1000`). Toplam coverage %72. 8. madde: Nautilus testi geçici kurulumla yerelde geçti, paket projeye eklenmedi. Tek komut: `.venv/bin/python scripts/run_coverage.py`. Aşağıdaki yüzdeler ilk ölçümdür.

Açık kalan iki davranış:
- İstemci 418/429/451 dahil her hatayı en fazla 3 kez deniyor ve `Retry-After` okumuyor. Testler yalnızca denemenin sınırlı olduğunu ve hatanın yutulmadığını doğrular.
- Motor 10 günden uzun kapalı kalırsa funding penceresi (240 saat) aradaki ödemelerin tamamını kapsamaz.

Sıra yüzdeye göre değil, hatanın paper sonucunu bozma riskine göredir.

## 1. [bug, P0] Saatlik funding'li coinlerde en yeni 40 saat kayboluyor
- **Yer:** `src/trade/engine/paper.py`, `fund_start = ref_ms - 240h` ve `fetch_funding_rates(limit=200)`.
- **Neden:** Binance `startTime` verilince pencerenin **en eski** `limit` kaydını döndürüyor (canlı uçta doğrulandı). Coin 200 saatten uzun süredir saatlik funding ödüyorsa 240 kaydın son 40'ı gelmez.
- **Etki (sentetik veriyle ölçüldü):** Sinyal 168 yerine 128 saat görür. Son 24 saatin 24 funding ödemesi de hesaba girmez, hata kaydı da oluşmaz.
- **Kapsam:** 27 Aralık'ta 15 coin saatlikti. Bakılan 4 tanesinde son 10 günün kayıt sayısı 200'ün altındaydı; yani hata şu an gizli, koşul oluşunca ortaya çıkar.
- **Bitti:** Önce hatayı gösteren test yazılır (sahte istemci `startTime` + `limit` davranışını taklit eder), sonra limit pencereyi kapsar. 4 ve 8 saatlik coinlerin sonucu değişmez.

## 2. [test, P0] Canlı veri istemcisi: `data/binance_public.py` %21
- Ağ kullanmadan, sahte HTTP yanıtıyla: sembol filtreleri, lot/min-notional okuma, bozuk bid/ask, kapanmamış mumun atılması, `startTime` öncesinin atılması, boş yanıt.
- Yeniden deneme: şu an 418, 429 ve 451 dahil her hata yeniden deneniyor ve `Retry-After` okunmuyor. İstenen davranış testle sabitlenir.
- **Bitti:** en az %95 ve testlerde sıfır gerçek ağ isteği.

## 3. [test, P1] Backtest'in felaket yolları: `engine/backtest.py` %82
- Hiç çalışmayan satırlar: likidasyon (231–248, 278–282, 409–413), devre kesicinin pozisyon kapatması (453–456), marj kalmayınca ret (598–601), sıfırlanma (677–681).
- **Bitti:** Her yol küçük bir sentetik panelle tetiklenir; bakiye korunumu hatası < 1e-6.

## 4. [test, P1] Risk ve mühür korumaları
- `risk/stops.py` %87: net tavanın **short ağırlıklı** tarafı (158–163) hiç test edilmemiş.
- `risk/breaker.py` %86: sonlu olmayan bakiye (39–40) ve elle sıfırlama.
- `data/splits.py` %82: NaT, bool, `datetime64`, saat dilimli ve belirsiz zaman damgaları.
- **Bitti:** `risk/` ve `splits.py` en az %98.

## 5. [test, P1] Paper motorunun hata yolları: `engine/paper.py` %93
- Funding/premium isteği düşünce, defter fiyatı yokken, BTC verisi yokken ve marj tükenince (1021–1023) ne olduğu.
- **Bitti:** Her durumda beklenen davranış ve `fetch_errors` kaydı test edilir.

## 6. [test, P2] CLI: `cli.py` %0
- `paper-step`, `backtest`, `check-exchange`, `verify-parity` komutları sahte motor ve istemciyle; desteklenmeyen strateji reddedilir.

## 7. [chore, P2] Tek komutla coverage ve düşüş engeli
- Test dosyaları 4 paralel işle koşar (ölçülen süre ~20 sn). Coverage düşerse komut hata verir.
- GitHub CI'da yalnızca veri paneli gerektirmeyen testler koşabilir; panel repoda yok.

## 8. [chore, P3] `engine/nautilus_bridge.py` yerelde %0
- `nautilus_trader` yerelde kurulu değil; test Phase 16'da Modal'da geçti. Yerel yüzde bu dosya için yanıltıcıdır.

**Bilerek dışarıda:** elenmiş RL/Transformer modülleri (`house_rl_transformer`, `cross_asset_mtf`, `c3_house_ppo`, `daily_mtf`, `large_rl_transformer`). Açık satırların çoğu burada, ama paper bunları kullanmıyor.

## Ajan döngüsü
1. Sıradaki en yüksek öncelikli **tek** issue'yu al, ayrı branch aç.
2. Testi yaz. Kod hatası çıkarsa önce başarısız testi göster, sonra düzelt.
3. Tüm testleri ve coverage'ı koş. Düzeltmeyi geçici olarak geri alınca test kırılmalı; kırılmıyorsa test işe yaramıyordur.
4. PR aç ve dur. Birleştirme insanındır. Aynı anda en fazla 2 açık PR.
5. Backlog bitince **dur**, yeni iş uydurma.

**Yasak:** strateji parametresi, eşik veya parity referansı değiştirmek; `research/` ön kayıtlarına dokunmak; mühürlü veriyi okumak; test geçsin diye toleransı gevşetmek, test silmek veya atlamak; `LIVE_ORDERS_DISABLED` değerini değiştirmek.
