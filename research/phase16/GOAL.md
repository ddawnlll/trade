# Phase 16 Goal: temiz paper kıyası + funding toplama (cash-and-carry)

## Amaç
1. K1 2× (`k1_c3_house_static_2x`) ile K1 v2 2× (`k1v2_adaptive_carry_2x`) stratejilerini paper'da doğru ve yan yana çalıştırmak.
2. K1'den bağımsız yeni bir getiri kaynağını sınamak: spot al, perp sat, funding topla.
3. Yeni işlem kodunu bağımsız motorda (NautilusTrader) doğrulamak.

Yüksek PnL ve düşük düşüş hedeftir, ama goal'ün bitmesi için olumlu sonuç şart değildir. Kurala uygun KILL geçerli bir bitiştir.

## Başlangıç durumu
| Selection, $10.000, taker_1x | Aylık | Sharpe | Max DD | P30 |
|---|---|---|---|---|
| K1 2× | +%3,80 | 1,82 | %15,7 | %0,8 |
| K1 v2 2× | +%3,54 | 1,77 | %14,5 | %0,6 |

- v2'nin K1'den iyi olduğu kanıtlanmadı. v2 "daha düşük maliyetli alternatif" diye anılır.
- Phase 15 günlük baz geri dönüş stratejisi KILL. Yeniden açılmaz, ayarı değiştirilmez.

## Değişmez kurallar
- **Final mühürlü:** 2023-12-18 00:00 UTC ile 2026-11-30 23:59 UTC arası indirilmez, okunmaz, raporlanmaz. Bu perp, spot, funding, premium, Modal ve paper için geçerlidir. Aylık arşiv zorunlu olarak Aralık 2023'ü içeriyorsa mühürlü satırlar okuyucuda hemen atılır ve bu test edilir.
- **Selection bir kez:** Ayarlar yalnızca Pretrain'de seçilir. Tanı ve maliyetsiz koşular da Selection bakışı sayılır. Her bakış `research/phase16/selection_ledger.md` dosyasına yazılır.
- **Ön kayıt:** Her deney koşudan önce yazılır ve SHA-256 ile kilitlenir. Eşikler sonradan gevşetilmez.
- **K1 ve v2 parametreleri donmuştur.** Yeni K1 varyantı, kaldıraç artışı veya büyük model eğitimi yok.
- **Gerçek emir yok:** `LIVE_ORDERS_DISABLED=True` kalır. API anahtarı istenmez, yalnızca herkese açık veri okunur.
- Mevcut kullanıcı değişiklikleri silinmez veya geri alınmaz. Commit ve push yapılmaz.

## Compute: Modal CLI
- Sistemdeki `modal` komutu kullanılır (1.7.1, `.venv` içinde değil). Önce `modal --version` ve `modal profile current` çalıştırılır. Token yazdırılmaz.
- Uygulama: `research/phase16/modal_app.py`, app adı `trade-phase16`, özel volume `trade-phase16`. Örnek: `research/phase14/run_phase14_looped_modal.py`.
- **GPU kullanılmaz.** İşler CPU'dur. Başlangıç ayarı: `cpu=2`, `memory=8192`, `timeout=900`, `max_containers=20`, `retries=1`. Bellek ihtiyacı smoke'ta ölçülür.
- İmaj Python 3.12 ve sabit paket sürümleri kullanır. Yalnızca `src/`, gerekli `research/` betikleri ve mühürsüz veri yüklenir. `.git`, `.venv`, anahtarlar ve paper state yüklenmez.
- Sıra: yerel küçük test, sonra `modal run research/phase16/modal_app.py --stage smoke`, sonra tam koşu.
- Smoke, K1 2× (6967,85) ve v2 2× (6379,60) Selection PnL'lerini 0,01 USDT toleransla tekrar üretmeli. Bu, sonucu bilinen donmuş ayarların doğrulamasıdır ve deftere öyle yazılır. Tutmazsa tam koşu başlamaz.
- Bağımsız işler `.starmap()` ile dağıtılır: tüm günlerin paritesi, Pretrain ızgarası, bootstrap parçaları, maliyet stresleri. Her işin sabit seed'i ve kendi çıktı dosyası olur; tekrar çalışınca tamamlananlar atlanır.
- Toplam Modal bütçesi **10 USD**. Her aşamadan önce tahmin, sonra gerçekleşen süre `modal_cost_log.md` dosyasına yazılır. Tahmini toplam 8 USD'yi geçerse durup kullanıcıya sorulur.
- Sonuçlar `modal volume get` ile indirilir ve hash'lenir. Yalnızca bu goal'ün başlattığı uygulamalar durdurulur.

## İş 1: Paper'ı düzelt
1. K1 2×'i paper izin listesine ekle. Bilinmeyen aileler açık hata vermeye devam etsin.
2. **Parite:** Aynı panel girdileri ve aynı başlangıç durumuyla paper ve backtest'i açık dönemlerin tüm uygun 00:00 UTC barlarında karşılaştır. Bu yalnızca kod paritesidir, performans raporlanmaz.
   - Sinyal, hedef ağırlık, işlem bandı, dilimleme, stop, cooldown, funding ve yuvarlama sonrası miktar karşılaştırılır.
   - Kabul: hedef ağırlık farkı en fazla 1e-6; miktar farkı en fazla bir `stepSize`; yön farkı ve tek tarafta kalan sembol sıfır.
   - Bilinen sorun: 32 günlük örnekte sinyal farkı bir coinde 0,49'a çıktı, 954 eşleşmenin 7'sinde yön tersti. Önce kök nedeni bul. Tolerans yalnızca medyana indirgenemez.
   - Evren seçimi (canlı 24s hacim, backtest aylık PIT) ayrı raporlanır, paritede aynı evren verilir.
3. **Zaman:** Backtest'in 00:00 barı 01:00 UTC'de kapanır. Günlük adım 01:05 UTC'de çalışır ve `ref_ms` 01:00 UTC'ye sabitlenir. Kaçan günler atlanmış olarak kaydedilir, geriye dönük işlem uydurulmaz.
4. **Mühür kapısı:** İlk adım **2027-01-04 01:05 UTC**. Kod daha erken adımı reddeder. Kline, funding ve premium sorguları `startTime >= 2026-12-01 00:00 UTC` ile sınırlanır, daha eski satırlar atılır. Yalnızca `limit` vermek yeterli değildir: 200 funding kaydı mühürlü döneme uzanır.
5. Mevcut `data/paper/` kayıtlarını silme; `data/paper/archive_2026-12-27/` altına taşı. İki strateji ayrı state ve ledger ile 10.000 USDT'den başlasın.
6. **Zamanlama:** `modal deploy` ile `trade-phase16-paper` uygulamasını kur: `modal.Cron("5 1 * * *")`, volume üzerinde state, atomik yazma, `max_containers=1`, her adım sonunda `volume.commit()`.
   - Önce Modal'dan yalnızca `exchangeInfo` erişimini dene. Binance bölge engeli (HTTP 451/403) dönerse engeli aşmaya çalışma; proxy veya bölge değiştirme yok. Bu durumda yerel `launchd` dosyasını hazırla ve kurmadan önce kullanıcıya sor.
   - Aynı anda iki zamanlayıcı çalışmaz.
7. Günlük kayıt: iki stratejinin equity'si, düşüşü, maliyeti, funding'i, pozisyonları, veri hataları, modellenen kayma ve emir defterinden ölçülen anlık spread.
8. 4 Ocak'tan önce canlı bar çekilen dry-run yapılmaz. Uçtan uca test sahte istemciyle yapılır.

## İş 2: Funding toplama araştırması
**Fikir:** Funding kalıcı olarak pozitifken spot al, aynı miktarda perp sat, funding'i topla. Spot açığa satılmaz; negatif funding'de pozisyon yoktur.

**Tasarım (ön kayda aynen girer):**
- Evren: o ayın `top30_pit` üyesi ve spot karşılığı olan coinler. Eksik spot çiftleri raporlanır, sıfır getiriyle doldurulmaz.
- Sinyal: yalnızca gerçekleşmiş funding'in 168 saatlik ortalaması. Günlük karar, işlem **bir sonraki saatlik barda**.
- Giriş: beklenen funding (ortalama × tutma süresi), gidiş-dönüş maliyetin `m` katını aşarsa. Çıkış: ortalama sıfırın altına inerse, coin evrenden çıkarsa veya risk sınırı aşılırsa.
- Pretrain ızgarası yalnızca 6 kol: tutma süresi {7, 14, 30 gün} × `m` {1,0; 1,5}. Eşit ağırlık, coin başına en fazla sermayenin %20'si.
- Sermaye: spot tutarı ve perp teminatı birlikte sayılır. Perp bacağı en fazla 2× kaldıraçlı. Getiri **toplam sermayeye** bölünür.
- Maliyet: spot 10 bp + 2 bp yarım spread, perp 5 bp + panel spread'i + kayma, her bacakta her işlem için. Stres: 2× maliyet. Maker varsayımı yok.
- Risk: saatlik mark-to-market, perp likidasyonu, baz açılması, funding yön değişimi ve delist modellenir.
- Testler: iki bacağın muhasebesi, funding işareti, gecikmeli işlem, gelecekten veri sızmaması, mühür, PnL mutabakatı (hata < 1e-6 USDT).

**Karar sırası:**
1. 6 kol yalnızca Pretrain'de koşulur. Aday: net Sharpe ≥ 1, 2× maliyette net getiri > 0, likidasyon 0 koşullarını sağlayanlardan en yüksek Sharpe'lı kol.
2. Aday yoksa **KILL**; Selection'a hiç bakılmaz.
3. Aday varsa K1 2× ile karışım oranı yalnızca Pretrain'de seçilir: sermayenin {%10, %20, %30}'u. K1'in payı buna göre küçülür, toplam sermaye %100'ü aşmaz.
4. Selection'a donmuş tek kol ve tek oranla **bir kez** bakılır. Geçme şartlarının tümü:
   - tek başına net Sharpe ≥ 1 ve 2× maliyette getiri > 0;
   - K1 2× ile günlük korelasyon < 0,30;
   - karışımın Sharpe'ı K1 2×'ten yüksek, Max DD'si düşük, P30 < %5;
   - 14 günlük bloklu eşleştirilmiş bootstrap ile Sharpe farkının %90 aralığı raporlanır. Aralık sıfırı içeriyorsa sonuç "umut verici, kanıtlanmadı" diye yazılır.
5. Şartlardan biri tutmazsa **KILL**. Yeni eşik veya varyant denenmez.

## İş 3: Bağımsız motor
- Modal imajında `nautilus_trader==1.231.0` ile K1 2× ve v2 2× fill'lerini yeniden oynat. PnL farkı ≤ %0,1 olmalı.
- `test_nautilus_bridge.py` Modal'da atlanmadan geçmeli. Kurulum mümkün değilse hata çıktısıyla "doğrulanmadı" yazılır, geçti sayılmaz.

## Teslimatlar (`research/phase16/`)
Ön kayıtlar ve hash'leri, Modal uygulaması, maliyet kaydı, `paper_parity_report.md`, `cash_carry_report.md`, `selection_ledger.md`, `verify_phase16.py`, `verification_report.md`, spot dosyaları için SHA-256 manifesti ve tek sayfalık `DECISION.md`. `docs/OZET.md` ve `README.md` güncellenir. Raporlar düz Türkçe olur; başarısız kapılar en üstte yazılır.

`DECISION.md` şunları açıkça söyler: K1 ile v2 arasında kazanan ilan edilmedi; funding kaynağı geçti mi, KILL mi; Final'i açma kararı kullanıcıya aittir. Paper kıyası 3 ay dolmadan yorumlanmaz.

## Bitti sayılması
1. Tüm testler geçer; her atlamanın gerekçesi yazılıdır.
2. Paper paritesi yukarıdaki toleransları tüm günlerde sağlar.
3. Zamanlayıcı kuruludur (veya bölge engeli kanıtlı, `launchd` dosyası kullanıcı onayını bekliyordur) ve 4 Ocak öncesi adımı reddettiği test edilmiştir. İlk canlı adımın beklenmesi gerekmez, atılmış gibi de yazılmaz.
4. Funding araştırması kurala uygun GEÇTİ veya KILL sonucuyla kapanmıştır.
5. NautilusTrader sonucu geçti ya da kanıtlı "doğrulanmadı" olarak raporlanmıştır.
6. `verify_phase16.py` sayıları rapordan okumakla yetinmez, ham çıktılardan yeniden hesaplar.
7. Final mühürlüdür, Modal harcaması 10 USD altındadır, bu goal'e ait boşta çalışan uygulama kalmamıştır (kurulu paper cron'u hariç).

Parite sağlanamazsa toleransı gevşetme; nedenini, etkilenen gün ve coinleri raporlayıp kullanıcıya sor.
