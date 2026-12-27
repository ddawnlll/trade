# Phase 17 Goal: yeni veri bölünmesi ve K1 v3

## Amaç
1. Geliştirme verisini Temmuz 2020 – Aralık 2024'e genişletmek.
2. Donmuş K1 2× ve v2 2×'i, daha önce görülmemiş 2024 döneminde bir kez sınamak.
3. Az sayıda önceden yazılmış seçenekten K1 v3'ü yıl yıl ilerleyen testle seçmek.
4. 2025–2026 mühürlü testi için tek adaylı donmuş paket hazırlamak. **Test bu goal'de açılmaz.**

Hedef daha yüksek getiri ve daha düşük düşüştür. v3'ün K1'i geçememesi de geçerli bir sonuçtur.

## Yeni veri bölünmesi (UTC)
| Dönem | Kullanım |
|---|---|
| 2020-01-01 – 2020-06-30 | Yalnızca ısınma |
| 2020-07-01 – 2024-12-31 | Geliştirme (yeni Pretrain) |
| 2025-01-01 | Boşluk, mühürlü |
| 2025-01-02 – 2026-11-30 | Final test, mühürlü |
| 2026-12-01 ve sonrası | Yalnızca canlı paper |

Kullanıcı 2023-12-18 – 2024-12-31 döneminin açılmasını onayladı. Bu geri alınamaz ve yalnızca aşağıdaki sırayla yapılır. Eski Selection artık geliştirme verisidir.

## Değişmez kurallar
- **Mühür:** 2025-01-01 – 2026-11-30 arası fiyat, funding, premium veya spot verisi indirilmez, okunmaz, raporlanmaz. Phase 0 sayımının bu dönemin hacim ve listeleme üst verisini okuduğu raporda belirtilir; o bilgi v3'te kullanılmaz.
- **Ön kayıt:** Aşağıdaki sınav ve v3 kuralları koda dökülür, SHA-256 ile kilitlenir. Kilit **2024 verisi açılmadan önce** atılır. Sonradan kol, eşik veya kapı değiştirilmez.
- K1 ve v2 parametreleri donmuştur. Kaldıraç 2×, hedef oynaklık %24 ve `g_max=2` sabittir.
- Model eğitimi, GPU, stop ayarı taraması ve yeni sinyal ailesi yoktur. Kapanmış baz ve funding stratejileri yeniden açılmaz.
- `LIVE_ORDERS_DISABLED=True`. API anahtarı istenmez.
- Mevcut değişiklikler, eski panel ve eski raporlar korunur. Commit ve push yapılmaz.

## Compute: Modal CLI
- Sistemdeki `modal` komutu; app ve özel volume adı `trade-phase17`; kod `research/phase17/modal_app.py`. Örnek: `research/phase16/modal_app.py`.
- Yalnızca CPU: `cpu=2`, `memory=8192`, `timeout=1800`, `max_containers=20`, `retries=1`. Yeni panel daha büyük olduğu için bellek smoke'ta ölçülür.
- Sıra: yerel test, `--stage smoke`, sonra tam koşu. Bağımsız işler `starmap` ile dağıtılır; sabit seed, işe özel çıktı dosyası, tamamlananı atlama.
- Bütçe **10 USD**. Tahmin 8 USD'yi geçerse durup kullanıcıya sor. Süre ve tutar `modal_cost_log.md` dosyasına yazılır. Token yazdırılmaz.
- Arşiv kaynağı `data.binance.vision`. Modal'dan erişim engellenirse aşmaya çalışma; mühürsüz ayları yerelde indirip volume'a yükle.

## Aşama 1: Veri ve mühür
1. Bölünmeyi sürümlü yap. Eski sınırlar varsayılan kalsın; yeni sınırlar yalnızca açıkça `split_version="v3"` istenince geçerli olsun. Sınırlar hem `src/trade/data/splits.py` hem `research/pipeline/splits.py` içinde var; tek kaynağa bağla.
2. v3 okuyucusu iki kilitli olsun: 2025-01-01 ve sonrası her zaman reddedilir; 2023-12-18 – 2024-12-31 ise ön kayıt hash'i doğrulanmadan reddedilir.
3. Yeni paneli `data/panel_v3/` altına kur. `data/unsealed_panel/` değişmez. `research/phase2/build_unsealed_dataset.py` içindeki sabit yıllar ve sınırlar parametre olur.
4. Evren her ay yalnızca geçmiş veriyle seçilen ilk 30 coindir. Sonradan listeden çıkan coinler dahil edilir. 30'dan az uygun coin olan aylar raporlanır, bugünkü coinlerle doldurulmaz.
5. İndirilenler Binance `.CHECKSUM` dosyalarıyla doğrulanır. Eksik ay, funding ve premium kapsaması coin ve ay bazında raporlanır.
6. **Doğrulama:** 2021-01 – 2023-12-17 ortak satırları eski panelle karşılaştır. Eski panelde K1 2× = 6967,85 ve v2 2× = 6379,60 USDT, 0,01 toleransla üretilmeli. Yeni panelde aynı dönem PnL farkı %1'i geçerse nedeni bulunmadan ilerleme.

## Aşama 2: 2024 sınavı (bir kez)
- Ön kayıt kilitlendikten sonra K1 2× ve v2 2×, hiçbir değişiklik olmadan 2023-12-18 – 2024-12-31 döneminde koşulur: 10.000 USDT, `top30_pit`, 1× maliyet, ayrıca 2× maliyet stresi.
- Raporlanacaklar: aylık getiri, Sharpe ve 14 günlük bloklu bootstrap ile %90 aralığı, Max DD, P30, maliyet payı, aylık sonuçlar, en çok kazandıran coin çıkarılınca sonuç.
- Önceden yazılan yorum: Sharpe ≥ 1 "destekliyor"; 0–1 "zayıf"; < 0 "başarısız". Sonuç ne olursa olsun `exam_2024_report.md` dosyasına yazılır ve değiştirilmez.
- Teknik hata çıkarsa ilk sonuç saklanır, hata ve düzeltme ayrı raporlanır. Kötü sonuç hata sayılmaz.
- Temmuz–Aralık 2020 de ilk kez görülür; ayrı satırda, "az coinli dönem" uyarısıyla raporlanır.

## Aşama 3: K1 v3 seçimi
**Toplam 12 kol: 3 × 2 × 2. Başka kol yok.**

| Boyut | Seçenekler |
|---|---|
| Carry payı | **F:** sabit %50. **V2:** donmuş v2 kuralı. **S:** funding gücü düşükse %25, ortaysa %50, yüksekse %75 |
| İşlem paketi | **E1:** K1 (`kappa_b=4`, tam işlem, K1 CPPI). **E2:** v2 (`kappa_b=12`, %50 dilim, CPPI kapalı) |
| Oynaklık düzeltmesi | **Kapalı.** **Açık:** çarpan = `clip(0,24 / son 30 günün gerçekleşen yıllık oynaklığı, 0,5, 1,0)`; yalnızca azaltır, 30 gün dolmadan 1'dir |

- S kuralının funding gücü v2'deki `fund_mag` ölçüsüdür. Alt ve üst eşik, yalnızca ilgili eğitim döneminin %25 ve %75 dilimidir.
- `F+E1+Kapalı` K1'i, `V2+E2+Kapalı` v2'yi birebir üretmelidir. Bu test geçmeden ızgara koşulmaz.

**Yıl yıl ilerleyen test:**

| Tur | Ayar seçimi | Sınama |
|---|---|---|
| 1 | 2020-07 – 2021-12 | 2022 |
| 2 | 2020-07 – 2022-12 | 2023 |
| 3 | 2020-07 – 2023-12 | 2024 |

- Eğitim ile sınama arasında 7 günlük boşluk vardır; boşluk eğitimin sonundan düşülür. Her sınama yılı nakitle başlar.
- Seçim kuralı: eğitimde P30 < %5 ve 2× maliyette büyüme > 0 olanlardan en yüksek Sharpe. Fark 0,10'dan azsa daha düşük işlem hacimli kol. Uygun kol yoksa K1.
- Sınama yılları birleştirilir ve aynı günlerdeki K1 2× ve v2 2× ile karşılaştırılır.
- Son v3 ayarı, aynı kuralla tüm geliştirme döneminde seçilir.
- 2021–2023 eskiden çok kullanıldı, 2024 de sınavda görüldü. Bu test "temiz kanıt" diye sunulmaz.

**v3'ün K1'in yerini alması için tüm kapılar geçilmeli:**
1. Birleşik sınama Sharpe'ı K1 ve v2'den yüksek.
2. Üç yılın en az ikisinde Sharpe K1'den yüksek.
3. Birleşik sınamada Max DD K1'den düşük veya eşit, aylık bileşik getiri K1'den düşük değil.
4. P30 < %5; 2× maliyette birleşik getiri > 0; likidasyon 0.
5. En çok kazandıran coin tamamen çıkarılınca birleşik getiri hâlâ pozitif.
6. Son v3 ayarı K1 veya v2'nin aynısı değil.

14 günlük bloklu eşleştirilmiş bootstrap ile v3−K1 Sharpe farkının %90 aralığı ve güncel deneme sayısıyla DSR raporlanır. Aralık sıfırı içeriyorsa v3 "umut verici, kanıtlanmadı" diye anılır.

Kapılardan biri tutmazsa **v3 KILL** ve test adayı K1 2× kalır. Yeni kol denenmez.

## Aşama 4: Bağımsız doğrulama ve donmuş paket
- Kazanan aday NautilusTrader 1.231.0 ile Modal'da yeniden oynatılır; PnL farkı ≤ %0,1.
- v3 geçerse paper kodu desteklenir ve tüm geliştirme günlerinde hedef ağırlık farkı ≤ 1e-6, miktar farkı ≤ 1 `stepSize` olur. v3 yeni zamanlayıcı oluşturmadan ayrı deftere eklenmeye hazır bırakılır; K1 ve v2 paper kıyası değişmez.
- `FINAL_TEST_PACKAGE.md`: tek aday, kod ve veri hash'leri, tek koşuluk komut, önceden yazılmış başarı ölçütleri ve yaklaşık 1,9 yıllık testin Sharpe belirsizliği (%90 için kabaca ±1,2). Final açma kodu varsayılan olarak kapalıdır; açma kararı kullanıcıya aittir.

## Paper zamanlayıcısı
- Mac'te `com.trade.paperdaily` kurulu: 03:05 TRT = 00:05 UTC. Backtest'in 00:00 mumu o saatte kapanmamıştır. Phase 16'nın doğru işi 04:05 TRT = 01:05 UTC'dir.
- Yalnızca kullanıcı `/goal` metninde izin verdiyse: eski işi durdur, plist dosyasını silmeden `data/paper/archive_launchd/` altına taşı, `com.trade.phase16.paper` işini kur. İkisi birlikte çalışmaz. İlk adımın 2027-01-04'ten önce reddedildiği doğrulanır. İzin yoksa dokunma, raporla.

## Teslimatlar (`research/phase17/`)
Ön kayıt ve hash, `DATA_VERSION_V3.md`, kapsama raporu, `exam_2024_report.md`, `walkforward_report.md`, ham sonuçlar, `trial_ledger.md`, `modal_cost_log.md`, `verify_phase17.py`, `verification_report.md`, `FINAL_TEST_PACKAGE.md`, `DECISION.md`. `docs/OZET.md` ve `README.md` güncellenir. Raporlar düz Türkçedir; başarısız kapılar en üsttedir.

## Bitti sayılması
1. Tüm testler geçer; atlamaların gerekçesi yazılıdır. Eski panel sonuçları değişmemiştir.
2. v3 paneli, kapsama raporu ve iki kademeli mühür testleri tamamdır.
3. 2024 sınavı ön kayıttan sonra bir kez koşulmuş ve raporlanmıştır.
4. 12 kollu yıl yıl test tamamlanmış, v3 kurala göre GEÇTİ veya KILL olmuştur.
5. Kazanan aday bağımsız motorda doğrulanmış, final paketi hazırlanmış, final **açılmamıştır**.
6. `verify_phase17.py` temel sayıları ham getirilerden yeniden hesaplar ve ön kaydın 2024 verisinden önce kilitlendiğini zaman damgası ve hash ile kontrol eder.
7. Modal harcaması 10 USD altındadır ve bu goal'e ait çalışan uygulama kalmamıştır.

Bir şart sağlanamazsa kuralı gevşetme; nedeni raporlayıp kullanıcıya sor.
