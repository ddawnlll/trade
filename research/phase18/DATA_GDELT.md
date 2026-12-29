# Phase 18 — GDELT haber verisi: bir aylık pilot (issue #7)

Durum: **PİLOT TAMAM, ÖNERİ: BIRAK.** Ekim 2024'ün 2.976 on-beş-dakikalık
GKG dosyası akış hâlinde işlendi (17,45 GB zip → 54,0 GB ham metin),
yalnızca kriptoyla ilgili satırlar saklandı: **21.005 eşleşme**, 216 coin,
10.728 günlük satır (coin × gün × {sayı, ton ortalaması, ton std}). Elle
bakılan 100 eşleşmede doğruluk **%82**, reddedilen 100 yakın-kaçışta
doğruluk **%99** (round-2 düzeltmesiyle; bkz. bölüm 4). Tam indirmenin
fiyatı ucuz (aşağıda); pahalı olan atıf doğruluğu ve sinyal değeri,
ucuzluk değil. Hiçbir veri `2025-01-01` ve sonrası için indirilmedi,
okunmadı ya da yazılmadı ("Mühür" bölümü).

Kod: `src/trade/data/gdelt_news.py` · Pilot: `research/phase18/pilot_gdelt.py`
· Denetim: `research/phase18/audit_gdelt_lib.py` · Ölçüm:
`research/phase18/gdelt_pilot_summary.json` +
`gdelt_pilot_daily.csv.gz` + `gdelt_pilot_audit.csv` · Testler:
`tests/test_phase18_gdelt.py` (ağsız).

## 1. Kaynak ve kullanım koşulları (kaynağından okundu)

GDELT Global Knowledge Graph 2.1, 15 dakikalık dosyalar,
`https://data.gdeltproject.org/gdeltv2/YYYYMMDDHHMMSS.gkg.csv.zip`
(27 sütun, sekme-ayrılmış; kod kitabı V2.1, 2015-02-19). Koşullar
`https://gdeltproject.org/about.html#termsofuse` ("Terms of Use",
2026-12-28'de kaynaktan okundu):

> "all datasets released by the GDELT Project are available for unlimited and unrestricted use for any academic, commercial, or governmental use
> of any kind without fee**" … "You may redistribute, rehost, republish,
> and mirror any of the GDELT datasets in any form. However, any use or
> redistribution of the data must include a **citation** to the GDELT
> Project and a link to this website."

Yani lisans kapısından **geçer** (ticari kullanım serbest, atıf şart).
Kapsam sınırı: bu izin GDELT'in kendi alanlarını (URL, ton, temalar, …)
kapsar; URL'lerin işaret ettiği yayıncı makalelerinin haklarını vermez —
pilot makaleleri hiç çekmez, yalnızca GDELT satırını saklar. Ton,
GDELT'in kendi `V15Tone` ortalamasıdır (pozitif − negatif); metni hazır
bir dil modeline okutmadık (DESIGN §4 kural 3).

Manifest ölçümü (yayıncının kendi `masterfilelist.txt`'i, mühür-öncesi
girişler): **340.384 dosya, 2,58 TB zip**, ilk slot `20150218230000`,
son mühür-öncesi slot `20241231234500`. Satır şekli (canlı manifestte
doğrulandı): üç alan — `<boyut> <md5> <url>` — ve GKG girişi yalnızca
url `….gkg.csv.zip` son ekiyle tanınır; bozuk bir GKG satırı sessizce
atlanmaz, hata verir (`parse_manifest_lines`). Yıllara göre (zip
baytı): 2015: 30.140 dosya / 273 GB · 2016: 35.092 / 403 GB · 2017:
34.050 / 348 GB · 2018: 34.048 / 311 GB · 2019: 35.029 / 259 GB · 2020:
32.551 / 216 GB · 2021: 34.430 / 187 GB · 2022: 35.035 / 165 GB · 2023:
34.875 / 214 GB · 2024: 35.134 / 204 GB.

Para hesabındaki Modal CPU ücretleri **kaynaklıdır** (önceki
0,13/0,52 USD/sa rakamları DESIGN §8'e yanlış atfedilmiş kaynaksız
plan varsayımlarındı; DESIGN §8 yalnızca GPU ücretlerini listeler —
A100 2,69 / H100 4,29 USD/sa). Gerçek ücretler
`scripts/modal_run.py`'deki yayınlanmış birim fiyatlarından,
`modal.com/pricing`'den (2026-12-28'de okundu): çekirdek başına
0,0000131 USD/sn + GiB başına 0,00000222 USD/sn. `kos` konteyner
boyutlarıyla (normal 4 çekirdek/16 GiB, big 8 çekirdek/64 GiB):
normal **0,316512 USD/sa**, big **0,888768 USD/sa**.

## 2. Tam indirmenin tahmini (acceptance 1)

Ölçülen pilot verimi (Modal, `--big`, 8 süreç): 17.451 MB zip / 391 sn =
**44,6 MB/sn** uçtan uca (indir + aç + ayrıştır + eşle); ham/zip oranı 3,10.

| Kalem | Değer |
|---|---|
| Tam arşiv (zip) | 2,58 TB |
| Ham metin (×3,10) | ~8,0 TB |
| Akış süresi (44,6 MB/sn) | **~16 saat** |
| Para (normal konteyner, 0,316512 USD/sa — kaynaklı, bkz. üstte) | **~5,1 USD** |
| Para (big konteyner, 0,888768 USD/sa — kaynaklı) | **~14,3 USD** |
| Arşivdiski (zip saklanırsa) | 2,58 TB |
| Süzülmüş korpus (pilot hızı: 21.005 satır/ay) | ~2,0M satır ≈ 100 MB parquet |

Para ve süre ucuzdur; sorun diskte değil doğrulukta (bölüm 4). Not:
tahmin, 2024 temposuyla ölçülmüştür; 2015–2019 dosyaları daha büyüktür
(yukarıdaki yıl tablosu), manifest toplamı bunu zaten içerir.

## 3. Pilot eşleşmesi ve sembol karışıklığı

Eşleme kuralı: coin adı/ticker'ı tam kelime olarak (URL + kaynak +
kuruluşlar + `V21AllNames` + başlığın yaşadığı `V2ExtrasXML` içinde),
**artı** kripto bağlamı (`cryptocurrency|bitcoin|ethereum|blockchain|
crypto|token|exchange|defi|nft|web3|…`) eşleşmenin 120 karakter
içindeyse — çıplak ticker'lar (LINK, NEAR, ONE, SOL, OP, AI, HIGH, …)
bağlamsız hiç geçmez; tam proje adları (`chainlink`, `near protocol`,
`theta network`) ve `bitcoin`/`ethereum` tek başına geçer. 1–2 harfli
ticker'lar ve `TOKEN` taranmaz (haber metninde kullanılamazlar).
Konaklama 255 coin (Ekim 2024'te aktif 258'den, dışlananlar düşüldü);
216 coin en az bir makale aldı, 31 coin 31 günün ≥28'inde vardı.

En çok eşleşenler (makale sayısı / ortalama ton): BTC 5.216 (%+0,04) ·
OP 1.721 · AVAX 1.673 · ETH 1.625 · XRP 884 · SOL 749 · AI 665 · ONE 529.
Belirsiz semboller: LINK 283 makale (ton +1,69) · NEAR 77 (+0,83) ·
ONE 529 (+1,26) · SOL 749 (+1,75) · OP 1.721 (+0,85) · HIGH 217 (−3,56)
· DASH 31 · SAND 31 · ATOM 50 · BAT 30. Yani çıplak kelime karışıklığı
bağlam kapısıyla büyük ölçüde kesildi; kalan hata başka yerden geliyor
(bölüm 4).

![Pilot: coin başına makale sayısı, Ekim 2024](figures/issue-7-coverage.png)

## 4. Elle bakılan 100 eşleşmede doğruluk (acceptance 2)

Dürüst sınır: "elle bakma" burada başlık+URL üzerinde **yazılı el
kuralıyla** sınıflandırma (insan okuması değildir); 200 dava
`gdelt_pilot_audit.csv`'de durur (`search_name` dahil), insan yeniden
yargılayabilir. Sonuç (round-2 kuralı):

| | n | doğru | oran |
|---|---:|---:|---:|
| Tutulan eşleşmeler | 100 | 82 | **%82** |
| Reddedilen yakın-kaçışlar | 100 | 99 | **%99** |

Round 1'de %52/%90 raporlanmıştı; ikisi de yanlış etiketti ve
round-2'de düzeltildi. Eski kural iki yönde de hatalıydı: eşleşen
coinin kendi adı/fiyat şablonu ("GMX Trading Down 14.7% This Week
(GMX)", "EOS 1-Day Trading Volume Tops $42.97M") "trading/volume"
ekosistem listesinde olmadığı için yanlış-pozitif sayılıyordu
(48 "yanlış"ın 34'ü), ters yönde başka coinin makalesi ("XRP price
prediction" → ONDO etiketi, "Alice Cooper" → ALICE) genel kripto
kelimesi geçtiği için doğru sayılıyordu. Yeni kural (`about_coin`)
yalnızca **eşleşen coine atıf**ı sayar: `$TICKER`, `(TICKER)`
parantezi, fiyat/sendikasyon şablonu veya proje haberi bağlamıyla
birlikte gelen coinin kendi adı/tam proje adı. `V21AllNames`/org
alanları artık sayılmaz — başka coin adlarının sızdığı yer tam
orasıydı.

Kalan 18 yanlış-pozitifin anatomisi (düzeltilmiş etiketlerle):

- **Yanlış-coin atfı (8) + İngilizce çarpışma (1: "Ripple Road" → XRP):** makale başka bir coin hakkında, eşleşen
  coin yalnızca bağlam penceresine girmiş — "XRP price prediction"
  (ONDO), "Grayscale … DOGE" (MANA), "UFO Gaming (UFO)" (SUPER),
  "My DeFi Pet (DPET)" (ALPHA), "district0x … (DNT)" (JOE),
  "Kusama (KSM)" (DOT), "Next Cryptocurrency … Turbo, Jito, Lido DAO"
  (PENDLE), "Tribe … (TRIBE)" (TURBO). Bunlar eşleşme kuralının
  komşuluk penceresinden geçer; başlıkta eşleşen coin yoktur.
- **Genel kripto yuvarlamaları (4):** başlık hiçbir coini adlandırmaz
  — "Cryptos Slip Ahead Of PCE Data" (ETH), "Why Crypto Prices
  Soared" (FTM), "Best Practices For Securing Your Crypto Assets"
  (RONIN), "Dubai's Ultimate Blockchain Event" (ROSE). Satır kripto
  bağlamından geçer ama coin-bazında haber değildir.
- **İngilizce kelime çarpışmaları (3):** "Alice Cooper" (ALICE),
  "Hardy Says Boundaries in Music …" (HOT), "Lina Khan" (LINA).
- **Diğer (2):** OP spor yazısı (Dansby Swanson), SEI "Nibiru Chain"
  (başka zincir).

Reddedilen 100 yakın-kaçışın yalnızca 1'i yanlış-reddi:
PEOPLE ("working people"). "Not" kelimesi NOT coiniyle eşleşmez
(NOT/NOTCOIN sembolü zaten taranmadığı için bu aile kullanılamaz).
Yani reddetme tarafı çok temiz (%99), tutma tarafı %82.

![Denetim: tutulan ve reddedilenlerde doğruluk](figures/issue-7-audit.png)

## 5. Öneri: BIRAK (acceptance 3)

**Bırak** — bu hâliyle coin-bazında haber sinyali olarak. Düzeltilmiş
gerekçe: tutulan eşleşmelerin **%18'i coin hakkında değildir** ve
hata coin × güne eşit yayılmaz; yanlış-coin atfı ve genel-kripto
yuvarlamaları belirli coinlerin sayı/tonunu şişirir (OP ve ONE,
ETH'den çok "haber" üretir; genel yuvarlamalar her coine aynı
bitişik gürültüyü ekler). %82, `%90` barajımızın altında kalır ve
hatalar başlıkta görünmediği için yalnızca başlık-düzeyinde varlık
bağlama (entity linking) ile giderilebilir — bağlam penceresi
genişletilerek değil. Tam indirme ucuz (~16 saat, ~5–14 USD,
kaynaklı ücrete göre) ama ucuzluk değeri kurtarmaz; kısıtlı bir
BTC/ETH/SOL piyasa-geneli sayacı temizdir ama zaten modeldeki
fear/greed ve Wikipedia ilgisiyle örtüşür — ek değer göstermez.
Yeniden bakış şartı: başlıkta varlık doğrulayan bir bağlayıcı + aynı
denetimde ≥%90 tutma doğruluğu. O zamana dek EVENT yığınının
`news_*` kolonları `missing` işaretli kalır (DESIGN §5).

## 6. Mühür: `2025-01-01` ve sonrası indirilmez, okunmaz

- Her slot URL'i `gkg_url()` içinde `YYYYMMDDHHMMSS` damgası
  mühür-kontrolünden geçtikten **sonra** kurulur; `>= 2025-01-01`
  damgası `SealedDateError` verir, istek yapılmaz (test:
  `test_slot_urls_refuse_sealed_stamps`, casus fetch hiç çağrılmaz).
- `iter_month_slots` pencereyi istekten önce doğrular; manifest taraması
  da `20241231234500`'da keser, mühürlü girişler hiçbir yere sayılmaz.
- Pilot deposunda en büyük slot `20241031234500`, günlük çerçevede en
  büyük `event_ms` 2024-10-31'dir; gecikme tam 1 gündür
  (`available_ms = event_ms + 1 gün`), yani Ekim'in haberi Kasım'a
  ancak ertesi gün görünür — karar anından sonrası modele giremez.

## 7. Yeniden çalıştırma

```
kos --big python research/phase18/pilot_gdelt.py --start 2024-10-01 --end 2024-10-31 --workers 8
PATH=/home/quant/venv/bin:$PATH kos python scripts/make_issue7_figures.py
python -m pytest tests/test_phase18_gdelt.py -q
```

## Kabul durumu (issue #7)

- [x] **Tam indirmenin süre, disk ve para tahmini** — Bölüm 2:
  2,58 TB zip (~8,0 TB ham), ~16 saat akış, ~5,1 USD (normal) /
  ~14,3 USD (big), kaynaklı Modal CPU ücretleriyle, süzülmüş korpus
  ~100 MB. Manifestten + ölçülen
  44,6 MB/sn verimden.
- [x] **Elle bakılan 100 eşleşmede doğruluk oranı** — Bölüm 4:
  tutulan 82/100 (%82), reddedilen 99/100 (%99);
  `gdelt_pilot_audit.csv` (200 dava, başlık+URL ile).
- [x] **'Devam' veya 'bırak' önerisi** — **Bırak** (bölüm 5), mühür
  bölüm 6'da ve testlerle (`test_slot_urls_refuses_sealed_stamps`).

## Bilerek yapılmayanlar / dürüst notlar

- Denetim insan okuması değil, başlık+URL üzerindeki yazılı el
  kuralıdır; davalar dosyadadır, yeniden yargılanabilir. Round-2
  düzeltmesi atıfı eşleşen coine bağlar (sendikasyon fiyat
  şablonları artık doğru sayılır); kalan hata sınıfları bölüm 4'tedir.
- Ton, GDELT'in `V15Tone` ortalamasıdır; dil/ülke ayrımı pilot'ta yok.
- Coin evreni Ekim 2024 aktif kümesidir; eski yıllara genişletirken
  evren pencereye göre yeniden kurulmalıdır.
- `news_dispersion` türetmesi pilot'ta yok (ton std saklanır; dağılım
  çağıranda hesaplanır).
