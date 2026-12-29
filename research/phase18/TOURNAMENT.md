# Phase 18 Turnuva Kolu — On Kayit (issue #16)

**Tarih:** 28 Aralik 2026 · **Durum:** Kosudan ONCE yazildi ve git'e ilk commit olarak
islenmistir; kosu sonuclari bu dosyaya eklenmez (sonuclar `tournament_eval.md`'dedir).
Sahip SHA-256 kilidini `preregistration_draft.md`'deki usulle ayrica uretir
(`sha256sum research/phase18/TOURNAMENT.md`); bu commit, metnin hicbir kosu
sonucundan once degismediginin kanitidir.

Bu dosya DESIGN.md bolum 7'deki turnuva kolunun kurallarini aynen kodlar:
en guclu ve en likit coinlerde sikisma sonrasi kirilim, ilk stop dar,
kazanan pozisyon trend bozulana kadar tasinir. K1'e stop eklenmez; bu ayri
bir stratejidir. Yalnizca CPU, 1x kaldirac, sanal hesap.

## 1. Sekiz varyant (kosudan once, tam liste)

Uch eksen: likit kumesi (TOP10/TOP30) x ilk stop (0,5x / 1,0x ATR) x cikis
(TRAIL: sabit hedef yok / TP3: 3R sabit hedef). Toplam 8; baska varyant kosulmaz.

| ID | Likidite kumesi | Ilk stop | Cikis |
|---|---|---|---|
| T16-TOP10-S05-TRAIL | rank_top30 1-10 | 0,5 x ATR24s | trail-only |
| T16-TOP10-S05-TP3 | rank_top30 1-10 | 0,5 x ATR24s | 3R hedef + trail |
| T16-TOP10-S10-TRAIL | rank_top30 1-10 | 1,0 x ATR24s | trail-only |
| T16-TOP10-S10-TP3 | rank_top30 1-10 | 1,0 x ATR24s | 3R hedef + trail |
| T16-TOP30-S05-TRAIL | rank_top30 1-30 | 0,5 x ATR24s | trail-only |
| T16-TOP30-S05-TP3 | rank_top30 1-30 | 0,5 x ATR24s | 3R hedef + trail |
| T16-TOP30-S10-TRAIL | rank_top30 1-30 | 1,0 x ATR24s | trail-only |
| T16-TOP30-S10-TP3 | rank_top30 1-30 | 1,0 x ATR24s | 3R hedef + trail |

## 2. Degismeyecek parametreler (tum varyantlarda ortak)

Gunluk barlar panel saatlik serisinden turetilir (UTC gun, 00:00-23:00 saatleri;
gun gecerli sayilirsa en az 18 saat present ve sonlu fiyatlanmis olmali).

- **Sikisma:** `R20(d) = log(max H[son 20 gun] / min L[son 20 gun])` (gunler d-20..d-1).
  Baz deger, gecerli gunlar uzerinden kayan 120 gunluk `R20`'lerin medyanidir
  (pencereler d-120..d-1). Sikisma sarti: `R20(d) <= 0,70 x medyan120`. Esik 0,70 sabittir.
- **Kirilim:** `C_{d-1}`, kirilim gununden ONCEKI 20 gunluk araligin (satirlar
  `d-21..d-2`) disina kapanirsa ve 20 gunluk surus ayni yondeyse sinyal uretilir:
  long icin `C_{d-1} > max H[d-21..d-2]` ve `C_{d-1} > C_{d-21}`; short icin tersi.
  Sinyal yalnizca `d-1` gun sonu kapanisi ile bilinebilir. (Kirilim gununun kendi
  `H`'si araliga dahil edilmez; `C <= H` oldugundan kosul imkansiz olurdu.)
  Ilk yazimdaki `H[d-20..d-1]` araligi bu anlamdadir ve kosu oncesi kod incelemesinde
  duzeltilmistir; varyantlar ve esikler degismemistir.
- **Giris:** Sinyal gunu `d`'nin ilk 1 dk mumu (00:00 UTC). Giris fiyati o mumun
  `open`'idir. O gun hic 1 dk mum yoksa sinyal atlanir (sayilir, doldurulmaz).
- **Likidite kumesi (PIT):** Giris ayinin `monthly_universe` satirindaki `rank_top30`
  degeri esas alinir. TOP10: 1-10; TOP30: 1-30. Aylik uyelik sonradan degismez.
- **ATR:** Giris barindan onceki son saatlik barin `ATR24` degeridir
  (`trade.risk.stops.compute_atr_same_epoch`, pencere 24 saat, en az 18 gecerli).
  ATR giriste dondurulur ve tum stop/trail hesaplarinda bu deger kullanilir
  (1 dk barlarda ATR yeniden hesaplanmaz). ATR sonlu ve > 0 degilse sinyal atlanir.
- **Ilk stop:** `R = stop_mult x ATR0` mesafesi; long stop = giris - R, short stop = giris + R.
- **Breakeven:** Fisilde lehine hareket `>= 1R` olunca stop, giris + 0,15R'ye (long;
  short'ta tersi) cekilir. Tetikleme onceki barin tepesine gore bakilir; ayni barda
  stop once kontrol edilir, tepe sonra guncellenir (stops.py ile ayni sira).
- **Trail:** Breakeven sonrasi stop, `tepe - 2,5 x ATR0` (long) ile cekilir ve yalnizca
  lehine hareket eder (monoton). Esik 2,5 sabittir.
- **TP3 varyantlari:** Hedef giris +/- 3R. TP'ye vuran islem normal cikis maliyetiyle,
  hedef fiyattan (lehe gap iyilestirmesi yok) kapanir.
- **Azami tutma:** 14 gun (20.160 dk). Sure dolarsa son 1 dk kapanistan normal maliyetle cikilir.
- **Stop kontrolu 1 dk mumlarla:** Her 1 dk barda once stop, sonra hedef, sonra
  tepe guncellemesi. Ayni dakikada stop ve hedef ikisi de vurulursa **stop once** sayilir.
  Stop vurusu gap'li acilirsa fill: long'da `min(open, stop)`, short'ta `max(open, stop)`.
- **Ayni coin cakismasi yok:** Bir coin'in yeni girisi, onceki islemin cikis gununden
  sonraki ilk gunluk kararda degerlendirilir (pozisyonlar cakismaz). Farkli coinler
  ayni anda acik olabilir; beklenti islem basina oldugu icin kaldirac girmez.
- **Funding:** Tutma sirasinda paneldeki funding settle saatleri, `stops.py` ile ayni
  isaretle birikir: `side x (mark_close / giris_fiyati) x funding_event_rate`.
- **Maliyetler:** `trade.risk.costs.compute_exit_cost_components` aynen kullanilir:
  panel katman `tier_half_spread_bps` / `tier_base_slip_bps` ve giris barindaki
  `sigma_720` ile. Giris maliyeti normal; stop/trail cikislari `stressed_stop=True`;
  TP ve sure/muhur cikislari normal. Her varyant **1x ve 2x maliyetle** (`cost_mult`)
  ayri olculur; hukum 2x uzerindendir.
- **Muhur:** Girisler yalnizca 2022-01-01 .. 2024-12-31 arasindadir. Tutma 2024-12-31
  23:59 dakikasini asamaz; son mum kapanisindan "seal_end" cikisi yapilir (sayilir).
  2025-01-01 ve sonrasi hicbir veri okunmaz.

## 3. Degerlendirme ve hukum

Degerlendirme donemi: girisleri 2022-01-01 .. 2024-12-31 olan islemler (DESIGN bolum 6
sinav yillari). Islem basina net getiri, 1x kaldirac varsayimiyla notional kesridir.

Varyant **GECTI** yalnizca uc sart birlikteyse:

1. Islem sayisi `n >= 20`,
2. 2x maliyette ortalama net getiri (beklenti) `> 0`,
3. 2x maliyette **en iyi 5 islem cikarildiktan sonra** toplam net getiri `> 0`.

1x maliyetteki degerler de raporlanir ama hukum 2x uzerindendir. Sartlari saglamayan
varyant GECTI degildir; sart saglayan hic varyant yoksa kol **KILL**'dir ve kaldirac
kurtarma olarak kosulmaz ya da savunulmaz. `n < 20` ise hukum `INSUFFICIENT`
(ayrica GECTI sayilmaz).

Raporlananlar: islem sayisi, isabet orani, ortalama/medyan net (1x ve 2x, bps),
toplam net, en iyi 5 haric toplam, odeme orani (ort kazanc / ort kayip), en iyi/en
kotu islem, yillara gore beklenti isareti, cikis nedeni dagilimi, ort tutma suresi (dk).
