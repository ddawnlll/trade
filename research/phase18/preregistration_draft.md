# Phase 18 On Kayit Taslagi — K2-100M Sinavi

**Tarih:** 27 Aralik 2026 · **Durum:** TASLAK. Bu dosya henuz kilitli degildir.
SHA-256 kilidi yalnizca repo sahibinin onayiyla yapilir (`sha256sum` ile
`preregistration_draft.sha256` uretilir). Kilitleme oncesi hicbir egitim baslamaz;
kilitleme sonrasi hicbir bolum degistirilemez.

Tasarim kaynagi: `research/phase18/DESIGN.md` bolum 6. Bu taslak DESIGN'daki
esikleri aynen kodlar; esik gevsetme, kapı ekleme/çıkarma veya yorum bandı
degisikligi ancak yeni bir taslak ve sahibin acik onayiyla olur.

## 1. Sinav duzeni (3 tur, 7 gun bosluk)

| Tur | Egitim (UTC) | Bosluk | Sinama (her yil 10.000 USDT nakitle baslar) |
|---|---|---|---|
| 1 | 2020-07-01 00:00 .. 2021-12-24 23:00 | 2021-12-25 .. 2021-12-31 (7 gun) | 2022-01-01 .. 2022-12-31 |
| 2 | 2020-07-01 00:00 .. 2022-12-24 23:00 | 2022-12-25 .. 2022-12-31 (7 gun) | 2023-01-01 .. 2023-12-31 |
| 3 | 2020-07-01 00:00 .. 2023-12-24 23:00 | 2023-12-25 .. 2023-12-31 (7 gun) | 2024-01-01 .. 2024-12-31 |

- Kod: `research/phase18/exam.py` (`ROUNDS`, `gap_hours == 168` her turda korunur).
- 100M govde her turda bastan egitilir. Uc seed; birincil aday serisi seed'lerin
  saatlik getiri ortalamasidir (DESIGN bolum 5: uc seed'in ortalamasi kullanilir).
- Taslak seed degerleri: 11, 12, 13. Kesin seed listesi kilit aninda bu metinde sabitlenir.
- Ic ayar secimi yalnizca egitim penceresinin son 6 ayinda yapilir
  (`inner_validation_window`): Tur 1 icin 2021-06-25..2021-12-24,
  Tur 2 icin 2022-06-25..2022-12-24, Tur 3 icin 2023-06-25..2023-12-24.
- Asil aday onceden **100M** yazilir; 6M ve 25M yalnizca teshiatir, sonradan
  iyi cikan boy sevilmez.

## 2. Veri ve muhur siniri

- Tum sinav verisi `< 2025-01-01`'dir. Panel: `data/panel_v3/` (`split_version="v3"`),
  2020-07-01 .. 2024-12-31. 2025-01-01 ve sonrasi okunmaz, indirilmez, raporlanmaz.
- Kod `assert_all_before_seal` ile 2025-01-01'e ulasan her girisi fail-closed reddeder.
- Kiyasis: donmus `k1v2_adaptive_carry_2x`, 10.000 USDT, `top30_pit`.
  Phase 17 birlesik Sharpe referansi: **1,4880458191662016** (2022-2024, Phase 17
  yillik dikisi; her yil nakitle baslar, saatlik getiriler birlestirilir).

## 3. Kabul kapilari (7'si de gerekli; biri tutmazsa KILL)

Birlesik olcumler 2022-2024 dikis serisi uzerinden, K1 v2 2x'e karsi hesaplanir.

1. **Sharpe ve anlamlilik:** Aday birlesik Sharpe >= **1,75** VE eslestirilmis
   14 gunluk blok bootstrap (B=2.000, seed=20261227) ile farkin %90 guven
   araliginin alt ucu > **0**.
2. **Risk:** Aday en buyuk dusus K1 v2'den buyuk degil VE aylik bilesik getiri dusuk degil.
3. **Karisim:** Uc yilin en az ikisinde (seed-ortalama yillik Sharpe) VE uc seed'in
   en az ikisinde (dikis Sharpe) K1 v2'den iyi.
4. **Maliyet ve kurtulma riski:** 2x maliyette aday Sharpe K1 v2'den yuksek;
   likidasyon **0**; P30 (12 ayda %30 dusus olasiligi, 10.000 yol, seed=20260603) < **%5**.
5. **Tek coin bagimliligi:** En cok kazandiran coin tamamen cikarilinca aday yine
   K1 v2'den iyi.
6. **LightGBM kiyasi:** Ayni veriyle egitilen LightGBM'den iyi. Degilse buyuk modele gerek yok.
7. **Sizinti testi:** Zamani karistirilmis girdide ustunluk kaybolur
   (karistirilmis Sharpe <= K1 v2 Sharpe). Kaybolmazsa sizinti vardir, kapı FAIL olur.

Eksik veya sonlu olmayan (NaN/inf) girdi kapiyi **gecmis saymaz** (fail-closed):
seride tek bir NaN/inf saat bile varsa o kapı FAIL olur; NaN'lar atilmaz ve
0'a cevrilmez. Seri uzunluklari yillik beklenen saat sayisina (8760 / 8760 /
8784) uymali ve aday seed kumesi tam olarak {11, 12, 13} olmalidir; aksi halde
sinav girdileri gecersiz sayilir ve sonuc KILL olur. Her yillik eslemenin
anahtar kumesi TAM olarak {2022, 2023, 2024} olmalidir: beklenmeyen anahtar
(2025 veya None dahil) veya eksik yil/seed girdiyi gecersiz kilar; `stitched()`
yalnizca bu uc yili birlestirir, 2025+ serisi sinava katilmaz. Eksik/kisa/
sonlu-olmayan seed yili ve tipi bozuk alanlar (None, metin, eslesme olmayan
deger, karisik anahtar tipleri, 0-boyutlu/2-boyutlu dizi) icin `mean_over_seeds`
ve `stitched` ValueError firlatir; `evaluate_exam` bu hatayi ve korumasiz kalan
tum stitch cagrilarini KILL sozlesmesine (inputs_valid=False + tum kapilarda
olabildigince FAIL) cevirir. Sinav icindeki her stitch cagrisi korumalidir, her
kapi cagrisi `_run_gate` ile try/except altindadir ve en dista son care bir
try/except vardir; sinav hicbir girdide istisna firlatmaz. Her kapı tek basina
da fail-closed'dur:
dikis kapilari (1, 4, 5, 6, 7) tam 26304 saat (8760+8760+8784), Kapi 2 ozet
`t_hours` tam 26304, Kapi 3 tam yil/seed kumesi ve tam yillik uzunluk ister;
kisaltilmis seri hicbir kapiyi tek basina gecemez. Kapi 4'te likidasyon sayisi
tam tamsayi 0 olmalidir (0,5 gibi kesir, bool veya metin fail-closed kalir;
`np.int64(0)` tamsayi sifir sayilir; `int()` ile kirpilma yoktur).
K1 v2'nin kendisiyle kiyaslanmasi GECMISTI veremez: Sharpe 1,4880 < 1,75 ve
bootstrap alt ucu 0 oldugu icin Kapı 1 fail olur.

## 4. Raporlama

- Her kapı icin olculen degerler ve gec/kalir karari `exam.json` benzeri tek bir
  cikta yazilir; basarisiz kapilar raporda en ustte yer alir.
- 2022-2024 onceki fazlarda goruldu; gecmek temiz kanit degildir (DESIGN bolum 6).
- Bu sinav `LIVE_ORDERS_DISABLED=True` altinda yalnizca arastirma/paper amaciyla kosulur.
  Final donemi (2025-01-02 .. 2026-11-30) bu sinavda acilmaz.

## 5. Kilitlenme adimi (sahip yapar)

1. Bu metin ve `exam.py` son halini alir, degisiklikler gozden gecirilir.
2. Sahip SHA-256 kilidini uretir: `sha256sum research/phase18/preregistration_draft.md`
   ciktisi `research/phase18/preregistration_draft.sha256` dosyasina yazilir.
3. Kilitten sonra yalnizca bugfix (davranis degistirmeyen) duzeltmeler yapilir;
   esik/kapi degisikligi yeni taslak gerektirir.

Taslak hash'i bu dosyanin altinda degildir; kilit ayri dosyadir ve sahibi uretir.
