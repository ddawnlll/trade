# Phase 18 — Sızıntı testleri (issue #8)

Sahte kazancın en olası nedeni geleceği görmektir. Bu belge, Faz 18 sınavının
tüm veri yollarında "gelecek geçmişi değiştiremez" kuralının nasıl test
edildiğini ve ölçüldüğünü özetler. Makine: `research/phase18/leakage.py`;
testler: `tests/test_phase18_leakage.py`; ölçüm: `research/phase18/
measure_leakage.py` → `research/phase18/leakage_summary.json`.

## Üç sonda (üç madde)

1. **Gelecek bozulur, geçmiş değişmez.** Kesinti zamanından sonraki her satır
   `x -> 5x + 123` ile bozulur; kesintiye kadar olan tüm çıktılar birebir
   aynı (bit-exact, `atol=0`) kalmak zorundadır. Saatlik panelde test_phase7
   (`build_daily_features_12`) ve ev özellikleri (`build_house_features_16`)
   üzerinde, kesim seçim penceresinin 60. gününde.
2. **Ölçekleyici yalnızca eğitim dönemine bakar.** Bildirilen fit penceresi
   `[fit_start, fit_end]` eğitim sonundan sonra bitmez; eğitim sonundan
   sonraki her şey karıştırıldığında ölçekleyici bit-birebir aynı kalır.
   Karıştırma *sonrası* kayıt da aynı fit penceresini bildirmek zorundadır:
   parametreler kıpırdamadan pencere eğitim dışına kayıyorsa sonda yine
   başarısız olur (gerileme testi bunu kilitler). Kontrol: fit penceresi
   *içindeki* karıştırma ölçekleyiciyi hareket ettirir — hareket
   ettirmeseydi sonda hiçbir şeyi göremezdi.
3. **Zamanı karıştırılmış placebo (sınav kapısı 7).** Bilerek eklenen hizalı
   etki (`target = signal + küçük gürültü`) zaman permütasyonunda ölür;
   ölmezse sonda başarısız olur (fail-closed). Gözlenen istatistik için
   `observed_shuffle_statistic`, kapı 7'nin sözleşmesini (gözlenen vs
   karıştırılmış) döndürür.

## Ölçülen sonuçlar (`leakage_summary.json`)

| Sonda | Sonuç |
|---|---|
| A1 gövde-12 gelecek değişmezliği | kesim öncesi 17760 saatin hepsi birebir aynı; sonrası eşitlik oranı 0.45 (bozma gerçekten ısırıyor) |
| A2 ev-16 aynı | birebir aynı |
| B fit-içi duyarlılık kontrolü | kesim öncesi aynı; ölçekleyici hareket ediyor (kontrol çalışıyor) |
| C gövde ölçekleyici | fit dilimi `pretrain_top30_pit_daily00`, fit sonu 2022-10-10 ≤ eğitim sonu 2022-10-11; gelecek karıştırması değiştirmiyor |
| D K2 nedensel maskeler | erken gün/event temsilleri farkı 0.0; geç yarı hareket ediyor |
| E OI yayın gecikmesi | `t` damgalı değer `t`'de görünmez, `t+5dk`'da görünür |
| F ekilmiş etki placebo | hizalı kor. ≈ 1.0, karıştırılmış ≈ 0.026 |
| Kaynak kaydı (G) | `panel_hourly`, `panel_v3_hourly`, `futures_1m`, `open_interest`, `internet_daily` (#6 ile eklendi) genel sondalardan geçer; OI/internet ölçekleyici kaydı yok (aşağıya bakın) |

## Bilerek eklenen sızıntı yakalanıyor (kabul maddesi 1)

Dört sahte sızıntı sondalara beslenir ve **yakalanmalıdır**: ortalanmış
(merkezli) kayan ortalama, ertesi çubuğu okuyan özellik, tüm satırlara fitlenen
ölçekleyici ve — karıştırma sonrası bildirilen fit penceresi eğitim dışına
kayan ölçekleyici. Dördü de testlerde `invariant is False` /
`LeakageProbeError` / `passed is False` olarak assert edilir. Sonda bozuksa
testler bunu da yakalar (örn. karıştırma etkiyi öldürmezse placebo
fail-closed patlar).

## Yeni veri kaynağı = tek satır (kabul maddesi 2)

Her kaynak `leakage.LEAKAGE_SOURCES`'a bir satırla kaydedilir: yükleyici,
builder, (varsa) ölçekleyici refit'i, zaman kolonu, kesim ve eğitim sonu
zamanları ve builder çıktısının saati farklıysa her çıktı satırının damgası
(`output_ts`). Sondalar bu kayıttan okur; yeni kaynak sonda kodunu değiştirmez.
Panel (saatlik), 1dk, OI ve günlük internet kayıtları hazırdır; 1dk/OI/internet için builder'lar yine
üretim fonksiyonlarıdır (`aggregate_hourly`, `align_to_grid`, `align_daily`).

Kayıtlı kesim/eğitim-sonu değerleri yükleyicinin döndürdüğü dilimin *içinde*
olmak zorundadır — yoksa sondalar boş (vacuous) diye patlar. Genel sondalar
dört kaynağın dördünde de uçtan uca koşulur (`test_registry_probes_*`):
panel kayıtları günlük çıktıyı saatlik çerçevenin damgalarıyla hizalar,
1dk kaydı saatlik kümelenmiş çıktının damgalarını, OI kaydı yoğun 5dk
ızgarasının damgalarını kullanır. Ölçek kolu, ölçekleyici kayıtlı kaynaklarda
(iki panel + 1dk referansı) koşulur; OI'da üretim ölçekleyicisi henüz
olmadığı için ölçek kolu açıkça atlanır (`scaler=None`, testte assert edilir).

## Kapsam notları (dürüst sınırlar)

- Panel sondaları üretim builder'ının görebildiği dilimde koşar. Üretim
  özellikleri (`build_daily_features_12`, `build_house_features_16`) v1
  korumalıdır (`assert_unsealed` varsayılanı: `>= 2023-12-18` yasak), bu
  yüzden v3 panel kaydı da `2023-12-17 23:00`'e kadar olan dilimle sınanır;
  v3'ün 2023-12-18..2024-12-31 kısmı K1 v2'nin yoludur, özellik
  builder'ının değil. Mühür (`>= 2025-01-01`) hiçbir sondada delinmez —
  her sonda damgaları reddeder.
- Sınav turlarındaki purge/gap (7 gün) sınav düzeneğinin kendisindedir
  (#2, `tests/test_phase18_exam.py`); bu iş sondaları feature/scaler/maske/OI
  yollarına odaklanır.
- 1dk ve OI ölçekleyicileri henüz üretimde yok (#11 eğitim önbelleğini
  kuracak); 1dk'da referans train-only ölçekleyici sondayı gösterir, OI
  ölçek kolu üretim ölçekleyicisi gelene kadar atlanır.

## Yeniden çalıştırma

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/quant/venv/bin/python research/phase18/measure_leakage.py
/home/quant/venv/bin/python -m pytest tests/test_phase18_leakage.py -q
```
