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
   Kontrol: fit penceresi *içindeki* karıştırma ölçekleyiciyi hareket
   ettirir — hareket ettirmeseydi sonda hiçbir şeyi göremezdi.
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

## Bilerek eklenen sızıntı yakalanıyor (kabul maddesi 1)

Üç sahte sızıntı sondalara beslenir ve **yakalanmalıdır**: ortalanmış
(merkezli) kayan ortalama, ertesi çubuğu okuyan özellik, tüm satırlara fitlenen
ölçekleyici. Üçü de testlerde `invariant is False` / `LeakageProbeError`
olarak assert edilir. Sonda bozuksa testler bunu da yakalar (örn. karıştırma
etkiyi öldürmezse placebo fail-closed patlar).

## Yeni veri kaynağı = tek satır (kabul maddesi 2)

Her kaynak `leakage.LEAKAGE_SOURCES`'a bir satırla kaydedilir: yükleyici,
builder, (varsa) ölçekleyici refit'i, zaman kolonu, kesim ve eğitim sonu
zamanları. Sondalar bu kayıttan okur; yeni kaynak sonda kodunu değiştirmez.
Panel (saatlik), 1dk ve OI kayıtları hazırdır; 1dk/OI için builder'lar yine
üretim fonksiyonlarıdır (`aggregate_hourly`, `align_to_grid`).

## Kapsam notları (dürüst sınırlar)

- Panel sondaları **v1 diliminde** koşar (üretim özellikleri v1'de tanımlı);
  v3 (2025-01-01 mührü) paneli `load_unsealed_panel` ile aynı loader üzerinden
  okunur ve mühür hiçbir sondada delinmez — `>= 2025-01-01` damgası her sondada
  reddedilir.
- Sınav turlarındaki purge/gap (7 gün) sınav düzeneğinin kendisindedir
  (#2, `tests/test_phase18_exam.py`); bu iş sondaları feature/scaler/maske/OI
  yollarına odaklanır.
- 1dk ölçekleyici henüz üretimde yok (#11 eğitim önbelleğini kuracak); o
  zamana kadar referans train-only ölçekleyici sondayı gösterir.

## Yeniden çalıştırma

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/quant/venv/bin/python research/phase18/measure_leakage.py
/home/quant/venv/bin/python -m pytest tests/test_phase18_leakage.py -q
```
