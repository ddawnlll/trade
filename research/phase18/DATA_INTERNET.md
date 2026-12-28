# Phase 18 — Günlük internet verisi (issue #6)

Durum: **KOD + ÖLÇÜM TAMAM.** Duygu, stablecoin, on-chain, ilgi ve makro için
aday kaynaklar tek bir bitemporal şemada toplandı; lisans kapısından geçenler
modele girebilir, geçemeyenler yalnızca kayda geçti. Hiçbir veri
`2025-01-01` ve sonrası için indirilmedi, okunmadı ya da yazılmadı
(aşağıda "Mühür" bölümü; tam-geçmiş ruhsatı veren iki uç hariç — orada da
mühürlü satırlar ayrıştırıcıda atılır, hiç yazılmaz).

Kod: `src/trade/data/internet_daily.py` · İndirici:
`scripts/download_internet_daily.py` · Ölçüm:
`research/phase18/measure_internet.py` · Testler:
`tests/test_phase18_internet_daily.py` (ağsız — bütün ağ çağrıları
`fetch` olarak enjekte edilir) +
`tests/test_phase18_leakage.py` içindeki internet sondaları.

Depo (Modal'da indirildi, `/home/quant/work/phase18_internet`; yerelde
`/home/quant/data/phase18_internet`): her seri için bir parquet
(`source, series, event_ms, available_ms, value, present, missing`) ve bir
`.meta.json`. Toplam 10 dosya, **320.177 bayt**.

## 1. Kaynak tablosu (acceptance 1)

Makine okunur hâli: `research/phase18/internet_sources.csv` (sütunlar:
`source, family, title, series, start, lag_ms, lag_days, lag_note, revised,
vintage, license, license_url, commercial_use, model_allowed,
model_block_reason`). `start`, serinin doğrulanmış ilk günlük gözlemidir.

| Kaynak (aile) | Başlangıç | En az gecikme | Revizyon / ilk sürüm | Lisans | Modele? |
|---|---|---|---|---|---|
| `fear_greed` (duygu) | 2018-02-01 | 1 gün | Revize edilmiyor (günlük değer) | Alternative.me: ticari kullanım, görüntü yanında atıf ile serbest | **Evet** |
| `defillama_stablecoins` (stablecoin) | 2017-11-27 | 1 gün | Revize ediliyor, ilk-sürüm akışı yok | DefiLlama Şartları (24.06.2025): yalnızca kişisel, ticari olmayan | **Hayır** (lisans + ilk sürüm yok) |
| `coinmetrics_onchain` (on-chain) | 2009-01-03 | 2 gün | Revize ediliyor, ücretsiz katmanda ilk sürüm yok | Coin Metrics Community: CC BY-NC 4.0 | **Hayır** (lisans + ilk sürüm yok) |
| `blockchain_onchain` (on-chain) | 2009-01-17 | 2 gün | Revize ediliyor, ilk sürüm yok | Blockchain.com API Şartları: "shall not commercialize, copy, store or cache" | **Hayır** (belirsiz + ilk sürüm yok) |
| `wikipedia_attention` (ilgi) | 2015-07-01 | 1 gün | Revize edilmiyor (REST sayımları) | Wikimedia Şartları; olgusal sayımlar atıfla yeniden kullanılabilir | **Evet** |
| `fred_macro` (makro) | 1962-01-02 | 7 gün | Piyasa serileri revizesiz; CPI/UNRATE ALFRED ilk sürümle | FRED API Şartları; atıf, telifli üçüncü taraf seriler dışlandı | **Evet** (CPI/UNRATE yalnızca ilk sürümle) |

Lisans kapısı kodda: `assert_model_allowed()` yasak/belirsiz lisanslı ya da
`model_allowed=False` kaynağı reddeder. Kapı montaj noktasında da zorlanır:
`align_daily` `assert_model_allowed` çağırır — bloke kaynağın saklı
çerçevesi sessizce hizalanıp modele giremez, `source` etiketi `source_key`
ile uyuşmayan çerçeve ayrıca reddedilir (kötü etiketlemele aklama yok);
`event_feature_frame` her seri adını `source_for_model_series` ile kayıt
defterinde çözer ve bloke kaynağa ait (örn. `stablecoin_supply_total`) ya
da bilinmeyen adı reddeder (test:
`test_align_and_assemble_refuse_blocked_sources`). İlk-sürüm kapısı ayrıca
`require_first_vintage()`: revize edilen FRED serisi (CPIAUCSL, UNRATE)
yalnızca `vintage_kind="alfred_first_vintage"` + geçerli bir
`vintage_date` ile geçer; düz güncel-değer indirme `fred_url` /
`download_fred_series` tarafından da reddedilir. DefiLlama, Coin Metrics
ve Blockchain.com bu yüzden **modele hiç giremez**; stablecoin ve on-chain
aileleri için lisanslı+ilk-sürümlü bir kaynak bulunana dek EVENT yığını
bu iki sütunu `missing` işaretiyle besler (DESIGN §4 kural 4–5; §5'te
"yok" işareti sıfır doldurmadan verilir).

## 2. Olay zamanı ≠ yayımlanma zamanı (acceptance 2)

Her kayıt iki zaman taşır: `event_ms` (serinin günü, 00:00 UTC) ve
`available_ms = event_ms + gecikme`. Karar anı `t` yalnızca
`available_ms <= t` kayıtlarını görür (`visible_at` /
`align_daily`). Gecikme kayıtta saklanmaz, kaynaktan zorlanır: kayıt
minimumunun altında gecikme `make_daily_frame` ve `align_daily`
tarafından reddedilir — gecikme sessizce sıfıra çekilemez.

| Kaynak | Gecikme | Gerekçe |
|---|---|---|
| `fear_greed` | 1 gün | Günün değeri gün içinde yayımlanır; ertesi gün 00:00'dan önce kullanılamaz |
| `wikipedia_attention` | 1 gün | Gün-D görüntüleri D+1 00:00 UTC'de tamamlanır |
| `defillama_stablecoins` | 1 gün | Günlük arz gün sonunda kesinleşir (kayıtlı, model dışı) |
| `coinmetrics_onchain` | 2 gün | Günlük metrikler gün sonu kapanışından sonra tamamlanır (kayıtlı) |
| `blockchain_onchain` | 2 gün | Günlük toplamlar gün kapanışından sonra (kayıtlı) |
| `fred_macro` | 7 gün | Seriye göre yayın takvimi değişir; kod 7 günlük tabanı zorlar, seri kuralı ayrıca bakılır |

Testle gösterilenler (`tests/test_phase18_internet_daily.py`):
`test_record_published_after_decision_cannot_enter` (karar anından sonra
yayımlanan kayıt modele giremez), `test_align_daily_value_never_visible_at_event_day`
(değer kendi gününde görünmez), `test_align_daily_rejects_weakened_lag_and_bad_rows`
(sıfır gecikmeli satır reddedilir), `test_macro_lag_is_seven_days`
(makro ilk görünürlük adımı tam 7. günde). Ayrıca #8 sondası
(`internet_daily` kaydı, `research/phase18/leakage.py`): gelecek değerler
bozulursa kesim öncesi ızgara bit-birebir aynı kalır
(`test_internet_align_never_shows_value_early` +
`test_internet_registered_source_is_future_invariant_when_store_present`,
ikincisi depo varsa gerçek veride koşar).

Eksik değer **sıfır yapılmaz**: yok olan gün `present=False, missing=True`,
değer `NaN` kalır; arşivdeki açık `0` (ör. T10Y2Y'de 4 gözlem) `0.0` olarak
korunur. `align_daily` son *kullanılabilir* değeri ızgara içinde taşır ama
satırı gerçek `event_ms`'iyle etiketler; ilk gözlemden önceki günler
`missing` işaretlidir.

## 3. Ölçülen kapsama (Modal, gerçek baytlar)

Makine okunur hâli: `research/phase18/internet_measured.csv` +
`internet_measured_summary.json`. Sınav penceresi 2022-01-01..2024-12-31
(1.096 gün).

| Dosya | Seri | Satır | İlk → son olay | Sınavda var | Takvim boşluğu |
|---|---|---:|---|---:|---|
| `fear_greed.parquet` | `fear_greed_value` | 2.522 | 2018-02-01 → 2024-12-31 | 1.095/1.096 | 4 gün (yayım boşluğu, aşağıda) |
| `wikipedia_Bitcoin.parquet` | `attention_pageviews` | 3.472 | 2015-07-01 → 2024-12-31 | 1.096/1.096 | 0 |
| `wikipedia_Ethereum.parquet` | `attention_pageviews` | 3.472 | 2015-07-01 → 2024-12-31 | 1.096/1.096 | 0 |
| `fred_DGS10.parquet` | `macro_dgs10` | 1.251 | 2020-01-02 → 2024-12-31 | 749/1.096 | hafta sonu/tatil (boş ≠ 0) |
| `fred_T10Y2Y.parquet` | `macro_t10y2y` | 1.251 | 2020-01-02 → 2024-12-31 | 749/1.096 | aynı; 4 açık `0.0` korundu |
| `fred_VIXCLS.parquet` | `macro_vix` | 1.277 | 2020-01-02 → 2024-12-31 | 772/1.096 | aynı |
| `fred_CPIAUCSL_v20241231.parquet` | `macro_cpi` (ALFRED ilk sürüm) | 59 | 2020-01-01 → 2024-11-01 | 35/1.096 | aylık seri |
| `fred_UNRATE_v20241231.parquet` | `macro_unrate` (ALFRED ilk sürüm) | 59 | 2020-01-01 → 2024-11-01 | 35/1.096 | aylık seri |
| `defillama_stablecoin.parquet`† | `stablecoin_supply_total` | 2.590 | 2017-11-29 → 2024-12-31 | 1.096/1.096 | 0 |
| `coinmetrics_btc_AdrActCnt.parquet`† | `onchain_adractcnt` | 5.842 | 2009-01-03 → 2024-12-31 | 1.096/1.096 | 0 |

† Kayıtlı, model dışı (lisans). ALFRED ilk sürümünde son gözlem
2024-11-01'dir (Aralık TÜFE'si 2024-12-31 sürümünde henüz yoktu) — bu,
ilk-sürüm disiplininin görünür kanıtıdır; güncel-seri indirmesi
2024-12-01'i de gösterirdi.

![Ölçülen günlük kapsama: sınav penceresinde var olan gün sayısı](figures/issue-6-coverage.png)

**Duygu boşlukları gerçek yayım boşluklarıdır.** Fear/greed'de eksik 4 gün
(2018-04-14..16, 2024-10-26) ham yanıtta da yoktur (doğrulandı: tam-geçmiş
yanıtında bu tarihlerin hiçbiri yok); doldurulmadı, `missing` kaldılar.

**Ölçüm sırasında bulunan iki uç davranışı:**
- FRED cevapları UA-duyarlı: sürümlü/özel UA tarpit'e takılır (zaman aşımı),
  yorumlayıcı varsayılanı anında cevap verir. `fetch_bytes` bu yüzden
  varsayılan UA'yı korur (yalnızca Wikimedia'a açıklayıcı UA gönderir —
  Wikimedia varsayılanı 403 ile reddeder: "Please set a user-agent…",
  robot politikası https://w.wiki/4wJS).
- Coin Metrics Community API 100 satır/sayfa döner, en yeniden eskiye
  sayfalar (`next_page_url`); sayfalar izlendi (59 sayfa, 2009–2024 tam).

## 4. Mühür: `2025-01-01` ve sonrası indirilmez, okunmaz (acceptance 3)

- Tüm URL kurucu ve indiriciler pencereyi **istekten önce** doğrular
  (`assert_window_allowed`); uç `>= 2025-01-01` ise `SealedDateError`,
  hiçbir ağ çağrısı yapılmaz (test: `test_download_refuses_sealed_window_before_any_fetch`,
  `test_window_refuses_sealed_endpoints_before_url` — casus `fetch` hiç çağrılmaz).
  DefiLlama istisnası: `defillama_url()` tarih almaz (API tarih aralığı
  almaz); ancak indirici script'teki defillama dalı pencereyi fetch'ten
  **önce** aynı fonksiyonla doğrular — mühürlü pencere orada da sıfır ağ
  çağrısıyla reddedilir (test:
  `test_defillama_branch_validates_window_before_fetch`).
- Ayrıştırıcılar mühürlü satırları atar ve kalan olmadığını assert eder
  (`test_parsers_drop_sealed_rows`); `align_daily` sınırı aşan ızgarayı,
  `visible_at` mühürlü karar anını reddeder.
- **İstisna (dürüst not):** Alternative.me ve DefiLlama API'leri tarih
  aralığı almaz — `limit` "şimdiden geriye" sayar ve tam geçmiş tek
  yanıtta gelir. Bu iki kaynakta mühürlü satırlar sunucuda yanıta biner;
  ayrıştırıcı onları **okumadan atar, hiç yazılmaz, hiç modellenmez**.
  İstenen pencere yine de her zaman mühür-öncesi doğrulanır; ölçülen
  depoda en büyük `event_ms = 1735603200000` (2024-12-31) ve mühürlü satır
  sayısı 0'dır (`internet_measured.csv` `seal_clean=true` hepsinde).
- FNG `limit` anlambilimi ölçüldü: `limit=100` → en yeni 100 gün
  (2026-09-20..12-28) — yani eski bir pencere limit ile istenemez; bu
  yüzden tam geçmiş + anında süzme tek yoldur.

## 5. K2 EVENT yığınına eşleme

`trade.signals.k2_100m.EVENT_FEATURE_NAMES` = `news_count, news_tone_mean,
news_tone_std, news_dispersion, onchain_flow, stablecoin_supply_change,
macro_surprise, attention`. Bu kartın kolonları
(`EVENT_COLUMNS`): `onchain_flow, stablecoin_supply_change,
macro_surprise, attention` — hepsi EVENT adlarında vardır (test:
`test_event_columns_map_to_k2_event_names`). Şu an beslenebilenler:
`macro_surprise` (FRED serilerinden türetilir, bu kart türetme yapmaz) ve
`attention` (Wikipedia sayfaları). `onchain_flow` ve
`stablecoin_supply_change` lisans kapısından geçen kaynak olmadığı için
`missing` işaretli kalır; GDELT haber kolonları #7'nindir.
`event_feature_frame()` yalnızca verilen hizalı serileri toplar — yok
olan aile sessizce sıfır doldurulmaz.

## 6. Yeniden çalıştırma

```
# Modal'da (RULES: tüm indirmeler orada; depo /home/quant/work/phase18_internet):
kos python scripts/download_internet_daily.py --all --overwrite
kos python scripts/download_internet_daily.py --recorded --only defillama --overwrite
kos python scripts/download_internet_daily.py --recorded --only coinmetrics --overwrite
kos python research/phase18/measure_internet.py --store /home/quant/work/phase18_internet
python -m pytest tests/test_phase18_internet_daily.py tests/test_phase18_leakage.py -q
```

## Kabul durumu (issue #6)

- [x] **Kaynak, başlangıç, gecikme ve lisans tablosu** —
  `research/phase18/internet_sources.csv` (6 kaynak; yukarıdaki tablo) +
  `test_source_table_has_all_five_families`,
  `test_committed_source_table_matches_registry`,
  `test_license_gate_allows_only_cleared_sources` (DefiLlama + Coin
  Metrics CC BY-NC + Blockchain.com belirsiz reddedilir).
- [x] **Karar anından sonra yayımlanan kaydın modele giremediği testle
  gösterilir** — `test_record_published_after_decision_cannot_enter`,
  `test_align_daily_value_never_visible_at_event_day`,
  `test_align_daily_rejects_weakened_lag_and_bad_rows`,
  `test_macro_lag_is_seven_days` + #8 sondası
  (`test_internet_align_never_shows_value_early`,
  `test_internet_registered_source_is_future_invariant_when_store_present`).
- [x] **Mühür: `2025-01-01` ve sonrası indirilmez, okunmaz** —
  `test_window_refuses_sealed_endpoints_before_url`,
  `test_download_refuses_sealed_window_before_any_fetch`,
  `test_parsers_drop_sealed_rows`, `test_align_daily_refuses_sealed_grid`;
  ölçülen depoda `max event_ms = 2024-12-31`, mühürlü satır 0 (yukarıdaki
  dürüst istisna notuyla).

## Bilerek yapılmayanlar / dürüst notlar

- İlk-sürüm kuralı tam uygulandı: CPIAUCSL/UNRATE yalnızca ALFRED
  `vintage_date=2024-12-31` ilk sürümüyle; düz güncel FRED reddedilir
  (`require_first_vintage` + `fred_url`). Revize edilen ve ilk sürümü
  olmayan kaynaklar (DefiLlama, Coin Metrics, Blockchain.com) modele
  alınmadı.
- `blockchain_onchain` için indirici yazılmadı (şekli değişti, lisansı
  belirsiz, ilk sürüm yok); yalnızca kaynak tablosunda kayıtlı.
- Makro için 2020-01-01'den başlayan pencere ölçüldü (sınav için yeterli:
  tur-1 eğitimi 2021-12-24'e kadar + 128 günlük EVENT bağlamı); daha eski
  tarih istenirse pencereyi genişletmek yeterli, mühür yine 2024-12-31.
- `macro_surprise` türetmesi bu kartta yok (seri ham verilir); #7 GDELT
  haber kolonları bu kartın konusu değildir.
