# Phase 13/14 arXiv Literatür İncelemesi — Meta-Labeling, Order Flow, Looped Transformer & Pretrain Kalitesi

**Tarih:** 2026-12-26 · **Durum:** Kod/eğitim koşusundan ÖNCE tamamlandı (goal sözleşmesi: "önce arXiv araştırması")
**Yöntem:** arXiv API (`export.arxiv.org/api/query`) üzerinden konu sorguları + çekirdek makalelerin ID ile doğrulanması.
Ham sorgu çıktısı: `_arxiv_query_results.json`, `_arxiv_core_papers.json` (bu klasörde).

> Her makale için: **Bulgusu → Bu projede ne anlama gelir → Hipotez + kill kriteri.** Sayısal iddialar `measured` (API'den), `sourced` (makale) veya `assumed` (bizim tasarım kararı) olarak etiketlidir.

---

## A. Meta-labeling ve trade-episode öğrenmesi (Phase 13 çekirdeği)

| Kaynak | Bulgusu |
|---|---|
| López de Prado, *Advances in Financial Machine Learning* (2018) — kitap, arXiv değil; triple-barrier etiketleme ve meta-labeling çerçevesi | Birincil model (burada: C3/K1) yönü verir; ikincil model **"bu trade maliyet sonrası para kazandırır mı?"** sorusunu öğrenir. Etiket: kâr bariyeri / stop bariyeri / zaman bariyeri üçlüsüne önce hangisi değdi. |
| Bieganowski & Ślepaczuk, arXiv:2411.12753 (2024), "Supervised Autoencoders with Fractionally Differentiated Features and Triple Barrier Labelling…" | Triple-barrier etiketler + meta-öğrenme ile forecast skill'de iyileşme raporlar (tek pazar, bizim verimizde kanıt değil — hipotez kaynağı). |

**Projeye yansıması:** Phase 10 forenziği kaybın dört kaynağını ölçtü (whipsaw flip −$815, zayıf-sinyal churn'ü, long funding bleed, vol-spike). Bunların hepsi **episode-seviyesi** olgular; günlük sinyal modeline değil, **trade'i kabul/reddeden meta-model**e doğal hedef. Düzeltme: H1'deki abstention sıkı stoplarla paketlenmiş ve stop'lar suçluydu; meta-gate'i K1 geniş-stop (10×ATR) iskeletiyle test etmek literatürdeki "primary + secondary" ayrımına tam uyar.

- **H13-1:** Episode feature'larından (giriş sinyali büyüklüğü/flip durumu, funding z, vol rejimi, spread tier) eğitilen meta-model, pretrain-ekranamasında K1 anchor'ının net LogG'sini iyileştirir.
  - **Kill:** Pretrain ekranamasında net LogG ≤ K1 veya kapı episode'ların <%10'unu açıyorsa (H3 tipi dejenere abstention) Selection'a taşımadan KILL.
- **H13-2:** Meta-modelin tahmini EV'si, gerçekleşen episode net-R'si ile rank korelasyonu (Spearman) > 0 verir (pretrain val).
  - **Kill:** val Spearman ≤ 0 ise hiçbir threshold/per-varyant üretilmez.

## B. Order-flow imbalance ve fiyat etkisi (Phase 14 çekirdeği)

| Kaynak | arXiv | Bulgusu |
|---|---|---|
| Cont, Kukanov & Stoikov, "The Price Impact of Order Book Events" | 1011.6402 (2010) | Kısa pencerede fiyat değişimi, net order flow ile yaklaşık doğrusal; katsayı likiditenin tersi (derinlik arttıkça etki düşer). |
| Gould & Bonart, "Queue Imbalance as a One-Tick-Ahead Price Predictor in a Limit Order Book" | 1512.03492 (2015) | En iyi bid/ask kuyruk dengesizliği (queue imbalance), bir-tick-ileri fiyat yönünü anlamlı öngörür; etki horizon ile hızla sönümlenir. |
| Su et al., "The Price Impact of Generalized Order Flow Imbalance" | 2112.02947 (2021) | Genelleştirilmiş OFI (tüm derinlik seviyeleri) tek-seviye OFI'dan daha iyi açıklar. |
| Cont, Cucuringu & Zhang, "Cross-Impact of Order Flow Imbalance in Equity Markets" | 2112.13213 (2021) | OFI'nin **çapraz** etkisi var: bir varlığın akışı diğerlerinin fiyatını da etkiler (lead-lag benzeri kanal). |
| Anantha & Jain, "Forecasting High Frequency Order Flow Imbalance" | 2408.03594 (2024) | OFI'nin kendisi kısa horizonlarda öngörülebilir (akış sürekliliği/persistence). |
| Sirignano (2016) 1601.01987; Briola et al. (2018) 2007.07319; Briola, Bartolucci & Aste (2024) 2403.09267 "Deep Limit Order Book Forecasting" | — | Derin LOB modelleri kısa horizonlarda yön doğruluğu üretir ama **maliyet + gecikme sonrası** yayınlanmış edge kanıtı zayıf/heterojen; temsil ve etiket tasarımı kritik. |
| Kyle (1985) — klasik model (arXiv değil) | — | λ-sürtünme: fiyat etkisi = λ × işaretli hacim. λ şoku = likidite kuruluğu göstergesi. |

**Projeye yansıması:** Bizim panelde taker-buy sadece **saatlik agregat**; 1m/5m zamansal yapı kayboluyor. Tick veride OFI'nın **sönüm yarı-ömrü** ölçülmeden model kurulmaz: etki 5dk'da varsa günlük rebalance'a taşınamaz; 1–24sa sürüyorsa günlük feature olarak kullanılabilir. Cross-impact bulgusu, BTC OFI → altcoin forward return kanalını (N4'ün tick versiyonu) test etmeyi haklı çıkarır.

- **H14-1 (OFI persistence):** 1m işaretli akış (taker-buy − taker-sell) / toplam hacim, 15dk–24sa forward mid getirisini maliyet sonrası öngörür.
  - **Kill:** IC-decay eğrisinde maliyet-duyarlı ufukların hiçbirinde maliyet-sonrası IC ≤ 0 veya gün-blok bootstrap CI sıfırı içeriyorsa.
- **H14-2 (queue imbalance):** bookTicker kuyruk dengesizliği kısa ufukta (5–60dk) öngörür; günlük feature'a agregasyonu (günlük ortalama kuyruk dengesizliği) 24sa IC taşır mı?
  - **Kill:** 24sa maliyet-sonrası IC ≤ 0 ise intraday execution modeli (ayrı proje) gerekir → bu goal'de KILL (maker varsayımı yasak).
- **H14-3 (Kyle λ):** 1m |Δmid| / işaretli hacim (regülarize) likidite şoku; şok sonrası tersine dönüş (exhaustion).
  - **Kill:** Koşullu forward getiri (şok sonrası 1–24sa) işaretli/simli beklentiyi vermezse.
- **H14-4 (çapraz etki / BTC tick lead-lag):** BTC 1m OFI, altcoin 5–60dk forward return'ü öngörür.
  - **Kill:** Coin panelinde medyan maliyet-sonrası IC ≤ 0 ise.

## C. Perpetual funding / likidasyon dinamiği

| Kaynak | arXiv | Bulgusu |
|---|---|---|
| He, Manela, Ross & von Wachter, "Fundamentals of Perpetual Futures" | 2212.06888 (2022) | Perp fiyatı, funding mekanizmasıyla spot'a bağlanır; basis/funding kalıcı transfer kanalını tarifler. |
| Kim & Park, "Designing funding rates for perpetual futures" | 2506.08573 (2025) | Funding tasarımının crowded pozisyonları cezalandırma işlevi; aşırı funding = kalabalık yön göstergesi. |
| Giagkiozis & Said, "Reconciling Open Interest with Traded Volume in Perpetual Swaps" | 2310.14973 (2023) | OI ile hacim ilişkisi; OI düşüşü + hacim patlaması tasfiye profiliyle uyumlu olabilir (bizde OI politikası gereği feature **değil**, sadece hipotez kaynağı). |

**Projeye yansıması:** Carry edge'i (C1–C3) zaten funding/basis'ten geliyor ama **saatlik** çözünürlükte; settlement anı mikrozamanlaması (funding timestamp çevresi premium dinamiği) test edilmemiş ayrı bir hipotez. Likidasyon verisi arşivde güvenilir değildir; proxy: hacim patlaması + taker ekstermi + mark/last ayrışması.

- **H14-5 (funding-settlement zamanlaması):** Settlement çevresinde premium/funding lokal dinamiği sonraki 1–24sa getiriyi öngörür.
  - **Kill:** Settlement-olayı etrafı forward getiri IC'si maliyet sonrası ≤ 0 ise.
- **H14-6 (burst exhaustion):** Hacim z > eşik + taker ekstermi + sert 1sa hareket sonrası exhaustion/reversal.
  - **Kill:** Olay-sonrası koşullu getiri, maliyet sonrası ve işaret beklentisi yönünde değilse.

## D. Looped Transformer ve pretrain kalitesi (Looped-10M çekirdeği)

| Kaynak | arXiv | Bulgusu |
|---|---|---|
| Dehghani et al., "Universal Transformers" | 1807.03819 (2018) | Aynı katman bloğunun recurrent uygulanması (weight sharing + adım başına yeniden capacitasyon) — parametre verimli derinlik. |
| Giannou et al., "Looped Transformers as Programmable Computers" | 2301.13196 (2023) | Loop'lu Transformer sabit derinlikte algoritmik görevleri çözebilir; loop sayısı "compute derinliği" görevi görür. |
| Yang et al., "Looped Transformers are Better at Learning Learning Algorithms" | 2311.12424 (2023) | Looped mimari, in-context öğrenme görevlerinde aynı parametreyle daha iyi genelleme. |
| Huang et al., "Deep Networks with Stochastic Depth" | 1603.09382 (2016) | Katman-drop (stochastic depth) derin ağlarda regularizasyon; loop'lu yapıda loop-drop varyantı doğal. |
| Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla) | 2203.15556 (2022) | Kapasite/data/compute dengesi: parametre büyütmek, veri büyütmeden optimal değil. **Bizim dersimiz: 10M parametre ancak tick-büyütülmüş veriyle anlamlı; aksi hâlde M9 dersi tekrarlanır.** |
| Schulman et al., "Proximal Policy Optimization Algorithms" | 1707.06347 (2017) | Clipped surrogate PPO; bizde KL-to-ref anchor'lı varyant (Phase 9–12 pratiği). |
| Shao et al., DeepSeekMath (GRPO) | 2402.03300 (2024) | Group-relative advantage; critic-free RL post-training alternatifi. |

**Projeye yansıması:** Phase 9/10 kanıtı: pretrain val Huber epoch 1–2'de ~0,362 dibini görüp sonra bozuldu — sorun **optimizasyon/regularizasyon kalitesi + effective data**, sadece parametre sayısı değil. Looped mimari, unique parametreyi (~10M hedefi) effective derinlikten ayırır: aynı unique bloğun 2–4 recurrent geçişi, overfit riskini yeni katman eklemekten düşük tutarken hesaplama derinliğini artırır. Pretrain kalite kapısı (val Huber < 0,362 + step-0 paritesi) bu yüzden RL öncesi zorunlu.

- **L1:** Looped backbone, aynı unique parametre bütçesinde loop'suz eşdeğerinden daha iyi pretrain val Huber üretir (iç-val karşılaştırması, tek koşu çifti).
  - **Kill:** Looped val Huber ≥ loop'suz eşdeğer veya ≥ 0,362 ise RL aşaması koşulmaz.
- **L2:** Pretrain kalite teknikleri (EMA, warmup+cosine, stochastic-depth, contiguous sampling, erken durdurma) train/val gap'ini M9'daki ~2,7×'ten küçültür.
  - **Kill:** Gap küçülmezse "kalite iyileştirme" iddiası düşer; mimari RL'e taşınmaz.

## E. Sentez: bu literatürden çıkan protokol kararları

1. **Edge önce, model sonra.** OFI/queue literatürü kısa-horizon etkiyi gösterir; bizim execution'ımız günlük rebalance + taker maliyet. IC-decay eğrisi (5dk→24sa) kapı olmadan Transformer koşusu yok.
2. **Meta-labeling, birincil modeli değiştirmeden execution kalitesini artırır** — Phase 10'un dört kaybı tam bu katmanın hedefi.
3. **Chinchilla dersi:** 10M parametre, ancak tick veriyle büyüyen effective sample ile savunulabilir; bu yüzden sıra: tick event-study → (kanıt varsa) feature'lar → looped pretrain kapısı → RL.
4. **Maliyet gerçekçiliği:** LOB derin-öğrenme literatüründe bile maker/latency varsayımı edge'i şişirir; bizde tek geçerli kanıt taker-maliyet sonrası IC'dir.
5. **Looped literatürü:** recurrent depth, unique parametreyi şişirmeden compute derinliği sağlar — 10M unique parametre hedefi ile loop birleşik tasarım: geniş unique blok (d=384 sınıfı) × 2–4 loop. Nihai sayı kodda assert ile kilitlenir.
