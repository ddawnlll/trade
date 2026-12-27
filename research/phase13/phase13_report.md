# Phase 13 Report — Trade-Episode Meta-Labeling (`phase13_meta`)

**Verdict: KILL (her iki meta-model de ön-kayıtlı val kapısında elendi; Selection'a bakılmadı)**
**Prereg:** `phase13_preregistration.md` (SHA-256 kilitli, koşu öncesi doğrulandı) · **Literatür:** `arxiv_literature_review.md`

## Anchor reproduction (K1 = C3 + geniş stop + deadband CPPI, `$10,000 top30_pit`, taker_1x)
Yeniden üretilen panel (945.343 satır, max_ts 2023-12-17 < mühür) ile K1 anchor'ları Phase 12'ye yakın üretildi:

| Slice | Net PnL | %/ay | Ann LogG | Sharpe | MaxDD | Phase 12 karşılığı |
|---|---:|---:|---:|---:|---:|---|
| Pre-train 1× | +$3,964.52 | +%1,58 | 0,188 | 1,56 | %9,59 | — (yeni) |
| Selection 1× | +$3,214.54 | +%1,99 | 0,236 | 1,81 | %8,80 | +$3,242.59 / +%2,00 (fark %−0,9) |
| Selection 2× | +$6,967.85 | +%3,80 | 0,448 | 1,82 | %15,70 | +$7,148.86 / +%3,88 (fark %−2,5) |

## Episode dataset
- Pre-train K1 1×: **1.889 kapalı episode** (29 open-at-end hariç), Train 1.511 / Val 377 (kronolojik %80/%20, 3 gün purge).
- **Reconciliation uyarısı:** fill_events'ten yeniden kurulan episode net toplamı engine PnL'sinin **+%458,86 (pre) / +%387,55 (sel)** üzerinde. Kaynak: gross'un fill-fiyatı teleskopu + funding'in kümülatif settlement integrali (mark referansı) yaklaşıklığı ve flip maliyet atfı. Etiketler bu yüzden gürültülü; mutlak büyüklükler değil **sıralama/kapı kararları** yorumlanır. (Küçük fark doğrulamada WARN.)

## Meta-modeller (loss değerleri)
| Model | Train logloss | **Val logloss** | Val Brier | Val AUC | **Val Spearman (prob vs net_r)** | Kapı eşiği | Val gate frac | Val gated net | Val anchor net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M13_logreg | 0,631 | **0,637** | 0,223 | 0,509 | **+0,004** | 0,50 | **%0,8** | +$19,47 | −$867,25 |
| M13_hgb | 0,085 | **0,808** | 0,276 | 0,509 | **−0,019** | 0,40 | %32,6 | −$308,84 | −$867,25 |

Base-rate logloss (hep çoğunluk sınıfı) ≈ 0,63 civarıdır; logreg val'da pratikte **öğrenmemiş**, HGB val'da belirgin **overfit** (train 0,085 → val 0,808).

## Kill kararları (ön-kayıtlı kriterler, sonradan gevşetilmedi)
1. **M13_logreg — KILL:** Kapı Val episode'larının %0,8'ini açıyor (< %10 alt sınırı, H3 tipi dejenere abstention). Val gated net (+$19,47, ~3 episode) bu yüzden iyileşme sayılmaz.
2. **M13_hgb — KILL:** Val Spearman ≤ 0 (−0,019). Val gated episode toplamındaki görünür iyileşme (−$308,84 vs −$867,25) negatif rank korelasyonu ve çöken val logloss karşısında eşik-ızgara artığıdır; ön-kayıt "Spearman ≤ 0 ise hiçbir threshold üretilmez" dediği için kurtarma koşusu yapılmadı.

İki model de öldüğü için **pretrain ekran koşusu ve Selection değerlendirmesi yapılmadı** (tasarım gereği; Selection'a bakmak protokol ihlali olurdu). Gate NPZ artefaktı üretilmedi; `meta13_*` src preset'leri artefakt yokluğunda çalışmaz (bilerek — sahte sinyal üretilmedi).

## %10/ay hedefi mesafesi
Değişmedi: anchor Selection 1× **+%1,99/ay**, 2× **+%3,80/ay** (hedefin sırasıyla %20 / %38'i; log-growth açığı ~5× / ~2,6×). Phase 13'ün katkısı getiri değil, bilgi: **episode-seviyesi meta-öğrenme, günlük feature'larla bu episode'ların sonucunu öngöremiyor** (AUC ≈ 0,51 her iki modelde). Sıradaki bilgi kaynağı adayı Phase 14 tick akışı.

## Sınırlılıklar
- Etiket gürültüsü (recon +%11–12) meta-modelin tavanını düşürür; yine de AUC 0,51 bandı, gürültünün tek başına açıklayamayacağı kadar sıfır sinyaline işaret eder.
- `prev20` feature'ı anchor geçmişinden hesaplanır (causal; kapılı geçmişten değil) — kapı hiç koşulamadığı için bu yaklaşımın etkisi ölçülmedi.
- Val dönemi (pre-train son %20) anchor açısından negatif bir dönemdir (−$867); kapı bu rejimde seçildi, rejim-bağımlılığı Phase 14 feature'larıyla ayrıca test edilecek.
