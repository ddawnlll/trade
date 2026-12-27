# Phase 13 Red Team Review

**Rol:** Adversarial reviewer — kill kararının protokol-dışı yollardan kurtarılıp kurtarılamayacağını ve etiket/veri kusurlarının sonucu değiştirip değiştirmeyeceğini sınar.
**Kapsam:** `phase13_results.json`, `phase13_report.md`, `run_phase13_meta.py`, `verify_phase13.py` (10/10 PASS).

## Bulgular

1. **[Etiket gürültüsü — WARN, karar değiştirmez]** Episode reconstruction net'i engine PnL'sinin +%11,6/+%12,1 üzerinde. Funding integrali mark referanslı ve flip maliyet atfı oransal; etiketler sistematik yukarı eğilimli gürültülü. Buna rağmen iki bağımsız model ailesi de val AUC ≈ 0,509 veriyor; gürültü tek başına bu kadar temiz bir sıfırı iki modelde birden üretmez (üretseydi HGB train'de de 0,51 kalırdı — train AUC/logloss ezberliyken val 0,51). Sonuç: sinyal yok hükmü gürültüden daha güçlü.
2. **[Val rejimi tek taraflı — bilgi]** Val dilimi anchor için −$867 negatif dönem. Eşik bu rejimde seçildi. Pozitif rejimde kapı davranışı bilinmiyor; ancak ön-kayıt kapısı tam da bu yüzden val'a kilitliydi — rejim değişince eşiği yeniden seçmek yasak. Sınırlılık olarak kabul edildi, Phase 14'te rejim-koşullu IC ayrıca ölçülecek.
3. **[Logreg eşik patolojisi — design]** Logreg val gated toplamı (+$19) %0,8 gate ile "neredeyse hiç trade etme" stratejisidir. Ön-kayıttaki <%10 dejenerasyon kill'i bunu doğru yakaladı; H3'ün (Phase 11) boş-model patolojisinin meta versiyonu olacaktı.
4. **[HGB val iyileşmesi tuzağı — design doğru işledi]** HGB val gated episode toplamı anchor'dan iyi (−$309 vs −$867). Rank korelasyonu negatifken eşik ızgarası toplamı iyileştirebilir; ön-kayıttaki "Spearman ≤ 0 → hiçbir threshold yok" kuralı bu tuzağı kapattı. Kural sonradan gevşetilmedi. ✓
5. **[prev20 feature yaklaşımı — test edilmedi]** Gate hiç koşulamadığı için anchor-geçmişi vs kapılı-geçmiş farkı ölçülemedi. Phase 14B'de (varsa) aynı tuzak için feature'lar kapıdan bağımsız (coin-gün) tanımlanacak.
6. **[Panel rebuild sapması — kabul]** Anchor Selection 1× −%0,9, 2× −%2,5 (patch indirme farkları). %5 tolerans içinde; Phase 12 sayılarıyla karıştırılmamalı, raporda ayrı etiketlendi.

## Karar
Kill kararları ön-kayıtla birebir tutarlı; Selection'a bakılmaması protokolün doğru uygulamasıdır. **Phase 13: KILL. Kurtarma koşusu önerilmez.** Bilgi değeri: günlük feature setiyle episode sonucu öngörülemiyor → Phase 14 tick akışı bu sorunun cevabı olabilecek tek yeni bilgi kaynağı.
