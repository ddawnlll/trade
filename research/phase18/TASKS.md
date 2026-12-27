# Phase 18 görevleri

Ayrıntılar GitHub issue'larında. Bağımlılığı kapanmayan işe başlanmaz.

| Issue | İş | Etiket | Bağımlılık |
|---|---|---|---|
| [#1](https://github.com/ddawnlll/trade/issues/1) | [repo] Phase 13–17 kodunu ve Phase 18 tasarımını yayımla | needs-owner, P0 | yok |
| [#2](https://github.com/ddawnlll/trade/issues/2) | [eval] Phase 18 sınav düzeneği ve ön kayıt taslağı | agent-ready, eval, P0 | #1 |
| [#3](https://github.com/ddawnlll/trade/issues/3) | [data] 1 dakikalık vadeli mum verisi: tüm uygun coinler, 2020-07 – 2024-12 | agent-ready, data, P0 | #1 |
| [#4](https://github.com/ddawnlll/trade/issues/4) | [data] 1 dakikalık spot mum verisi: 2017-08 – 2024-12 | agent-ready, data, P0 | #1 |
| [#5](https://github.com/ddawnlll/trade/issues/5) | [data] Açık pozisyon ve long/short oranları (ayrı kol) | agent-ready, data, P0 | #1 |
| [#6](https://github.com/ddawnlll/trade/issues/6) | [data] Günlük internet verisi: duygu, stablecoin, on-chain, ilgi, makro | agent-ready, data, P1 | #1 |
| [#7](https://github.com/ddawnlll/trade/issues/7) | [data] GDELT haber verisi: bir aylık pilot | agent-ready, data, P2 | #6 |
| [#8](https://github.com/ddawnlll/trade/issues/8) | [eval] Sızıntı testleri | agent-ready, eval, P0 | #2, #3 |
| [#9](https://github.com/ddawnlll/trade/issues/9) | [model] LightGBM kıyas modeli | agent-ready, model, P0 | #2, #3, #5, #8 |
| [#10](https://github.com/ddawnlll/trade/issues/10) | [model] K2-100M model kodu | agent-ready, model, P0 | #1 |
| [#11](https://github.com/ddawnlll/trade/issues/11) | [model] Modal eğitim hattı ve smoke test | agent-ready, model, P0 | #3, #10 |
| [#12](https://github.com/ddawnlll/trade/issues/12) | [model] Ölçek testi: 6M / 25M / 100M, yalnızca birinci tur | needs-owner, model, P1 | #4, #8, #9, #11 |
| [#13](https://github.com/ddawnlll/trade/issues/13) | [model] Karar katmanı: maliyet sonrası büyümeye eğitim | agent-ready, model, P1 | #2, #10 |
| [#14](https://github.com/ddawnlll/trade/issues/14) | [eval] Üç yıllık sınav: K2-100M, 3 tur × 3 seed | needs-owner, eval, P1 | #12, #13 |
| [#15](https://github.com/ddawnlll/trade/issues/15) | [eval] Bağımsız doğrulama | agent-ready, eval, P1 | #14 |
| [#16](https://github.com/ddawnlll/trade/issues/16) | [eval] Turnuva kolu: dar stoplu kırılım stratejisi | agent-ready, eval, P1 | #2, #3 |
| [#17](https://github.com/ddawnlll/trade/issues/17) | [eval] Risk kademeleri: oynaklık, getiri ve düşüş tablosu | agent-ready, eval, P2 | #2 |
| [#18](https://github.com/ddawnlll/trade/issues/18) | [paper] K2'yi canlı paper'a ekle | needs-owner, paper, P2 | #15 |
| [#19](https://github.com/ddawnlll/trade/issues/19) | [paper] Binance istemcisi `Retry-After` süresine uysun | agent-ready, bug, paper, P1 | #1 |
| [#20](https://github.com/ddawnlll/trade/issues/20) | [paper] Motor 10 günden uzun kapalı kalınca funding eksik kalıyor | agent-ready, bug, paper, P1 | #1 |
| [#21](https://github.com/ddawnlll/trade/issues/21) | [repo] GitHub CI: panel gerektirmeyen testler | agent-ready, enhancement, P1 | #1 |
| [#22](https://github.com/ddawnlll/trade/issues/22) | [repo] 7/24 ajan döngüsü | needs-owner, P0 | #1, #21 |
