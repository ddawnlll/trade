# Phase 18 Turnuva Kolu — Sonuclar (issue #16)

On kayit: `research/phase18/TOURNAMENT.md` (8 varyant kosudan once yazildi,
ilk commit `e0eea20`; kirilim araligindaki imkansiz-kosul duzeltmesi kosu oncesi
`9a4405a`'da, varyantlar/esikler degismeden). Kosu: `measure_tournament.py`,
sonuclar `tournament_results.json` + islem defteri `tournament_trades.csv` (2.288 satir).

## Hukum: KILL

Sekiz varyantin hicbiri gecmedi. Kaldiracla kurtarilmaz; 1x ve 2x maliyetle olculdu,
hukum 2x uzerindendir. Tum islemler 1x kaldirac varsayimiyla, muhurden once
(en gec cikis 2024-12-08) ve 1 dk mumlarla, ayni dakikada stop once sayilarak kosuldu.

| Varyant | n | Isabet (1x) | Ort. net 1x (bps) | Ort. net 2x (bps) | Toplam 2x | En iyi 5 haric 2x | Odeme |
|---|---:|---:|---:|---:|---:|---:|---:|
| T16-TOP10-S05-TRAIL | 148 | %10,1 | -33,2 | -64,0 | -%94,7 | -%128,7 | 4,70 |
| T16-TOP10-S05-TP3 | 148 | %16,9 | -35,5 | -65,3 | -%96,7 | -%112,7 | 2,41 |
| T16-TOP10-S10-TRAIL | 148 | %25,0 | -2,3 | -33,0 | -%48,9 | -%104,7 | 2,93 |
| T16-TOP10-S10-TP3 | 148 | %25,0 | +0,5 | -29,1 | -%43,0 | -%83,0 | 3,02 |
| T16-TOP30-S05-TRAIL | 424 | %11,1 | -34,6 | -67,5 | -%286,1 | -%335,8 | 4,13 |
| T16-TOP30-S05-TP3 | 424 | %16,7 | -35,0 | -66,9 | -%283,4 | -%303,6 | 2,49 |
| T16-TOP30-S10-TRAIL | 424 | %24,8 | -19,3 | -52,1 | -%221,1 | -%291,2 | 2,43 |
| T16-TOP30-S10-TP3 | 424 | %24,8 | -13,4 | -45,2 | -%191,6 | -%245,5 | 2,61 |

Sartlar: n>=20 (hepsi sagladi), 2x maliyetle pozitif beklenti (hicbiri saglamadi),
en iyi 5 cikarilinca hala karli (hicbiri saglamadi). Her varyant her yilda (2022/2023/2024)
2x maliyetle negatifti. Brüt (maliyet oncesi) beklenti de dar stoplarda (S05)
negatif (-1,4 ile -5,7 bps); genis stoplarda (+13 ile +30 bps) brutu maliyetler
(yaklasik 30 bps/islem 1x) yedi.

Kapsama: test penceresinde 696 sinyal adayi; 243'u ayni coin cakismasi nedeniyle,
1'i giris mumu olmadigi icin atlandi. Cikislar: S05 trail varyantlarinda islemlerin
tamami stop ile kapandi (ortalama tutma 95-152 dk); TP3 varyantlarinda hedef
vurusu %17-20. Isabet %10-25 bandinda, odeme orani 2,4-4,7 — az isabet buyuk kazanc
profili olusmuyor; buyuk kazanclar da kaybedenlerin sikligini telafi etmiyor.
