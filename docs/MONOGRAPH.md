# Monograph Extraction: Sürekli öğrenen Transformer (doc.pdf)

> **Extraction & Verification Header (English — Verified 2026-12-24)**
> - **Source file**: `doc.pdf` (18 pages, dated Dec 24, 2026, author: Yusuf).
> - **Version checks (all 5 confirmed present)**:
>   1. **14 inputs**: Section 4, p. 4 (`3 + 3 + 1 + 1 + 2 + 2 + 2 = 14`).
>   2. **Data from January 2021**: Section 4, p. 3 ("Ocak 2021’de başlar ve 2026 sonuna kadar 6 yıl eder").
>   3. **3.0-year final slice**: Section 10.1, p. 15 ("Son dilim | 50% | 3,0 yıl | Tek seferlik final testi").
>   4. **Portfolio multiplier `m_t`**: Section 5.3, p. 8.
>   5. **Weekly from-scratch retraining as main rival**: Section 7.3 (p. 12) and Section 10.2 (pp. 15–16).
> - **Visual equation audit**: Every rendered equation on **pages 2, 7, 8, 9, and 12** was visually inspected via high-resolution page images (`ContentLayers: ["page_image"], MediaResolution: "high"`). Equations in `doc.pdf` are displayed as literal LaTeX strings inside grey rounded boxes. **Zero dropped minus signs and zero uncertain glyphs** were found across all 11 equations:
>   1. p. 2 (Sec 2.1): `p^{*} = \frac{h + c}{2h}` — verified (table check: 66.7%, 55.0%, 52.5%).
>   2. p. 7 (Sec 5.2, step 1): `\mu_{t,h} = \sigma_t \sqrt{h} \sum_{k=1}^{7} \omega_k \, \hat{q}_{t,h}^{\tau_k}, \quad \omega = (0.06,\ 0.115,\ 0.20,\ 0.25,\ 0.20,\ 0.115,\ 0.06)` — verified (`sum(omega) = 1.000`).
>   3. p. 7 (Sec 5.2, step 2): `e_t = \sum_h w_h \, \frac{\mu_{t,h} - F_{t,h}}{h}, \quad s_t = \sigma_t \sum_h w_h \, \frac{\hat{q}_{t,h}^{0.90} - \hat{q}_{t,h}^{0.10}}{2.56}` — verified (minus signs intact).
>   4. p. 7 (Sec 5.2, step 3a): `\tilde{a}_t = \frac{e_t}{m_t \gamma s_t^2}, \quad b_t = \frac{c_t}{m_t \gamma s_t^2 H}` — verified.
>   5. p. 7 (Sec 5.2, step 3b): `a_t = \operatorname{clip}\Big( a_{t-1} + \operatorname{sign}(\tilde{a}_t - a_{t-1}) \, \max\big(|\tilde{a}_t - a_{t-1}| - b_t,\ 0\big),\ -1,\ 1 \Big)` — verified (all minus signs intact, bounds `-1, 1`).
>   6. p. 8 (Sec 5.3): `m_t = \min\Big\{ m \ge 1 \ :\ \tfrac{1}{N} \sqrt{a_t(m)^{\top} \, \Sigma_t \, a_t(m)} \ \le\ \sigma_{\text{hedef}} \Big\}` — verified.
>   7. p. 9 (Sec 6.1a): `y_{t,h} = \frac{\ln(\bar{P}_{t+h}/\bar{P}_t)}{\sigma_t \sqrt{h}}` — verified.
>   8. p. 9 (Sec 6.1b): `\mathcal{L}_{\text{tahmin}} = \frac{1}{|H||Q|} \sum_{h \in H} \sum_{\tau \in Q} \max\big(\tau e,\ (\tau - 1)e\big), \quad e = y_{t,h} - \hat{q}_{t,h}^{\tau}` — verified (all minus signs intact).
>   9. p. 9 (Sec 6.2a): `R_{t+1} = \frac{1}{N} \sum_i \Big[ a_{i,t}\,(r_{i,t+1} - f_{i,t+1}) - c_{i,t}\,|a_{i,t} - a_{i,t-1}| \Big]` — verified (all minus signs intact).
>   10. p. 9 (Sec 6.2b): `\mathcal{L}_{\text{poz}} = \frac{1}{T} \sum_t \Big[ \tfrac{\lambda}{2} R_{t+1}^2 - R_{t+1} \Big]` — verified (minus sign intact).
>   11. p. 12 (Sec 7.3): `\bar{\theta}_t = (1 - \alpha)\,\bar{\theta}_{t-1} + \alpha\,\theta_t` — verified (minus sign intact).
> - **Note on status**: Everything below is a set of untested hypotheses, NOT verified empirical truth.

---

# Sürekli öğrenen Transformer: kripto vadeli işlemleri için bir model tasarımı

Dec 24, 2026 · Yusuf

## Özet

Bu monografi, ağırlıklarını her saat güncelleyen, yaklaşık 170 bin parametreli bir Transformer tasarlar. Model, 30 coinin 1 saatlik vadeli işlem verisinden getiri dağılımını tahmin eder. Sonuç belli olunca hatasını hesaplar ve kendi ağırlıklarını değiştirir.

Tasarımın üç dayanağı var:

- **Her mumdan öğrenme.** Model yalnızca kendi işlemlerinden değil, izlenen bütün coinlerin her mumundan öğrenir.
- **Yavaş kopya ile işlem.** Tahmini, öğrenen ağırlıklar değil, onların yavaş ortalaması üretir.
- **İki kıyas.** Donmuş ikiz, öğrenmenin gerekli olup olmadığını gösterir. Her hafta sıfırdan eğitilen kopya ise saatlik güncellemenin gerekli olup olmadığını gösterir.

**Kanıt durumu:** Bu bir tasarımdır. Model henüz eğitilmedi, hiçbir deney yapılmadı. Verilen hiperparametreler başlangıç değerleridir; kârlılık iddiası yoktur.

## 1. Problem ve kapsam

Araştırma sorusu şudur: Ağırlıklarını canlıda sürekli güncelleyen bir Transformer, aynı modelin donmuş ve her hafta sıfırdan eğitilen hallerinden maliyet sonrası daha iyi olur mu?

Model her saat, her coin için iki şey üretir:

1. Gelecek 1, 4 ve 24 saatlik getirinin olasılık dağılımı.
2. −1 (tam short) ile +1 (tam long) arasında bir hedef pozisyon. 0, beklemek demektir.

İlk sürümde dışarıya yalnızca olasılık dağılımı sinyal olarak verilir. Pozisyon kuralı emir göndermez, ama testlerdeki net getiri onunla hesaplanır. Böylece dağılımın işe yarayıp yaramadığı sabit ve bilinen bir karar kuralıyla ölçülür.

Kapsam dışı kalanlar: 1 saatten kısa vade, emir defteri verisi, haber ve sosyal medya metni, kaldıraç seçimi.

## 2. Piyasada öğrenmek neden zor

Piyasa verisinde sinyal zayıf, maliyet sabit ve kurallar değişkendir. Tasarımdaki her karar bu üç zorluktan birine cevaptır.

### 2.1 Maliyet kısa vadeyi eler

Hedef ve stop eşit uzaklıkta ($h$), gidiş-dönüş maliyeti $c$ ise başabaş isabet oranı:

$$p^{*} = \frac{h + c}{2h}$$

Maliyet %0,10 varsayıldığında:

| Hedef ve stop (%) | Başabaş isabet (%) |
| --- | --- |
| 0,3 | 66,7 |
| 1 | 55,0 |
| 2 | 52,5 |

Kaldıraç bu oranı değiştirmez, çünkü kazancı ve maliyeti aynı katla büyütür. 1 saat ve üstü vadelerin seçilme nedeni budur.

### 2.2 İşlem sonucu az bilgi taşır

%55 isabeti yazı turadan ayırmak için yaklaşık 785 bağımsız işlem gerekir (iki yönlü %5 anlamlılık, %80 güç). Günde 5 işlemle bu 157 gün eder. Yalnızca kendi işlemlerinden öğrenen bir model, bu süre boyunca büyük ölçüde şansa uyum sağlar.

Buna karşılık küçük bir hesabın emri fiyatı pek etkilemez. Long, short ve beklemenin sonucu her mum için sonradan hesaplanabilir. 30 coin, günde 720 örnek demektir.

### 2.3 Örnekler bağımsız değildir

Üç yıllık veri 30 coinde yaklaşık 788 bin mum eder. Ancak coinler birlikte hareket eder, ardışık mumlar da birbirine benzer. Etkin örnek sayısı bu yüzden çok daha azdır. Model küçük başlar ve boyutu deneyle seçilir (bölüm 5.1).

Bu tasarım yalnızca günlük BTC verisiyle eğitilmemelidir. 7 yıllık günlük veri yaklaşık 2.555 örnek eder. 830 bin parametreli bir model o durumda örnek başına yaklaşık 325 parametre taşır ve veriyi ezberler.

## 3. İlgili çalışmalar

Tasarımın parçaları tek tek denenmiştir. Hepsini kripto vadeli işlemlerde birleştiren bir sonuç bu çalışma için taranan kaynaklarda bulunmadı.

| Çalışma | Gösterdiği | Bu tasarıma etkisi |
| --- | --- | --- |
| Moody ve Saffell, 1998 | Kâr veya Sharpe oranı, fiyat tahmini aracı olmadan doğrudan eğitilebilir | Pozisyon loss’u (bölüm 6.2) |
| Borrageiro ve ark., 2021 | Çevrim içi öğrenen bir döviz ajanı, 7 yıllık testte maliyet sonrası 0,52 bilgi oranına ulaşmış | Gerçekçi beklenti: iyi sonuç bile mütevazıdır |
| Zeng ve ark., 2022 | Tek katmanlı doğrusal modeller, dokuz veri setinde uzun vadeli tahmin Transformer’larını geçmiş | Doğrusal rakip zorunlu (bölüm 10) |
| Rolnick ve ark., 2019 | Eski deneyimi yeniden oynatmak unutmayı belirgin azaltır; sınırlı bir bellek de neredeyse yeterlidir | Tekrar belleği (bölüm 7.2) |
| Dohare ve ark., 2024 | Uzun süre güncellenen ağlar yeni şey öğrenme yetisini yitirir; Adam bunu ağırlaştırır, L2 kısmen hafifletir | Plastisite koruması (bölüm 7.4) |
| Bailey ve López de Prado, 2014 | Çok sayıda deneme arasından seçilen Sharpe oranı şişkindir | Düzeltilmiş Sharpe (bölüm 10) |
| Constructor CLA-1, 2026 | 2,7 milyar parametreli model, dağıtımdayken ağırlıklarını güncelliyor | Çıkış fikri: tahmin et, hatandan öğren |

CLA-1’den yalnızca öğrenme ilkesi alınmıştır. O model Transformer değil, yinelemeli bir ağdır. Sayfası standart bir benchmark, makale veya kod vermediği için kanıt olarak kullanılmaz.

## 4. Veri ve girdiler

Ana veri, her ay yeniden seçilen 30 likit USDT vadeli kontratının gerçek 1 saatlik geçmişidir. Veri Ocak 2021’de başlar ve 2026 sonuna kadar 6 yıl eder. 2020’nin başında Binance’te yalnızca 17 dolayında kontrat vardı. Ocak 2021’de 60 gününü doldurmuş 30 coin bulunup bulunmadığı veri çekilince sayılır.

Her coin ve saat için 14 girdi vardır:

| Grup | Girdi | Adet |
| --- | --- | --- |
| Getiri | 1, 4 ve 24 saatlik getiri, volatiliteye bölünmüş | 3 |
| Mum şekli | Gövde ve iki fitil, volatiliteye bölünmüş | 3 |
| Volatilite | Kısa ve uzun volatilitenin oranı, logaritması | 1 |
| Hacim | Hacmin 7 günlük ortalamasına oranı, logaritması | 1 |
| Türev piyasa | Saat başına funding oranı, sonraki ödemeye kalan süre | 2 |
| Piyasa geneli | BTC’nin 1 ve 24 saatlik getirisi | 2 |
| Zaman | Günün saati, sinüs ve kosinüs olarak | 2 |

Üç kural geçerlidir:

- **Ham fiyat girmez.** Fiyat seviyesi zamanla kayar ve model onu ezberler.
- **Ölçekler geçmişten hesaplanır.** Bir mumun normalizasyonunda o mumdan sonraki hiçbir veri kullanılmaz.
- **Her girdinin yayınlanma saati tutulur.** Funding, ancak gerçekten erişilebilir olduğu andan sonra girer.

Funding ödeme aralığı kontrata ve zamana göre değişebilir. Oran bu yüzden o andaki aralığa bölünür ve saat başına yazılır.

Bütün girdiler −5 ile +5 arasında kırpılır. Böylece tek bir haber mumu eğitimi ele geçiremez.

### 4.1 Coin listesi o günün bilgisiyle kurulur

Liste her ayın ilk günü, önceki 30 günün işlem hacmine göre yeniden seçilir. Bugünün popüler coinleriyle geçmişi test etmek geleceği sızdırır.

- Bir coin, ilk 60 gününü doldurmadan listeye giremez. Bu süre 256 mumluk pencereyi ve volatilite hesabını doldurur.
- Uygun coin 30’dan azsa hepsi kullanılır ve hesaplardaki $N$ o ayki sayıdır. 10’dan azsa o ay kullanılmaz.
- Listeden düşen coindeki pozisyon ay başında kapatılır ve maliyeti hesaba yazılır. Yeni giren coin sıfır pozisyonla başlar.
- Silinen kontratlar, işlem gördükleri dönemde listede kalır. Kontrat, hacmi sıfırdan büyük olan son mumda bitmiş sayılır ve pozisyon o fiyattan kapatılır.

### 4.2 Verinin kaynağı ve eksikleri

Gerekli verinin tamamı Binance’in ücretsiz arşivinde görünüyor; tek istisna eski açık pozisyon verisidir. Arşiv, silinmiş SRM kontratı üzerinden 24 Aralık 2026’da kontrol edildi.

| Veri | Durum |
| --- | --- |
| 1 dakikalık mum | Var, SRM için Eylül 2020’den başlıyor |
| Funding | Var, aylık dosyalar |
| Prim endeksi | Var, SRM için Eylül 2020 – Temmuz 2023 |
| Açık pozisyon | Eksik: BTC’de Eylül 2020’den, incelenen diğer dokuz coinde Aralık 2021’den başlıyor |

İki sonucu vardır:

- Açık pozisyon ilk sürümde yoktur. Tek bir girdi için bir yıla yakın geçmişten vazgeçilmez. Aralık 2021 sonrası veriyle ayrı bir deney olarak denenir.
- Silinen kontratların dosyaları silinmeden sonra da sürebilir. SRM’in aylık dosyası Aralık 2022’de yaklaşık 1,2 MB’tan 0,23 MB’a iniyor ve Mayıs 2024’e kadar öyle kalıyor. Bu, işlemsiz donuk mumlara işaret eder; dosya içeriği henüz açılıp doğrulanmadı. Son hacimli mum kuralı bu yüzden zorunludur.

## 5. Model mimarisi

Model, bütün coinlerin paylaştığı tek bir küçük, nedensel Transformer’dır. Nedensel demek, her mumun yalnızca kendisine ve geçmişe bakabilmesidir.

| Bileşen | Başlangıç değeri |
| --- | --- |
| Pencere | 256 mum (yaklaşık 10,7 gün); deneyle seçilir |
| Katman | 3 |
| Gizli boyut | 64 |
| Dikkat başlığı | 4 |
| İleri besleme boyutu | 256 |
| Tahmin çıkışı | 3 vade × 7 yüzdelik (%2, 10, 25, 50, 75, 90, 98) |
| Pozisyon çıkışı | Yüzdeliklerden türetilen 1 sayı, −1 ile +1 arasında (bölüm 5.2) |
| Toplam parametre | Yaklaşık 170 bin |

Coin kimliği modele verilmez. Böylece model “SOL hep yükselir” gibi bir ezber kuramaz ve listeye yeni eklenen bir coinde de çalışabilir.

Transformer burada bir varsayımdır, sonuç değildir. Aynı deneylerde doğrusal bir modeli ve LightGBM’i geçemezse yerini onlara bırakır.

### 5.1 Boyut ve pencere deneyle seçilir

170 bin parametre ve 256 mum birer başlangıç varsayımıdır. Orta dilimde önce üç boyut, 256 mumluk pencereyle karşılaştırılır:

| Boyut | Katman | Gizli boyut | Parametre |
| --- | --- | --- | --- |
| Küçük | 2 | 32 | 35 bin |
| Orta (varsayılan) | 3 | 64 | 170 bin |
| Büyük | 4 | 128 | 830 bin |

Sonra seçilen boyutla 64, 128, 256 ve 512 mumluk pencereler denenir. Kurallar şunlardır:

- Bütün adaylar aynı mumları tahmin eder. Her ayar üç farklı rastgele başlangıçla çalıştırılır.
- Ölçüt kâr değil, görülmemiş mumlardaki tahmin hatasıdır.
- En iyi adaydan anlamlı kötü olmayan en küçük boyut ve en kısa pencere seçilir.
- Eğitim hatası düşerken görülmemiş mumlardaki hata yükseliyorsa model ezberliyordur ve o boyut elenir.

Bu altı ayar, orta dilimdeki bütün diğer denemelerle birlikte deneme defterine yazılır (bölüm 10.1).

### 5.2 Pozisyon, tahminden türetilir

Pozisyon ayrı bir ağ değildir. Tahmin edilen dağılımdan, işlem maliyetinden, funding’den ve eldeki pozisyondan hesaplanır. Bütün büyüklükler ham getiri cinsindendir; böylece beklenen kazanç maliyetle doğrudan kıyaslanır.

**Adım 1: beklenen getiri.** Yedi yüzdeliğin ağırlıklı toplamı alınır ve volatiliteyle çarpılarak ham getiriye çevrilir:

$$\mu_{t,h} = \sigma_t \sqrt{h} \sum_{k=1}^{7} \omega_k \, \hat{q}_{t,h}^{\tau_k}, \quad \omega = (0.06,\ 0.115,\ 0.20,\ 0.25,\ 0.20,\ 0.115,\ 0.06)$$

$\omega$ sabittir ve yüzdelikler arası doğrusal dağılımın ortalamasını verir. Medyanın aksine çarpıklığı da hesaba katar.

**Adım 2: saat başına net avantaj ve risk.** $F$, gelecek $h$ saatte beklenen toplam funding’dir:

$$e_t = \sum_h w_h \, \frac{\mu_{t,h} - F_{t,h}}{h}, \quad s_t = \sigma_t \sum_h w_h \, \frac{\hat{q}_{t,h}^{0.90} - \hat{q}_{t,h}^{0.10}}{2.56}$$

$F$ yalnızca $h$ saatin içine düşen gerçek ödeme anlarını sayar. Sonraki ödeme 6 saat uzaktaysa 1 saatlik vadede $F$ sıfırdır. İlk ödeme, o ana kadarki prim endeksinden tahmin edilir. Sonraki ödemelerde oran, coinin 30 günlük ortalamasına doğru yaklaşır; yaklaşma hızı geçmiş veriden ölçülür.

**Adım 3: hedef ve işlemsizlik bandı.** $c$ tek yön maliyet, $m$ bütün coinlerde ortak olan portföy çarpanıdır (bölüm 5.3):

$$\tilde{a}_t = \frac{e_t}{m_t \gamma s_t^2}, \quad b_t = \frac{c_t}{m_t \gamma s_t^2 H}$$

$$a_t = \operatorname{clip}\Big( a_{t-1} + \operatorname{sign}(\tilde{a}_t - a_{t-1}) \, \max\big(|\tilde{a}_t - a_{t-1}| - b_t,\ 0\big),\ -1,\ 1 \Big)$$

$a = 1$, sermayenin $N$’de biri kadar long demektir. Bütün pozisyonların toplamı bu yüzden sermayeyi aşamaz.

Hedef, eldeki pozisyona banttan daha yakınsa işlem yapılmaz. Uzaksa pozisyon yalnızca bandın kenarına kadar taşınır. Bu kural, verilen $m$ için $H$ saat boyunca kazanç eksi risk eksi maliyeti en yüksek yapan pozisyonun kapalı çözümüdür.

Öğrenilen beş sayı vardır: üç vade ağırlığı ($w$, negatif olamaz, toplamı 1), riskten kaçınma ($\gamma > 0$) ve etkin tutma süresi ($H > 0$).

Kuralın sonuçları:

- Pozisyon yokken, $H$ saatlik net kazanç maliyeti aşmıyorsa işlem açılmaz.
- Sıfırdan açılan pozisyon her zaman net avantajın yönündedir.
- Eldeki pozisyon, sinyal zayıfça ters döndüğünde bir süre korunabilir. Bu bir çelişki değil, gereksiz al-sat maliyetinden kaçınmaktır.

Yüzdelikler birbirini geçemez: model medyanı ve pozitif aralıkları üretir. Kalan zayıflık en uçtaki %2’lik kuyruktur; ani çöküşün büyüklüğü oradadır ve bu ortalama onu eksik ölçer.

### 5.3 Portföy tek bahse dönüşmemelidir

Altcoinler BTC ile birlikte hareket eder. 30 coinde aynı yöndeki pozisyonlar pratikte tek bir büyük BTC bahsidir. Bu yüzden portföyün toplam riski sınırlanır:

$$m_t = \min\Big\{ m \ge 1 \ :\ \tfrac{1}{N} \sqrt{a_t(m)^{\top} \, \Sigma_t \, a_t(m)} \ \le\ \sigma_{\text{hedef}} \Big\}$$

Sınır aşılmıyorsa $m = 1$’dir ve hiçbir şey değişmez. Aşılıyorsa bütün coinlerde riskten kaçınma aynı oranda artırılır. Hedef ve bant birlikte küçülür; $m$ yeterince büyüdüğünde risk her zaman sınırın altına iner.

Pozisyonlar bant uygulandıktan sonra ayrıca çarpılıp küçültülmez. Öyle yapılsaydı kural, hedef eldeki pozisyonun üstündeyken satış yapabilirdi.

$\Sigma$, son 30 günün saatlik getirilerinden hesaplanan ve köşegenine doğru büzülen kovaryanstır. $\sigma$ hedefi yıllık %20 ile başlar; bu, saatlik yaklaşık %0,21 eder. Aynı kural eğitimde, testte ve canlıda çalışır.

## 6. Loss fonksiyonu

İki ayrı loss vardır ve farklı ağırlıkları eğitirler. Tahmin hatası Transformer’ı her saat günceller. Pozisyon loss’u yalnızca bölüm 5.2’deki beş sayıyı haftada bir günceller.

Pozisyon loss’u Transformer’a gradyan göndermez. Böylece gürültülü kâr sinyali tahminleri çarpıtamaz.

Beş sayı, türevsiz bir aramayla (CMA-ES) bulunur. Kuralın bandında ve kırpma sınırlarında türev sıfırdır; gradyanla arama orada takılabilir.

### 6.1 Tahmin hatası

Hedef, emrin gerçekten dolabileceği fiyattan ölçülür. $\bar{P}$, mum kapanışından sonraki 1–5 dakikanın ortalama fiyatıdır:

$$y_{t,h} = \frac{\ln(\bar{P}_{t+h}/\bar{P}_t)}{\sigma_t \sqrt{h}}$$

Model böylece emir dolmadan önce kaybolan hareketleri öğrenmez.

Model her vade için yedi yüzdelik tahmin eder ve yüzdelik (pinball) loss ile eğitilir:

$$\mathcal{L}_{\text{tahmin}} = \frac{1}{|H||Q|} \sum_{h \in H} \sum_{\tau \in Q} \max\big(\tau e,\ (\tau - 1)e\big), \quad e = y_{t,h} - \hat{q}_{t,h}^{\tau}$$

Bu seçim tek bir nokta yerine belirsizliği de öğretir. Uç hareketler, kare hataya göre çok daha az baskın olur.

Hedef yalnızca fiyat getirisidir. Funding bilinen bir kurala göre ödendiği için öğretilmez, pozisyon kuralında ayrıca düşülür.

### 6.2 Pozisyon loss’u

Loss tek tek coinlere değil, portföyün net getirisine bakar. $N$ o ayki coin sayısı, $r$ iki gerçekleşme fiyatı arasındaki getiri, $f$ o saatte ödenen funding, $c$ coine özel tek yön maliyettir:

$$R_{t+1} = \frac{1}{N} \sum_i \Big[ a_{i,t}\,(r_{i,t+1} - f_{i,t+1}) - c_{i,t}\,|a_{i,t} - a_{i,t-1}| \Big]$$

$$\mathcal{L}_{\text{poz}} = \frac{1}{T} \sum_t \Big[ \tfrac{\lambda}{2} R_{t+1}^2 - R_{t+1} \Big]$$

Loss küçültülür, yani net getiri büyütülür. $\lambda$ sabittir ve öğrenilmez; öğrenilseydi model riski görmezden gelerek loss’u düşürebilirdi.

Listeden düşen coinin kapanış maliyeti de bu toplama girer.

Bu, pekiştirmeli öğrenmenin (RL) en sade biçimi olan doğrudan politika aramasıdır. Emrin fiyatı etkilemediği varsayıldığı için her aday kural geçmişte baştan sona çalıştırılabilir ve rastgele deneme işlemi gerekmez. Hesap büyürse bu varsayım bozulur.

### 6.3 Maliyet ve gerçekleşme fiyatı

%0,10 gidiş-dönüş yalnızca en likit coinler için bir başlangıç varsayımıdır. Her coinin maliyeti komisyon, alış-satış farkının yarısı ve volatiliteyle büyüyen bir kaymadan oluşur.

Emir, mum kapanış fiyatından gerçekleşmiş sayılmaz. Testte, kapanıştan sonraki 1–5 dakikanın ortalama fiyatı kullanılır; bunun için 1 dakikalık veri gerekir. Kâr-zarar işlem fiyatıyla, funding ise mark fiyatıyla hesaplanır.

## 7. Sürekli öğrenme kuralı

Her mum kapandığında Transformer bir kez güncellenir. Güncelleme, yalnızca sonucu artık bilinen tahminlerden yapılır.

### 7.1 Etiket gecikmesi

4 saatlik bir tahminin hatası ancak 4 saat sonra hesaplanabilir. Her vade kendi süresi dolunca eğitime girer; 1 saatlik hedef 24 saatlik hedefi beklemez.

Her saat önce tahmin üretilir. Öğrenme, 1–5 dakikanın ortalama fiyatı belli olduktan sonra yapılır ve ancak bir sonraki tahmini etkiler.

Güncellemede 256 mumluk pencere güncel ağırlıklarla yeniden hesaplanır. Loss yalnızca pencerenin son 24 mumundan alınır, çünkü canlıda da model hep uzun bir geçmişle tahmin yapar. Vadesi dolmamış mum ve vade çiftleri maskelenir. Bu kural bozulursa gelecek eğitime sızar ve testler sahte kâr gösterir.

### 7.2 Her güncellemenin verisi

Örneklenen birim tek mum değil, 256 ardışık mumluk penceredir. Pencerelerin yarısı yakın geçmişten seçilir ve seçilme olasılığı 30 günde bir yarıya iner. Diğer yarısı bütün geçmişten eşit olasılıkla seçilir.

Bunun sonucunda 6 yıllık geçmişte eğitim payları şöyle dağılır:

| Mumun yaşı | Eğitimdeki payı (%) |
| --- | --- |
| 0–7 gün | 7,6 |
| 7–30 gün | 18,1 |
| 30–90 gün | 20,1 |
| 90 günden eski | 54,2 |

30 günlük yarı ömür bir başlangıç değeridir; 7 ve 90 gün de orta dilimde denenir. Haftalık sıfırdan eğitim de aynı payları kullanır, böylece iki kol yalnızca güncelleme biçimiyle ayrılır.

Pozisyon kuralı bu karışık örneklerle eğitilmez, çünkü bir önceki pozisyona bağlıdır. Haftada bir, son 12 ayın kesintisiz akışında ve bütün coinlerle birlikte eğitilir.

### 7.3 Dört hız

| Ağırlıklar | Güncelleme | Başlangıç hızı |
| --- | --- | --- |
| Çıkış katmanları | Her saat | $1 \times 10^{-4}$ |
| Transformer gövdesi | Her saat | $5 \times 10^{-6}$ |
| Yavaş kopya | Her saat, ortalama ile | $\alpha = 0,01$ |
| Pozisyon kuralı (5 sayı) | Haftada bir | Son 12 ayda yeniden uydurulur |

Yavaş kopyanın kuralı şudur:

$$\bar{\theta}_t = (1 - \alpha)\,\bar{\theta}_{t-1} + \alpha\,\theta_t$$

$\alpha = 0,01$ iken eski ağırlıkların etkisi yaklaşık 69 saatte yarıya, 9,5 günde onda birine iner. Tek bir kötü saat canlı tahmini neredeyse hiç değiştirmez.

Bunun bedeli gecikmedir. Ağırlıklar saatlik değişse de sistem yeni bir piyasa dönemine günler, hatta 1–2 hafta sonra uyum sağlar. Hızlı değişimi ağırlıklar değil, girdideki son 256 mum taşır.

Haftada bir sıfırdan eğitilen bir model de ortalama 3,5 gün geriden gelir, yani benzer bir zaman ölçeğinde çalışır. Üstelik çok daha basittir. Bu yüzden bölüm 10.2’deki en önemli rakip odur.

### 7.4 Öğrenme yetisini korumak

Uzun süre güncellenen ağlar yeni şey öğrenme yetisini kaybedebilir. Bu, unutmadan ayrı bir sorundur. Transformer’da sıfıra düşen birimleri saymak yeterli bir ölçü değildir, çünkü GELU birimleri tam sıfırda kalmaz.

- **Ölçü:** Ara katman çıktılarının etkin rankı her hafta, aynı sabit mum kümesinde ölçülür.
- **Önlem:** Ağırlık küçültme (L2) baştan açıktır.
- **Tepki:** Etkin rank ön eğitim sonundaki değerin yarısına inerse, bütün geçmişle sıfırdan yeni bir model eğitilir. Tek tek birimler yeniden başlatılmaz.
- **Deney:** AdamW, momentumlu SGD ile karşılaştırılır.

Her sıfırdan eğitim sayılır ve raporlanır. Final testinde birden fazla gerçekleşirse sonuç sürekli öğrenmeye değil, gerektiğinde yeniden eğitime yazılır.

## 8. Bozulma koruması

Model kendini bozarsa sistem bunu insan beklemeden fark eder ve son sağlam sürüme döner.

| Belirti | Ölçüm | Tepki |
| --- | --- | --- |
| Tek mumda aşırı güncelleme | Gradyan normu 1’i aşar | Gradyan kırpılır |
| Bozuk veri | Eksik mum, sıfır hacim, saat kayması | O saat güncelleme yapılmaz; mum belleğe yazılmaz |
| Yavaş sapma | 30 günlük tahmin hatası, güvenlik noktasından 3,6 standart hata kötü | Tam geri dönüş (bölüm 8.2) |
| Kalibrasyon kaybı | %10–90 aralığının 30 günlük kapsaması, %80’den 3,8 standart hata uzak | Sinyal durur, öğrenme sürer |

### 8.1 Eşikler belirsizliği hesaba katar

30 günde 30 coin 21.600 tahmin üretir, ama bunlar bağımsız değildir. Etkin sayı 30 ise, kusursuz kalibre bir modelin kapsaması bile zamanın yaklaşık %49’unda %75–85 bandının dışına çıkar. Sabit bir bant sürekli yanlış alarm verir.

Standart hatalar bu yüzden günlük bloklar yeniden örneklenerek (block bootstrap) hesaplanır. Bir blok, o günün bütün coinlerini birlikte taşır. 24 saatlik vadede örtüşme nedeniyle blok 3 gündür.

Test her gün tekrarlandığı için eşik ayrıca yükseltilir. %99’luk sıradan bir eşik 3 yıl boyunca her gün denenirse, kusursuz bir model bile yaklaşık %87 olasılıkla en az bir yanlış alarm verir. Alarm için 14 gün kesintisiz ihlal istemek bu olasılığı ancak %11’e indirir.

3,6 ve 3,8 standart hatalık eşikler, 3 yılda alarm başına toplam yanlış alarm olasılığını yaklaşık %5’te tutar. Sayılar bağımsız günler varsayan bir simülasyondan gelir ve gerçek veriyle yeniden ayarlanır. Bedeli, küçük bozulmaların geç yakalanmasıdır.

Geri dönüş kararı kâra değil tahmin hatasına bakar. Kâr 30 günde çoğunlukla şansı gösterir.

### 8.2 Tam geri dönüş

İki ayrı kopya tutulur, çünkü ölçüm ve kurtarma farklı işlerdir:

- **Kıyas ikizi** final testinin başında dondurulur ve hiç değişmez. Yalnızca öğrenmenin faydasını ölçer; ona dönülmez.
- **Güvenlik noktası** dönülecek sağlam yedektir. Üç ayda bir yavaş kopyadan yenilenir, ancak yavaş kopya o sürede ondan anlamlı kötü değilse. Testte ve canlıda aynı kural işler.

Geri dönüş şu adımlardan oluşur:

1. Öğrenen model ve yavaş kopya birlikte güvenlik noktasının ağırlıklarına döner.
2. Optimizer’ın birikmiş durumu sıfırlanır.
3. Tekrar belleği korunur, çünkü içinde modelin çıktısı değil piyasa verisi vardır. Yalnızca bozuk mumlar silinir.
4. Öğrenme 30 gün yarı hızla sürer, sonra normal hızına döner.

12 ay içinde üçüncü geri dönüşte öğrenme durur ve insan kararı beklenir.

Kaldıraç ve günlük zarar limitleri modelin dışındadır; model bunları göremez ve değiştiremez.

## 9. Sentetik verinin yeri

Sentetik veri sistemi sınar, piyasada avantaj olduğunu göstermez. Model bir simülatörden en fazla simülatöre konan örüntüyü öğrenebilir.

Beş kullanım vardır:

1. **Boş dünya.** Hiç sinyal içermeyen rastgele yürüyüş. Yön isabeti %50’den anlamlı saparsa kodda sızıntı vardır.
2. **Sabit sinyal.** Yaklaşık %55 isabet sağlayan gömülü bir örüntü. Model bunu bulamazsa gerçek veriye geçilmez.
3. **Değişen sinyal.** Örüntü birkaç ayda bir yön değiştirir. Sürekli öğrenme burada donmuş ikizi geçemezse tasarımın temel iddiası çürür.
4. **Ön eğitim.** Gerçek veriden önce sentetik veriyle ısınma. Faydası yalnızca gerçek veride, ayrı bir deney koluyla ölçülür.
5. **Kural testi.** Pozisyon kuralı binlerce rastgele durumda çalıştırılır. Hedefinin ters yönünde işlem yapmamalı, maliyeti karşılamayan işlem açmamalı ve risk sınırını aşmamalıdır.

Üreteç şu özellikleri taklit eder: kümelenen volatilite, kalın kuyruklar, coinler arası ortak hareket ve ani çöküşler.

## 10. Deney protokolü ve geçme şartları

Model, geçmişi canlıdaymış gibi sırayla yaşar: tahmin eder, sonucu görür, öğrenir, ilerler. Hiçbir mum tahminden önce eğitime girmez.

### 10.1 Verinin bölünmesi

| Dilim | Pay (%) | 6 yılda süre | Kullanım |
| --- | --- | --- | --- |
| İlk dilim | 30 | 1,8 yıl | Ön eğitim |
| Orta dilim | 20 | 1,2 yıl | Bütün ayarların seçimi |
| Son dilim | 50 | 3,0 yıl | Tek seferlik final testi |

Final dilimi uzun tutulur, çünkü kısa bir dilim gerçek avantajı şanstan ayıramaz. Dilimler arasında 24 saatlik boşluk bırakılır.

Orta dilimde denenen her şey deneme defterine yazılır: boyut, pencere, öğrenme hızı, optimizer, $\alpha$, yarı ömür ve parça çıkarma denemeleri. Bu sayı 20–50’yi bulabilir. Seçim tahmin hatasına göre yapılır, kâra göre değil.

Seçilen ayarın orta dilimdeki Sharpe oranı, defterdeki bütün denemelerle düzeltilir (DSR). DSR %50’nin altındaysa sonuç, şansla beklenen en iyi denemeyi geçememiştir ve final dilimi açılmaz.

Para testine tek bir aday girer. Orta dilimde sürekli öğrenen Transformer, haftalık sıfırdan eğitileni anlamlı geçemezse aday haftalık olandır. Son dilime bakıldıktan sonra ayar değişirse o dilim artık test sayılmaz.

### 10.2 Yarışan kollar

Final dilimi başlarken bütün kollar o ana kadarki verinin tamamıyla eğitilir. Donmuş ikiz de o anda dondurulur; böylece final testine bayat başlamaz.

| Kol | Neyi sınar |
| --- | --- |
| Hep bekle | Sıfır çizgisi |
| Momentum ve funding kuralı | Makine öğrenmesi gerekli mi? |
| Doğrusal model, sürekli güncellenen | Transformer gerekli mi? |
| LightGBM, her gün yeniden eğitilen | Derin öğrenme gerekli mi? |
| Transformer, donmuş | Öğrenme gerekli mi? |
| Transformer, her hafta sıfırdan eğitilen | Saatlik güncelleme gerekli mi? |
| Transformer, sürekli öğrenen | Önerilen tasarım |

Haftalık kol her seferinde rastgele ağırlıklardan başlar. Kaldığı yerden devam etseydi, sürekli öğrenmenin yavaş bir sürümü olurdu ve kıyas anlamını yitirirdi. 3 yıllık final diliminde bu yaklaşık 157 eğitim demektir.

Tahmin üreten bütün kollar aynı pozisyon kuralını kullanır; fark yalnızca tahminden gelir.

Haftalık kol, sürekli öğrenen kadar iyiyse haftalık olan seçilir. Daha basittir, hatası daha kolay bulunur.

Önerilen tasarımdan ayrıca tekrar belleği ve yavaş kopya tek tek çıkarılır. Çıkarılınca sonucu kötüleştirmeyen parça atılır. Bu denemeler orta dilimde yapılır.

### 10.3 Geçme şartları

Birinci kapı tahmin kalitesidir, çünkü en çok örneğe o sahiptir. İkinci kapı paradır. Bütün karşılaştırmalar aynı block bootstrap ile, %95 güvenle yapılır.

**Kapı 1: tahmin**

- Yüzdelik hatası kıyas ikizinden, doğrusal modelden ve LightGBM’den anlamlı düşük.
- Aday sürekli öğrenen modelse, haftalık sıfırdan eğitilenden de anlamlı düşük.
- Üstünlük, final diliminin üç yılının en az ikisinde aynı yönde.

**Kapı 2: maliyet sonrası getiri**

- Sharpe oranının tek yönlü %95 alt sınırı sıfırın üstünde.
- Net getiri, momentum ve funding kuralından ve LightGBM’den yüksek. Kıyas için bütün kollar aynı volatiliteye ölçeklenir.
- Maliyet iki katına çıkınca sonuç hâlâ sıfırın üstünde.

3 yılda ikinci kapının ilk şartı yaklaşık 0,95 yıllık Sharpe ister. Gerçek Sharpe oranı 1,5 olan bir strateji bu şartı yaklaşık %83 olasılıkla geçer. Bu iki sayı planlama içindir ve normal dağılım varsayar. Asıl karar bootstrap ile verilir; kalın kuyruklar sınırı yükseltebilir.

Sürekli öğrenen aday yalnızca haftalık kolu geçemediği için elenirse, haftalık model onun yerine otomatik olarak kabul edilmez. Yeni veriyle ayrıca sınanır.

### 10.4 Canlıya geçiş

Final testini geçen model 2–3 ay gerçek para olmadan çalışır. Bu süre kârlılığı kanıtlamaz. Amaç, canlı tahminlerin geçmiş testle aynı davrandığını ve gerçekleşen fiyatların maliyet varsayımına uyduğunu görmektir.

## 11. Sınırlar ve açık sorular

En olası başarısızlık, maliyet sonrası hiç avantaj çıkmamasıdır. Sürekli öğrenme var olan bir avantajı güncel tutabilir, ama olmayanı yaratamaz.

Bilinen sınırlar:

- **Hız ikilemi.** Hızlı öğrenen model gürültüyü kovalar, yavaş öğrenen donmuş ikizden farksız kalır. İkisinin arasında işe yarar bir aralık olduğu garanti değildir.
- **Tek geçmiş.** Kripto vadeli işlemlerin geçmişi kısadır ve az sayıda farklı piyasa dönemi içerir.
- **Ortak hareket.** 30 coin, 30 bağımsız kanıt değildir. Büyük bir düşüşte hepsi birlikte yanılır.
- **Tekrarlanabilirlik.** Canlıda değişen ağırlıklar hata aramayı zorlaştırır. Bu yüzden her tahmin, kullanılan ağırlık sürümüyle birlikte kaydedilir.
- **Uç kayıplar.** En kötü %2’lik kuyruğun büyüklüğü tahmin edilmez. Ani çöküşe karşı asıl koruma modelin dışındaki limitlerdir.
- **Tek dönemlik karar.** Pozisyon kuralı $H$ saatlik bir ufuk için en iyisidir. Gelecekteki yeniden dengelemeleri planlamaz.

Deneylerin cevaplaması gereken sorular:

1. Her saat güncelleme, haftalık sıfırdan eğitimi geçiyor mu?
2. Açık pozisyon verisi eklenince tahmin iyileşiyor mu?
3. Sentetik ön eğitim gerçek veride fayda sağlıyor mu?
4. Pozisyon kuralı ne zaman emir göndermeye hazır sayılır?

## Kaynaklar

Makalelerin çoğunda özet sayfası okundu; tam metin değil.

- Bailey, D. H. ve López de Prado, M. (2014). *The Deflated Sharpe Ratio*. Journal of Portfolio Management.
- Borrageiro, G., Firoozye, N. ve Barucca, P. (2021). *Reinforcement Learning for Systematic FX Trading*. arXiv:2110.04745.
- Constructor (2026). *CLA-1*. Blog yazısı.
- Dohare, S. ve ark. (2024). *Loss of plasticity in deep continual learning*. Nature, 632, 768–774.
- Moody, J. ve Saffell, M. (1998). *Reinforcement Learning for Trading*. NIPS 11.
- Rolnick, D. ve ark. (2019). *Experience Replay for Continual Learning*. NeurIPS 32.
- Zeng, A. ve ark. (2022). *Are Transformers Effective for Time Series Forecasting?*. arXiv:2205.13504.

Veri kaynakları:

- Binance. *Binance Data Collection*. SRM dosya listeleri 24 Aralık 2026’da incelendi.
- Daegu-Agent-Crew (2026). *Research Data v1*. Açık pozisyon başlangıç tarihleri buradan alındı.

Maliyet (%0,10), öğrenme hızları, veri payları, risk hedefi ve eşikler kaynaktan alınmadı; bu tasarımın varsayımlarıdır.
