---
title: "Chest X-Ray Pneumonia sınıflandırmasında standart ve sınıf ağırlıklı Cross-Entropy: kritik sınıfın kaçırılması"
subtitle: "MYZ309 Yapay Zekânın Matematiği, Güz 2026 · Dönem Projesi, Seçenek B"
author: "Grup [GRUP KODU] · Öğrenci A: [AD SOYAD, NUMARA] · Öğrenci B: [AD SOYAD, NUMARA]"
date: "20 Aralık 2026"
lang: tr
---

<!--
YAZIM NOTLARI (PDF'e girmez):
- [SONUÇ: ...] ile işaretli her yer notebook'un GERÇEK veriyle (SENTETIK = False, EPOCHS = 10) çalıştırılmış çıktısından doldurulur.
  Sentetik çalıştırmanın sayıları kullanılmaz. Her sayının yanına notebook kaynağını yazın, örn. (NB §5.2).
- [YORUM: ...] ile işaretli yerleri kendi gözleminize göre yazın/değiştirin; taslaktaki cümleler, ön plandaki öngörüye göre yazılmıştır
  ve sonuç farklı çıkarsa düzeltilmelidir.
- Ön plandaki beklenti (docs/01_on_plan.md) tabloya AYNEN kopyalanmıştır; değiştirmeyin.
- PDF: `pandoc docs/02_rapor.md -o rapor.pdf --pdf-engine=xelatex -V geometry:margin=2cm -V mainfont="DejaVu Serif" --resource-path=.`
  Sınır 5 sayfa; bireysel ekler bu sınıra dahil değil.
-->

## 1. Problem ve veri

**Soru.** Akciğer grafisinden pnömoni tespitinde iki tür hata eşit maliyetli değildir. Pnömonisi olan bir hastayı NORMAL olarak sınıflandırmak (PNEUMONIA için **yanlış negatif, FN**) tedavinin gecikmesine yol açar; sağlıklı bir hastayı PNEUMONIA olarak işaretlemek (**yanlış pozitif, FP**) ise ek inceleme maliyeti doğurur. Bu nedenle yalnızca genel doğruluk (accuracy) yeterli bir ölçüt değildir. Bu projede aynı küçük CNN'i iki farklı kayıp fonksiyonuyla eğitiyoruz: **Deney 1** standart Cross-Entropy (CE), **Deney 2** sınıf ağırlıklı CE. Değişen tek şey kayıp olduğundan, kritik sınıf PNEUMONIA'nın FN/FP dengesindeki farkı doğrudan kayba bağlayabiliyoruz. Küçük kontrol deneyi olarak, yeniden eğitim yapmadan karar eşiğini tarıyoruz.

**Veri.** Kermany ve ark. (2018) tarafından yayımlanan, Kaggle'da `paultimothymooney/chest-xray-pneumonia` olarak bulunan pediatrik göğüs röntgeni veri seti kullanıldı. İki sınıf vardır: NORMAL (0) ve PNEUMONIA (1, kritik sınıf). Resmî klasörler: train 5216 (1341 NORMAL, 3875 PNEUMONIA), val 16 (8/8), test 624 (234/390).

**Ayrım.** Resmî test kümesi hiç değiştirilmedi ve yalnızca seçilmiş modeller için en sonda bir kez kullanıldı. Resmî val yalnızca 16 görüntü olduğu için model seçimine güvenilir bir dayanak değildir; bu yüzden resmî train ve val birleştirildi (5232 görüntü). Veri setinde hasta kimliği sütunu yoktur. Dosya adlarındaki `personN_` (PNEUMONIA) ve `IM-XXXX` (NORMAL) öneklerini **varsayımsal hasta anahtarı** kabul ederek `StratifiedGroupKFold` (tohum 309) ile ~%85 eğitim / ~%15 doğrulama ayrımı yaptık; aynı anahtar hem eğitimde hem doğrulamada yer almaz. Eğitim ile test arasında ortak anahtar sayısı yalnızca ölçüldü: **151** (NB §1.2). Bu, anahtarın gerçekten hastayı göstermediğine ya da aynı hastanın görüntülerinin teste de düştüğüne işaret edebilir; ikisini ayırt edemiyoruz. Ayrım `results/split.csv` dosyasına kaydedildi.

| Küme | NORMAL | PNEUMONIA | Toplam | PNEUMONIA oranı |
|---|---|---|---|---|
| Eğitim | 1159 | 3342 | 4501 | 0.743 |
| Doğrulama | 190 | 541 | 731 | 0.740 |
| Test | 234 | 390 | 624 | 0.625 |

*Tablo 1. Sınıf dağılımı (NB §1.2). Şekil: `results/figures/sinif_dagilimi.png`.*

Eğitim kümesinde **kritik sınıf PNEUMONIA çoğunluktadır** (%74.3). Bu, olağan "azınlık sınıfı kritik sınıftır" durumunun tersidir ve aşağıda göreceğimiz gibi sınıf ağırlıklarının etkisini belirler. Test kümesinde PNEUMONIA oranı daha düşüktür (%62.5); yani eğitim ve test sınıf oranları farklıdır.

**Ön işleme.** Görüntüler gri tonlamaya çevrilip 128×128'e küçültüldü. Normalizasyon $x' = (x/255 - \mu)/\sigma$ ile yapıldı; $\mu$ ve $\sigma$ yalnızca eğitim kümesinden hesaplandı: $\mu = 0.4821$, $\sigma = 0.2353$ (NB §1.2). Veri artırma ve yeniden örnekleme kullanılmadı.

**Referans.** Eğitim kümesinin çoğunluk sınıfını (PNEUMONIA) her görüntü için tahmin eden model. Testte bu model accuracy = 390/624 = 0.625, PNEUMONIA recall = 1, FN = 0, FP = 234 verir; NORMAL'i hiç tanımadığı için macro-F1'i düşüktür (NB §2). Bu, yüksek recall'un tek başına anlamlı olmadığını gösterir.

## 2. Matematik modeli

**Mimari.** `KucukCNN` dört evrişim bloğu ve iki tam bağlantılı katmandan oluşur. Her blok Conv(3×3, stride 1, padding 1) → ReLU → MaxPool(2×2) yapısındadır. Çıktı boyutu $n_\text{çıkış} = \lfloor (n + 2p - k)/s \rfloor + 1$ formülüyle hesaplanır: 3×3 çekirdek, $p=1$, $s=1$ için $n_\text{çıkış} = n$ olur; 2×2 pooling ise boyutu yarıya indirir.

| Katman | Çıkış boyutu | Parametre formülü | Parametre |
|---|---|---|---|
| Girdi | 1×128×128 | | 0 |
| conv1 (1→8) + ReLU + pool | 8×64×64 | $8(1\cdot 9 + 1)$ | 80 |
| conv2 (8→16) + ReLU + pool | 16×32×32 | $16(8\cdot 9 + 1)$ | 1 168 |
| conv3 (16→32) + ReLU + pool | 32×16×16 | $32(16\cdot 9 + 1)$ | 4 640 |
| conv4 (32→32) + ReLU + pool | 32×8×8 | $32(32\cdot 9 + 1)$ | 9 248 |
| Flatten | 2048 | | 0 |
| fc1 (2048→32) + ReLU | 32 | $32(2048 + 1)$ | 65 568 |
| fc2 (32→2) | 2 (logit $\mathbf z$) | $2(32 + 1)$ | 66 |
| **Toplam** | | | **80 770** |

*Tablo 2. Katman ve parametre tablosu (NB §3). Parametrelerin %81'i fc1'dedir.*

**Bir nöron.** fc2'nin $k$. nöronu $z_k = \mathbf w_k^\top \mathbf h + b_k = \sum_{j=1}^{32} W_{kj} h_j + b_k$ hesaplar; $\mathbf h = \mathrm{ReLU}(\mathbf u)$ fc1'in çıktısıdır. Olasılıklar $p_k = e^{z_k} / \sum_m e^{z_m}$ ile elde edilir. Softmax modelin içinde değildir; `CrossEntropyLoss` logitleri alıp log-softmax'ı kendisi uygular. Gerçek sayılarla örnek (NB M1, Deney 1 modeli, doğrulama örneği #432 `person280_bacteria_1322.jpeg`, gerçek sınıf PNEUMONIA): 32 gizli nöronun yalnızca 7'si sıfırdan farklıdır (ReLU), $b_1 = -0.55857$ ve kod çıktısı $z_1 = 3.0682$, $z_0 = -7.4948$, $p_1 = 0.99997$. Elle hesap Öğrenci A'nın ekindedir.

**Bir filtre.** conv1'in $f$. filtresi $(i,j)$ konumunda çapraz korelasyon $Z_f(i,j) = \sum_{u=0}^{2}\sum_{v=0}^{2} K_f(u,v)\, X(i+u-1,\, j+v-1) + b_f$ hesaplar (padding sıfırlarla). Ardından $A = \max(0, Z)$ ve 2×2 max-pool $P(i,j) = \max_{u,v\in\{0,1\}} A(2i+u, 2j+v)$ uygulanır. Gerçek sayılarla örnek (NB M2, aynı görüntü, filtre $f=0$, konum $(24,104)$): normalize edilmiş 3×3 yama ile $K_0$'ın eleman eleman çarpımlarının toplamı ve $b_0 = 0.02586$ kod çıktısında $Z_0(24,104) = 0.7945$ verir; değer pozitif olduğu için ReLU değiştirmez. Bu konumu içeren 2×2 bloğun maksimumu $P_0(12,52) = 0.8066$'dır. Elle hesap Öğrenci A'nın ekindedir.

**Temsil edilen fonksiyon ailesi.** Model, girdiyi iki logite götüren, parçalı doğrusal (ReLU ve max nedeniyle) fonksiyonlardan oluşan bir ailedir. Evrişim katmanları **yerel bağlantı** (her çıkış 3×3 komşuluğa bakar) ve **ağırlık paylaşımı** (aynı filtre her konumda kullanılır) kısıtları getirir. Bu sayede 128×128 girdide tam bağlantılı bir katmana göre çok daha az parametre gerekir ve aynı desen görüntünün farklı yerlerinde aynı şekilde algılanır. Pooling, küçük kaymalara karşı sınırlı bir değişmezlik sağlar. Dört bloktan sonra her nöronun alıcı alanı girdinin geniş bir bölgesini kapsar.

## 3. Kayıp ve optimizasyon

**Standart CE.** Tek örnek için $\ell = -\log p_y = -z_y + \log\sum_m e^{z_m}$; batch kaybı $L = \frac1B\sum_i \ell_i$.

**Sınıf ağırlıklı CE.** $\ell_w = -w_y \log p_y$. Ağırlıklar yalnızca eğitim kümesinden $w_c = N/(2N_c)$ ile hesaplandı, böylece $\sum_c N_c w_c = N$ olur. Değerler: $w_\text{NORMAL} = 4501/(2\cdot 1159) = 1.9418$, $w_\text{PNEUMONIA} = 4501/(2\cdot 3342) = 0.6734$ (NB §4). PNEUMONIA çoğunlukta olduğundan $w_\text{PNEUMONIA} < 1 < w_\text{NORMAL}$'dir; oran $w_0/w_1 = N_1/N_0 = 3342/1159 \approx 2.88$.

PyTorch'ta `weight` ile `reduction="mean"` birlikte kullanıldığında batch kaybı $L = \sum_i w_{y_i}\ell_i \,/\, \sum_i w_{y_i}$ olarak hesaplanır, yani düz $\frac1B$ ortalaması değil, ağırlıklı ortalamadır. Bu nedenle tek örnekte ağırlıklı ve ağırlıksız `mean` kaybı aynı çıkar ($w_y\ell / w_y = \ell$); ağırlığın etkisi ancak batch içinde farklı sınıflar karıştığında ortaya çıkar. NB M3'teki 4 örnekli batch'te ($y = [0,0,1,1]$) ağırlıksız ortalama 0.2141, PyTorch'un ağırlıklı ortalaması 0.3178, düz $\frac1B\sum w\ell$ ise 0.4156'dır.

**Gradyan.** Softmax ve CE birlikte türetildiğinde
$$\frac{\partial \ell_w}{\partial z_k} = w_y\,(p_k - \mathbb 1[k=y]).$$
Ağırlık gradyanı doğrudan ölçekler: aynı hata büyüklüğünde bir NORMAL örneği, bir PNEUMONIA örneğinden $w_0/w_1$ kat daha büyük güncelleme üretir. Zincir kuralı fc2 ağırlığına kadar $\frac{\partial \ell_w}{\partial W_{kj}} = \frac{\partial \ell_w}{\partial z_k}\cdot h_j$ verir. Seçilen bir bağlantı için elle hesap, autograd ve sayısal türev karşılaştırması: [SONUÇ: NB M4. **Not:** mevcut çalıştırmada geçici seçim $W_{1,7}$ ve $h_7 = 0$ (ReLU kapalı) olduğu için gradyan tam sıfır çıktı. `SECIM["B"]` içinde $h_j > 0$ olan bir $j$ (örn. M1 tablosundaki 13, 16, 17, 19, 22, 27, 30) seçilip M4–M5 yeniden çalıştırılmalı.]

**Optimizasyon.** Adam, $\eta = 10^{-3}$, batch 64, 10 epoch. İki deney aynı kaydedilmiş başlangıç ağırlıklarından (`init_state_dict.pt`) ve aynı batch sırasıyla (aynı tohumlu `Generator`) başladı; değişen tek şey kayıp fonksiyonudur. Her deneyde doğrulama macro-F1'i en yüksek epoch saklandı. Farklı kayıpların değerleri birbirine kıyaslanamayacağı için ortak ölçüt olarak ağırlıksız doğrulama CE de kaydedildi.

**Bir GD adımı.** M5'te tek bir parametrede düz gradyan inişi $W \leftarrow W - \eta\, g$ uygulandı ve kaybın birinci mertebe tahmini $\Delta L \approx -\eta g^2$ ile ölçülen değişim karşılaştırıldı: [SONUÇ: NB M5, yeni seçimle yeniden çalıştırıldıktan sonra]. Bu, Adam adımı değildir; Adam gradyanı birinci ve ikinci moment tahminleriyle ölçeklediği için güncelleme $-\eta\, \hat m/(\sqrt{\hat v}+\epsilon)$ biçimindedir ve elle izlemesi daha zordur.

## 4. Deneyler ve hata analizi

**Kayıp eğrileri.** [Şekil: `results/figures/kayip_egrileri.png`] Seçilen epoch'lar: Deney 1 için **10** (doğrulama macro-F1 0.958), Deney 2 için **5** (0.960) (NB §5.1). Deney 1'de eğitim ve doğrulama kaybı 10 epoch boyunca birlikte düştü (0.283 → 0.106 ve 0.302 → 0.130). Deney 2'de ağırlıklı kayıp daha hızlı düştü ama ağırlıksız doğrulama CE 2. ve 6. epoch'ta sıçradı (0.254 ve 0.137); en düşük değer 8. epoch'ta 0.077'dir. [YORUM: eğrilere bakarak aşırı öğrenme olup olmadığını kendi cümlelerinizle yazın.]

**Test sonuçları (eşik 0.5).**

| Model | Accuracy | Macro-F1 | Recall PNE | Precision PNE | Recall NOR | FN (PNE) | FP (PNE) |
|---|---|---|---|---|---|---|---|
| Referans (çoğunluk) | 0.625 | 0.385 | 1.000 | 0.625 | 0.000 | 0 | 234 |
| Deney 1: standart CE | 0.748 | 0.667 | 0.995 | 0.715 | 0.338 | 2 | 155 |
| Deney 2: ağırlıklı CE | 0.768 | 0.701 | 0.992 | 0.732 | 0.393 | 3 | 142 |

*Tablo 3. Test kümesi, eşik 0.5 (NB §5.2). Confusion matrix: `results/figures/confusion_matrix_test.png`.*

Doğrulama ile test arasında büyük bir fark var: seçilen epoch'ta doğrulamada accuracy 0.967 / 0.969 ve NORMAL recall 0.958 / 0.963 iken testte accuracy 0.748 / 0.768 ve NORMAL recall yalnızca 0.338 / 0.393'tür (Deney 1 / Deney 2). Testteki hataların neredeyse tamamı FP'dir (157 hatanın 155'i, 145 hatanın 142'si).

[YORUM: Ağırlıklı CE, PNEUMONIA'nın FN ve FP sayılarını nasıl değiştirdi? Ön plandaki beklenti FN'nin artması ve FP'nin azalmasıydı. Fark $w_c$ değerleri ve $\partial L/\partial z = w_y(p - e_y)$ ile nasıl açıklanır? Her iki model referansı macro-F1'de geçiyor mu (0.385 → 0.667 / 0.701)? FN farkı yalnızca 1 görüntü olduğuna göre ne kadar anlamlı?]

**Küçük kontrol deneyi: eşik taraması.** Tahmin kuralı $\hat y = 1 \iff P(\text{PNE}\mid x) \ge t$; bu, $z_1 - z_0 \ge \log\frac{t}{1-t}$ kuralına denktir. Yani eşiği değiştirmek, logit farkına sabit bir öteleme eklemek demektir. Sınıf ağırlığı ise eğitim sırasında karar sınırını kaydırır. Eşik doğrulamada $t\in\{0.05,\dots,0.95\}$ üzerinde tarandı ve ön plandaki kural (doğrulamada PNEUMONIA recall ≥ 0.95 olan en büyük eşik) uygulandı. Seçilen eşikler: Deney 1 $t^* = 0.85$, Deney 2 $t^* = 0.70$. İki modelde de doğrulamada PNEUMONIA recall 0.5'te zaten 0.95'in üzerinde olduğu için kural eşiği **düşürmedi, yükseltti**. [Şekil: `results/figures/esik_taramasi_val.png`]

| Model | Eşik | Accuracy | Macro-F1 | Recall PNE | Precision PNE | FN | FP |
|---|---|---|---|---|---|---|---|
| Deney 1 | 0.50 | 0.748 | 0.667 | 0.995 | 0.715 | 2 | 155 |
| Deney 1 | 0.85 | 0.811 | 0.771 | 0.982 | 0.775 | 7 | 111 |
| Deney 2 | 0.50 | 0.768 | 0.701 | 0.992 | 0.732 | 3 | 142 |
| Deney 2 | 0.70 | 0.792 | 0.742 | 0.985 | 0.756 | 6 | 124 |

*Tablo 4. Seçilen eşiğin teste tek seferlik uygulanması (NB §6).*

**Öngörü – deney – sonuç tablosu.**

| Değişken / deney | Önceden beklenen etki ve neden (ön plandan) | Ölçülen sonuç | Farkın yorumu |
|---|---|---|---|
| Ana karşılaştırma: standart CE → ağırlıklı CE | PNEUMONIA çoğunlukta olduğu için $w_\text{PNE} \approx 0.67 < w_\text{NOR} \approx 1.9$. NORMAL hataları daha büyük gradyan üretir, sınır NORMAL lehine kayar: PNEUMONIA recall düşer, FN artar, FP azalır; macro-F1 benzer veya biraz daha iyi. | FN 2 → 3, FP 155 → 142; Recall PNE 0.995 → 0.992, Recall NOR 0.338 → 0.393, macro-F1 0.667 → 0.701, accuracy 0.748 → 0.768. Yön beklendiği gibi; FN farkı yalnızca 1 görüntü. | [YORUM] |
| Küçük kontrol: eşik 0.5 → doğrulamada seçilen $t^*$ | Eşik düştükçe $\log\frac{t}{1-t}$ küçülür, daha çok görüntü PNEUMONIA olarak etiketlenir: FN azalır, FP artar. | Kural eşiği yükseltti ($t^* = 0.85$ ve $0.70$). Deney 1: FN 2 → 7, FP 155 → 111; Deney 2: FN 3 → 6, FP 142 → 124. Testte PNEUMONIA recall 0.982 ve 0.985, yani ≥ 0.95 hedefi tuttu. | [YORUM: doğrulamada recall ≥ 0.95 hedefi testte tuttu mu? Test PNEUMONIA oranı farklı olduğu için sapma var mı?] |

**Hata analizi.** Her model için test kümesinde en yüksek güvenle yapılan 3 yanlış tahmin incelendi [Şekil: `results/figures/hatalar_d1.png`, `hatalar_d2.png`] Toplam yanlış: Deney 1'de 157, Deney 2'de 145. İki modelde de en güvenli 3 hatanın hepsi $P(\text{PNE}) = 1.000$ ile PNEUMONIA denen NORMAL görüntülerdir ve hepsi `NORMAL2-IM-…` önekli dosyalardır (`0259`, `0256`, `0198`; Deney 2'de `0198`, `0232`, `0256`).. [YORUM: dosya adı, gerçek/tahmin, $P(\text{PNE})$; ortak bir desen var mı? Olası nedenler (ör. düşük kontrast, cihaz işaretleri, kesilmiş akciğer alanı, etiket gürültüsü) yalnızca **varsayım** olarak yazılmalıdır.]

**Öğrenmenin izi (M6).** Aynı sabit girdi için başlangıç ve eğitilmiş modelde bir conv1 ağırlığı, bir fc2 ağırlığı, ara aktivasyonlar, doğru sınıf olasılığı $p_y$ ve CE kaybı karşılaştırıldı: eğitim öncesi → sonrası $z_1$: −0.006 → 3.068, $p_y$: 0.520 → 0.99997, CE: 0.653 → 0.00003; conv1 $K_0(1,1)$: 0.123 → 0.157, fc2 $W_{1,7}$: −0.059 → −0.030 (NB M6, Deney 1 modeli). Eğitimden önce model bu görüntüde yazı-tura düzeyindeyken eğitimden sonra çok emin ve doğrudur. Şekil: `results/figures/m6_conv1_filtre.png`. [YORUM: Filtre görsel olarak nasıl değişti (ör. kenar benzeri bir desen)?]

## 5. Sonuç, sınırlılıklar ve katkı beyanı

**Sonuç.** [YORUM, 3–4 cümle: Ağırlıklı CE kritik sınıfı daha az mı kaçırdı, yoksa beklendiği gibi daha çok mu? Eşik kaydırma FN'yi azaltmada sınıf ağırlığından daha doğrudan bir araç mı? İki model referansa göre ne kazandırdı? En olası sınırlayıcı faktör (temsil kapasitesi, optimizasyon, veri kalitesi, genelleme) ve dayandığı kanıt (ör. doğrulama–test farkı, NORMAL recall'un testte düşmesi, `NORMAL2` önekli hatalar).]

Bu veri setinde kritik sınıf çoğunlukta olduğu için ters frekansla sınıf ağırlıklandırması, kritik sınıfın ağırlığını **azaltır**. "Sınıf ağırlığı kullanmak kritik sınıfı korur" genellemesi ancak kritik sınıf azınlıktaysa geçerlidir. Kritik sınıfın kaçırılmasını azaltmak için ağırlığın sınıf sıklığına göre değil, hata maliyetine göre seçilmesi ya da eşiğin doğrulamada önceden yazılmış bir kurala göre ayarlanması gerekir.

**Sınırlılıklar.** (1) **Klinik yeterlilik iddiası yoktur**; küçük bir CNN ve tek bir veri seti klinik karar için kullanılamaz. (2) Resmî hasta kimliği yoktur; dosya adından çıkarılan anahtar doğrulanmamıştır ve eğitim–test arasında 151 ortak anahtar bulunmuştur. (3) Görüntüler tek bir merkezden ve çocuk hastalardan gelir; başka cihaz, hastane ve yaş grubuna genelleme test edilmedi. (4) Eğitim (%74.3) ve test (%62.5) PNEUMONIA oranları farklıdır ve modeller doğrulamadaki NORMAL başarısını teste taşıyamamıştır (NORMAL recall 0.96 → 0.34–0.39); doğrulama kümesi resmî train'den geldiği için test dağılımını temsil etmeyebilir. (5) Tek tohum kullanıldı; sonuçların tohuma duyarlılığı ölçülmedi. GPU'da çalıştırıldığı için tekrar çalıştırmada küçük sayısal farklar olabilir. (6) 128×128'e küçültme ince ayrıntıları kaybettirebilir. (7) [YORUM: kendi gözleminiz, ör. aşırı öğrenme.]

**Katkı beyanı.** Öğrenci A: veri yükleme ve ayrım, referans, model ve parametre tablosu, M1–M2, rapor bölüm 1–2, slayt 1–2. Öğrenci B: kayıp ve sınıf ağırlıkları, eğitim, metrikler, eşik taraması, M3–M5, rapor bölüm 3–4, slayt 3–4. Ortak: hata analizi, M6, öngörü tablosu, sınırlılıklar. [Commit/PR bağlantıları]

**Kaynak ve araç beyanı.** Veri, kütüphaneler ve üretken YZ kullanımının ayrıntısı `docs/05_kaynak_ve_arac_beyani.md` dosyasındadır. Notebook iskeleti ve rapor taslağının yapısı YZ aracı (Claude) yardımıyla hazırlandı; tüm sayılar notebook'un gerçek çalıştırmasından alındı, elle hesaplar ve yorumlar öğrencilere aittir.

## Kaynaklar

- Kermany, D. S. ve ark. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.
- Mooney, P. Chest X-Ray Images (Pneumonia). Kaggle veri seti, `paultimothymooney/chest-xray-pneumonia`.
- Kingma, D. P. ve Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.
- PyTorch dokümantasyonu: `torch.nn.CrossEntropyLoss`, `torch.nn.Conv2d`, `torch.nn.MaxPool2d`.
- MYZ309 ders notları.
