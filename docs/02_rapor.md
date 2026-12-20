---
title: "Chest X-Ray Pneumonia sınıflandırmasında standart ve sınıf ağırlıklı Cross-Entropy: kritik sınıfın kaçırılması"
subtitle: "MYZ309 Yapay Zekânın Matematiği, Güz 2026 · Dönem Projesi, Seçenek B"
author: "Grup 1 · Öğrenci A: Rauf Ekşi, 090230305 · Öğrenci B: Yusuf İsmail Kesikbaş, 090230348"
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

**Ayrım.** Resmî test kümesi hiç değiştirilmedi ve yalnızca seçilmiş modeller için en sonda bir kez kullanıldı. Resmî val yalnızca 16 görüntü olduğu için model seçimine güvenilir bir dayanak değildir; bu yüzden resmî train ve val birleştirildi (5232 görüntü). Veri setinde hasta kimliği sütunu yoktur. Dosya adlarındaki `personN_` (PNEUMONIA) ve `IM-XXXX` (NORMAL) öneklerini **varsayımsal hasta anahtarı** kabul ederek `StratifiedGroupKFold` (tohum 309) ile ~%85 eğitim / ~%15 doğrulama ayrımı yaptık; aynı anahtar hem eğitimde hem doğrulamada yer almaz. Eğitim ile test arasında ortak anahtar sayısı yalnızca ölçüldü: **140** (NB §1.2). Bu, anahtarın gerçekten hastayı göstermediğine ya da aynı hastanın görüntülerinin teste de düştüğüne işaret edebilir; ikisini ayırt edemiyoruz. Ayrım `results/split.csv` dosyasına kaydedildi.

| Küme | NORMAL | PNEUMONIA | Toplam | PNEUMONIA oranı |
|---|---|---|---|---|
| Eğitim | 1156 | 3328 | 4484 | 0.742 |
| Doğrulama | 193 | 555 | 748 | 0.742 |
| Test | 234 | 390 | 624 | 0.625 |

*Tablo 1. Sınıf dağılımı (NB §1.2). Şekil: `results/figures/sinif_dagilimi.png`.*

Eğitim kümesinde **kritik sınıf PNEUMONIA çoğunluktadır** (%74.2). Bu, olağan "azınlık sınıfı kritik sınıftır" durumunun tersidir ve aşağıda göreceğimiz gibi sınıf ağırlıklarının etkisini belirler. Test kümesinde PNEUMONIA oranı daha düşüktür (%62.5); yani eğitim ve test sınıf oranları farklıdır.

**Ön işleme.** Görüntüler gri tonlamaya çevrilip 128×128'e küçültüldü. Normalizasyon $x' = (x/255 - \mu)/\sigma$ ile yapıldı; $\mu$ ve $\sigma$ yalnızca eğitim kümesinden hesaplandı: $\mu = 0.4820$, $\sigma = 0.2351$ (NB §1.2). Veri artırma ve yeniden örnekleme kullanılmadı.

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

**Bir nöron.** fc2'nin $k$. nöronu $z_k = \mathbf w_k^\top \mathbf h + b_k = \sum_{j=1}^{32} W_{kj} h_j + b_k$ hesaplar; $\mathbf h = \mathrm{ReLU}(\mathbf u)$ fc1'in çıktısıdır. Olasılıklar $p_k = e^{z_k} / \sum_m e^{z_m}$ ile elde edilir. Softmax modelin içinde değildir; `CrossEntropyLoss` logitleri alıp log-softmax'ı kendisi uygular. Gerçek sayılarla örnek (NB M1, Deney 1 modeli, doğrulama örneği #32 `IM-0435-0001.jpeg`, gerçek sınıf NORMAL): 32 gizli nöronun yalnızca 5'i sıfırdan farklıdır (ReLU), $b_1 = -0.43812$ ve kod çıktısı $z_1 = 0.64151$, $z_0 = -1.4543$, $p_1 = 0.89050$. Elle hesap ($z_1 = 0.64151$, $p_1 = 0.890495$) ve defter taraması Öğrenci A'nın ekindedir (`docs/03_bireysel_ek_ogrenci_A.md`, `results/figures/m1_elle_hesap_ogrenci_A.jpg`).

**Bir filtre.** conv1'in $f$. filtresi $(i,j)$ konumunda çapraz korelasyon $Z_f(i,j) = \sum_{u=0}^{2}\sum_{v=0}^{2} K_f(u,v)\, X(i+u-1,\, j+v-1) + b_f$ hesaplar (padding sıfırlarla). Ardından $A = \max(0, Z)$ ve 2×2 max-pool $P(i,j) = \max_{u,v\in\{0,1\}} A(2i+u, 2j+v)$ uygulanır. Gerçek sayılarla örnek (NB M2, aynı görüntü, filtre $f=0$, konum $(24,104)$): normalize edilmiş 3×3 yama ile $K_0$'ın eleman eleman çarpımlarının toplamı ve $b_0 = 0.03220$ kod çıktısında $Z_0(24,104) = 0.50999$ verir; değer pozitif olduğu için ReLU değiştirmez. Bu konumu içeren 2×2 bloğun maksimumu $P_0(12,52) = 0.54151$'dir. Elle hesap ($Z_0 = 0.509913$, $P_0 = 0.5415$) ve defter taraması Öğrenci A'nın ekindedir (`docs/03_bireysel_ek_ogrenci_A.md`, `results/figures/m2_elle_hesap_ogrenci_A.jpg`).

**Temsil edilen fonksiyon ailesi.** Model, girdiyi iki logite götüren, parçalı doğrusal (ReLU ve max nedeniyle) fonksiyonlardan oluşan bir ailedir. Evrişim katmanları **yerel bağlantı** (her çıkış 3×3 komşuluğa bakar) ve **ağırlık paylaşımı** (aynı filtre her konumda kullanılır) kısıtları getirir. Bu sayede 128×128 girdide tam bağlantılı bir katmana göre çok daha az parametre gerekir ve aynı desen görüntünün farklı yerlerinde aynı şekilde algılanır. Pooling, küçük kaymalara karşı sınırlı bir değişmezlik sağlar. Dört bloktan sonra her nöronun alıcı alanı girdinin geniş bir bölgesini kapsar.

## 3. Kayıp ve optimizasyon

**Standart CE.** Tek örnek için $\ell = -\log p_y = -z_y + \log\sum_m e^{z_m}$; batch kaybı $L = \frac1B\sum_i \ell_i$.

**Sınıf ağırlıklı CE.** $\ell_w = -w_y \log p_y$. Ağırlıklar yalnızca eğitim kümesinden $w_c = N/(2N_c)$ ile hesaplandı, böylece $\sum_c N_c w_c = N$ olur. Değerler: $w_\text{NORMAL} = 4484/(2\cdot 1156) = 1.9394$, $w_\text{PNEUMONIA} = 4484/(2\cdot 3328) = 0.6737$ (NB §4). PNEUMONIA çoğunlukta olduğundan $w_\text{PNEUMONIA} < 1 < w_\text{NORMAL}$'dir; oran $w_0/w_1 = N_1/N_0 = 3328/1156 \approx 2.88$.

PyTorch'ta `weight` ile `reduction="mean"` birlikte kullanıldığında batch kaybı $L = \sum_i w_{y_i}\ell_i \,/\, \sum_i w_{y_i}$ olarak hesaplanır, yani düz $\frac1B$ ortalaması değil, ağırlıklı ortalamadır. Bu nedenle tek örnekte ağırlıklı ve ağırlıksız `mean` kaybı aynı çıkar ($w_y\ell / w_y = \ell$); ağırlığın etkisi ancak batch içinde farklı sınıflar karıştığında ortaya çıkar. NB M3'teki 4 örnekli batch'te ($y = [0,0,1,1]$) ağırlıksız ortalama 0.1901, PyTorch'un ağırlıklı ortalaması 0.2816, düz $\frac1B\sum w\ell$ ise 0.3679'dur.

**Gradyan.** Softmax ve CE birlikte türetildiğinde
$$\frac{\partial \ell_w}{\partial z_k} = w_y\,(p_k - \mathbb 1[k=y]).$$
Ağırlık gradyanı doğrudan ölçekler: aynı hata büyüklüğünde bir NORMAL örneği, bir PNEUMONIA örneğinden $w_0/w_1$ kat daha büyük güncelleme üretir. Zincir kuralı fc2 ağırlığına kadar $\frac{\partial \ell_w}{\partial W_{kj}} = \frac{\partial \ell_w}{\partial z_k}\cdot h_j$ verir. Seçilen bağlantı için ($W_{1,10}$, Deney 1, $h_{10} = 2.82541$, $p_1 = 0.89050$, $y=0$, NB M4): $\partial L/\partial z_1 = 0.890496$, $\partial L/\partial W_{1,10} = 2.516012$ (autograd `2.51601171`, sayısal merkezi fark `2.51601057`, $|$fark$|=1.14\times 10^{-6}$). (Öğrenci B ayrıca `deney2_agirlikli_CE` üzerinde kendi seçimini (`ornek=202`, $W_{0,5}$) bireysel ekinde doğrulamıştır.)

**Optimizasyon.** Adam, $\eta = 10^{-3}$, batch 64, 10 epoch. İki deney aynı kaydedilmiş başlangıç ağırlıklarından (`init_state_dict.pt`) ve aynı batch sırasıyla (aynı tohumlu `Generator`) başladı; değişen tek şey kayıp fonksiyonudur. Her deneyde doğrulama macro-F1'i en yüksek epoch saklandı. Farklı kayıpların değerleri birbirine kıyaslanamayacağı için ortak ölçüt olarak ağırlıksız doğrulama CE de kaydedildi.

**Bir GD adımı.** M5'te tek bir parametrede ($W_{1,10}$, $\eta = 0.5$) düz gradyan inişi $W \leftarrow W - \eta\, g$ uygulandı: $W_{1,10}: 0.208463 \to -1.049543$, kayıp $2.211793 \to 0.209102$ ($\Delta = -2.002691$); birinci mertebe doğrusal tahmin $\Delta L \approx -\eta g^2 = -3.165157$ (büyük $\eta$ nedeniyle doğrusal olmayan bölgeye girildiği için fark oluştu, NB M5). Bu, Adam adımı değildir; Adam gradyanı birinci ve ikinci moment tahminleriyle ölçeklediği için güncelleme $-\eta\, \hat m/(\sqrt{\hat v}+\epsilon)$ biçimindedir ve elle izlemesi daha zordur.

## 4. Deneyler ve hata analizi

**Kayıp eğrileri.** [Şekil: `results/figures/kayip_egrileri.png`] Seçilen epoch'lar: Deney 1 için **8** (doğrulama macro-F1 0.956), Deney 2 için **9** (0.963) (NB §5.1). Deney 1'de eğitim ve doğrulama kaybı 10 epoch boyunca birlikte düşme eğilimi gösterdi (0.299 → 0.121 ve 0.282 → 0.141). Deney 2'de ağırlıklı eğitim kaybı daha hızlı düştü (0.178 → 0.042) ama ağırlıksız doğrulama CE 2., 5. ve 7. epoch'ta sıçradı (0.417, 0.183, 0.196); en düşük değer 9. epoch'ta 0.082'dir. Eğrilere göre doğrulama kümesinde belirgin bir aşırı öğrenme (overfitting) görülmemektedir; ancak aşağıda görüleceği gibi doğrulama başarısı test kümesine tam olarak genellenememiştir.

**Test sonuçları (eşik 0.5).**

| Model | Accuracy | Macro-F1 | Recall PNE | Precision PNE | Recall NOR | FN (PNE) | FP (PNE) |
|---|---|---|---|---|---|---|---|
| Referans (çoğunluk) | 0.625 | 0.385 | 1.000 | 0.625 | 0.000 | 0 | 234 |
| Deney 1: standart CE | 0.748 | 0.668 | 0.992 | 0.715 | 0.342 | 3 | 154 |
| Deney 2: ağırlıklı CE | 0.716 | 0.603 | 1.000 | 0.688 | 0.244 | 0 | 177 |

*Tablo 3. Test kümesi, eşik 0.5 (NB §5.2). Confusion matrix: `results/figures/confusion_matrix_test.png`.*

Doğrulama ile test arasında büyük bir fark var: seçilen epoch'ta doğrulamada accuracy 0.967 / 0.972 ve NORMAL recall 0.917 / 0.938 iken testte accuracy 0.748 / 0.716 ve NORMAL recall yalnızca 0.342 / 0.244'tür (Deney 1 / Deney 2). Testteki hataların neredeyse tamamı FP'dir (157 hatanın 154'ü, 177 hatanın 177'si).

Ön plandaki beklenti, $w_c = N/(2N_c)$ ve $\partial L/\partial z = w_y(p - e_y)$ ölçeklemesi ($w_\text{NOR}/w_\text{PNE} \approx 2.88$) nedeniyle ağırlıklı CE'nin FN'yi artırıp FP'yi azaltmasıydı. Ancak bu tek tohumluk CPU çalıştırmasında Deney 2, Deney 1'e göre FN'yi 3'ten 0'a düşürürken FP'yi 154'ten 177'ye çıkarmış ve macro-F1 0.668'den 0.603'e gerilemiştir. Bununla birlikte her iki model de çoğunluk referansını macro-F1'de belirgin şekilde geçmektedir (0.385 → 0.668 / 0.603).

**Küçük kontrol deneyi: eşik taraması.** Tahmin kuralı $\hat y = 1 \iff P(\text{PNE}\mid x) \ge t$; bu, $z_1 - z_0 \ge \log\frac{t}{1-t}$ kuralına denktir. Yani eşiği değiştirmek, logit farkına sabit bir öteleme eklemek demektir. Sınıf ağırlığı ise eğitim sırasında karar sınırını kaydırır. Eşik doğrulamada $t\in\{0.05,\dots,0.95\}$ üzerinde tarandı ve ön plandaki kural (doğrulamada PNEUMONIA recall ≥ 0.95 olan en büyük eşik) uygulandı. Seçilen eşikler: Deney 1 $t^* = 0.80$, Deney 2 $t^* = 0.95$. İki modelde de doğrulamada PNEUMONIA recall 0.5'te zaten 0.95'in üzerinde olduğu için kural eşiği **düşürmedi, yükseltti**. [Şekil: `results/figures/esik_taramasi_val.png`]

| Model | Eşik | Accuracy | Macro-F1 | Recall PNE | Precision PNE | FN | FP |
|---|---|---|---|---|---|---|---|
| Deney 1 | 0.50 | 0.748 | 0.668 | 0.992 | 0.715 | 3 | 154 |
| Deney 1 | 0.80 | 0.788 | 0.740 | 0.977 | 0.756 | 9 | 123 |
| Deney 2 | 0.50 | 0.716 | 0.603 | 1.000 | 0.688 | 0 | 177 |
| Deney 2 | 0.95 | 0.779 | 0.725 | 0.977 | 0.747 | 9 | 129 |

*Tablo 4. Seçilen eşiğin teste tek seferlik uygulanması (NB §6).*

**Öngörü – deney – sonuç tablosu.**

| Değişken / deney | Önceden beklenen etki ve neden (ön plandan) | Ölçülen sonuç | Farkın yorumu |
|---|---|---|---|
| Ana karşılaştırma: standart CE → ağırlıklı CE | PNEUMONIA çoğunlukta olduğu için $w_\text{PNE} \approx 0.67 < w_\text{NOR} \approx 1.9$. NORMAL hataları daha büyük gradyan üretir, sınır NORMAL lehine kayar: PNEUMONIA recall düşer, FN artar, FP azalır; macro-F1 benzer veya biraz daha iyi. | FN 3 → 0, FP 154 → 177; Recall PNE 0.992 → 1.000, Recall NOR 0.342 → 0.244, macro-F1 0.668 → 0.603, accuracy 0.748 → 0.716. | Öngörüyle ters yönde çıktı: Deney 2 doğrulamada yüksek macro-F1 (0.963) almasına karşın test dağılımındaki kayma nedeniyle NORMAL sınıfında daha fazla FP üretti; tek tohumluk run farkı da etkilidir. |
| Küçük kontrol: eşik 0.5 → doğrulamada seçilen $t^*$ | Eşik düştükçe $\log\frac{t}{1-t}$ küçülür, daha çok görüntü PNEUMONIA olarak etiketlenir: FN azalır, FP artar. | Kural eşiği yükseltti ($t^* = 0.80$ ve $0.95$). Deney 1: FN 3 → 9, FP 154 → 123; Deney 2: FN 0 → 9, FP 177 → 129. Testte PNEUMONIA recall 0.977 ile ≥ 0.95 hedefi tuttu. | Doğrulamada recall ≥ 0.95 hedefi 0.5 eşiğinde zaten sağlandığı için kural eşiği yükseltti; mekanizma beklendiği gibi çalışarak FP'yi azalttı ve macro-F1'i (0.740 / 0.725) artırdı. |

**Hata analizi.** Her model için test kümesinde en yüksek güvenle yapılan 3 yanlış tahmin incelendi [Şekil: `results/figures/hatalar_d1.png`, `hatalar_d2.png`] Toplam yanlış: Deney 1'de 157, Deney 2'de 177. İki modelde de en güvenli 3 hatanın hepsi $P(\text{PNE}) = 1.000$ ile PNEUMONIA denen NORMAL görüntülerdir ve hepsi `NORMAL2-IM-…` önekli dosyalardır (Deney 1: `0198`, `0201`, `0256`; Deney 2: `0198`, `0238`, `0201`). Görsellerde sol üst köşede belirgin `R` yön/cihaz işareti, köşelerde metin/zaman damgaları (`KV50` vb.) ve dar kadraj dikkat çekmektedir; modellerin hastalık yerine bu çekim/cihaz artefaktlarını PNEUMONIA ile ilişkilendirmiş olması bir **varsayımdır** ve köşe işaretlerinin maskelenmesiyle test edilebilir.

**Öğrenmenin izi (M6).** Aynı sabit girdi (#32, `IM-0435-0001.jpeg`, gerçek sınıf NORMAL) için başlangıç ve eğitilmiş modelde bir conv1 ağırlığı, bir fc2 ağırlığı, ara aktivasyonlar, doğru sınıf olasılığı $p_y$ ve CE kaybı karşılaştırıldı: eğitim öncesi → sonrası $z_1$: −0.006 → 0.642, $p_y$: 0.479 → 0.110, CE: 0.736 → 2.212; conv1 $K_0(1,1)$: 0.123 → 0.151, fc2 $W_{1,10}$: 0.157 → 0.208 (NB M6, Deney 1 modeli). Bu örnekte model eğitim sonunda yanlış sınıfa daha yüksek olasılık vermiştir (tek örnekten genelleme yapılamaz). Şekil: `results/figures/m6_conv1_filtre.png` incelendiğinde 3×3 `conv1` filtresinin görsel deseninin büyük ölçüde korunduğu, yalnızca değerlerin hafifçe keskinleştiği görülür; asıl büyük değişim `h_10` (0.020 → 2.825) gibi derin katman aktivasyonlarında gerçekleşmiştir.

## 5. Sonuç, sınırlılıklar ve katkı beyanı

**Sonuç.** Bu çalışmada kritik sınıf PNEUMONIA eğitim kümesinde çoğunluk (%74.2) olduğu için ters frekans ağırlıklı CE beklenen koruma etkisini göstermemiş, hatta yerel CPU çalıştırmasında test macro-F1'i standart CE'ye göre düşürmüştür (0.668 → 0.603; FP 154 → 177). Karar eşiği taraması ise modeli yeniden eğitmeden FP/FN dengesini doğrudan kontrol etmeyi sağlamış, doğrulamadaki recall ≥ 0.95 kuralıyla seçilen eşikler ($0.80$ ve $0.95$) testte hem hedef recall'u (0.977) korumuş hem de macro-F1'i 0.740 ve 0.725'e yükseltmiştir. Her iki model de çoğunluk referansını (macro-F1 0.385) açık ara geçmiştir. Projedeki en büyük sınırlayıcı faktör **genelleme** ve **veri dağılımı farkıdır**; bunun kanıtı doğrulamada 0.917–0.938 olan NORMAL recall'un testte 0.244–0.342'ye düşmesi ve en güvenli hataların `NORMAL2-IM-…` önekli görüntülerde toplanmasıdır.

Bu veri setinde kritik sınıf çoğunlukta olduğu için ters frekansla sınıf ağırlıklandırması, kritik sınıfın ağırlığını **azaltır**. "Sınıf ağırlığı kullanmak kritik sınıfı korur" genellemesi ancak kritik sınıf azınlıktaysa geçerlidir. Kritik sınıfın kaçırılmasını azaltmak için ağırlığın sınıf sıklığına göre değil, hata maliyetine göre seçilmesi ya da eşiğin doğrulamada önceden yazılmış bir kurala göre ayarlanması gerekir.

**Sınırlılıklar.** (1) **Klinik yeterlilik iddiası yoktur**; küçük bir CNN ve tek bir veri seti klinik karar için kullanılamaz. (2) Resmî hasta kimliği yoktur; dosya adından çıkarılan anahtar doğrulanmamıştır ve eğitim–test arasında 140 ortak anahtar bulunmuştur. (3) Görüntüler tek bir merkezden ve çocuk hastalardan gelir; başka cihaz, hastane ve yaş grubuna genelleme test edilmedi. (4) Eğitim (%74.2) ve test (%62.5) PNEUMONIA oranları farklıdır ve modeller doğrulamadaki NORMAL başarısını teste taşıyamamıştır (NORMAL recall 0.917–0.938 → 0.244–0.342); doğrulama kümesi resmî train'den geldiği için test dağılımını temsil etmeyebilir. (5) Tek tohum kullanıldı; sonuçların tohuma duyarlılığı ölçülmedi. (6) 128×128'e küçültme ince ayrıntıları kaybettirebilir. (7) Eğitim–doğrulama eğrilerinde belirgin aşırı öğrenme görülmemesine rağmen testte yalnızca NORMAL sınıfının karışması (`NORMAL2` önekli FP'ler), veri kaynağı/çekim farkına işaret etmektedir.

**Katkı beyanı.** Öğrenci A: veri yükleme ve ayrım, referans, model ve parametre tablosu, M1–M2, rapor bölüm 1–2, slayt 1–2. Öğrenci B: kayıp ve sınıf ağırlıkları, eğitim, metrikler, eşik taraması, M3–M5, rapor bölüm 3–4, slayt 3–4. Ortak: hata analizi, M6, öngörü tablosu, sınırlılıklar. Depo ve geçmiş: `github.com/RaufEksi/myz309-chest-xray-pneumonia` (ön plan: `9142e53` / PR #1 `28d5656`, ilk çalıştırma: `f0ee634` / PR #2 `720ffec`, yerel CPU sonuçları ve yorumlar: `95ca8b5`).

**Kaynak ve araç beyanı.** Veri, kütüphaneler ve üretken YZ kullanımının ayrıntısı `docs/05_kaynak_ve_arac_beyani.md` dosyasındadır. Notebook iskeleti ve rapor taslağının yapısı YZ aracı (Claude) yardımıyla hazırlandı; tüm sayılar notebook'un gerçek çalıştırmasından alındı, elle hesaplar öğrencilere aittir, yorum metinlerinde YZ desteği alınmıştır.

## Kaynaklar

- Kermany, D. S. ve ark. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. *Cell*, 172(5), 1122–1131.
- Mooney, P. Chest X-Ray Images (Pneumonia). Kaggle veri seti, `paultimothymooney/chest-xray-pneumonia`.
- Kingma, D. P. ve Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.
- PyTorch dokümantasyonu: `torch.nn.CrossEntropyLoss`, `torch.nn.Conv2d`, `torch.nn.MaxPool2d`.
- MYZ309 ders notları.
