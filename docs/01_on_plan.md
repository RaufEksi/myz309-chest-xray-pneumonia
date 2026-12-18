# Ön Plan (eğitimden önce, en fazla yarım sayfa)

> Bu dosya eğitimi başlatmadan önce doldurulup commit'lenir (commit tarihi kanıttır). Ninova'da ilan edilen ön plan tarihinde gönderin.

| Öğe | İçerik |
|---|---|
| Grup kodu | [GRUP KODU] |
| Öğrenciler | A: Rauf Ekşi, 090230305 · B: Yusuf İsmail Kesikbaş, 090230348 |
| Konu | Seçenek B: Doğru tahmin mi, kritik sınıfı kaçırmamak mı? |
| Veri | Chest X-Ray Images (Pneumonia), Kaggle `paultimothymooney/chest-xray-pneumonia` (Kermany ve ark., 2018). 2 sınıf: NORMAL (0), PNEUMONIA (1, kritik sınıf). Resmî klasörler: train 5216 (1341 NORMAL / 3875 PNEUMONIA), val 16 (8 / 8), test 624 (234 / 390). |
| Veri ayrımı | Resmî test kümesi korunur, yalnızca son değerlendirmede bir kez kullanılır. Resmî train + val (5232 görüntü) birleştirilir; dosya adından çıkarılan varsayımsal hasta anahtarına göre gruplu ve tabakalı (`StratifiedGroupKFold`, tohum 309) ~%85 eğitim / ~%15 doğrulama ayrımı yapılır. Resmî hasta kimliği olmaması bir sınırlılıktır. |
| Deney 1 | Küçük CNN (4 Conv blok + 2 Dense, ~80.8 bin parametre), standart Cross-Entropy |
| Deney 2 | Aynı CNN, sınıf ağırlıklı Cross-Entropy, $w_c = N/(2N_c)$, yalnızca eğitim kümesinin sınıf sayılarından |
| Küçük kontrol deneyi | Yeniden eğitim olmadan karar eşiği taraması ($t \in \{0.05, 0.10, \dots, 0.95\}$) iki model için doğrulama kümesinde. **Eşik seçme kuralı:** doğrulamada PNEUMONIA recall ≥ 0.95 olan en büyük eşik; hiçbir eşik sağlamazsa en küçük eşik. Seçilen eşik teste yalnızca bir kez uygulanır. |
| Referans | Eğitim kümesindeki çoğunluk sınıfını (PNEUMONIA) her görüntü için tahmin eden model |
| Sabit ayarlar | Aynı başlangıç ağırlıkları (kaydedilmiş `state_dict`), tohum = 309, aynı batch sırası, 128×128 gri görüntü, yalnızca eğitim istatistikleriyle normalizasyon, Adam, LR = 1e-3, batch = 64, epoch = 10, veri artırma ve yeniden örnekleme yok, epoch seçimi doğrulama macro-F1 ile (test kullanılmaz) |
| Ortak metrikler | Test kümesinde confusion matrix; sınıf bazlı Precision, Recall, F1; Accuracy; macro-F1; PNEUMONIA için FN ve FP. Ek ortak ölçüt: ağırlıksız doğrulama CE. |

**Beklenen sonuç ve gerekçe**

> **Beklenti:** Bu veri setinde eğitim kümesinin yaklaşık %74'ü PNEUMONIA olduğu için $w_c = N/(2N_c)$ formülü azınlık sınıfı NORMAL'e büyük (≈1.9), kritik sınıf PNEUMONIA'ya küçük (≈0.67) ağırlık verir. Bu yüzden Deney 2'de, Deney 1'e göre PNEUMONIA recall'unun **düşmesini** ve FN'nin **artmasını**, buna karşılık NORMAL recall'unun artıp PNEUMONIA için FP'nin **azalmasını** bekliyoruz; macro-F1'in benzer ya da biraz daha iyi, accuracy'nin benzer olmasını bekliyoruz. Eşik 0.5'ten düşürüldüğünde her iki modelde FN'nin azalıp FP'nin artmasını bekliyoruz.
>
> **Gerekçe:** Ağırlıklı CE'de gradyan $\partial L/\partial z = w_y(p - e_y)$ olduğundan NORMAL örneklerinin hataları ≈2.9 kat ($1.9/0.67$) daha büyük gradyan üretir; bu, karar sınırını NORMAL lehine iter, yani model belirsiz görüntüleri daha sık NORMAL der. Kritik sınıf burada azınlık değil çoğunluk olduğu için "ters frekansla ağırlıklandırma" kritik sınıfı korumaz, tersine onun ağırlığını azaltır. Eşik kuralı $z_1 - z_0 \ge \log\frac{t}{1-t}$ ile denktir; $t$ düşünce sağ taraf küçülür ve daha çok görüntü PNEUMONIA olarak etiketlenir. Ayrıca test kümesinde PNEUMONIA oranı (%62.5) eğitimdekinden (~%74) düşük olduğundan çoğunluk referansının test accuracy'si 0.625 olur.

## Değişiklik kaydı (ön plandan sonra)
| Tarih | Değişiklik | Gerekçe |
|---|---|---|
| | | |
