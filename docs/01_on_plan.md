# Ön Plan (eğitimden önce, en fazla yarım sayfa)

> Bu dosya **eğitimi başlatmadan önce** doldurulup commit'lenmelidir (commit tarihi, ön planın eğitimden önce yazıldığının kanıtıdır). Ninova'da ilan edilen ön plan tarihinde gönderin.

| Öğe | İçerik |
|---|---|
| Grup kodu | TODO |
| Öğrenciler | A: TODO · B: TODO |
| Konu | Seçenek B: Doğru tahmin mi, kritik sınıfı kaçırmamak mı? |
| Veri | Chest X-Ray Images (Pneumonia), Kaggle `paultimothymooney/chest-xray-pneumonia` (Kermany ve ark., 2018). 2 sınıf: NORMAL (0), PNEUMONIA (1, kritik sınıf). Resmî train/val/test klasörleri. |
| Veri ayrımı | Resmî test kümesi korunur (yalnızca son değerlendirme). Resmî train + val (16 görüntü) birleştirilip tohumla, dosya adından çıkarılan hasta anahtarına göre gruplu ve tabakalı ~%85/%15 eğitim/doğrulama ayrımı. Resmî hasta kimliği olmaması bir sınırlılıktır. |
| Deney 1 | Küçük CNN (4 Conv blok + 2 Dense, ~80.8 bin parametre), standart Cross-Entropy |
| Deney 2 | Aynı CNN, sınıf ağırlıklı Cross-Entropy, $w_c = N/(2N_c)$ yalnızca eğitim kümesinden |
| Küçük kontrol deneyi | Yeniden eğitim olmadan karar eşiği taraması; eşik seçme kuralı: TODO (örn. "doğrulamada PNEUMONIA recall ≥ 0.95 olan en büyük eşik") |
| Referans | Eğitim kümesindeki çoğunluk sınıfı |
| Sabit ayarlar | Aynı başlangıç ağırlıkları (kaydedilmiş `state_dict`), tohum = TODO, 128×128 gri görüntü, eğitim istatistikleriyle normalizasyon, Adam, LR = 1e-3, batch = 64, epoch = 10, veri artırma yok, epoch seçimi doğrulama macro-F1 ile |
| Ortak metrikler | Test kümesinde confusion matrix; sınıf bazlı Precision, Recall, F1; Accuracy; PNEUMONIA için FN ve FP |

**Beklenen sonuç ve gerekçe (TODO, 3–5 cümle, kendi cümlelerinizle):**
Yazmadan önce şunlara bakın: Eğitim kümesinde hangi sınıf çoğunlukta? $w_c = N/(2N_c)$ formülü hangi sınıfa büyük ağırlık verir? Ağırlık, $\partial L/\partial z = w_y(p - e_y)$ gradyanını hangi örnekler için büyütür? Bu, karar sınırını hangi yöne iter ve PNEUMONIA'nın FN/FP sayılarını nasıl etkiler? Eşik düşürülürse ne beklersiniz?

> Beklenti: …
> Gerekçe: …

## Değişiklik kaydı (ön plandan sonra)
| Tarih | Değişiklik | Gerekçe |
|---|---|---|
| | | |
