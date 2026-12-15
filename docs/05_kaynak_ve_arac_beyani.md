# Kaynak ve Araç Beyanı

## Veri
- Chest X-Ray Images (Pneumonia), Kaggle: `paultimothymooney/chest-xray-pneumonia`. Orijinal kaynak: Kermany ve ark. (2018), *Cell* 172(5). Veri repoya konmamıştır; notebook `kagglehub` ile indirir.

## Hazır kod ve kütüphaneler
- PyTorch, scikit-learn (`StratifiedGroupKFold`, metrikler), NumPy, pandas, Matplotlib, Pillow.
- Notebook iskeleti (veri yükleme, eğitim döngüsü, metrik ve kontrol hücreleri) üretken YZ aracı (Claude, Anthropic) yardımıyla hazırlandı. Ön plan, rapor (`02_rapor.md`) ve sunum (`06_sunum_taslagi.md`) metinlerinin taslağı da aynı araçla hazırlandı; sonuç sayıları ve yorumlar bu taslağa notebook'un gerçek çalıştırmasından sonra tarafımızdan eklendi. Grup olarak her hücreyi çalıştırdık, inceledik ve aşağıdaki değişiklikleri kendimiz yaptık: [DEĞİŞİKLİKLERİNİZ]

## Üretken yapay zekâ kullanımı (her öğrenci en az bir somut örnek)
| Öğrenci | Hangi yardım alındı (somut örnek) | Kendi değiştirdiğim / eklediğim | Nasıl doğruladım |
|---|---|---|---|
| A | [SOMUT ÖRNEK] | [DEĞİŞİKLİK] | [DOĞRULAMA] |
| B | [SOMUT ÖRNEK] | [DEĞİŞİKLİK] | [DOĞRULAMA] |

> Elle hesaplar (M1–M5 `TODO` hücreleri ve bireysel ekler) ve tüm yorumlar öğrencilerin kendi çalışmasıdır. Sonuçlar notebook'un gerçek çalıştırmasından alınmıştır. Araç kullanılmadıysa bunu yazın.
