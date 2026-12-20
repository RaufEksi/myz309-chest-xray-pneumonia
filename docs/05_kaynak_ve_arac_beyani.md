# Kaynak ve Araç Beyanı

## Veri
- Chest X-Ray Images (Pneumonia), Kaggle: `paultimothymooney/chest-xray-pneumonia`. Orijinal kaynak: Kermany ve ark. (2018), *Cell* 172(5). Veri repoya konmamıştır; notebook `kagglehub` ile indirir.

## Hazır kod ve kütüphaneler
- PyTorch, scikit-learn (`StratifiedGroupKFold`, metrikler), NumPy, pandas, Matplotlib, Pillow.
- Notebook iskeleti (veri yükleme, eğitim döngüsü, metrik ve kontrol hücreleri) üretken YZ aracı (Claude, Anthropic) yardımıyla hazırlandı. Ön plan, rapor (`02_rapor.md`) ve sunum (`06_sunum_taslagi.md`) metinlerinin taslağı da aynı araçla hazırlandı; sonuç sayıları ve yorumlar bu taslağa notebook'un gerçek çalıştırmasından sonra tarafımızdan eklendi. Grup olarak her hücreyi çalıştırdık, inceledik ve aşağıdaki değişiklikleri kendimiz yaptık: `SEED=309` ve `SECIM["A"]/["B"]` (sıfır olmayan $h_j$) seçimleri yapıldı; gerçek veriyle (`SENTETIK=False`, `EPOCHS=10`) yerel CPU çalıştırması alınıp tüm yorum hücreleri (§1.2, §5.2, §6, §7, M6, §9, §10) ve rapor/sunum sayıları bu çıktıya göre güncellendi; M1–M5 elle hesapları kâğıt üzerinde çözülüp notebook'a eklendi; `W[1,10]` (A) ve $w_1 \to 3w_1$ (B) değişiklik senaryoları çalıştırıldı.

## Üretken yapay zekâ kullanımı (her öğrenci en az bir somut örnek)
| Öğrenci | Hangi yardım alındı (somut örnek) | Kendi değiştirdiğim / eklediğim | Nasıl doğruladım |
|---|---|---|---|
| A | Veri yükleme/eğitim notebook iskeleti ve M1–M2/rapor şablonunun oluşturulması; M1'de 32 nöronun tamamını gösteren ara hücre (Hücre 34) fikri ve PDF dönüştürme desteği | `SECIM["A"]` (`#32`, `j=10`, `f=0`, `(24,104)`) seçimi, §1.2/§7/§9/§10 yorumları, M1–M2 defter elle hesapları ve `W[1,10] -= 0.25` değişiklik senaryosu | M1 ve M2 değerlerini notebook `kontrol(...)` çıktısıyla (`|fark| < 1e-4` ✔) ve değişiklik senaryosunu tek ileri yayılım çıktısıyla (`CE: 2.2118 → 1.6120`) doğruladım |
| B | Notebook iskeleti ve bireysel ek şablonu; defterdeki M3–M5 değerlerinin notebook'a ve eke aktarılması, `#202` için kontrol kodunun (autograd, sayısal türev, farklı $\eta$ değerleri) yazılması, ek metninin düzenlenmesi ve notebook'taki M3–M5 yorum hücresinin (Hücre 49) yazımı (Claude) | M3–M5 defter elle hesapları: `#202` için softmax, ağırlıksız/ağırlıklı CE, 4 örnekli batch indirgemeleri, $\partial L/\partial W_{0,5}$ türetmesi, $\eta = 0.5$ ile GD adımı ve $w_1 \to 3w_1$ senaryosu | Elle değerleri notebook `kontrol(...)` çıktısıyla (tek örnekte `\|fark\| < 1e-6` ✔), gradyanı ayrıca autograd ve merkezi farkla (`0.00227766`), senaryoyu Hücre 54 çıktısıyla (oran `3.0000x`) doğruladım |

> Elle hesaplar (M1–M5 `TODO` hücreleri ve bireysel ekler) öğrencilerin kendi çalışmasıdır; yorum ve açıklama metinlerinde yukarıda belirtilen ölçüde YZ desteği alınmıştır. Sonuçlar notebook'un gerçek çalıştırmasından alınmıştır.
