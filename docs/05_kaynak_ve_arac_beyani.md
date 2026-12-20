# Kaynak ve Araç Beyanı

## Veri
- Chest X-Ray Images (Pneumonia), Kaggle: `paultimothymooney/chest-xray-pneumonia`. Orijinal kaynak: Kermany ve ark. (2018), *Cell* 172(5). Veri repoya konmamıştır; notebook `kagglehub` ile indirir.

## Hazır kod ve kütüphaneler
- PyTorch, scikit-learn (`StratifiedGroupKFold`, metrikler), NumPy, pandas, Matplotlib, Pillow.
- Notebook iskeleti (veri yükleme, eğitim döngüsü, metrik ve kontrol hücreleri) üretken YZ aracı (Claude, Anthropic) yardımıyla hazırlandı. Ön plan, rapor (`02_rapor.md`) ve sunum (`06_sunum_taslagi.md`) metinlerinin taslağı da aynı araçla hazırlandı; sonuç sayıları ve yorumlar bu taslağa notebook'un gerçek çalıştırmasından sonra tarafımızdan eklendi. Grup olarak her hücreyi çalıştırdık, inceledik ve aşağıdaki değişiklikleri kendimiz yaptık: `SEED=309` ve `SECIM["A"]/["B"]` (sıfır olmayan $h_j$ ve belirsiz örnek) seçimleri yapıldı; gerçek veriyle (`SENTETIK=False`, `EPOCHS=10`) yerel CPU çalıştırması alınıp tüm yorum hücreleri (§1.2, §5.2, §6, §7, M6, §9, §10) ve rapor/sunum sayıları bu çıktıya göre güncellendi; M1–M2 elle hesapları kâğıt üzerinde çözülüp notebook'a eklendi ve `W[1,10]` değişiklik senaryosu çalıştırıldı.

## Üretken yapay zekâ kullanımı (her öğrenci en az bir somut örnek)
| Öğrenci | Hangi yardım alındı (somut örnek) | Kendi değiştirdiğim / eklediğim | Nasıl doğruladım |
|---|---|---|---|
| A | Veri yükleme/eğitim notebook iskeleti ve M1–M2/rapor şablonunun oluşturulması; M1'de 32 nöronun tamamını gösteren ara hücre (Hücre 34) fikri ve PDF dönüştürme desteği | `SECIM["A"]` (`#32`, `j=10`, `f=0`, `(24,104)`) seçimi, §1.2/§7/§9/§10 yorumları, M1–M2 defter elle hesapları ve `W[1,10] -= 0.25` değişiklik senaryosu | M1 ve M2 değerlerini notebook `kontrol(...)` çıktısıyla (`|fark| < 1e-4` ✔) ve değişiklik senaryosunu tek ileri yayılım çıktısıyla (`CE: 2.2118 → 1.6120`) doğruladım |
| B | [Öğrenci B kendi somut örneğini ekleyecek] | [Öğrenci B kendi değişikliğini ekleyecek] | [Öğrenci B doğrulamasını ekleyecek] |

> Elle hesaplar (M1–M5 `TODO` hücreleri ve bireysel ekler) ve tüm yorumlar öğrencilerin kendi çalışmasıdır. Sonuçlar notebook'un gerçek çalıştırmasından alınmıştır. Araç kullanılmadıysa bunu yazın.
