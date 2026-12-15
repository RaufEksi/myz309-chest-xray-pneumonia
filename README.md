# MYZ309 Dönem Projesi — Chest X-Ray: Standart vs Sınıf Ağırlıklı Cross-Entropy

**Ders:** MYZ309 Yapay Zekânın Matematiği, Güz 2026 · **Seçenek B:** Doğru tahmin mi, kritik sınıfı kaçırmamak mı?
**Teslim:** 20 Aralık 2026 · **Grup:** 2 öğrenci (A, B)

Aynı küçük CNN'i Chest X-Ray (Pneumonia) verisinde **standart CE** (Deney 1) ve **sınıf ağırlıklı CE** (Deney 2) ile, aynı başlangıç ağırlıkları ve aynı ayarlarla eğitip PNEUMONIA sınıfının yanlış negatif / yanlış pozitif dengesini karşılaştırıyoruz. Küçük kontrol deneyi: yeniden eğitim olmadan **karar eşiği taraması**. Referans: çoğunluk sınıfı.

> ⚠️ Klinik yeterlilik iddiası yoktur. Bu bir ders projesidir.

## Repo yapısı
```
notebooks/chest_xray_ce_vs_weighted_ce.ipynb   # ana, çalıştırılabilir notebook (teslim edilecek)
docs/01_on_plan.md                              # ön plan (EĞİTİMDEN ÖNCE doldurulur)
docs/02_rapor.md                                # 5 sayfalık rapor taslağı ([SONUÇ] yerleri gerçek çalıştırmadan doldurulur)
docs/03_bireysel_ek_ogrenci_A.md                # Öğrenci A'nın 1 sayfalık eki
docs/04_bireysel_ek_ogrenci_B.md                # Öğrenci B'nin 1 sayfalık eki
docs/05_kaynak_ve_arac_beyani.md                # kaynak ve YZ aracı beyanı
docs/06_sunum_taslagi.md                        # 4 slaytın metni + soru-cevap hazırlığı
results/                                        # notebook'un ürettiği CSV/JSON/şekiller (model .pt ve cache commit'lenmez)
```

## Çalıştırma
**Colab (önerilen):** [Colab'da aç](https://colab.research.google.com/github/RaufEksi/myz309-chest-xray-pneumonia/blob/main/notebooks/chest_xray_ce_vs_weighted_ce.ipynb) (repo private olduğu için Colab GitHub erişimi isteyebilir) → `Çalışma zamanı türü: T4 GPU` → `Tümünü çalıştır`. Veri `kagglehub` ile iner; kimlik isterse Kaggle API anahtarını ortam değişkeni olarak girin, **notebook'a veya repoya kaydetmeyin**.
**Kaggle:** Notebook'u içe aktarın, `Add Input → chest-xray-pneumonia`, GPU açık, `Run All`.
**Yerel:** `pip install -r requirements.txt && jupyter lab`.

Kod denemesi için `SENTETIK = True` sahte veriyle saniyeler içinde baştan sona çalışır. **Sentetik çıktılar raporda kullanılamaz.** Teslimden önce gerçek veriyle `SENTETIK = False` ve `EPOCHS = 10` ile baştan çalıştırıp **çıktılarıyla birlikte** kaydedin (yönerge: "kayıtlı hücre çıktıları").

Tekrar üretilebilirlik: tohum, `results/split.csv`, `results/config.json`, `results/init_state_dict.pt` (yerelde). Aynı tohumla iki çalıştırma aynı sayıları verir (CPU'da doğrulandı; GPU'da çok küçük farklar olabilir).

## Raporu PDF'e çevirme
`[SONUÇ]` ve `[YORUM]` yerlerini doldurduktan sonra:
```bash
pandoc docs/02_rapor.md -o rapor.pdf --pdf-engine=xelatex -V geometry:margin=2cm -V mainfont="DejaVu Serif" --resource-path=.
```
Kalan yer tutucuları bulmak için: `grep -n "\[SONUÇ\|\[YORUM\|\[AD\|\[GRUP" docs/*.md`

## Görev dağılımı
Her ikiniz de projenin **tamamından** sorumlusunuz ve sunumda kendi bölümünüz dışından soru gelebilir. Dağılım, kimin neyi *önce* yazıp diğerine açıklayacağını belirler.

| | Öğrenci A | Öğrenci B |
|---|---|---|
| Notebook | §1 veri, ayrım, dağılım · §2 referans · §3 model, parametre tablosu · M1 nöron · M2 conv/pool/stride-padding | §4 kayıp, sınıf ağırlıkları, eğitim · §5 metrikler, confusion matrix · §6 eşik taraması · M3 CE · M4 zincir kuralı · M5 GD adımı |
| Ortak | §7 hata analizi, M6 öncesi/sonrası, §9 öngörü tablosu, §10 sınırlılıklar | aynı |
| Rapor | Bölüm 1–2 | Bölüm 3, 4'ün sonuç kısmı |
| Sunum | Slayt 1–2 (problem, veri, model, bir matematik işlemi) | Slayt 3–4 (kayıp, optimizasyon, karşılaştırma, sonuç) |
| Bireysel ek | `03_...A.md` — kendi örneği/bağlantısı | `04_...B.md` — **farklı** örnek/bağlantı |

## Akademik dürüstlük (yönerge §7)
- `TODO` ile işaretli **elle hesapları** ve yorumları her öğrenci kendisi yapar; notebook yalnızca gerçek değerleri çıkarır ve hesabınızı kontrol eder.
- Çalıştırmadığınız deneyin sonucunu, açıklayamadığınız hesabı yazmayın. Yapay hata/çalışma kaydı üretmeyin.
- Notebook iskeleti YZ aracı yardımıyla hazırlandı; bunu `docs/05_kaynak_ve_arac_beyani.md`'de beyan edin ve her öğrenci kendi somut örneğini ekleyin.

## Git iş akışı
1. `main` her zaman çalışır durumda kalır; doğrudan `main`'e push yok.
2. Her öğrenci kendi dalında çalışır: `ogrenci-a/<konu>`, `ogrenci-b/<konu>` (örn. `ogrenci-a/veri-ayrimi`).
3. İş bitince Pull Request açın; **diğer öğrenci inceler** ve değişikliği açıklayabildiğinde onaylar (sunumda iki kişi de her şeyden sorumlu).
4. Notebook çakışmalarını azaltmak için aynı anda aynı bölümü düzenlemeyin; PR'ı küçük tutun. Mümkünse PR öncesi `Çalışma zamanı → Tüm çıktıları temizle`; çıktılı son çalıştırma en sonda tek bir PR ile gelir.
5. Ön plan, eğitimden **önce** `main`'e girer (commit tarihi kanıttır). Sonraki değişiklikler `01_on_plan.md` içindeki değişiklik kaydına yazılır.

```bash
git clone https://github.com/RaufEksi/myz309-chest-xray-pneumonia.git
git checkout -b ogrenci-a/veri-ayrimi
# ... çalış ...
git add -A && git commit -m "Veri ayrımı ve dağılım tablosu"
git push -u origin ogrenci-a/veri-ayrimi   # sonra GitHub'da PR aç
```

## Takvim (20 Aralık teslim)
| Tarih | İş | Kim |
|---|---|---|
| 11 Ara Cum | Repoyu klonla, Colab'da `SENTETIK=True` ile dene, gerçek veriyi indir; ön plan taslağı | A + B |
| 12 Ara Cmt | **Ön planı bitir ve commit'le** (tohum, eşik kuralı, beklenen sonuç). Ninova'daki ön plan tarihini kontrol edin | A + B |
| 13 Ara Paz | Gerçek veriyle tam eğitim (Deney 1–2), çıktılar; dağılım ve ayrımın yorumu | A: §1–3 · B: §4–5 |
| 14 Ara Pzt | Eşik taraması, hata analizi, sonuç tablosu | B: §6 · A: §7 |
| 15–16 Ara | Matematiksel inceleme M1–M6, **elle hesaplar** (her öğrenci kendi `SECIM`'i ile) | A: M1–M2 · B: M3–M5 · ikisi: M6 |
| 17 Ara Per | Bireysel ekler, öngörü – deney – sonuç tablosu, sınırlılıklar, kaynak beyanı | A + B |
| 18 Ara Cum | Rapor PDF (≤5 sayfa) ve 4 slayt | A: rapor 1–2, slayt 1–2 · B: rapor 3–4, slayt 3–4 |
| 19 Ara Cmt | Son baştan çalıştırma (çıktılı kaydet), çapraz kontrol, sunum provası (7–8 dk) ve birbirinize soru sorma | A + B |
| 20 Ara Paz | **Teslim:** .ipynb + rapor PDF + 2 bireysel ek + ön plan + slaytlar | A + B |

## Teslim kontrol listesi
- [ ] Veri ayrımını ve deney koşullarını yeniden oluşturabiliyor muyuz?
- [ ] İki modelin sonuçlarını ortak ölçütlerle ve referansla kıyasladık mı?
- [ ] İki öğrenci de kendi hesabını model çıktısıyla doğruladı mı?
- [ ] Deney öncesi öngörüyü ve deney sonrası yorumu ayırdık mı?
- [ ] Sınırlılıkları ve kaynakları açıkça belirttik mi?
- [ ] Notebook gerçek veriyle, kayıtlı çıktılarla teslim ediliyor mu (`SENTETIK = False`)?
