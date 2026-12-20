# Zorlu Koşullarda Termal Görüntü İyileştirme ve Hedef Tespiti

Sis, duman, gece ve sensör gürültüsü altında çekilmiş (16-bit veya 8-bit) termal
kamera görüntülerini **önce otomatik olarak analiz eden**, bulunan koşula göre
**kendi kendine ayarlanan** bir iyileştirme hattından geçiren ve sonucun
**YOLO hedef tespiti başarımına etkisini** ölçen proje.

## Klasör yapısı

```
thermal/                  Ana paket
  io_utils.py             16-bit okuma, yüzdelik germe ile 8-bit'e dönüşüm
  degrade.py              Yapay sis, duman, gürültü, düşük kontrast, gece bozulmaları
  analyze.py              Otonom koşul analizi (öznitelikler + şiddet puanları)
  enhance.py              Uyarlamalı iyileştirme + karşılaştırma yöntemleri
  metrics.py              PSNR, SSIM, entropi, kontrast, ortalama gradyan, EME
scripts/
  run_enhance.py          Görüntü kalitesi deneyi (boz → iyileştir → ölç → görselleştir)
  prepare_flir_yolo.py    FLIR ADAS (COCO) → YOLO formatı
  make_variants.py        Val setinin bozulmuş / iyileştirilmiş kopyaları
  detect_eval.py          YOLO eğitimi ve her koşulda mAP ölçümü
  make_synthetic.py       Test için sentetik 16-bit sahneler / sahte FLIR seti
data/gercek_ornek/        10 adet gerçek 16-bit termal görüntü (Fieldscale deposu, MIT)
sonuclar_gercek/          Bu 10 görüntü üzerindeki hazır sonuçlar
sonuclar_tespit/          FLIR ADAS v2 tespit sonuçlarının tamamı (Colab çıktısı: tablo, grafik, 63 örnek tespit görseli)
sonuclar_tespit_flir/     FLIR ADAS v2 üzerinde YOLO tespit sonuçları (mAP tablosu + grafik)
sonuclar_tespit_sahte/    Uçtan uca tespit hattının sentetik veriyle deneme sonucu
agirliklar/               Eğitilmiş YOLO ağırlığı (best.pt) buraya konur
rapor/                    Proje makalesi (Word)
app.py                    Gradio deneme arayüzü (görüntü yükle → iyileştir → tespit et)
Termal_Proje_Colab.ipynb  Her şeyi Colab'da adım adım çalıştıran defter
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Deneme arayüzü

```bash
python app.py            # Colab'da: !python app.py → gradio.live bağlantısı
```

## Hızlı başlangıç (veri indirmeden, 1 dakika)

```bash
python scripts/run_enhance.py --input data/gercek_ornek --out sonuclar_gercek
```

`sonuclar_gercek/ozet.md` tabloyu, `karsilastirma/` önce/sonra görsellerini,
`grafikler/` çubuk grafiklerini içerir.

## Yöntem

### 1. 16-bit → 8-bit
Ham termal değerler (ör. 224–5655) düz min-max ile ölçeklenirse birkaç sıcak
nokta yüzünden sahne karanlık kalır. %1–%99 yüzdelik kırpma (AGC benzeri) kullanılır.

### 2. Otonom koşul analizi (`analyze.py`)
Her görüntüden açıklanabilir öznitelikler çıkarılır:

| Öznitelik | Neyi gösterir |
|---|---|
| Gürültü σ (Immerkaer çekirdeği + MAD) | Sensör gürültüsü |
| Sütun profili (yatay yüksek geçiren artığın sütun medyanı) | Sabit desen (FPN) çizgileri |
| Karanlık taban (15×15 yerel minimumun %5'lik değeri) | Sis/duman sahneyi ortam sıcaklığına "kaldırır" |
| Dinamik aralık (%99 − %1) | Düşük kontrast |
| Ortalama parlaklık | Karanlık / kötü AGC |

Bunlardan 0–1 arası **şiddet puanları** (noise, stripe, haze, lowcontrast, dark)
hesaplanır. Birden fazla koşul aynı anda aktif olabilir.

### 3. Uyarlamalı iyileştirme (`enhance.py`)
Sıra: çizgi giderme → gürültü azaltma (NLM, h ∝ σ) → sis giderme → gamma → CLAHE → keskinleştirme.
Her adım yalnızca ilgili şiddet eşiği aşılırsa ve şiddetle orantılı güçte uygulanır.
**Temiz görüntüye dokunulmaz.**

Sis giderme için not: Renkli görüntülerdeki *Karanlık Kanal Önseli (DCP)* termalde
tutmaz (temiz termal sahnede de yol, bina gibi düz ve ılık bölgelerin yerel minimumu
yüksektir); denemelerde DCP PSNR'ı 12.3'ten 8.3'e düşürdü. Bu yüzden
**global germe + yerel zarf tabanlı geri çatma** kullanıldı: sis yerel aralığı (U−L)
daralttığından iletim t ≈ (U−L)/max(U−L) tahmin edilir ve J = (I−A)/t + A ile geri
çatılır. Yerel adımın ağırlığı karanlık tabanın yüksekliğiyle orantılıdır.

### 4. Karşılaştırma yöntemleri
`bozuk` (hiçbir şey yapma), `histeq` (global histogram eşitleme), `clahe_sabit` (clip=2, 8×8), `uyarlamali` (bizim yöntem).

## Sonuçlar — 10 gerçek 16-bit termal görüntü

PSNR / SSIM, orijinal temiz görüntüye göre (yüksek = daha iyi):

| Bozulma | bozuk | histeq | clahe_sabit | **uyarlamalı** |
|---|---|---|---|---|
| Sis | 12.29 / 0.776 | 16.80 / 0.784 | 12.42 / 0.806 | 15.44 / 0.773 |
| Duman | 17.93 / 0.859 | 18.28 / 0.822 | 16.33 / 0.846 | 18.13 / 0.859 |
| Gürültü | 25.54 / 0.330 | 17.62 / 0.236 | 16.10 / 0.124 | **36.75 / 0.921** |
| Düşük kontrast | 18.54 / 0.868 | 19.61 / 0.821 | 18.11 / 0.877 | **26.24 / 0.936** |
| Gece | 9.56 / 0.360 | 16.39 / 0.269 | 11.73 / 0.208 | **17.32 / 0.830** |
| Temiz | – / 1.000 | 19.34 / 0.834 | 22.04 / 0.873 | **– / 1.000** (dokunmadı) |

Koşul tespiti doğruluğu: temiz, sis, gürültü, düşük kontrast, gece %100; duman %80.

Dürüst değerlendirme: Gürültü, gece ve düşük kontrastta yöntem açık ara en iyisi.
Sisin PSNR'ını 12.3'ten 15.4'e çıkarıyor ama global histogram eşitleme PSNR'da biraz
daha yüksek. Duman (yerel, düzensiz örtü) en zor durum; yöntem görüntüyü bozmuyor
ama belirgin iyileştirme de yapmıyor. Bu kısım raporda "geliştirme önerisi" olarak yazılabilir.

## Hedef tespiti deneyi (FLIR ADAS)

1. Veriyi indirin: <https://www.flir.com/adasdataset> (form doldurulunca ücretsiz).
   Roboflow kopyası: <https://universe.roboflow.com/mateusz-dorobek/flir_adas_v2_thermal/dataset/1>
2. YOLO formatına çevirin:
   ```bash
   python scripts/prepare_flir_yolo.py --flir FLIR_ADAS_v2 --out datasets/flir_yolo \
       --classes person,bike,car --max-train 3000 --max-val 500
   ```
3. Val setinin koşullu kopyalarını üretin:
   ```bash
   python scripts/make_variants.py --yolo datasets/flir_yolo
   ```
4. Temiz görüntülerle eğitip her koşulda değerlendirin (Colab GPU ile ~30-40 dk):
   ```bash
   python scripts/detect_eval.py --data datasets/flir_yolo/data.yaml --train --epochs 30 \
       --variants datasets/flir_yolo/varyantlar --out sonuclar_tespit
   ```
   Çıktı: `tespit_sonuclari.md` (mAP50, mAP50-95, precision, recall), `mAP50.png`, örnek tespit görselleri.

### FLIR ADAS v2 sonuçları (YOLOv8n, `sonuclar_tespit_flir/`)

mAP50, temiz görüntülerde **0.657**:

| Koşul | bozuk | histeq | clahe_sabit | **uyarlamalı** |
|---|---|---|---|---|
| Sis | 0.521 | 0.527 | **0.574** | 0.558 |
| Duman | 0.611 | 0.589 | 0.624 | **0.630** |
| Gürültü | 0.400 | 0.327 | 0.191 | **0.574** |
| Düşük kontrast | **0.648** | 0.617 | 0.635 | 0.625 |
| Gece | 0.405 | 0.375 | 0.313 | **0.510** |

Uyarlamalı yöntem gürültüde (+%43) ve gecede (+%26) tespiti belirgin biçimde artırıyor; sabit CLAHE ise bu iki
koşulda tespiti bozuyor.

Hat ayrıca sentetik verilerle uçtan uca denendi (`sonuclar_tespit_sahte/`, CPU, 12 epoch).
Bu sayılar yalnızca kodun çalıştığını gösterir:

| Koşul | bozuk | clahe_sabit | uyarlamalı | (temiz: 0.993) |
|---|---|---|---|---|
| Sis | 0.957 | 0.982 | 0.982 | mAP50 |
| Gürültü | 0.933 | 0.917 | 0.991 | |
| Gece | 0.905 | 0.890 | 0.987 | |

## Yeniden çalıştırma (Colab kapandıktan sonra)

Colab kapanınca içindeki her şey silinir, ama kod burada, GitHub'da güvende. Baştan çalıştırmak için:

1. Defteri doğrudan Colab'da açın:
   <https://colab.research.google.com/github/orlgulendam/termal-goruntu-iyilestirme/blob/main/Termal_Proje_Colab.ipynb>
2. **Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU**. (Bunu ilk iş yapın; sonradan değiştirirseniz her şey silinir.)
3. Hücreleri yukarıdan aşağı çalıştırın:
   - **0** kodu GitHub'dan indirir (`git clone`) ve paketleri kurar,
   - **1-2** iyileştirme deneyini yapar (veri indirmeden çalışır),
   - **3** `kaggle.json` dosyanızı sorar ve FLIR ADAS v2'yi Kaggle'dan indirir
     (`samdazel/teledyne-flir-adas-thermal-dataset-v2`, birkaç dakika),
   - **4** `agirliklar/best.pt` varsa **eğitimi atlar** ve sadece değerlendirir (~5 dk); yoksa yeniden eğitir (~30-40 dk),
   - **5** `best.pt` ve sonuçları bilgisayarınıza indirir,
   - **6** `app.py` arayüzünü açar; çıkan `gradio.live` bağlantısına tıklayın.

## Colab dosyalarını GitHub'a ekleme (best.pt ve sonuclar_tespit)

Eğittiğiniz `best.pt` ve `sonuclar_tespit` klasörü yalnızca Colab'da durur. Kaybolmamaları için:

1. Colab'da sol **Dosyalar** panelinde `termal_proje/runs/.../weights/best.pt` dosyasına sağ tıklayıp **İndir** deyin
   (ya da defterdeki 5. hücreyi çalıştırın). `sonuclar_tespit` klasörünü zip'leyip indirmek için:
   `!zip -r /content/sonuclar_tespit.zip /content/termal_proje/sonuclar_tespit`
2. GitHub'da depo sayfasında `agirliklar` klasörüne girin → **Add file > Upload files** → `best.pt` dosyasını sürükleyin
   → **Commit changes**. (`best.pt` ~6 MB, web yüklemesinin 25 MB sınırının altında.)
3. Ana sayfada yine **Add file > Upload files** → zip'ten çıkardığınız `sonuclar_tespit` **klasörünü** sürükleyin
   → **Commit changes**.

Bundan sonra defterin 4. hücresi eğitimi kendiliğinden atlar.

## Kaynaklar
- Teledyne FLIR ADAS Thermal Dataset v2 (veri seti lisansı gereği bu depoda yer almaz; yukarıdaki bağlantılardan indirilir)
- Gil vd., *Fieldscale* (örnek 16-bit görüntüler, MIT lisansı) — github.com/HyeonJaeGil/fieldscale
- He, Sun, Tang — *Single Image Haze Removal Using Dark Channel Prior* (2009) ve *Guided Image Filtering* (2010)
- Zuiderveld — *Contrast Limited Adaptive Histogram Equalization* (1994)
- Immerkaer — *Fast Noise Variance Estimation* (1996)
- Agaian vd. — EME ölçütü
- Ultralytics YOLOv8
