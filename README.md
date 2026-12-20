# Temiz Gökyüzü

Gece gökyüzü fotoğraflarında bozucu izlerin (uydu, uçak, meteor), sıcak piksellerin ve ışık
kirliliğinin tespiti, sınıflandırılması ve seçmeli olarak temizlenmesi.

MYAZ351/YZM209 Sayısal Görüntü İşleme dersi dönem projesi – Yasemin İlhan (251478044)

## Durum (2. ara rapor, 20 Aralık 2026)

| Hedef | Durum |
|---|---|
| H1 Ön işleme (sıcak piksel, ışık kirliliği) | İlk sürüm tamamlandı, sentetik veride ölçüldü |
| H2 İz tespiti ve maskeleme | Gerçek veride bağımsız değerlendirme %82,5 bulma, 0 yanlış alarm; kaçırılan izlerin SNR analizi yapıldı |
| H3 Sınıflandırma | Sentetikte kural tabanlı makro F1 %96,6; gerçek meteor verisinde kural 0,500 / RF 0,791 / CNN 0,802 (rastgele bölme, gruplu bölme sırada) |
| H4 Seçmeli temizleme | Tek kare (sentetik) ve çok kare (gerçek MILAN kareleri) modları ölçüldü |
| H5 Arayüzlü araç | Gradio arayüzünün ilk sürümü (python app.py) |

## Yapı

```
src/synth.py       Sentetik test görüntüsü üreteci (yıldız alanı, gürültü, sıcak piksel,
                   ışık kirliliği, uydu/uçak/meteor izleri + doğru cevap maskeleri)
src/preprocess.py  H1: sıcak piksel tespiti (keskinlik ölçütü) + seçici medyan,
                   arka plan modelleme (blok medyan / büyük Gauss) ve gradyan çıkarma
src/detect.py      H2: top-hat + çok açılı çizgi biçimli morfolojik açma + histerezis eşikleme
                   + inceltme tabanlı bileşen süzgeci + maske genişletme
src/metrics.py     PSNR, duyarlılık, kesinlik, iz akısı kapsama
src/classify.py    H3: iz özellikleri (uzunluk, incelme, periyodiklik, yan renk farkı), Hough ile
                   kesişen izleri ayırma ve kural tabanlı uydu/uçak/meteor sınıflandırıcı
src/clean.py       H4: seçmeli maske + tek kare onarım (Telea, NS, doku eklemeli NS, medyan)
run_experiments.py 30 test görüntüsünde tüm deneyler -> results/
run_h3.py          H3 deneyi: sınıflandırma, karışıklık matrisi -> results/h3_*
run_h4.py          H4 deneyi: hepsini sil / meteoru koru senaryoları -> results/h4_*
gercek_veri_testi.py  H2'nin gerçek veride ilk denemesi (StreaksYoloDataset görüntüleri)
ayar_kumesi_tarama.py H2 gerçek veri parametre taraması: ayar kümesinde (validation, 30 izli + 30 izsiz)
                      24 ayar -> results/ayar_kumesi_tarama.json
soluk_iz_analizi.py   H2: ayar kümesinde kaçırılan soluk izlerin sinyal/gürültü (SNR) analizi
                      -> results/soluk_iz_analizi.json
meteor_deney.py       H3 gerçek veri: meteor var/yok için kural tabanlı, Random Forest ve CNN
                      karşılaştırması (meteor veri seti, CroppedImages) -> results/meteor_deney.json
run_h4_cokkare.py     H4 çok kare modu: gerçek MILAN karelerinde tek kare / çok kare onarım
                      karşılaştırması (yalnızca sayısal sonuç) -> results/h4_cokkare_sonuclar.json
app.py                H5: Gradio arayüzü (yükle, tespit et, sınıflandır, seçmeli temizle, indir)
```

## Çalıştırma

```bash
pip install -r requirements.txt
python run_experiments.py
```

Parametreler 1–20 numaralı sentetik görüntülerde ayarlandı; sonuçlar ayrı tohumlu 30 test
görüntüsünde (100–129) ölçüldü. Çıktılar: `results/sonuclar.json`, `results/ornek_*.png`,
`results/sicak_piksel_*.png`.

## Arayüzü çalıştırma

```bash
pip install -r requirements.txt
python app.py
```

Tarayıcıda http://127.0.0.1:7860 açılır. Bir fotoğraf yükleyin (ya da örnek sentetik görüntü
oluşturun), silinecek iz türlerini seçin ve **İşle**'ye basın; temizlenmiş görüntü PNG olarak indirilebilir.

## Veri kaynakları ve lisanslar

- **StreaksYoloDataset** – O. Parisot, *StreaksYoloDataset: labeled raw astronomical images for
  streaks detection*, Zenodo, DOI [10.5281/zenodo.14047944](https://doi.org/10.5281/zenodo.14047944),
  lisans: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (Zenodo kayıt sayfası
  CC BY 4.0 diyor, arşivdeki license.txt CC BY-SA 4.0; daha kısıtlayıcı olan esas alındı).
  `results/gercek_veri_test.png` bu veri setindeki görüntülerden (test kümesi 603, 717, 777, 818
  ve izsiz 7, 747) türetilmiştir. Ham görüntüler depoya eklenmemiştir; veri setini yukarıdaki
  DOI'den indirip `python gercek_veri_testi.py <klasor>` ile denemeyi yeniden üretebilirsiniz.

  Bu veriden türetilen görseller (ör. results/gercek_veri_test.png) CC BY-SA 4.0 ile paylaşılır;
  kaynak: StreaksYoloDataset, Zenodo, DOI 10.5281/zenodo.14047944.

- **MILAN Sky Survey** – O. Parisot, *MILAN project: raw images of deep sky objects captured with a
  Stellina observation station – [2022-10]*, Zenodo, DOI
  [10.5281/zenodo.7304607](https://doi.org/10.5281/zenodo.7304607), lisans:
  [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Ham kareler ve bu
  verilerden üretilen işlenmiş görseller depoya konmaz; depoda yalnızca kod ve sayısal sonuçlar yer alır.

- **Meteor veri seti** – V. Y. Shirasuna, A. L. S. Gradvohl, *Image dataset for the creation of an
  automatic system for meteor fall detection*, Zenodo, DOI
  [10.5281/zenodo.7830132](https://doi.org/10.5281/zenodo.7830132), lisans:
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Projede yalnızca `CroppedImages`
  klasörü kullanılıyor (`meteor_deney.py`); ham görüntüler depoya eklenmemiştir.
