# Temiz Gökyüzü

Gece gökyüzü fotoğraflarında bozucu izlerin (uydu, uçak, meteor), sıcak piksellerin ve ışık
kirliliğinin tespiti, sınıflandırılması ve seçmeli olarak temizlenmesi.

MYAZ351/YZM209 Sayısal Görüntü İşleme dersi dönem projesi – Yasemin İlhan (251478044)

## Durum (2. rapor, 6 Aralık 2026)

| Hedef | Durum |
|---|---|
| H1 Ön işleme (sıcak piksel, ışık kirliliği) | İlk sürüm tamamlandı, sentetik veride ölçüldü |
| H2 İz tespiti ve maskeleme | İlk sürüm tamamlandı, sentetik veride ölçüldü; gerçek veride ilk deneme yapıldı |
| H3 Sınıflandırma | İlk sürüm (kural tabanlı) sentetik veride ölçüldü; gerçek meteor verisinde test sırada |
| H4 Seçmeli temizleme | Tek kare modu (inpainting) sentetik veride ölçüldü; çok kare modu sırada |
| H5 Arayüzlü araç | Başlanmadı |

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
```

## Çalıştırma

```bash
pip install -r requirements.txt
python run_experiments.py
```

Parametreler 1–20 numaralı sentetik görüntülerde ayarlandı; sonuçlar ayrı tohumlu 30 test
görüntüsünde (100–129) ölçüldü. Çıktılar: `results/sonuclar.json`, `results/ornek_*.png`,
`results/sicak_piksel_*.png`.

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
