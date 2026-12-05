# Temiz Gökyüzü

Gece gökyüzü fotoğraflarında bozucu izlerin (uydu, uçak, meteor), sıcak piksellerin ve ışık
kirliliğinin tespiti, sınıflandırılması ve seçmeli olarak temizlenmesi.

MYAZ351/YZM209 Sayısal Görüntü İşleme dersi dönem projesi – Yasemin İlhan (251478044)

## Durum (2. rapor, 6 Aralık 2026)

| Hedef | Durum |
|---|---|
| H1 Ön işleme (sıcak piksel, ışık kirliliği) | İlk sürüm tamamlandı, sentetik veride ölçüldü |
| H2 İz tespiti ve maskeleme | İlk sürüm tamamlandı, sentetik veride ölçüldü; gerçek veride test sırada |
| H3 Sınıflandırma | Başlanmadı |
| H4 Seçmeli temizleme | Başlanmadı |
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
run_experiments.py 30 test görüntüsünde tüm deneyler -> results/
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
  lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  `results/gercek_veri_test.png` bu veri setindeki görüntülerden (test kümesi 603, 717, 777, 818
  ve izsiz 7, 747) türetilmiştir. Ham görüntüler depoya eklenmemiştir; veri setini yukarıdaki
  DOI'den indirip `python gercek_veri_testi.py <klasor>` ile denemeyi yeniden üretebilirsiniz.
