"""H5 – Temiz Gökyüzü arayüzü (Gradio).

Bir gece fotoğrafı yüklenir; sistem sırasıyla
  1) ön işleme (H1: sıcak piksel temizliği, ışık kirliliği gradyanının çıkarılması),
  2) iz tespiti (H2),
  3) iz sınıflandırma (H3: uydu / uçak / meteor),
  4) seçmeli temizleme (H4: kullanıcının seçtiği sınıflardaki izler silinir, diğerleri korunur)
adımlarını uygular. Sonuçlar ekranda gösterilir; temizlenmiş görüntü PNG olarak indirilebilir.

Çalıştırma:  python app.py   (tarayıcıda http://127.0.0.1:7860 açılır)
"""
import json
import os
import sys
import tempfile
import time

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import numpy as np
import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from classify import classify_image, LABELS  # noqa: E402
from clean import build_mask, inpaint  # noqa: E402
from synth import make_image  # noqa: E402

AD = {1: "Uydu", 2: "Uçak", 3: "Meteor"}
RENK = {1: (60, 160, 255), 2: (255, 80, 80), 3: (80, 230, 120)}   # RGB


def profil_parametreleri(profil):
    if profil.startswith("Gerçek"):
        f = os.path.join(ROOT, "results", "ayar_kumesi_tarama.json")
        return json.load(open(f, encoding="utf-8"))["secilen"]["P"]
    return {"max_width": 18}


def gorunum(img, ref=None):
    """Ekranda göstermek için germe: doğrusal veriyi göz için aydınlatır (yalnızca görüntüleme).
    ref verilirse aynı germe onun düzeylerinden hesaplanır (önce/sonra adil karşılaştırma için)."""
    g = (img if ref is None else ref).mean(2)
    lo, hi = np.percentile(g, 0.5), np.percentile(g, 99.8)
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    return (np.sqrt(x) * 255).astype(np.uint8)


def isle(dosya, profil, silinecek, yontem):
    if dosya is None:
        raise gr.Error("Önce bir görüntü yükleyin ya da örnek görüntü oluşturun.")
    t0 = time.time()
    bgr = cv2.imread(dosya, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise gr.Error("Görüntü okunamadı (JPG, PNG veya TIFF yükleyin).")
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    bgr = bgr[..., :3]
    olcek = 65535.0 if bgr.dtype == np.uint16 else 255.0
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / olcek

    pre = preprocess(img)[0]
    params = profil_parametreleri(profil)
    mask, _ = detect_trails(pre, **params)
    parcalar = classify_image(pre, mask)

    sil = {k for k, v in AD.items() if v in (silinecek or [])}
    sil_maske = build_mask(parcalar, sil, 2, pre.shape[:2]) if parcalar else np.zeros(pre.shape[:2], bool)
    temiz = inpaint(pre, sil_maske, yontem) if sil_maske.any() else pre.copy()

    # Tespit görünümü: her iz kendi sınıf rengiyle boyanır
    tespit = gorunum(pre).copy()
    tablo = []
    for i, (sub, cls, f) in enumerate(parcalar, 1):
        kenar = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        tespit[sub] = (0.45 * tespit[sub] + 0.55 * np.array(RENK[cls])).astype(np.uint8)
        tespit[kenar] = RENK[cls]
        ys, xs = np.nonzero(sub)
        cv2.putText(tespit, str(i), (int(xs.min()), max(int(ys.min()) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    RENK[cls], 2, cv2.LINE_AA)
        tablo.append([i, AD[cls], "Silindi" if cls in sil else "Korundu", round(f["uzunluk"]), round(f["genislik"], 1),
                      round(f["incelme"], 2), round(f["periyodiklik"], 2), round(f["yan_renk_farki"], 3)])

    out = (np.clip(temiz, 0, 1) * 255).astype(np.uint8)
    yol = os.path.join(tempfile.mkdtemp(), "temiz_gokyuzu.png")
    cv2.imwrite(yol, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))

    sayac = {v: sum(1 for _, c, _ in parcalar if AD[c] == v) for v in AD.values()}
    ozet = (f"**{len(parcalar)} iz bulundu** – uydu: {sayac['Uydu']}, uçak: {sayac['Uçak']}, meteor: {sayac['Meteor']}. "
            f"Silinen: {sum(1 for _, c, _ in parcalar if c in sil)}, korunan: {sum(1 for _, c, _ in parcalar if c not in sil)}. "
            f"İşlem süresi {time.time() - t0:.1f} sn. Ayar profili: {profil}.")
    return gorunum(img), tespit, gorunum(temiz, pre), tablo, ozet, yol


def ornek_olustur(tohum):
    r = make_image(int(tohum), trails=[1, 2, 3])
    x = (np.clip(r["noisy"], 0, 1) * 65535).astype(np.uint16)
    yol = os.path.join(tempfile.mkdtemp(), f"ornek_{int(tohum)}.png")
    cv2.imwrite(yol, cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
    return yol, "Sentetik (doğru cevaplı test)"


with gr.Blocks(title="Temiz Gökyüzü") as demo:
    gr.Markdown("## Temiz Gökyüzü – gece fotoğraflarında iz tespiti, sınıflandırma ve seçmeli temizleme\n"
                "Bir fotoğraf yükleyin, silinecek iz türlerini seçin ve **İşle**'ye basın. Örneğin meteoru koruyup "
                "uydu ve uçak izlerini silebilirsiniz.")
    with gr.Row():
        with gr.Column(scale=1):
            dosya = gr.File(label="Gece fotoğrafı (JPG / PNG / 16 bit TIFF)", file_types=["image"], type="filepath")
            with gr.Row():
                tohum = gr.Number(value=102, precision=0, label="Örnek tohumu")
                ornek = gr.Button("Örnek sentetik görüntü oluştur")
            profil = gr.Radio(["Gerçek fotoğraf (ayar kümesinde seçilen)", "Sentetik (doğru cevaplı test)"],
                              value="Gerçek fotoğraf (ayar kümesinde seçilen)", label="Ayar profili")
            silinecek = gr.CheckboxGroup(["Uydu", "Uçak", "Meteor"], value=["Uydu", "Uçak"], label="Silinecek izler")
            yontem = gr.Dropdown(["ns_doku", "ns", "telea", "medyan"], value="ns_doku",
                                 label="Onarım yöntemi (ns_doku: Navier-Stokes + gürültü dokusu)")
            calistir = gr.Button("İşle", variant="primary")
            ozet = gr.Markdown()
        with gr.Column(scale=2):
            with gr.Row():
                g1 = gr.Image(label="Yüklenen görüntü", interactive=False)
                g2 = gr.Image(label="Bulunan izler (mavi uydu, kırmızı uçak, yeşil meteor)", interactive=False)
            g3 = gr.Image(label="Temizlenmiş görüntü", interactive=False)
            indir = gr.File(label="Temizlenmiş görüntüyü indir (PNG)")
    tablo = gr.Dataframe(headers=["#", "Sınıf", "İşlem", "Uzunluk (px)", "Genişlik (px)", "İncelme", "Periyodiklik",
                                  "Yan renk farkı"], label="İz özellikleri (H3)", interactive=False)
    ornek.click(ornek_olustur, tohum, [dosya, profil])
    calistir.click(isle, [dosya, profil, silinecek, yontem], [g1, g2, g3, tablo, ozet, indir])

if __name__ == "__main__":
    demo.launch()
