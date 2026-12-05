"""Gerçek veride ilk deneme: StreaksYoloDataset'ten seçilen 4 izli + 2 izsiz görüntü.

Kullanım:  python gercek_veri_testi.py <gercek_test_klasoru>
Klasörde 717/818/777/603.jpeg (+ aynı isimli YOLO .txt etiketleri) ve izsiz/ alt klasörü beklenir.

İki parametre seti karşılaştırılır:
  - sentetik : sentetik veride ayarlanan varsayılanlar
  - gercek   : gerçek verinin gürültü düzeyine göre uyarlanmış ilk ayar
             (daha düşük histerezis eşikleri, daha uzun çizgi SE'si, kapama yok, daha uzun min. iz)
Not: Uyarlama bu 6 görüntüye bakılarak yapıldı; bağımsız değerlendirme tam test kümesinde yapılacak.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402

PARAMS = {
    "sentetik": {"max_width": 18},
    "gercek": {"max_width": 18, "k_high": 8, "k_low": 3.5, "length": 41, "close_len": 0, "min_len": 80},
}


def load(f):
    return cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def box_mask(txt, H, W):
    _, x, y, w, h = map(float, open(txt).read().split())
    m = np.zeros((H, W), bool)
    m[int((y - h / 2) * H):int((y + h / 2) * H) + 1, int((x - w / 2) * W):int((x + w / 2) * W) + 1] = True
    return m


def main(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.jpeg"))) + sorted(glob.glob(os.path.join(folder, "izsiz", "*.jpeg")))
    out = {}
    for name, P in PARAMS.items():
        res = {}
        for f in files:
            p, _, _ = preprocess(load(f))
            mask, _ = detect_trails(p, **P)
            txt = f[:-5] + ".txt"
            key = os.path.relpath(f, folder)
            if os.path.exists(txt):
                b = box_mask(txt, *mask.shape)
                res[key] = {"iz": 1, "kutu_ici_px": int((mask & b).sum()), "kutu_disi_px": int((mask & ~b).sum()),
                            "bulundu": bool((mask & b).sum() > 100)}
            else:
                res[key] = {"iz": 0, "maske_px": int(mask.sum()), "yanlis_alarm": bool(mask.sum() > 0)}
        out[name] = res
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "gercek_veri_test.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gercek_test")
