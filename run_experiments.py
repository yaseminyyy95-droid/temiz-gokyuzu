"""H1 ve H2 deneylerini çalıştırır, sonuç tablolarını ve görselleri üretir.

Kullanım:  python run_experiments.py            (30 test görüntüsü)
Parametreler 1-20 numaralı görüntülerde ayarlandı; değerlendirme ayrı tohumlardaki
(100-129) görüntülerde yapılır, böylece ayar verisiyle test verisi karışmaz.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from synth import make_image  # noqa: E402
from preprocess import (detect_hot_pixels, selective_median, filter_mean, filter_gauss,  # noqa: E402
                        filter_median, background_gauss, background_block_median, remove_gradient)
from detect import detect_trails, detect_threshold_baseline  # noqa: E402
from metrics import psnr, hot_scores, trail_scores  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)
SEEDS = list(range(100, 130))


def corner_center_diff(img):
    g = img.mean(2)
    h, w = g.shape
    s = 64
    win = lambda y, x: float(np.median(g[y:y + s, x:x + s]))
    c = win(h // 2 - s // 2, w // 2 - s // 2)
    corners = [win(0, 0), win(0, w - s), win(h - s, 0), win(h - s, w - s)]
    return max(abs(v - c) for v in corners)


def stretch(img):
    """Görselleştirme için asinh germe (sönük yapıları görünür kılar)."""
    x = np.clip(img, 0, None)
    lo = np.percentile(x, 5)
    y = np.arcsinh((x - lo) * 40) / np.arcsinh(40 * 0.5)
    return (np.clip(y, 0, 1) * 255).astype(np.uint8)


def to_bgr(img8):
    return cv2.cvtColor(img8, cv2.COLOR_RGB2BGR)


def main():
    h1 = {k: [] for k in ["hot_rec", "hot_prec", "psnr_raw", "psnr_mean", "psnr_gauss", "psnr_median",
                          "psnr_selective", "star_mean", "star_gauss", "star_median", "star_selective",
                          "bg_rmse_gauss", "bg_rmse_block", "cc_raw", "cc_gauss", "cc_block",
                          "psnr_h1_in", "psnr_h1_out"]}
    methods = ["otsu", "adaptive", "morf_genisletmesiz", "morf"]
    h2 = {m: {"rec": [], "prec": [], "flux": [], "objs": [], "t": []} for m in methods}

    for n, seed in enumerate(SEEDS):
        d = make_image(seed)
        img = d["noisy"]
        target_filter = np.clip(d["clean"] + d["trail"] + d["lp"], 0, 1)   # sıcak piksel ve gürültü olmadan
        star_px = d["stars_only"].mean(2) > 0.02

        # ---- H1a: sıcak piksel ve filtre karşılaştırması
        hot = detect_hot_pixels(img)
        r, p = hot_scores(hot, d["hot"])
        h1["hot_rec"].append(r); h1["hot_prec"].append(p)
        outs = {"raw": img, "mean": filter_mean(img), "gauss": filter_gauss(img),
                "median": filter_median(img), "selective": selective_median(img, hot)}
        for k, o in outs.items():
            h1[f"psnr_{k}"].append(psnr(o, target_filter))
            if k != "raw":
                # yıldız bölgelerinde hata: filtre yıldızları ne kadar bozuyor?
                h1[f"star_{k}"].append(psnr(o[star_px], target_filter[star_px]))
        a = outs["selective"]

        # ---- H1b: ışık kirliliği gradyanı
        true_bg = d["lp"] + d["b0"]
        bg_g, bg_b = background_gauss(a), background_block_median(a)
        h1["bg_rmse_gauss"].append(float(np.sqrt(np.mean((bg_g - true_bg) ** 2))))
        h1["bg_rmse_block"].append(float(np.sqrt(np.mean((bg_b - true_bg) ** 2))))
        out_g, out_b = remove_gradient(a, bg_g), remove_gradient(a, bg_b)
        h1["cc_raw"].append(corner_center_diff(img))
        h1["cc_gauss"].append(corner_center_diff(out_g))
        h1["cc_block"].append(corner_center_diff(out_b))
        target_h1 = np.clip(d["clean"] + d["trail"], 0, 1)   # düz arka plan, sıcak piksel yok
        h1["psnr_h1_in"].append(psnr(img, target_h1))
        h1["psnr_h1_out"].append(psnr(out_b, target_h1))

        # ---- H2: iz tespiti
        pre = out_b
        for m in methods:
            t = time.time()
            if m in ("otsu", "adaptive"):
                mask = detect_threshold_baseline(pre, m)
            elif m == "morf_genisletmesiz":
                mask, _ = detect_trails(pre, grow=0, max_width=18)
            else:
                mask, resp = detect_trails(pre, max_width=18)
            h2[m]["t"].append(time.time() - t)
            rr, pp, ff, objs = trail_scores(mask, d)
            h2[m]["rec"].append(rr); h2[m]["prec"].append(pp); h2[m]["flux"].append(ff); h2[m]["objs"] += objs

        if n < 3:  # örnek görseller
            mask, resp = detect_trails(pre, max_width=18)
            ov = stretch(pre).copy()
            col = np.array([255, 60, 60], np.uint8)
            edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
            ov[edge] = col
            r8 = np.clip(resp / (np.percentile(resp, 99.9) + 1e-9) * 255, 0, 255).astype(np.uint8)
            tiles = [stretch(img), stretch(pre), cv2.cvtColor(r8, cv2.COLOR_GRAY2RGB), ov]
            names = ["1) Ham goruntu", "2) On isleme (H1)", "3) Cizgi yaniti (H2)", "4) Iz maskesi (H2)"]
            small = []
            for tile, nm in zip(tiles, names):
                t2 = cv2.resize(tile, (512, 384), interpolation=cv2.INTER_AREA).copy()
                cv2.putText(t2, nm, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
                small.append(t2)
            grid = np.vstack([np.hstack(small[:2]), np.hstack(small[2:])])
            cv2.imwrite(os.path.join(OUT, f"ornek_{seed}.png"), to_bgr(grid))
            # sıcak piksel yakın görünüm (önce/sonra)
            ys, xs = np.nonzero(d["hot"])
            y0, x0 = int(np.clip(ys[0] - 40, 0, img.shape[0] - 80)), int(np.clip(xs[0] - 40, 0, img.shape[1] - 80))
            crop = lambda z: cv2.resize(stretch(z)[y0:y0 + 80, x0:x0 + 80], (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(OUT, f"sicak_piksel_{seed}.png"),
                        to_bgr(np.hstack([crop(img), np.full((320, 8, 3), 255, np.uint8), crop(a)])))

    # ---- özet
    mean = lambda v: float(np.mean(v))
    summary = {"n_images": len(SEEDS), "H1": {k: mean(v) for k, v in h1.items()}, "H2": {}}
    for m in methods:
        objs = h2[m]["objs"]
        summary["H2"][m] = {
            "piksel_duyarlilik": mean(h2[m]["rec"]), "piksel_kesinlik": mean(h2[m]["prec"]),
            "iz_akisi_kapsama": mean(h2[m]["flux"]), "nesne_duyarlilik": mean([o[1] for o in objs]),
            "nesne_duyarlilik_sinif": {c: mean([o[1] for o in objs if o[0] == c]) for c in (1, 2, 3)},
            "n_iz": len(objs), "sure_s": mean(h2[m]["t"])}
    with open(os.path.join(OUT, "sonuclar.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
