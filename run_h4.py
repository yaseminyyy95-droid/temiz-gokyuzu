"""H4 deneyi: tek kare seçmeli temizleme – sentetik test kümesi (tohum 100-129).

Senaryo A (hepsini sil)       : uydu + uçak + meteor silinir.
Senaryo B (seçmeli, meteoru koru): uydu + uçak silinir, meteor korunur.

Ölçütler
  iz_bolgesi_psnr  : izlerin bulunduğu bölgede, temizlenmiş görüntünün gerçek temiz görüntüye
                     (yıldızlar + düz arka plan) benzerliği (dB). Temizleme öncesiyle karşılaştırılır.
  ssim             : tüm görüntüde yapısal benzerlik (gri)
  kalan_iz_orani   : silinmesi istenen izlerden temizlik sonrası hâlâ tespit edilebilenlerin oranı
  meteor_korunma   : (B) korunması istenen meteorlardan temizlik sonrası hâlâ görünenlerin oranı
  kayip_yildiz     : temizlenen maskenin altında kalan (silinen) yıldızların oranı
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from synth import make_image  # noqa: E402
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from classify import classify_image  # noqa: E402
from clean import clean  # noqa: E402
from metrics import CORE_T, FULL_T  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
SEEDS = list(range(100, 130))
METHODS = ["telea", "ns", "ns_doku", "medyan"]


def psnr_region(a, b, m):
    mse = np.mean((a[m] - b[m]) ** 2)
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def still_detected(img, cores):
    m, _ = detect_trails(img, max_width=18)
    return [bool((m & c).sum() >= 0.3 * c.sum()) for c in cores]


def main():
    agg = {s: {k: {"psnr_once": [], "psnr_sonra": [], "ssim_once": [], "ssim_sonra": [], "kalan": [],
                   "meteor": [], "kayip_yildiz": [], "sure": []} for k in METHODS} for s in ("A", "B")}
    example = None
    for seed in SEEDS:
        d = make_image(seed)
        p, _, _ = preprocess(d["noisy"])
        mask, _ = detect_trails(p, max_width=18)
        parts = classify_image(p, mask)
        tl = d["trail"].mean(2)
        no_trail = tl < FULL_T
        off = np.median((p - d["clean"])[no_trail], axis=0)       # ön işlemenin bıraktığı arka plan seviyesi
        stars = d["star_list"]
        sx = np.clip(stars[:, 0].astype(int), 0, p.shape[1] - 1)
        sy = np.clip(stars[:, 1].astype(int), 0, p.shape[0] - 1)
        bright = stars[:, 2] > 0.5
        for scen, remove in (("A", {1, 2, 3}), ("B", {1, 2})):
            keep_cls = {1, 2, 3} - remove
            tgt = d["clean"] + off
            # korunacak meteor izinin katmanı (meteor rengi: 0.8, 1.0, 0.85; ortalaması 0.883)
            keep_layer = np.zeros_like(d["trail"])
            for c, lum in d["trail_list"]:
                if c in keep_cls:
                    keep_layer += lum[..., None] * np.array([0.8, 1.0, 0.85], np.float32) / 0.883
            tgt = np.clip(tgt + keep_layer, 0, 1)
            region = np.zeros(tl.shape, bool)
            for c, lum in d["trail_list"]:
                if c in remove:
                    region |= lum > FULL_T
            if not region.any():
                continue
            rem_cores = [lum > CORE_T for c, lum in d["trail_list"] if c in remove and (lum > CORE_T).any()]
            keep_cores = [lum > CORE_T for c, lum in d["trail_list"] if c in keep_cls and (lum > CORE_T).any()]
            g_t = tgt.mean(2)
            for meth in METHODS:
                t = time.time()
                out, cm = clean(p, parts, remove, meth)
                dt = time.time() - t
                A = agg[scen][meth]
                A["psnr_once"].append(psnr_region(p, tgt, region))
                A["psnr_sonra"].append(psnr_region(out, tgt, region))
                A["ssim_once"].append(structural_similarity(p.mean(2), g_t, data_range=1.0))
                A["ssim_sonra"].append(structural_similarity(out.mean(2), g_t, data_range=1.0))
                det = still_detected(out, rem_cores + keep_cores)
                A["kalan"] += det[:len(rem_cores)]
                A["meteor"] += det[len(rem_cores):]
                A["kayip_yildiz"].append(float(cm[sy[bright], sx[bright]].mean()))
                A["sure"].append(dt)
                if example is None and scen == "B" and meth == "ns_doku" and keep_cores and rem_cores:
                    example = (seed, p, out, parts)
    summary = {}
    for scen in agg:
        summary[scen] = {}
        for meth, A in agg[scen].items():
            summary[scen][meth] = {
                "iz_bolgesi_psnr_once": float(np.mean(A["psnr_once"])),
                "iz_bolgesi_psnr_sonra": float(np.mean(A["psnr_sonra"])),
                "ssim_once": float(np.mean(A["ssim_once"])), "ssim_sonra": float(np.mean(A["ssim_sonra"])),
                "kalan_iz_orani": float(np.mean(A["kalan"])) if A["kalan"] else None,
                "meteor_korunma": float(np.mean(A["meteor"])) if A["meteor"] else None,
                "kayip_parlak_yildiz_orani": float(np.mean(A["kayip_yildiz"])),
                "sure_s": float(np.mean(A["sure"])), "n_goruntu": len(A["sure"])}
    with open(os.path.join(OUT, "h4_sonuclar.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if example:
        seed, p, out, parts = example
        def st(x):
            x = np.clip(x, 0, None); lo = np.percentile(x, 5)
            return (np.clip(np.arcsinh((x - lo) * 40) / np.arcsinh(20), 0, 1) * 255).astype(np.uint8)
        a, b = st(p), st(out)
        for im, txt in ((a, "Once (H1 sonrasi)"), (b, "Sonra: uydu+ucak silindi, meteor korundu")):
            cv2.putText(im, txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2, cv2.LINE_AA)
        grid = np.hstack([a, np.full((a.shape[0], 10, 3), 255, np.uint8), b])
        cv2.imwrite(os.path.join(OUT, f"h4_ornek_{seed}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
