"""H3 deneyi: iz sınıflandırma (uydu / uçak / meteor) – sentetik test kümesi.

Kural eşikleri 1-20 numaralı görüntülerde seçildi; sonuçlar ayrı tohumlu 30 test görüntüsünde
(100-129) ölçülür. Her gerçek iz, kendisiyle en çok örtüşen tespit edilmiş iz parçasının
sınıfıyla eşleştirilir.
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from synth import make_image  # noqa: E402
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from classify import classify_image, LABELS  # noqa: E402
from metrics import CORE_T  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "results")
SEEDS = list(range(100, 130))
NAMES = ["uydu", "ucak", "meteor"]


def main():
    conf = np.zeros((3, 4), int)  # satır: gerçek sınıf, sütun: tahmin (uydu, uçak, meteor, bulunamadı)
    spurious = 0
    example = None
    for seed in SEEDS:
        d = make_image(seed)
        p, _, _ = preprocess(d["noisy"])
        mask, _ = detect_trails(p, max_width=18)
        parts = classify_image(p, mask)
        used = set()
        for cls, lum in d["trail_list"]:
            core = lum > CORE_T
            if core.sum() == 0:
                continue
            ov = [(int((sub & core).sum()), i) for i, (sub, _, _) in enumerate(parts)]
            best = max(ov, default=(0, -1))
            if best[0] < 0.3 * core.sum():
                conf[cls - 1, 3] += 1
            else:
                conf[cls - 1, parts[best[1]][1] - 1] += 1
                used.add(best[1])
        spurious += len(parts) - len(used)
        if example is None and len({c for c, _ in d["trail_list"]}) >= 2:
            example = (seed, p, parts)

    tp = np.diag(conf[:, :3])
    prec = tp / np.maximum(conf[:, :3].sum(0), 1)
    rec = tp / np.maximum(conf.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    summary = {
        "n_goruntu": len(SEEDS), "n_iz": int(conf.sum()),
        "karisiklik_matrisi": {"satir=gercek": NAMES, "sutun=tahmin": NAMES + ["bulunamadi"],
                               "degerler": conf.tolist()},
        "dogruluk": float(tp.sum() / conf.sum()),
        "sinif_f1": {n: float(v) for n, v in zip(NAMES, f1)},
        "makro_f1": float(f1.mean()),
        "fazladan_parca": int(spurious),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "h3_sonuclar.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # örnek görsel: izler sınıflarına göre renklendirilmiş
    seed, p, parts = example
    x = np.clip(p, 0, None)
    lo = np.percentile(x, 5)
    vis = (np.clip(np.arcsinh((x - lo) * 40) / np.arcsinh(20), 0, 1) * 255).astype(np.uint8)
    colors = {1: (255, 200, 0), 2: (255, 60, 60), 3: (60, 255, 120)}
    for sub, c, f in parts:
        edge = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        vis[edge] = colors[c]
        ys, xs = np.nonzero(sub)
        cv2.putText(vis, LABELS[c], (int(xs.mean()) + 12, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    colors[c], 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, f"h3_ornek_{seed}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
