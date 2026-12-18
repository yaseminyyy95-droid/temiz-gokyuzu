"""H4 çok kare modu: gerçek gökyüzü kareleri (MILAN Sky Survey) üzerinde tek kare ve çok kare temizlemenin karşılaştırılması.

Deney düzeni ("gerçek arka plan + bilinen iz"):
  - Aynı oturumdan 10 sn arayla çekilmiş 3 ham FITS karesi (Bayer BGGR) renklendirilir ve 2 kat küçültülür.
  - Hedef karenin üzerine sentetik bir uydu ya da uçak izi eklenir. İzden önceki hâli "doğru cevap"tır.
  - İz, gerçek veride seçilmiş H2 parametreleriyle tespit edilir (ayar_kumesi_tarama.json, değiştirilmez).
  - Tespit maskesi iki yolla doldurulur:
      tek_kare : H4 tek kare modu (ns_doku: Navier-Stokes + gürültü dokusu)
      cok_kare : diğer iki kare hedef kareye hizalanır (ECC, öklid dönüşümü), maskelenen pikseller bu
                 karelerin aynı konumdaki değerlerinin ortalamasıyla doldurulur (gökyüzü düzeyi farkı düzeltilir).
  - Ölçütler: iz bölgesinde PSNR (doğru cevaba göre), izin altında kalan yıldızların akısının ne kadar
    geri geldiği, temizlikten sonra izin hâlâ tespit edilip edilmediği.
Her kare sırayla hedef yapılır; her biri için 10 uydu + 10 uçak izi (tohum 0-9) denenir.

Lisans notu: MILAN verisi CC BY-NC-ND 4.0'dır; bu betik yalnızca sayısal sonuç üretir, görsel kaydetmez.
Kullanım:  python run_h4_cokkare.py <fits_klasoru>
"""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from clean import inpaint  # noqa: E402
from synth import satellite, airplane  # noqa: E402


def load_fits(f):
    d = fits.getdata(f).astype(np.float32)
    rgb = cv2.cvtColor(np.clip(d, 0, 65535).astype(np.uint16), cv2.COLOR_BayerRG2RGB).astype(np.float32)
    rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return rgb


def normalize(frames):
    """Tüm karelere ortak doğrusal ölçek: siyah düzey ve parlak yıldız düzeyi ilk kareden."""
    lo = np.percentile(frames[0], 1)
    hi = np.percentile(frames[0], 99.95)
    return [np.clip((f - lo) / (hi - lo), 0, 1).astype(np.float32) for f in frames], float(lo), float(hi)


def align(ref, mov):
    """mov karesini ref karesine hizalar (ECC, öklid). Döndürür: hizalanmış kare, geçerlilik maskesi."""
    g1 = cv2.GaussianBlur(ref.mean(2), (0, 0), 1.5)
    g2 = cv2.GaussianBlur(mov.mean(2), (0, 0), 1.5)
    warp = np.eye(2, 3, dtype=np.float32)
    shift = cv2.phaseCorrelate(g2.astype(np.float64), g1.astype(np.float64))[0]
    warp[0, 2], warp[1, 2] = -shift[0], -shift[1]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        _, warp = cv2.findTransformECC(g1, g2, warp, cv2.MOTION_EUCLIDEAN, crit, None, 5)
    except cv2.error:
        pass
    h, w = ref.shape[:2]
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(mov, warp, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.ones((h, w), np.float32), warp, (w, h), flags=flags) > 0.999
    return out, valid, warp


def multi_frame_fill(target, refs, valids, mask):
    """Maskelenen pikselleri hizalanmış diğer karelerin ortalamasıyla doldurur."""
    out = target.copy()
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~mask
    acc = np.zeros_like(target); cnt = np.zeros(target.shape[:2], np.float32)
    for r, v in zip(refs, valids):
        # gökyüzü düzeyi farkını maskenin çevresinde düzelt
        off = np.median(target[ring & v], axis=0) - np.median(r[ring & v], axis=0)
        acc += (r + off) * v[..., None]; cnt += v
    ok = mask & (cnt > 0)
    out[ok] = acc[ok] / cnt[ok][:, None]
    rest = mask & ~ok                      # hiçbir kareden bilgi gelmeyen kenar pikselleri
    if rest.any():
        out = np.where(rest[..., None], inpaint(out, rest, "ns_doku"), out)
    return out


def psnr_region(a, b, m):
    mse = float(((a - b)[m] ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def main(D):
    files = sorted(glob.glob(os.path.join(D, "*.fits")))[:3]
    assert len(files) == 3, "3 FITS karesi bekleniyor"
    params = json.load(open(os.path.join("results", "ayar_kumesi_tarama.json"), encoding="utf-8"))["secilen"]["P"]
    t0 = time.time()
    frames, lo, hi = normalize([load_fits(f) for f in files])
    h, w = frames[0].shape[:2]
    print(f"{len(files)} kare, {w}x{h} (2x küçültülmüş), yükleme {time.time() - t0:.1f} sn", flush=True)

    # Karelerde zaten tespit edilen gerçek izler var mı? (varsa raporlanır)
    gercek_iz = [int(detect_trails(preprocess(f)[0], **params)[0].sum()) for f in frames]

    hizalama = {}
    res = {"tek_kare": {}, "cok_kare": {}}
    cases = []
    for ti in range(3):
        target = frames[ti]
        others = [j for j in range(3) if j != ti]
        al = [align(target, frames[j]) for j in others]
        refs = [a[0] for a in al]; valids = [a[1] for a in al]
        for j, a in zip(others, al):
            hizalama[f"{j + 1}->{ti + 1}"] = {"kayma_x": round(float(a[2][0, 2]), 2), "kayma_y": round(float(a[2][1, 2]), 2),
                                             "aci_derece": round(float(np.degrees(np.arctan2(a[2][1, 0], a[2][0, 0]))), 4)}
        for kind, maker in (("uydu", satellite), ("ucak", airplane)):
            for seed in range(10):
                rng = np.random.default_rng(1000 * ti + seed + (0 if kind == "uydu" else 500))
                layer = maker(h, w, rng)
                lum = layer.mean(2)
                region = lum > 0.004                     # izin gerçekten değdiği pikseller
                noisy = np.clip(target + layer, 0, 1).astype(np.float32)
                pre = preprocess(noisy)[0]
                mask, _ = detect_trails(pre, **params)
                det = float((mask & region).sum() / max(region.sum(), 1))
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
                # yıldız akısı: doğru cevapta iz bölgesindeki, gökyüzü düzeyinin 5 sigma üstündeki pikseller
                g = target.mean(2)
                sky = np.median(g); sig = 1.4826 * np.median(np.abs(g - sky))
                star = region & (g > sky + 5 * sig)
                outs = {"tek_kare": inpaint(noisy, mask, "ns_doku", seed=seed),
                        "cok_kare": multi_frame_fill(noisy, refs, valids, mask)}
                for name, out in outs.items():
                    flux_true = float((g[star] - sky).sum()) if star.any() else None
                    flux_out = float((out.mean(2)[star] - sky).sum()) if star.any() else None
                    m2, _ = detect_trails(preprocess(out)[0], **params)
                    cases.append({"hedef": ti + 1, "tur": kind, "tohum": seed, "yontem": name,
                                  "tespit_orani": det,
                                  "psnr_once": psnr_region(noisy, target, region),
                                  "psnr_sonra": psnr_region(out, target, region),
                                  "yildiz_aki_orani": (flux_out / flux_true) if flux_true else None,
                                  "kalan_iz": bool((m2 & region).sum() > 0.05 * region.sum())})
        print(f"hedef kare {ti + 1} bitti ({time.time() - t0:.0f} sn)", flush=True)

    def summarize(sel):
        def m(k):
            v = [c[k] for c in sel if c[k] is not None]
            return float(np.mean(v)) if v else None
        return {"n": len(sel), "iz_bolgesi_psnr_once": m("psnr_once"), "iz_bolgesi_psnr_sonra": m("psnr_sonra"),
                "yildiz_aki_orani": m("yildiz_aki_orani"), "kalan_iz_orani": m("kalan_iz"),
                "ortalama_tespit_orani": m("tespit_orani")}

    for name in res:
        res[name]["tum"] = summarize([c for c in cases if c["yontem"] == name])
        for kind in ("uydu", "ucak"):
            res[name][kind] = summarize([c for c in cases if c["yontem"] == name and c["tur"] == kind])
    out = {"veri": {"dosyalar": [os.path.basename(f) for f in files], "boyut": [w, h], "olcek": [lo, hi],
                    "karelerdeki_gercek_iz_pikseli": gercek_iz},
           "hizalama": hizalama, "h2_parametreleri": params, "sonuclar": res, "durumlar": cases,
           "sure_sn": round(time.time() - t0)}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open(os.path.join("results", "h4_cokkare_sonuclar.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for name in res:
        print(name, json.dumps(res[name]["tum"], ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
