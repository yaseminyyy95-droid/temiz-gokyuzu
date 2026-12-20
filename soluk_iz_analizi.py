"""H2 kaçırılan soluk izlerin incelenmesi (yalnızca AYAR KÜMESİ; değerlendirme kümesi kullanılmaz).

Her izli görüntü için, iz tespitinin kullandığı "çizgisellik" yanıtı hesaplanır ve iz etiketinin
(YOLO kutusu) içindeki en güçlü yanıt, görüntünün yanıt gürültüsü (σ, MAD) cinsinden ifade edilir:
  iz_snr = (kutu içindeki yanıtın 99,5. yüzdeliği - yanıt medyanı) / σ
Bulunan ve kaçırılan izlerin iz_snr değerleri, histerezis yüksek eşiğiyle (k_high) karşılaştırılır.
Ayrıca kutunun boyu (iz uzunluğu için üst sınır) ve kutudaki ortalama parlaklık fazlası raporlanır.

Kullanım: python soluk_iz_analizi.py <ayar_kumesi_klasoru>
"""
import glob, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess, robust_sigma  # noqa: E402
from detect import detect_trails, residual_gray, line_response  # noqa: E402
from gercek_veri_testi import load, box_mask  # noqa: E402


def main(D):
    P = json.load(open(os.path.join("results", "ayar_kumesi_tarama.json"), encoding="utf-8"))["secilen"]["P"]
    rows = []
    for f in sorted(glob.glob(os.path.join(D, "*.jpeg"))):
        pre = preprocess(load(f))[0]
        m, _ = detect_trails(pre, **P)
        b = box_mask(f[:-5] + ".txt", *m.shape)
        g = cv2.GaussianBlur(residual_gray(pre), (0, 0), 1.0)
        g = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        resp, _, _ = line_response(g, P["length"], close_len=P["close_len"])
        s, m0 = robust_sigma(resp), float(np.median(resp))
        snr = (float(np.percentile(resp[b], 99.5)) - m0) / s
        ys, xs = np.nonzero(b)
        gray = pre.mean(2)
        rows.append({"goruntu": os.path.basename(f), "bulundu": bool((m & b).sum() > 100),
                     "iz_snr": round(snr, 2), "kutu_kosegeni_px": round(float(np.hypot(np.ptp(xs), np.ptp(ys))), 1),
                     "goruntu_gurultusu": round(float(robust_sigma(gray)), 5)})
        print(rows[-1], flush=True)
    bul = [r["iz_snr"] for r in rows if r["bulundu"]]
    kac = [r["iz_snr"] for r in rows if not r["bulundu"]]
    ozet = {"k_high": P["k_high"], "bulunan_sayisi": len(bul), "kacirilan_sayisi": len(kac),
            "bulunan_snr_medyan": float(np.median(bul)), "bulunan_snr_min": float(np.min(bul)),
            "kacirilan_snr": sorted(kac),
            "kacirilan_kutu_kosegeni": sorted(r["kutu_kosegeni_px"] for r in rows if not r["bulundu"]),
            "bulunan_kutu_kosegeni_medyan": float(np.median([r["kutu_kosegeni_px"] for r in rows if r["bulundu"]]))}
    os.makedirs("results", exist_ok=True)
    json.dump({"ozet": ozet, "goruntuler": rows}, open(os.path.join("results", "soluk_iz_analizi.json"), "w",
              encoding="utf-8"), ensure_ascii=False, indent=1)
    print("OZET", json.dumps(ozet, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
