"""H2 gerçek veri ayarı: StreaksYoloDataset validation bölümünden seçilen ayar kümesinde (30 izli + 30 izsiz) parametre taraması.

Kullanım:  python ayar_kumesi_tarama.py <ayar_kumesi_klasoru>
Ölçütler: bulunan iz (kutu içinde >100 piksel maske), izsiz görüntülerde yanlış alarm (herhangi bir maske),
izli görüntülerde kutu dışı ortalama maske pikseli.
Seçim kuralı: önce yanlış alarm 0, sonra en çok bulunan iz, sonra en az kutu dışı piksel.
Değerlendirme kümesi (test bölümü) bu betikte KULLANILMAZ.
"""
import glob, itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from gercek_veri_testi import load, box_mask  # noqa: E402

def main(D):
    pos = sorted(glob.glob(os.path.join(D, "*.jpeg"))); neg = sorted(glob.glob(os.path.join(D, "izsiz", "*.jpeg")))
    pre = {f: preprocess(load(f))[0] for f in pos + neg}
    res = []
    for kh, kl, ml, L in itertools.product([6, 7, 8], [3.0, 3.5], [60, 80], [41, 61]):
        P = {"max_width": 18, "k_high": kh, "k_low": kl, "length": L, "close_len": 0, "min_len": ml}
        tp = 0; out = []; fa = 0
        for f in pos:
            m, _ = detect_trails(pre[f], **P); b = box_mask(f[:-5] + ".txt", *m.shape)
            tp += int((m & b).sum() > 100); out.append(int((m & ~b).sum()))
        for f in neg:
            m, _ = detect_trails(pre[f], **P); fa += int(m.sum() > 0)
        r = {"P": P, "bulunan": tp, "izli": len(pos), "yanlis_alarm": fa, "izsiz": len(neg), "izli_kutu_disi_ort": float(np.mean(out))}
        print(r, flush=True); res.append(r)
    best = sorted(res, key=lambda r: (r["yanlis_alarm"] > 0, -r["bulunan"], r["izli_kutu_disi_ort"]))[0]
    os.makedirs("results", exist_ok=True)
    json.dump({"tarama": res, "secilen": best}, open(os.path.join("results", "ayar_kumesi_tarama.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SECILEN:", best)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ayar_kumesi")
