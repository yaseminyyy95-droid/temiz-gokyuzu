"""H2 gerçek veri DEĞERLENDİRMESİ (tek seferlik).

Kullanım:  python degerlendirme.py <degerlendirme_kumesi_klasoru>
Parametreler ayar kümesinde seçildi (results/ayar_kumesi_tarama.json -> "secilen") ve burada DEĞİŞTİRİLMEZ.
Bu betik bir kez çalıştırılır; sonuca göre parametre ayarı yapılmaz.
Ölçütler: bulunan iz (kutu içinde >100 piksel maske), izsiz görüntülerde yanlış alarm, kutu dışı ortalama piksel.
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from gercek_veri_testi import load, box_mask  # noqa: E402

def main(D):
    sec = json.load(open(os.path.join("results", "ayar_kumesi_tarama.json"), encoding="utf-8"))["secilen"]["P"]
    pos = sorted(glob.glob(os.path.join(D, "*.jpeg"))); neg = sorted(glob.glob(os.path.join(D, "izsiz", "*.jpeg")))
    det = {}; tp = 0; out = []; fa = 0
    for f in pos:
        m, _ = detect_trails(preprocess(load(f))[0], **sec); b = box_mask(f[:-5] + ".txt", *m.shape)
        ok = bool((m & b).sum() > 100); tp += ok; out.append(int((m & ~b).sum()))
        det[os.path.basename(f)] = {"bulundu": ok, "kutu_ici_px": int((m & b).sum()), "kutu_disi_px": out[-1]}
    for f in neg:
        m, _ = detect_trails(preprocess(load(f))[0], **sec); fa += int(m.sum() > 0)
        det["izsiz/" + os.path.basename(f)] = {"yanlis_alarm": bool(m.sum() > 0), "maske_px": int(m.sum())}
    ozet = {"parametreler": sec, "izli": len(pos), "bulunan": int(tp), "duyarlilik": tp / len(pos),
            "izsiz": len(neg), "yanlis_alarm": fa, "yanlis_alarm_orani": fa / len(neg),
            "izli_kutu_disi_ort": float(np.mean(out))}
    os.makedirs("results", exist_ok=True)
    json.dump({"ozet": ozet, "goruntu": det}, open(os.path.join("results", "degerlendirme_sonuc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(ozet, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
