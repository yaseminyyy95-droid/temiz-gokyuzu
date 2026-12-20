"""H3 gerçek veri deneyi: meteor veri setinde (CroppedImages) üç yöntemin karşılaştırılması.

Görev: görüntüde meteor VAR / YOK (ikili). Veri setinde yalnızca bu iki etiket olduğu için uydu/uçak
ayrımı burada ölçülemez; o ayrım sentetik veride (run_h3.py) ölçülmektedir.

Yöntemler (hepsi AYNI test görüntülerinde ölçülür):
  1) kural   : H1 ön işleme -> H2 iz tespiti -> H3 kural tabanlı sınıflandırıcı; en az bir iz "meteor"
               sınıfına düşerse "meteor var". Hiçbir parametre bu veride ayarlanmaz.
  2) rf      : Aynı hattan çıkan iz özellikleri (uzunluk, genişlik, incelme, periyodiklik, renk...) +
               basit görüntü istatistikleri ile eğitilen Random Forest.
  3) cnn     : Ham görüntüden (128x128 gri) doğrudan öğrenen küçük bir evrişimli sinir ağı (PyTorch, CPU).

Bölme: seed=42, sınıf oranı korunarak %80 eğitim / %20 test. RF için eğitim havuzundan --n_rf_train
görüntülük alt küme kullanılır (iz tespiti hattı görüntü başına ~1 sn sürdüğü için). CNN tüm eğitim
havuzunu kullanır; eğitim havuzunun %10'u doğrulama (erken durdurma) için ayrılır. Test kümesi
hiçbir ayar için kullanılmaz.

Kullanım:
  python meteor_deney.py --meteor <meteorlu_klasor> --bos <meteorsuz_klasor> --cache <onbellek_klasoru>
Çıktı: results/meteor_deney.json
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from preprocess import preprocess  # noqa: E402
from detect import detect_trails  # noqa: E402
from classify import classify_image  # noqa: E402

SEED = 42
EXT = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def list_images(d):
    out = []
    for e in EXT:
        out += glob.glob(os.path.join(d, "**", e), recursive=True)
    return sorted(set(out))


def load(f):
    return cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ------------------------------------------------------------------ iz tespiti hattı (kural + RF özellikleri)
FEAT_KEYS = ["uzunluk", "genislik", "incelme", "degiskenlik", "periyodiklik", "yan_renk_farki", "yesillik", "parlaklik"]
PARAMS = None


def _init(params):
    global PARAMS
    PARAMS = params


def pipeline(f):
    """Bir görüntü için: kural tahmini ve RF özellik vektörü."""
    try:
        img = load(f)
        pre = preprocess(img)[0]
        mask, _ = detect_trails(pre, **PARAMS)
        parts = classify_image(pre, mask)
    except Exception as e:  # bozuk dosya vb.
        return f, None, None, repr(e)
    cls = [c for _, c, _ in parts]
    n = len(parts)
    feats = [p[2] for p in parts]
    g = img.mean(2)
    s = float(np.median(np.abs(g - np.median(g)))) * 1.4826
    vec = [n, cls.count(1), cls.count(2), cls.count(3), float(mask.mean()), float(g.mean()), s]
    for k in FEAT_KEYS:
        vals = [ft[k] for ft in feats]
        vec += [max(vals) if vals else -1.0, min(vals) if vals else -1.0]
    rule_pred = int(3 in cls)
    return f, rule_pred, vec, None


def run_pipeline(files, params, cache_file, workers):
    cache = {}
    if os.path.exists(cache_file):
        cache = json.load(open(cache_file, encoding="utf-8"))
    todo = [f for f in files if f not in cache]
    if todo:
        t = time.time()
        with Pool(workers, initializer=_init, initargs=(params,)) as pool:
            for i, (f, rp, vec, err) in enumerate(pool.imap_unordered(pipeline, todo, chunksize=4)):
                cache[f] = {"kural": rp, "ozellik": vec, "hata": err}
                if (i + 1) % 100 == 0:
                    print(f"  iz hattı: {i + 1}/{len(todo)}  ({time.time() - t:.0f} sn)", flush=True)
                    json.dump(cache, open(cache_file, "w", encoding="utf-8"))
        json.dump(cache, open(cache_file, "w", encoding="utf-8"))
    return cache


# ------------------------------------------------------------------ ölçütler
def scores(y, p):
    y = np.asarray(y); p = np.asarray(p)
    tp = int(((y == 1) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f1_neg_p = tn / (tn + fn) if tn + fn else 0.0
    f1_neg_r = tn / (tn + fp) if tn + fp else 0.0
    f1_neg = 2 * f1_neg_p * f1_neg_r / (f1_neg_p + f1_neg_r) if f1_neg_p + f1_neg_r else 0.0
    return {"dogruluk": (tp + tn) / len(y), "kesinlik": prec, "duyarlilik": rec, "f1_meteor": f1,
            "makro_f1": (f1 + f1_neg) / 2, "karisiklik": {"TP": tp, "FN": fn, "FP": fp, "TN": tn}, "n": int(len(y))}


# ------------------------------------------------------------------ CNN
def run_cnn(train, val, test, epochs, size=128):
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("PyTorch yok: CNN atlandı (pip install torch --index-url https://download.pytorch.org/whl/cpu)")
        return None
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    def tensor(items):
        X = np.zeros((len(items), 1, size, size), np.float32); y = np.zeros(len(items), np.float32)
        for i, (f, lab) in enumerate(items):
            g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            X[i, 0] = (g - g.mean()) / (g.std() + 1e-6); y[i] = lab
        return torch.from_numpy(X), torch.from_numpy(y)

    t = time.time()
    Xtr, ytr = tensor(train); Xva, yva = tensor(val); Xte, yte = tensor(test)
    print(f"  CNN verisi yüklendi ({time.time() - t:.0f} sn)", flush=True)

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    model = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 64),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.BCEWithLogitsLoss()

    def predict(X):
        model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 256):
                out.append(torch.sigmoid(model(X[i:i + 256])).squeeze(1))
        return torch.cat(out).numpy()

    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            idx = perm[i:i + 64]; xb = Xtr[idx]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, [3])          # yatay çevirme
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, [2])          # dikey çevirme
            opt.zero_grad(); loss = lossf(model(xb).squeeze(1), ytr[idx]); loss.backward(); opt.step()
        acc = float(((predict(Xva) > 0.5) == yva.numpy()).mean())
        hist.append(round(acc, 4))
        print(f"  CNN epoch {ep + 1}/{epochs}: doğrulama doğruluğu {acc:.3f}", flush=True)
        if acc > best:
            best = acc; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p = (predict(Xte) > 0.5).astype(int)
    n_par = sum(p_.numel() for p_ in model.parameters())
    return p, {"dogrulama_gecmisi": hist, "en_iyi_dogrulama": best, "parametre_sayisi": int(n_par),
               "girdi": f"{size}x{size} gri", "sure_sn": round(time.time() - t)}


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meteor", required=True); ap.add_argument("--bos", required=True)
    ap.add_argument("--cache", required=True, help="iz hattı önbelleği için klasör (depo dışında)")
    ap.add_argument("--n_rf_train", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--atla_cnn", action="store_true")
    a = ap.parse_args()

    pos, neg = list_images(a.meteor), list_images(a.bos)
    assert pos and neg, "Klasörlerde görüntü bulunamadı"
    rng = np.random.default_rng(SEED)
    split = {}
    for lab, fl in ((1, pos), (0, neg)):
        idx = rng.permutation(len(fl)); nte = int(round(0.2 * len(fl)))
        split.setdefault("test", []).extend((fl[i], lab) for i in idx[:nte])
        split.setdefault("train", []).extend((fl[i], lab) for i in idx[nte:])
    train = [split["train"][i] for i in rng.permutation(len(split["train"]))]
    test = sorted(split["test"])
    print(f"meteorlu {len(pos)}, meteorsuz {len(neg)} | eğitim {len(train)}, test {len(test)}")
    print("örnek dosya adları:", [os.path.basename(f) for f, _ in train[:8]])

    # Gerçek veri için ayar kümesinde seçilen H2 parametreleri (değiştirilmez)
    params = json.load(open(os.path.join("results", "ayar_kumesi_tarama.json"), encoding="utf-8"))["secilen"]["P"]
    rf_train = train[:a.n_rf_train]
    os.makedirs(a.cache, exist_ok=True)
    cache = run_pipeline([f for f, _ in rf_train + test], params, os.path.join(a.cache, "iz_hatti.json"), a.workers)

    def ok(items):
        return [(f, l) for f, l in items if cache[f]["hata"] is None]
    te_ok, tr_ok = ok(test), ok(rf_train)
    hatali = len(test) + len(rf_train) - len(te_ok) - len(tr_ok)
    y_te = [l for _, l in te_ok]
    res = {"gorev": "meteor var/yok (ikili)", "seed": SEED, "h2_parametreleri": params,
           "veri": {"meteorlu": len(pos), "meteorsuz": len(neg), "egitim_havuzu": len(train), "test": len(te_ok),
                    "rf_egitim": len(tr_ok), "okunamayan": hatali}}

    res["kural"] = scores(y_te, [cache[f]["kural"] for f, _ in te_ok])
    res["iz_var_mi"] = scores(y_te, [int(cache[f]["ozellik"][0] > 0) for f, _ in te_ok])
    print("kural:", res["kural"]); print("iz var mı (taban çizgi):", res["iz_var_mi"])

    from sklearn.ensemble import RandomForestClassifier
    Xtr = np.array([cache[f]["ozellik"] for f, _ in tr_ok]); ytr = [l for _, l in tr_ok]
    Xte = np.array([cache[f]["ozellik"] for f, _ in te_ok])
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced").fit(Xtr, ytr)
    res["rf"] = scores(y_te, rf.predict(Xte))
    names = ["iz_sayisi", "uydu_sayisi", "ucak_sayisi", "meteor_sayisi", "maske_orani", "ort_parlaklik", "gurultu"]
    names += [f"{k}_{m}" for k in FEAT_KEYS for m in ("max", "min")]
    res["rf"]["onemli_ozellikler"] = sorted(zip(names, rf.feature_importances_.round(4).tolist()), key=lambda x: -x[1])[:8]
    print("rf:", res["rf"])

    if not a.atla_cnn:
        nva = int(0.1 * len(train))
        out = run_cnn(train[nva:], train[:nva], te_ok, a.epochs)
        if out is not None:
            p, info = out
            res["cnn"] = scores(y_te, p); res["cnn"].update(info)
            print("cnn:", {k: v for k, v in res["cnn"].items() if k != "dogrulama_gecmisi"})

    res["test_dosyalari"] = [("meteor/" if l else "bos/") + os.path.basename(f) for f, l in te_ok]
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", "meteor_deney.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Yazıldı: results/meteor_deney.json")


if __name__ == "__main__":
    main()
