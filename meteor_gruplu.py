"""H3 meteor deneyi – GECE BAZINDA GRUPLU bölme ile yeniden ölçüm.

Amaç: meteor_deney.py'deki rastgele (görüntü bazında) bölmede, aynı gecenin birbirine çok benzeyen kareleri
hem eğitim hem test kümesine düşebiliyordu. Bu betik görüntüleri çekildikleri geceye göre gruplar
(dosya adındaki tarih/saat; öğleden önceki kayıtlar bir önceki geceye sayılır) ve bir gecenin TÜM
görüntülerini ya eğitime ya teste koyar. Böylece modelin "aynı geceyi tanıyarak" başarılı görünmesi engellenir.

Ölçülenler:
  - Rastgele bölmede sızıntı: test görüntülerinin ne kadarının gecesi eğitimde de vardı?
  - Gruplu bölmede kural / Random Forest / CNN sonuçları (rastgele bölme sonuçlarıyla karşılaştırma için).
Random Forest ve kural yöntemi, meteor_deney.py'nin önbelleğe aldığı iz hattı sonuçlarını kullanır (yeni iz
tespiti çalıştırılmaz); bu yüzden yalnızca önbellekteki ~3400 görüntü üzerinde ölçülür. CNN tüm görüntüleri kullanır.
Hiçbir parametre test kümesine göre ayarlanmaz; H2 parametreleri ve model ayarları meteor_deney.py ile aynıdır.

Kullanım:
  python meteor_gruplu.py --meteor <meteorlu_klasor> --bos <meteorsuz_klasor> --cache <onbellek_klasoru>
Çıktı: results/meteor_gruplu.json
"""
import argparse
import datetime as dt
import json
import os
import re
from collections import Counter

import numpy as np

from meteor_deney import SEED, list_images, scores, run_cnn, FEAT_KEYS

PAT = re.compile(r"(\d{8})_(\d{6})")


def night_of(f):
    """Dosya adından gece kimliği: '<ağ>_<YYYY-MM-DD gecesi>'. Ayrıştırılamazsa dosyanın kendisi."""
    b = os.path.basename(f)
    m = PAT.search(b)
    if not m:
        return "?" + b
    t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    if t.hour < 12:                       # gece yarısından sonraki kayıtlar önceki geceye ait
        t -= dt.timedelta(days=1)
    return b.split("_")[0] + "_" + t.strftime("%Y-%m-%d")


def random_split(pos, neg):
    """meteor_deney.py ile birebir aynı rastgele bölme (karşılaştırma ve sızıntı ölçümü için)."""
    rng = np.random.default_rng(SEED)
    tr, te = [], []
    for lab, fl in ((1, pos), (0, neg)):
        idx = rng.permutation(len(fl)); nte = int(round(0.2 * len(fl)))
        te += [(fl[i], lab) for i in idx[:nte]]
        tr += [(fl[i], lab) for i in idx[nte:]]
    return tr, te


def group_split(items, frac=0.2):
    """Geceleri karıştırıp, test kümesi görüntülerin ~%20'sine ulaşana kadar bütün geceleri teste ekler."""
    nights = sorted({night_of(f) for f, _ in items})
    rng = np.random.default_rng(SEED)
    order = [nights[i] for i in rng.permutation(len(nights))]
    size = Counter(night_of(f) for f, _ in items)
    test_n, total = set(), 0
    for n in order:
        if total >= frac * len(items):
            break
        test_n.add(n); total += size[n]
    tr = [(f, l) for f, l in items if night_of(f) not in test_n]
    te = [(f, l) for f, l in items if night_of(f) in test_n]
    return tr, te, test_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meteor", required=True); ap.add_argument("--bos", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--atla_cnn", action="store_true")
    a = ap.parse_args()

    pos, neg = list_images(a.meteor), list_images(a.bos)
    items = [(f, 1) for f in pos] + [(f, 0) for f in neg]
    nights = Counter(night_of(f) for f, _ in items)
    print(f"{len(items)} görüntü, {len(nights)} gece; en kalabalık gece {max(nights.values())} görüntü")
    print("örnek gece kimlikleri:", list(nights)[:6])

    # 1) Rastgele bölmedeki sızıntı
    rtr, rte = random_split(pos, neg)
    tr_nights = {night_of(f) for f, _ in rtr}
    leak = sum(night_of(f) in tr_nights for f, _ in rte) / len(rte)
    print(f"rastgele bölme: test görüntülerinin %{100 * leak:.1f}'inin gecesi eğitimde de var")

    # 2) Gruplu bölme
    gtr, gte, test_nights = group_split(items)
    assert not ({night_of(f) for f, _ in gtr} & test_nights)
    print(f"gruplu bölme: eğitim {len(gtr)}, test {len(gte)} görüntü; test gecesi {len(test_nights)}")
    res = {"seed": SEED, "gece_sayisi": len(nights),
           "rastgele_bolme_sizinti_orani": leak,
           "gruplu": {"egitim": len(gtr), "test": len(gte), "test_gece": len(test_nights),
                      "test_meteorlu": sum(l for _, l in gte), "test_meteorsuz": sum(1 - l for _, l in gte)}}

    cache = json.load(open(os.path.join(a.cache, "iz_hatti.json"), encoding="utf-8"))
    ok = lambda L: [(f, l) for f, l in L if f in cache and cache[f]["hata"] is None]  # noqa: E731
    ctr, cte = ok(gtr), ok(gte)
    y = [l for _, l in cte]
    res["gruplu"]["onbellekli_egitim"] = len(ctr); res["gruplu"]["onbellekli_test"] = len(cte)
    print(f"önbellekte: eğitim {len(ctr)}, test {len(cte)} (kural ve RF bunlarla ölçülür)")
    res["kural"] = scores(y, [cache[f]["kural"] for f, _ in cte])
    from sklearn.ensemble import RandomForestClassifier
    Xtr = np.array([cache[f]["ozellik"] for f, _ in ctr]); ytr = [l for _, l in ctr]
    Xte = np.array([cache[f]["ozellik"] for f, _ in cte])
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, class_weight="balanced").fit(Xtr, ytr)
    res["rf"] = scores(y, rf.predict(Xte))
    names = ["iz_sayisi", "uydu_sayisi", "ucak_sayisi", "meteor_sayisi", "maske_orani", "ort_parlaklik", "gurultu"]
    names += [f"{k}_{m}" for k in FEAT_KEYS for m in ("max", "min")]
    res["rf"]["onemli_ozellikler"] = sorted(zip(names, rf.feature_importances_.round(4).tolist()), key=lambda x: -x[1])[:8]
    print("kural:", {k: res["kural"][k] for k in ("dogruluk", "makro_f1")})
    print("rf:", {k: res["rf"][k] for k in ("dogruluk", "makro_f1")})

    if not a.atla_cnn:
        rng = np.random.default_rng(SEED)
        tr_n = sorted({night_of(f) for f, _ in gtr})
        val_n = {tr_n[i] for i in rng.permutation(len(tr_n))[:max(1, len(tr_n) // 10)]}   # doğrulama da gece bazında
        tr = [(f, l) for f, l in gtr if night_of(f) not in val_n]
        va = [(f, l) for f, l in gtr if night_of(f) in val_n]
        tr = [tr[i] for i in rng.permutation(len(tr))]
        out = run_cnn(tr, va, gte, a.epochs)
        if out is not None:
            p, info = out
            res["cnn"] = scores([l for _, l in gte], p); res["cnn"].update(info)
            print("cnn:", {k: res["cnn"][k] for k in ("dogruluk", "makro_f1")})

    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", "meteor_gruplu.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Yazıldı: results/meteor_gruplu.json")


if __name__ == "__main__":
    main()
