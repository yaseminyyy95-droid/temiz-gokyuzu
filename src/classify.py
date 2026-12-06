"""H3 – İz sınıflandırma: uydu, uçak, meteor.

Her iz bileşeni için şekil, parlaklık profili ve renk özellikleri çıkarılır; kural tabanlı
(eşik) bir sınıflandırıcı bunları kullanır.

Ayırt edici fiziksel özellikler:
  uydu   : uzun, düz, ince; parlaklık iz boyunca neredeyse sabit; renksiz
  uçak   : yanıp sönen beyaz ışık -> parlaklık profilinde düzenli tekrar (periyodiklik);
           kırmızı ve yeşil seyir ışıkları -> izin iki yanında zıt renkler; çift çizgi -> geniş
  meteor : kısa; parlaklık ortada en yüksek, uçlara doğru azalır (incelme); hafif yeşilimsi
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

LABELS = {1: "uydu", 2: "ucak", 3: "meteor"}


def _bilinear(img, xs, ys):
    return cv2.remap(img, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)


def components(mask, min_area=60):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = np.zeros(mask.shape, bool)
        comp[sl] = lab[sl] == i
        if comp.sum() >= min_area:
            out.append(comp)
    return out


def features(img: np.ndarray, comp: np.ndarray) -> dict:
    """img: ön işlenmiş RGB [0,1]; comp: tek bir izin maskesi."""
    gray = img.mean(2).astype(np.float32)
    bgl = float(np.median(gray[~comp]))
    ys, xs = np.nonzero(comp)
    pts = np.vstack([xs, ys]).astype(np.float32)
    c = pts.mean(1, keepdims=True)
    cov = np.cov(pts - c)
    ev, evec = np.linalg.eigh(cov)
    d = evec[:, 1]                       # izin doğrultusu
    nrm = np.array([-d[1], d[0]])        # dik doğrultu
    t = d @ (pts - c)
    t0, t1 = np.percentile(t, 1), np.percentile(t, 99)
    length = float(t1 - t0)
    sk = int(skeletonize(comp).sum())
    width = float(comp.sum() / max(sk, 1))

    # İz boyunca parlaklık profili (dik doğrultuda ±1 piksel ortalaması)
    n = max(int(length), 8)
    ts = np.linspace(t0, t1, n)
    base = c[:, 0][:, None] + d[:, None] * ts[None, :]
    prof = np.zeros(n, np.float32)
    for off in (-1, 0, 1):
        q = base + nrm[:, None] * off
        prof += _bilinear(gray, q[0][None, :], q[1][None, :])[0]
    prof = prof / 3 - bgl
    sm = cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 3).ravel()
    mid = sm[int(0.35 * n):int(0.65 * n)].mean()
    ends = np.r_[sm[:int(0.12 * n)], sm[-int(0.12 * n):]].mean()
    taper = float(ends / (mid + 1e-6))                       # meteor: küçük
    cv = float(prof.std() / (abs(prof.mean()) + 1e-6))        # parlaklık değişkenliği

    # Periyodiklik: profilin otokorelasyonunda, 6-80 piksel gecikme aralığındaki en yüksek tepe
    p0 = prof - cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 15).ravel()
    ac = np.correlate(p0, p0, "full")[n - 1:]
    ac = ac / (ac[0] + 1e-9)
    period = float(ac[6:min(80, n // 3)].max()) if n > 30 else 0.0

    # Renk: izin iki yanındaki (±4 px) renk farkı (kırmızı-yeşil karşıtlığı)
    side = []
    for off in (-4, 4):
        q = base + nrm[:, None] * off
        rgb = np.stack([_bilinear(img[..., k], q[0][None, :], q[1][None, :])[0] for k in range(3)], 1)
        side.append(rgb.mean(0))
    rg = [s[0] - s[1] for s in side]
    side_contrast = float(abs(rg[0] - rg[1]))
    rgb_in = img[comp].mean(0) - np.median(img[~comp], axis=0)
    green = float(rgb_in[1] / (rgb_in.mean() + 1e-6))

    return {"uzunluk": length, "genislik": width, "incelme": taper, "degiskenlik": cv,
            "periyodiklik": period, "yan_renk_farki": side_contrast, "yesillik": green,
            "parlaklik": float(np.median(prof))}


# Kural tabanlı sınıflandırıcı: eşikler sentetik ayar kümesinde (tohum 1-20) seçildi.
RULES = {"periyot": 0.85, "periyot_min_uzunluk": 360, "yan_renk": 0.06, "incelme": 0.45, "meteor_uzunluk": 360}


def classify(f: dict, r: dict = RULES) -> int:
    # Uçak: izin iki yanında zıt renkli seyir ışıkları VEYA uzun bir izde güçlü periyodik yanıp sönme
    if f["yan_renk_farki"] >= r["yan_renk"] or (f["periyodiklik"] >= r["periyot"] and f["uzunluk"] > r["periyot_min_uzunluk"]):
        return 2  # uçak
    if f["incelme"] <= r["incelme"] and f["uzunluk"] <= r["meteor_uzunluk"]:
        return 3  # meteor
    return 1      # uydu


# ---------------------------------------------------------------- kesişen izleri ayırma

def angle_map(img: np.ndarray, length: int = 25, step: float = 6.0, smooth: float = 1.0, tophat: int = 15):
    """Her piksel için en güçlü çizgi yanıtını veren açının indeksi (detect.py ile aynı ön adımlar)."""
    from detect import line_response, residual_gray
    g = residual_gray(img)
    if smooth:
        g = cv2.GaussianBlur(g, (0, 0), smooth)
    g = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tophat, tophat)))
    _, best, angles = line_response(g, length, step)
    return best, len(angles)


def split_by_orientation(comp: np.ndarray, best: np.ndarray, n_ang: int, min_frac: float = 0.15,
                         min_sep: int = 3, min_area: int = 60):
    """Kesişen izleri ayırır: bileşendeki piksellerin doğrultu histogramında birden fazla tepe
    varsa, her pikseli en yakın tepe doğrultusuna atar ve her grubu ayrı bileşen yapar."""
    a = best[comp]
    hist = np.bincount(a, minlength=n_ang).astype(float)
    hs = hist + np.roll(hist, 1) + np.roll(hist, -1)          # dairesel yumuşatma
    peaks = []
    for i in np.argsort(-hs):
        if hs[i] < min_frac * hist.sum():
            break
        if all(min(abs(i - j), n_ang - abs(i - j)) >= min_sep for j in peaks):
            peaks.append(int(i))
    if len(peaks) < 2:
        return [comp]
    pk = np.array(peaks)
    dist = np.abs(a[:, None] - pk[None, :])
    dist = np.minimum(dist, n_ang - dist)
    grp = pk[np.argmin(dist, 1)]
    ys, xs = np.nonzero(comp)
    out = []
    for p in peaks:
        sub = np.zeros(comp.shape, bool)
        sub[ys[grp == p], xs[grp == p]] = True
        sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        out += components(sub, min_area)
    return out or [comp]


def classify_image(img: np.ndarray, mask: np.ndarray, rules: dict | None = None, min_len: float = 60):
    """Bir görüntüdeki tüm izleri sınıflandırır: [(maske, sınıf, özellikler), ...]"""
    res = []
    for comp in components(mask):
        for sub in split_by_hough(comp):
            f = features(img, sub)
            if f["uzunluk"] < min_len:
                continue   # çok kısa parçalar: büyük olasılıkla yıldız kalıntısı
            res.append((sub, classify(f, rules or RULES), f))
    return res


def split_by_hough(comp: np.ndarray, min_line: int = 80, ang_tol: float = 12.0, rho_tol: float = 10.0,
                   min_area: int = 60):
    """Kesişen izleri ayırır: bileşenin iskeletinde olasılıksal Hough dönüşümüyle düz çizgi
    parçaları bulunur; benzer açı ve konumdaki parçalar birleştirilir. Birden fazla ayrı çizgi
    varsa her piksel kendisine en yakın çizgiye atanır."""
    sk = skeletonize(comp).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(sk, 1, np.pi / 180, threshold=30, minLineLength=min_line, maxLineGap=20)
    if segs is None:
        return [comp]
    lines = []  # (açı derece [0,180), rho, nokta, birim yön)
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        nrm = np.array([-u[1], u[0]])
        rho = float(nrm @ np.array([x1, y1], float))
        dup = False
        for L in lines:
            da = min(abs(ang - L[0]), 180 - abs(ang - L[0]))
            if da < ang_tol and abs(abs(rho) - abs(L[1])) < rho_tol:
                dup = True
                break
        if not dup:
            lines.append((ang, rho, np.array([x1, y1], float), u))
    if len(lines) < 2:
        return [comp]
    ys, xs = np.nonzero(comp)
    P = np.vstack([xs, ys]).T.astype(float)
    dist = np.stack([np.abs((P - L[2]) @ np.array([-L[3][1], L[3][0]])) for L in lines], 1)
    grp = np.argmin(dist, 1)
    out = []
    for k in range(len(lines)):
        sub = np.zeros(comp.shape, bool)
        sub[ys[grp == k], xs[grp == k]] = True
        out += components(sub, min_area)
    return out or [comp]
