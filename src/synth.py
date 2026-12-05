"""Sentetik gece gökyüzü görüntüsü üreteci.

Her görüntü için "doğru cevap" (ground truth) katmanları da üretilir:
  - clean      : yıldızlar + düz arka plan (gürültüsüz, kirliliksiz)  -> temizlemenin hedefi
  - stars_only : yalnızca yıldızlar
  - trail      : izlerin eklediği parlaklık (her piksel için)
  - label      : iz sınıfı haritası (0 yok, 1 uydu, 2 uçak, 3 meteor)
  - hot        : sıcak piksel / kozmik ışın maskesi
  - lp         : ışık kirliliği gradyanı

Görüntüler [0, 1] aralığında, RGB, float32'dir.
"""
from __future__ import annotations

import numpy as np

CLASSES = {1: "uydu", 2: "ucak", 3: "meteor"}


def _psf_stamp(size: int, sigma: float, dx: float, dy: float) -> np.ndarray:
    r = size // 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    g = np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def render_stars(h, w, n, rng, sigma=1.2):
    img = np.zeros((h, w, 3), np.float32)
    # Parlaklık dağılımı: çok sayıda sönük, az sayıda parlak yıldız (Pareto)
    flux = (rng.pareto(1.6, n) + 1.0) * 0.35
    flux = np.clip(flux, 0, 40)
    cols = np.stack([rng.uniform(0.85, 1.0, n), rng.uniform(0.85, 1.0, n), rng.uniform(0.8, 1.0, n)], 1)
    size = 11
    r = size // 2
    stars = []
    for i in range(n):
        x, y = rng.uniform(r, w - r - 1), rng.uniform(r, h - r - 1)
        ix, iy = int(x), int(y)
        st = _psf_stamp(size, sigma, x - ix - 0.5 + 0.5, y - iy - 0.5 + 0.5) * flux[i]
        img[iy - r:iy + r + 1, ix - r:ix + r + 1] += st[..., None] * cols[i]
        stars.append((x, y, flux[i]))
    return img, np.array(stars, np.float32)


def light_pollution(h, w, rng, strength):
    """Ufka (alt kenara) doğru artan, turuncu tonlu parlaklık + hafif yatay eğim."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    scale = rng.uniform(0.25, 0.5) * h
    lp = strength * np.exp(-(h - 1 - y) / scale)
    lp *= 1.0 + rng.uniform(-0.3, 0.3) * (x / w - 0.5)
    tint = np.array([1.0, 0.72, 0.45], np.float32)  # sodyum lambası turuncusu
    return lp[..., None] * tint


def _segment_dist(h, w, p0, p1):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
    d = p1 - p0
    L2 = float((d ** 2).sum()) + 1e-9
    t = ((x - p0[0]) * d[0] + (y - p0[1]) * d[1]) / L2
    tc = np.clip(t, 0, 1)
    px, py = p0[0] + tc * d[0], p0[1] + tc * d[1]
    dist = np.sqrt((x - px) ** 2 + (y - py) ** 2)
    return dist, t


def _line_layer(h, w, p0, p1, sigma, profile, color):
    dist, t = _segment_dist(h, w, p0, p1)
    inside = (t >= 0) & (t <= 1)
    val = np.where(inside, profile(np.clip(t, 0, 1)), 0.0) * np.exp(-dist ** 2 / (2 * sigma ** 2))
    return val[..., None].astype(np.float32) * np.asarray(color, np.float32)


def _random_segment(h, w, rng, length):
    ang = rng.uniform(0, np.pi)
    cx, cy = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
    dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
    return (cx - dx, cy - dy), (cx + dx, cy + dy), ang


def satellite(h, w, rng):
    p0, p1, _ = _random_segment(h, w, rng, rng.uniform(450, 1300))
    peak = rng.uniform(0.06, 0.35)
    ph = rng.uniform(0, 6.28)
    prof = lambda t: peak * (1 + 0.08 * np.sin(6 * t + ph))  # neredeyse sabit parlaklık
    return _line_layer(h, w, p0, p1, rng.uniform(0.9, 1.4), prof, (1.0, 1.0, 0.97))


def airplane(h, w, rng):
    p0, p1, ang = _random_segment(h, w, rng, rng.uniform(450, 1100))
    nx, ny = -np.sin(ang), np.cos(ang)  # izin dik yönü
    off = rng.uniform(3, 5)
    lvl = rng.uniform(0.05, 0.15)
    layer = np.zeros((h, w, 3), np.float32)
    # kırmızı ve yeşil seyir ışıkları: iki paralel sürekli çizgi
    for s, col in ((+1, (1.0, 0.12, 0.08)), (-1, (0.1, 1.0, 0.3))):
        q0 = (p0[0] + s * off * nx, p0[1] + s * off * ny)
        q1 = (p1[0] + s * off * nx, p1[1] + s * off * ny)
        layer += _line_layer(h, w, q0, q1, 1.1, lambda t: lvl + 0 * t, col)
    # beyaz yanıp sönen ışık: izin ortasında periyodik parlak noktalar
    period = rng.uniform(0.03, 0.06)
    strobe = rng.uniform(0.4, 1.0)
    prof = lambda t: strobe * (np.mod(t, period) < period * 0.25)
    layer += _line_layer(h, w, p0, p1, 1.4, prof, (1.0, 1.0, 1.0))
    return layer


def meteor(h, w, rng):
    p0, p1, _ = _random_segment(h, w, rng, rng.uniform(90, 320))
    peak = rng.uniform(0.25, 0.9)
    prof = lambda t: peak * np.clip(np.sin(np.pi * t), 0, 1) ** 1.5  # uçlara doğru incelen parlaklık
    return _line_layer(h, w, p0, p1, rng.uniform(1.0, 1.6), prof, (0.8, 1.0, 0.85))


def make_image(seed, h=768, w=1024, n_stars=700, trails=None, lp_strength=None):
    rng = np.random.default_rng(seed)
    stars, star_list = render_stars(h, w, n_stars, rng)
    b0 = 0.04
    clean = stars + b0

    lp = light_pollution(h, w, rng, rng.uniform(0.04, 0.12) if lp_strength is None else lp_strength)

    if trails is None:
        trails = list(rng.choice([1, 2, 3], size=rng.integers(1, 4)))
    trail = np.zeros((h, w, 3), np.float32)
    label = np.zeros((h, w), np.uint8)
    best = np.zeros((h, w), np.float32)
    makers = {1: satellite, 2: airplane, 3: meteor}
    trail_list = []
    for cls in trails:
        layer = makers[int(cls)](h, w, rng)
        lum = layer.mean(2)
        sel = (lum > best) & (lum > 0.004)
        label[sel] = cls
        best = np.maximum(best, lum)
        trail += layer
        trail_list.append((int(cls), lum))

    # Sensör gürültüsü (okuma gürültüsü + sinyale bağlı gürültü)
    signal = clean + lp + trail
    sigma = np.sqrt(0.008 ** 2 + 0.0004 * signal)
    noisy = signal + rng.normal(0, 1, signal.shape).astype(np.float32) * sigma

    # Sıcak pikseller ve kozmik ışınlar
    hot = np.zeros((h, w), bool)
    n_hot = rng.integers(150, 300)
    ys, xs = rng.integers(0, h, n_hot), rng.integers(0, w, n_hot)
    for yy, xx in zip(ys, xs):
        ch = rng.uniform(0.3, 1.0, 3).astype(np.float32)
        noisy[yy, xx] += ch * rng.uniform(0.2, 0.9)
        hot[yy, xx] = True
    for _ in range(rng.integers(3, 8)):  # kısa kozmik ışın izleri (2-4 piksel)
        yy, xx = rng.integers(2, h - 3), rng.integers(2, w - 3)
        for k in range(rng.integers(2, 5)):
            y2, x2 = yy + rng.integers(-1, 2), xx + k
            noisy[y2, x2] += rng.uniform(0.3, 0.8)
            hot[y2, x2] = True

    return {
        "noisy": np.clip(noisy, 0, 1).astype(np.float32),
        "clean": np.clip(clean, 0, 1).astype(np.float32),
        "stars_only": stars,
        "trail": trail,
        "trail_list": trail_list,
        "label": label,
        "hot": hot,
        "lp": lp,
        "b0": b0,
        "star_list": star_list,
    }
