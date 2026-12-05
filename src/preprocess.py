"""H1 – Ön işleme: sıcak piksel / kozmik ışın giderme ve ışık kirliliği gradyanının çıkarılması."""
from __future__ import annotations

import cv2
import numpy as np


def robust_sigma(a: np.ndarray) -> float:
    """Medyan mutlak sapma (MAD) ile gürültü tahmini: yıldızlar ve izler sonucu bozmaz."""
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


# ---------------------------------------------------------------- sıcak piksel

def filter_mean(img, k=3):
    return cv2.blur(img, (k, k))


def filter_gauss(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def filter_median(img, k=3):
    return np.dstack([cv2.medianBlur(img[..., c], k) for c in range(img.shape[2])])


def detect_hot_pixels(img: np.ndarray, k: float = 5.0, sharp: float = 0.15) -> np.ndarray:
    """Sıcak piksel ve kozmik ışınları bulur (keskinlik ölçütü).

    exc  : pikselin yerel arka plandan (7x7 medyan) parlaklık fazlası
    exc3 : aynı pikselin 3x3 medyanının arka plandan fazlası
    Yıldızlar ve izler optik bulanıklık (PSF) nedeniyle komşularına ışık yayar; 3x3 medyanları
    da parlaktır (exc3 ≈ 0,5–0,7·exc). Sıcak piksel ve 1 piksel kalınlığındaki kozmik ışın
    zincirleri keskindir; 3x3 medyanları arka plana yakındır (exc3 ≈ 0).
    """
    from scipy import ndimage as ndi
    gray = img.mean(2).astype(np.float32)
    bg = ndi.median_filter(gray, size=7)
    exc = gray - bg
    exc3 = cv2.medianBlur(gray, 3) - bg
    s = robust_sigma(exc)
    return (exc > k * s) & (exc3 < sharp * exc)


def selective_median(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Yalnızca maskelenen pikselleri 3x3 medyanla değiştirir; yıldızlara dokunmaz."""
    med = filter_median(img, 3)
    out = img.copy()
    out[mask] = med[mask]
    return out


# ---------------------------------------------------------------- ışık kirliliği

def background_gauss(img: np.ndarray, sigma: float = 60.0) -> np.ndarray:
    """Basit yöntem: büyük Gauss maskesiyle bulanıklaştırma (yıldız ve izlerden etkilenir)."""
    return filter_gauss(img, sigma)


def background_block_median(img: np.ndarray, block: int = 32, smooth: float = 2.0) -> np.ndarray:
    """Sağlam yöntem: görüntüyü bloklara böl, her bloğun sigma-kırpmalı medyanını al,
    blok ızgarasını yumuşatıp tam çözünürlüğe büyüt. Yıldız ve izler medyanı bozmaz."""
    h, w, c = img.shape
    gh, gw = int(np.ceil(h / block)), int(np.ceil(w / block))
    grid = np.zeros((gh, gw, c), np.float32)
    for i in range(gh):
        for j in range(gw):
            patch = img[i * block:(i + 1) * block, j * block:(j + 1) * block].reshape(-1, c)
            for ch in range(c):
                v = patch[:, ch]
                m, s = np.median(v), robust_sigma(v) + 1e-6
                v = v[np.abs(v - m) < 3 * s]  # yıldız/iz piksellerini dışla
                grid[i, j, ch] = np.median(v) if v.size else m
    grid = cv2.GaussianBlur(grid, (0, 0), smooth) if smooth > 0 else grid
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def remove_gradient(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Arka plan modelini çıkarır, en karanlık gökyüzü seviyesini geri ekler."""
    level = np.percentile(bg.reshape(-1, bg.shape[2]), 5, axis=0)
    return img - bg + level


def preprocess(img: np.ndarray, hot_k: float = 5.0):
    hot = detect_hot_pixels(img, hot_k)
    a = selective_median(img, hot)
    bg = background_block_median(a)
    out = remove_gradient(a, bg)
    return out, hot, bg
