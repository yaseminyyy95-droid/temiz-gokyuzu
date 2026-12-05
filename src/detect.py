"""H2 – İz tespiti ve maskeleme.

Fikir: yıldızlar küçük ve yuvarlaktır; uydu, uçak ve meteor izleri ise uzun ve ince çizgilerdir.
Çizgi biçimli bir yapısal elemanla (SE) yapılan morfolojik AÇMA, o doğrultuda SE'den kısa olan her
yapıyı (yıldızlar, gürültü) siler, yalnızca o doğrultudaki uzun yapıları (izleri) bırakır.
Farklı açılardaki SE'lerle açma yapılıp en büyük yanıt alınır; sonra eşiklenir ve maske genişletilir.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from preprocess import robust_sigma


def line_se(length: int, angle_deg: float) -> np.ndarray:
    """Verilen açıda, 1 piksel kalınlığında çizgi biçimli yapısal eleman."""
    L = length if length % 2 else length + 1
    k = np.zeros((L, L), np.uint8)
    c = L // 2
    a = np.deg2rad(angle_deg)
    dx, dy = np.cos(a) * (L // 2), np.sin(a) * (L // 2)
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def line_response(gray: np.ndarray, length: int = 25, step: float = 6.0, close_len: int = 0):
    """Her açı için (isteğe bağlı kapama +) açma; açılar üzerinden en büyük yanıt ve açı indeksi."""
    resp = np.full(gray.shape, -np.inf, np.float32)
    best = np.zeros(gray.shape, np.int16)
    angles = np.arange(0, 180, step)
    for i, ang in enumerate(angles):
        x = gray
        if close_len:
            x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, line_se(close_len, ang))  # kesik uçak izlerini birleştir
        r = cv2.morphologyEx(x, cv2.MORPH_OPEN, line_se(length, ang))
        upd = r > resp
        resp[upd], best[upd] = r[upd], i
    return resp, best, angles


def residual_gray(img: np.ndarray, bg: np.ndarray | None = None) -> np.ndarray:
    """Arka planı sıfıra çekilmiş gri görüntü (ön işlemeden sonra arka plan düzdür)."""
    gray = img.mean(2).astype(np.float32)
    level = np.median(gray) if bg is None else bg.mean(2)
    return gray - level


def detect_trails(img: np.ndarray, length: int = 25, k_high: float = 20.0, k_low: float = 6.0, min_area: int = 60,
                  min_len: int = 40, grow: int = 2, smooth: float = 1.0, close_len: int = 9,
                  tophat: int = 15, max_width: float = 12.0):
    """İz maskesi döndürür.

    1. Gri görüntü, arka plan çıkarılmış ve hafifçe Gauss ile yumuşatılmış (gürültüyü azaltmak için)
    2. Çok açılı çizgi açması -> 'çizgisellik' yanıtı
    3. Histerezis eşikleme (σ: yanıtın MAD ile tahmini): k_high·σ'yı aşan güçlü iz pikselleri
       tohum olur, bunlara bağlı ve k_low·σ'yı aşan sönük kısımlar da ize eklenir
    4. Küçük, kısa ya da kalın bileşenleri at (yıldız kalıntıları, yaygın parlaklık)
    5. Maskeyi genişlet: izin soluk kenarlarını (kanatlarını) da kapsa
    """
    g = residual_gray(img)
    if smooth:
        g = cv2.GaussianBlur(g, (0, 0), smooth)
    # Beyaz top-hat: geniş ve yaygın parlaklıkları (kalan ışık kirliliği, kenar etkileri) siler,
    # izler ve yıldızlar gibi ince/küçük yapıları bırakır.
    g = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tophat, tophat)))
    resp, best, angles = line_response(g, length, close_len=close_len)
    s = robust_sigma(resp)
    m0 = np.median(resp)
    from skimage.filters import apply_hysteresis_threshold
    core = apply_hysteresis_threshold(resp, m0 + k_low * s, m0 + k_high * s)

    # Bileşen süzgeci: iz ince ve uzundur. Ortalama genişlik = alan / iskelet uzunluğu
    # (inceltme ile). Kesişen iki iz de ince kaldığı için doğru korunur.
    from skimage.morphology import skeletonize
    lab, n = ndi.label(core, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        comp = lab[sl] == i
        area = int(comp.sum())
        if area < min_area:
            continue
        sk = int(skeletonize(comp).sum())
        if sk >= min_len and area / max(sk, 1) <= max_width:
            keep[i] = True
    mask = keep[lab]
    if grow:
        mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)).astype(bool)
    return mask, resp


def detect_threshold_baseline(img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Karşılaştırma için: morfoloji olmadan doğrudan eşikleme (Otsu ya da adaptif)."""
    g = residual_gray(img)
    g8 = np.clip((g - g.min()) / (np.percentile(g, 99.9) - g.min() + 1e-9) * 255, 0, 255).astype(np.uint8)
    if method == "otsu":
        _, m = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        m = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -10)
    return m > 0
