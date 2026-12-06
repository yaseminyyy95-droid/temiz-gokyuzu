"""H4 – Seçmeli temizleme (tek kare modu).

Kullanıcının seçtiği iz türlerinin maskesi birleştirilip biraz genişletilir (izin soluk kenarları
da kalsın diye), ardından maskelenen alan çevresindeki piksellerden doldurulur (inpainting).

Yöntemler:
  telea   : OpenCV Telea (hızlı yürüme yöntemi)
  ns      : OpenCV Navier-Stokes
  ns_doku : Navier-Stokes + çevredeki gürültü düzeyinde doku (görsel olarak en doğal)
  medyan  : maskenin çevresindeki halkanın kanal medyanı + yerel gürültü kadar rastgele doku
            (düz, "yağlı" görünen dolguyu önlemek için)
"""
from __future__ import annotations

import cv2
import numpy as np

from preprocess import robust_sigma


def build_mask(parts, remove_classes, grow: int = 2, shape=None):
    m = np.zeros(shape, bool) if shape is not None else np.zeros(parts[0][0].shape, bool)
    for sub, cls, _ in parts:
        if cls in remove_classes:
            m |= sub
    if grow and m.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        m = cv2.dilate(m.astype(np.uint8), k).astype(bool)
    return m


def inpaint(img: np.ndarray, mask: np.ndarray, method: str = "telea", radius: int = 5, seed: int = 0):
    if not mask.any():
        return img.copy()
    m8 = mask.astype(np.uint8)
    if method in ("telea", "ns"):
        flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        # OpenCV inpaint'i 16 bit tamsayı kanallarda çalıştır (ondalıklı girişte Telea hatalı sonuç veriyor)
        x16 = (np.clip(img, 0, 1) * 65535).astype(np.uint16)
        out = np.dstack([cv2.inpaint(x16[..., c], m8, radius, flag) for c in range(img.shape[2])])
        res = out.astype(np.float32) / 65535
        res[~mask] = img[~mask]          # maskenin dışı birebir korunur
        return res
    if method == "medyan":
        rng = np.random.default_rng(seed)
        out = img.copy()
        ring = cv2.dilate(m8, np.ones((15, 15), np.uint8)).astype(bool) & ~mask
        # her maske bileşeni için ayrı halka: arka plan konuma göre değişebilir
        n, lab = cv2.connectedComponents(m8)
        ringlab = cv2.dilate(lab.astype(np.float32), np.ones((15, 15), np.uint8)).astype(int)
        for i in range(1, n):
            r = ring & (ringlab == i)
            sel = lab == i
            for c in range(img.shape[2]):
                v = img[..., c][r]
                med, s = np.median(v), robust_sigma(v)
                out[..., c][sel] = med + rng.normal(0, s, sel.sum())
        return out
    if method == "ns_doku":
        # Navier-Stokes dolgusu + çevredeki gürültü düzeyinde rastgele doku: doldurulan alan
        # çevresi kadar "kumlu" görünür, pürüzsüz bir hayalet bant kalmaz.
        base = inpaint(img, mask, "ns", radius)
        rng = np.random.default_rng(seed)
        ring = cv2.dilate(m8, np.ones((15, 15), np.uint8)).astype(bool) & ~mask
        for c in range(img.shape[2]):
            v = img[..., c][ring]
            hp = v - np.median(v)
            base[..., c][mask] += rng.normal(0, robust_sigma(hp), mask.sum()).astype(np.float32)
        return base
    raise ValueError(method)


def clean(img, parts, remove_classes=(1, 2, 3), method="telea", grow=2):
    mask = build_mask(parts, set(remove_classes), grow, img.shape[:2])
    return inpaint(img, mask, method), mask
