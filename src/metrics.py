"""Değerlendirme ölçütleri."""
import cv2
import numpy as np

CORE_T, FULL_T = 0.03, 0.004  # izin çekirdeği / soluk kenarları için parlaklık eşikleri


def psnr(x, y):
    return float(10 * np.log10(1.0 / np.mean((np.clip(x, 0, 1) - y) ** 2)))


def hot_scores(pred, gt):
    tp = (pred & gt).sum()
    return float(tp / max(gt.sum(), 1)), float(tp / max(pred.sum(), 1))


def trail_scores(pred, d):
    tl = d["trail"].mean(2)
    core, full = tl > CORE_T, tl > FULL_T
    fullg = cv2.dilate(full.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rec = (pred & core).sum() / max(core.sum(), 1)
    prec = (pred & fullg).sum() / max(pred.sum(), 1)
    flux = tl[pred].sum() / max(tl.sum(), 1e-9)
    objs = []
    for c, lum in d["trail_list"]:
        cc = lum > CORE_T
        if cc.sum():
            objs.append((c, bool((pred & cc).sum() / cc.sum() >= 0.5)))
    return float(rec), float(prec), float(flux), objs
