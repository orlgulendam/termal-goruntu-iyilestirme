# Kalite ölçütleri: PSNR, SSIM, entropi, kontrast ve keskinlik hesaplar
"""Görüntü kalitesi ölçütleri.

Referanslı (orijinal temiz görüntü biliniyorsa): PSNR, SSIM
Referanssız: entropi, RMS kontrast, ortalama gradyan (AG), EME
"""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .analyze import entropy


def psnr(ref, img):
    if np.array_equal(ref, img):
        return float("nan")  # özdeş görüntüde PSNR sonsuzdur; ortalamayı bozmasın
    return float(peak_signal_noise_ratio(ref, img, data_range=255))


def ssim(ref, img):
    return float(structural_similarity(ref, img, data_range=255))


def rms_contrast(img):
    return float(img.astype(np.float32).std() / 255)


def average_gradient(img):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=1)
    return float(np.sqrt((gx ** 2 + gy ** 2) / 2).mean())


def eme(img, block=8):
    """Enhancement Measure Estimation (Agaian vd.): bloklardaki max/min oranının log ortalaması."""
    f = img.astype(np.float32) + 1.0
    h, w = f.shape
    h, w = h - h % block, w - w % block
    b = f[:h, :w].reshape(h // block, block, w // block, block)
    mx, mn = b.max(axis=(1, 3)), b.min(axis=(1, 3))
    return float((20 * np.log10(mx / mn)).mean())


def all_metrics(img, ref=None):
    m = {
        "entropi": entropy(img),
        "kontrast": rms_contrast(img),
        "ort_gradyan": average_gradient(img),
        "EME": eme(img),
    }
    if ref is not None:
        m["PSNR"] = psnr(ref, img)
        m["SSIM"] = ssim(ref, img)
    return m
