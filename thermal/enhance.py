# Uyarlamalı iyileştirme: bulunan koşula göre görüntüyü netleştirir
"""Koşula göre kendini ayarlayan (uyarlamalı) termal görüntü iyileştirme.

Akış:  çizgi giderme -> gürültü azaltma -> sis/duman giderme
       -> parlaklık (gamma) -> CLAHE -> keskinleştirme

Her adım yalnızca analizde ilgili koşulun şiddeti yeterince yüksekse ve
o şiddetle orantılı güçte uygulanır. Temiz görüntüye dokunulmaz.
"""
import cv2
import numpy as np

from .analyze import assess, stripe_profile


# ---------------------------------------------------------------- yardımcılar
def guided_filter(I, p, r=20, eps=1e-3):
    """He vd. (2010) yönlendirmeli filtre; ek kütüphane gerektirmez."""
    k = (2 * r + 1, 2 * r + 1)
    mean_I = cv2.blur(I, k)
    mean_p = cv2.blur(p, k)
    cov_Ip = cv2.blur(I * p, k) - mean_I * mean_p
    var_I = cv2.blur(I * I, k) - mean_I ** 2
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.blur(a, k) * I + cv2.blur(b, k)


def destripe(img, strength=1.0):
    f = img.astype(np.float32)
    f -= strength * stripe_profile(img)[None, :]
    return np.clip(f, 0, 255).astype(np.uint8)


def denoise(img, sigma):
    h = float(np.clip(0.9 * sigma, 3, 30))
    return cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)


def global_stretch(img, low=0.5, high=99.5):
    f = img.astype(np.float32)
    lo, hi = np.percentile(f, [low, high])
    return (np.clip((f - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def local_dehaze(img, win=61):
    """Termal görüntü için yerel zarf tabanlı sis giderme.

    Renkli görüntülerdeki Karanlık Kanal (DCP) varsayımı termalde tutmaz:
    temiz termal sahnede de yol, bina gibi ılık ve düz bölgelerin yerel
    minimumu yüksektir. Bunun yerine yerel taban (L) ve tavan (U) zarfları
    çıkarılır; sis yerel aralığı (U-L) daralttığı için iletim
    t ~ (U-L) / en geniş yerel aralık olarak tahmin edilir ve
    J = (I - A) / t + A ile geri çatılır.
    """
    f = cv2.GaussianBlur(img.astype(np.float32) / 255.0, (0, 0), 1.0)
    k = np.ones((win, win), np.uint8)
    L = guided_filter(f, cv2.blur(cv2.erode(f, k), (win, win)), r=win // 2, eps=1e-2)
    U = guided_filter(f, cv2.blur(cv2.dilate(f, k), (win, win)), r=win // 2, eps=1e-2)
    rng = np.maximum(U - L, 0.02)
    t = np.clip(rng / np.percentile(rng, 98), 0.1, 1.0)
    A = np.percentile(f, 60)
    J = (f - A) / t + A
    lo, hi = np.percentile(J, [0.5, 99.5])
    return (np.clip((J - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)


def dehaze(img, dark_floor):
    """Sis/duman/düşük kontrast giderme.

    1) Global germe: düzgün dağılmış örtüyü ve sıkışmış dinamik aralığı düzeltir.
    2) Örtü yoğunsa (karanlık taban çok yükselmişse = derinliğe bağlı sis),
       yerel zarf tabanlı geri çatma, yoğunlukla orantılı ağırlıkla karıştırılır.
    """
    g = global_stretch(img)
    alpha = 0.6 * float(np.clip((dark_floor - 0.30) / 0.2, 0, 1))
    if alpha > 0.05:
        loc = local_dehaze(img)
        g = cv2.addWeighted(loc, alpha, g, 1 - alpha, 0)
    return g, alpha


def auto_gamma(img, target=0.45):
    m = img.mean() / 255.0
    if m <= 0.01 or m >= 0.99:
        return img, 1.0
    gamma = float(np.clip(np.log(target) / np.log(m), 0.3, 1.0))
    lut = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(img, lut), gamma


def clahe(img, clip=2.0, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(img)


def unsharp(img, amount=0.6, sigma=1.5):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# ---------------------------------------------------------------- ana akış
def adaptive_enhance(img, return_report=True):
    """uint8 termal görüntüyü analiz edip uygun adımlarla iyileştirir."""
    rep = assess(img)
    sev, ft = rep["severity"], rep["features"]
    steps = []
    out = img.copy()

    if sev["stripe"] >= 0.25:
        out = destripe(out, strength=1.0)
        steps.append("cizgi_giderme")

    if sev["noise"] >= 0.2:
        out = denoise(out, ft["noise_sigma"])
        steps.append(f"gurultu_azaltma(sigma={ft['noise_sigma']:.1f})")

    if sev["haze"] >= 0.25 or sev["lowcontrast"] >= 0.25:
        out, alpha = dehaze(out, ft["dark_floor"])
        steps.append("global_germe" + (f" > yerel_sis_giderme(a={alpha:.2f})" if alpha > 0.05 else ""))

    if sev["dark"] >= 0.25:
        out, g = auto_gamma(out)
        steps.append(f"gamma({g:.2f})")

    contrast_need = max(sev["lowcontrast"], sev["haze"], sev["dark"])
    if contrast_need >= 0.15:
        clip = 1.0 + 1.0 * contrast_need
        out = clahe(out, clip=clip)
        steps.append(f"CLAHE(clip={clip:.1f})")

    # Gürültülü görüntüde keskinleştirme gürültüyü de büyütür, bu yüzden azaltılır
    if steps and ft["gradient"] < 0.08 and sev["haze"] < 0.25:
        amount = 0.5 * (1 - sev["noise"])
        if amount > 0.1:
            out = unsharp(out, amount=amount)
            steps.append(f"keskinlestirme({amount:.2f})")

    rep["steps"] = steps or ["degisiklik_yok"]
    return (out, rep) if return_report else out


# ---------------------------------------------------------------- karşılaştırma yöntemleri
def baseline_histeq(img):
    return cv2.equalizeHist(img)


def baseline_clahe(img):
    return clahe(img, clip=2.0, tiles=8)


METHODS = {
    "bozuk": lambda x: x,
    "histeq": baseline_histeq,
    "clahe_sabit": baseline_clahe,
    "uyarlamali": lambda x: adaptive_enhance(x, return_report=False),
}
