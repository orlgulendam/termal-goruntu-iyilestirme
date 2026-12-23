# Koşul analizi: sis, duman, gürültü ve karanlığı otomatik bulur
"""Otonom koşul analizi.

Her görüntüden basit, açıklanabilir öznitelikler çıkarılır ve bunlardan
0..1 arası "şiddet" puanları hesaplanır. Bir görüntüde birden fazla
koşul (ör. hem sis hem gürültü) aynı anda bulunabilir; iyileştirme
modülü bu puanlara göre hangi adımları ne kadar güçlü uygulayacağına karar verir.
"""
import cv2
import numpy as np


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def entropy(img):
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def stripe_profile(img):
    """Sütun (dikey çizgi) desenini çıkarır.

    Yatay yüksek geçiren artığın sütun bazında MEDYANI alınır: sabit desen
    gürültüsü her satırda aynı yerde olduğu için kalır, sahnedeki kenarlar
    ise yalnızca bazı satırlarda olduğu için medyanla elenir.
    """
    f = img.astype(np.float32)
    resid = f - cv2.GaussianBlur(f, (0, 0), sigmaX=3, sigmaY=0.1)
    return np.median(resid, axis=0)


def column_stripe_level(img):
    return float(np.std(stripe_profile(img)))


def noise_sigma(img):
    """Immerkaer (1996) çekirdeği + medyan (MAD) ile gürültü standart sapması tahmini.

    Çekirdek düz bölgeleri ve doğrusal eğimleri yok eder; geriye kalan
    büyük ölçüde gürültüdür. Medyan kullanmak kenarların etkisini azaltır.
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(img.astype(np.float32), -1, k)[1:-1, 1:-1]
    return float(np.median(np.abs(r)) / 0.6745 / 6.0)


def features(img):
    f = img.astype(np.float32)
    p1, p99 = np.percentile(f, [1, 99])
    local_mean = cv2.blur(f, (15, 15))
    local_sq = cv2.blur(f * f, (15, 15))
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0))
    dark = cv2.erode(f, np.ones((15, 15), np.uint8))
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    return {
        "mean": float(f.mean() / 255),
        "contrast": float(f.std() / 255),
        "dyn_range": float((p99 - p1) / 255),
        "entropy": entropy(img),
        "local_contrast": float(local_std.mean() / 255),
        "dark_ratio": float(dark.mean() / (f.mean() + 1e-6)),
        "dark_floor": float(np.percentile(dark, 5) / 255),
        "noise_sigma": noise_sigma(img),
        "stripe": column_stripe_level(img),
        "gradient": float(np.sqrt(gx ** 2 + gy ** 2).mean() / 255),
    }


def assess(img):
    """Öznitelikleri ve koşul şiddetlerini döndürür.

    Eşikler, FLIR benzeri temiz görüntüler ve bozulmuş kopyaları
    üzerinde gözlenen değerlere göre seçilmiştir (bkz. README).
    """
    ft = features(img)
    sev = {
        # Gauss gürültüsü: tahmini sigma 3'ün üstünde artmaya başlar
        "noise": _clip01((ft["noise_sigma"] - 3.0) / 12.0),
        # Sütun çizgileri
        "stripe": _clip01((ft["stripe"] - 0.6) / 2.0),
        # Sis/duman: karanlık kanal tabanı yükselir ve yerel kontrast düşer
        # Temiz termal görüntüde en soğuk bölgeler (gökyüzü, gölge) tabanı ~0'a çeker;
        # sis/duman ise tüm sahneyi ortam sıcaklığına doğru kaldırır.
        "haze": _clip01((ft["dark_floor"] - 0.08) / 0.2),
        # Genel düşük kontrast: dinamik aralık dar
        "lowcontrast": _clip01((0.75 - ft["dyn_range"]) / 0.5),
        # Karanlık / kötü AGC
        "dark": _clip01((0.30 - ft["mean"]) / 0.2),
    }
    active = [k for k, v in sev.items() if v >= 0.25]
    label = max(sev, key=sev.get) if active else "normal"
    return {"features": ft, "severity": sev, "active": active, "label": label}
