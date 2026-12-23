# Bozulma üretici: temiz görüntüye yapay sis, duman, gürültü ve gece ekler
"""Temiz termal görüntülere yapay çevresel bozulma ekler.

Gerçek sisli/dumanlı termal veri az olduğu için, temiz görüntüyü bozup
orijinaliyle karşılaştırmak hem kalite ölçümü (PSNR/SSIM) hem de tespit
deneyi için kontrollü bir ortam sağlar.

Tüm fonksiyonlar uint8 girdi alır ve uint8 döner. `level` 0..1 arasıdır.
"""
import cv2
import numpy as np

KINDS = ("fog", "smoke", "noise", "lowcontrast", "night")


def _rng(seed):
    return np.random.default_rng(seed)


def _depth_map(h, w):
    """Araç kamerası için kaba derinlik: üst satırlar (ufuk) uzak, alt satırlar yakın."""
    rows = np.linspace(1.0, 0.15, h, dtype=np.float32)[:, None]
    return np.repeat(rows, w, axis=1)


def add_fog(img, level=0.5, seed=0):
    """Atmosferik saçılma modeli: I = J*t + A*(1-t), t = exp(-beta*d).

    Termal bantta sis hem kontrastı düşürür hem de görüntüyü
    ortam sıcaklığına (A) doğru düzleştirir; saçılma ayrıca hafif bulanıklık yapar.
    """
    rng = _rng(seed)
    J = img.astype(np.float32) / 255.0
    h, w = J.shape
    beta = 0.5 + 3.5 * level
    d = _depth_map(h, w)
    # Sisin homojen olmaması için düşük frekanslı dalgalanma
    wobble = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), max(h, w) / 8)
    wobble = (wobble - wobble.mean()) / (wobble.std() + 1e-6)
    d = np.clip(d * (1 + 0.15 * wobble), 0.05, 1.2)
    t = np.exp(-beta * d)
    A = float(np.clip(np.median(J) + 0.15, 0, 1))
    I = J * t + A * (1 - t)
    k = 1 + 2 * int(1 + 3 * level)
    I = cv2.GaussianBlur(I, (k, k), 0)
    return (np.clip(I, 0, 1) * 255).astype(np.uint8)


def _fractal_noise(h, w, rng, octaves=5):
    field = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        sigma = max(h, w) / (4 * 2 ** o)
        layer = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), sigma)
        layer = (layer - layer.min()) / (np.ptp(layer) + 1e-6)
        field += amp * layer
        total += amp
        amp *= 0.5
    return field / total


def add_smoke(img, level=0.5, seed=0):
    """Duman: yerel ve düzensiz yoğunluklu, sıcak (parlak) bir örtü."""
    rng = _rng(seed)
    J = img.astype(np.float32) / 255.0
    h, w = J.shape
    density = _fractal_noise(h, w, rng)
    density = np.clip((density - 0.25) * 2.5, 0, 1) * (0.45 + 0.5 * level)
    smoke_temp = float(np.clip(np.percentile(J, 70), 0, 1))
    I = J * (1 - density) + smoke_temp * density
    I = cv2.GaussianBlur(I, (5, 5), 0) * density + I * (1 - density)
    return (np.clip(I, 0, 1) * 255).astype(np.uint8)


def add_noise(img, level=0.5, seed=0):
    """Termal sensör gürültüsü: Gauss gürültüsü + sütun şeklinde sabit desen gürültüsü (FPN)."""
    rng = _rng(seed)
    I = img.astype(np.float32)
    h, w = I.shape
    sigma = 4 + 22 * level
    I += rng.normal(0, sigma, (h, w))
    stripes = rng.normal(0, 2 + 8 * level, (1, w))
    I += np.repeat(stripes, h, axis=0)
    return np.clip(I, 0, 255).astype(np.uint8)


def add_low_contrast(img, level=0.5, seed=0):
    """Düşük termal kontrast (ör. ıslak, soğuk havada her şeyin benzer sıcaklıkta olması)."""
    I = img.astype(np.float32)
    factor = 1.0 - 0.8 * level
    m = I.mean()
    I = (I - m) * factor + m
    return np.clip(I, 0, 255).astype(np.uint8)


def add_night(img, level=0.5, seed=0):
    """Kötü kalibre edilmiş / karanlık AGC çıktısı: görüntü çok karanlık ve sıkışık."""
    I = img.astype(np.float32) / 255.0
    gamma = 1.0 + 2.0 * level
    I = I ** gamma * (1.0 - 0.5 * level)
    out = add_noise((I * 255).astype(np.uint8), 0.25 * level, seed)
    return out


_FUNCS = {
    "fog": add_fog,
    "smoke": add_smoke,
    "noise": add_noise,
    "lowcontrast": add_low_contrast,
    "night": add_night,
}


def degrade(img, kind, level=0.5, seed=0):
    if kind not in _FUNCS:
        raise ValueError(f"Bilinmeyen bozulma: {kind}. Seçenekler: {KINDS}")
    return _FUNCS[kind](img, level, seed)


def parse_spec(spec):
    """'fog:0.6,noise:0.4' biçimindeki metni [(fog,0.6),(noise,0.4)] listesine çevirir."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            k, v = part.split(":")
            out.append((k.strip(), float(v)))
        else:
            out.append((part, 0.5))
    return out
