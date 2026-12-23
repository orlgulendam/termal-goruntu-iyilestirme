# Görüntü okuma: 16-bit termal görüntüyü okur, 8-bit'e çevirir
"""16-bit / 8-bit termal görüntü okuma ve 8-bit'e dönüştürme."""
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def read_thermal(path):
    """Görüntüyü bit derinliğini koruyarak tek kanallı olarak okur.

    FLIR ADAS 16-bit TIFF, 16-bit PNG ve 8-bit JPEG dosyalarını destekler.
    Dönen dizi uint8 veya uint16 olur.
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            import tifffile
            img = tifffile.imread(str(path))
        except Exception as exc:  # pragma: no cover
            raise IOError(f"Görüntü okunamadı: {path}") from exc
    if img.ndim == 3:
        # Termal görüntü 3 kanallı kaydedilmişse griye çevir
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img


def to_8bit(img, low_pct=1.0, high_pct=99.0):
    """16-bit ham veriyi yüzdelik kırpma (percentile stretch / AGC) ile 8-bit'e indirir.

    Düz min-max ölçekleme, birkaç sıcak piksel (motor, egzoz) yüzünden
    sahnenin geri kalanını çok karanlık bırakır. Uç değerleri kırpmak
    bunu önler.
    """
    if img.dtype == np.uint8:
        return img
    f = img.astype(np.float32)
    lo, hi = np.percentile(f, [low_pct, high_pct])
    if hi - lo < 1e-6:
        return np.zeros(img.shape, np.uint8)
    out = (f - lo) / (hi - lo)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def to_8bit_minmax(img):
    """Karşılaştırma için düz min-max dönüşümü."""
    if img.dtype == np.uint8:
        return img
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def list_images(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)
