# Sentetik veri: veri indirmeden denemek için yapay termal sahneler üretir
"""Gerçek veri indirilmeden önce kodu denemek için sentetik 16-bit termal sahneler üretir.

Kullanım:
    python scripts/make_synthetic.py --out data/sentetik --n 12
    # FLIR ADAS v2 ile aynı klasör yapısında, COCO etiketli mini veri seti:
    python scripts/make_synthetic.py --out data/sahte_flir --coco --n 120
"""
import json
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def scene(rng, h=512, w=640):
    """(16-bit görüntü, [(sınıf, x, y, w, h), ...]) döndürür."""
    boxes = []
    base = 7400  # ~ FLIR Boson ham değer aralığı
    img = np.zeros((h, w), np.float32)
    horizon = int(h * rng.uniform(0.35, 0.5))
    # Gökyüzü soğuk, yukarı doğru daha soğuk
    img[:horizon] = base - 600 + np.linspace(-300, 0, horizon)[:, None]
    # Yol / zemin: yakına doğru ısınır
    img[horizon:] = base + np.linspace(0, 400, h - horizon)[:, None]
    # Binalar ve ağaçlar
    for _ in range(rng.integers(3, 7)):
        x0 = rng.integers(0, w - 60)
        bw = rng.integers(40, 160)
        bh = rng.integers(40, horizon)
        val = base + rng.uniform(-150, 250)
        img[horizon - bh:horizon + 10, x0:x0 + bw] = val
        for _ in range(rng.integers(2, 8)):  # pencereler
            wx, wy = x0 + rng.integers(2, max(3, bw - 12)), horizon - rng.integers(10, bh)
            img[wy:wy + 8, wx:wx + 6] += rng.uniform(80, 300)
    tex = cv2.GaussianBlur(rng.normal(0, 60, (h, w)).astype(np.float32), (0, 0), 2)
    img += tex
    # Araçlar: gövde ılık, motor ve tekerlekler sıcak
    for _ in range(rng.integers(1, 4)):
        cy = rng.integers(horizon + 20, h - 40)
        scale = 0.4 + 1.2 * (cy - horizon) / (h - horizon)
        cw, ch = int(110 * scale), int(50 * scale)
        cx = rng.integers(0, w - cw)
        img[cy - ch:cy, cx:cx + cw] = base + 350
        img[cy - ch // 2:cy, cx:cx + cw // 4] = base + 900
        r = max(3, int(9 * scale))
        for wx in (cx + cw // 6, cx + 5 * cw // 6):
            cv2.circle(img, (int(wx), int(cy)), r, base + 1100, -1)
        boxes.append(("car", int(cx), int(cy - ch), int(cw), int(ch + r)))
    # Yayalar: sıcak insan siluetleri
    for _ in range(rng.integers(1, 5)):
        cy = rng.integers(horizon + 10, h - 10)
        scale = 0.4 + 1.3 * (cy - horizon) / (h - horizon)
        px = rng.integers(10, w - 10)
        ph, pw = int(90 * scale), int(26 * scale)
        cv2.ellipse(img, (int(px), int(cy - ph // 2)), (max(2, pw // 2), max(4, ph // 2)), 0, 0, 360, base + 1300, -1)
        hr = max(2, int(9 * scale))
        cv2.circle(img, (int(px), int(cy - ph)), hr, base + 1500, -1)
        x0 = int(px - pw // 2)
        boxes.append(("person", x0, int(cy - ph - hr), int(max(pw, 2 * hr)), int(ph + hr)))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img += rng.normal(0, 8, (h, w))  # temiz sensör gürültüsü
    return np.clip(img, 0, 65535).astype(np.uint16), boxes


def write_coco(root, split, n, rng):
    """FLIR ADAS v2 düzeni: root/images_thermal_<split>/data/*.tiff + coco.json"""
    d = Path(root) / f"images_thermal_{split}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    cats = [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}]
    cid = {c["name"]: c["id"] for c in cats}
    images, anns = [], []
    for i in range(n):
        img, boxes = scene(rng)
        name = f"data/{split}_{i:04d}.tiff"
        cv2.imwrite(str(d / name), img)
        images.append({"id": i, "file_name": name, "width": img.shape[1], "height": img.shape[0]})
        for (c, x, y, w, h) in boxes:
            anns.append({"id": len(anns), "image_id": i, "category_id": cid[c],
                         "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    with open(d / "coco.json", "w") as fh:
        json.dump({"images": images, "annotations": anns, "categories": cats}, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sentetik")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--coco", action="store_true", help="FLIR düzeninde etiketli train/val üret")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.coco:
        write_coco(a.out, "train", a.n, rng)
        write_coco(a.out, "val", max(10, a.n // 4), rng)
        print(f"Sahte FLIR veri seti yazıldı: {a.out}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        cv2.imwrite(str(out / f"sahne_{i:03d}.tiff"), scene(rng)[0])
    print(f"{a.n} adet 16-bit sahne yazıldı: {out}")


if __name__ == "__main__":
    sys.exit(main())
