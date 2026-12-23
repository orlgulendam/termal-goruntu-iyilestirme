# Veri hazırlama: FLIR ADAS etiketlerini YOLO formatına çevirir
"""FLIR ADAS (COCO formatı) termal veri setini YOLO formatına çevirir.

Beklenen düzen (FLIR ADAS v2):
    FLIR_ADAS_v2/
        images_thermal_train/coco.json   + data/*.jpg (veya .tiff)
        images_thermal_val/coco.json     + data/*.jpg

16-bit görüntüler yüzdelik germe ile 8-bit'e çevrilir; 8-bit olanlar aynen kopyalanır.

Kullanım:
    python scripts/prepare_flir_yolo.py --flir FLIR_ADAS_v2 --out datasets/flir_yolo \\
        --classes person,bike,car --max-train 3000 --max-val 500
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal import read_thermal, to_8bit  # noqa: E402


def convert_split(flir_root, split, out_root, out_split, classes, limit, seed):
    src = Path(flir_root) / f"images_thermal_{split}"
    coco = json.loads((src / "coco.json").read_text())
    name_by_id = {c["id"]: c["name"] for c in coco["categories"]}
    cls_index = {n: i for i, n in enumerate(classes)}

    anns_by_img = {}
    for a in coco["annotations"]:
        n = name_by_id.get(a["category_id"])
        if n in cls_index:
            anns_by_img.setdefault(a["image_id"], []).append((cls_index[n], a["bbox"]))

    images = [im for im in coco["images"] if im["id"] in anns_by_img]
    random.Random(seed).shuffle(images)
    if limit:
        images = images[:limit]

    img_dir = Path(out_root) / "images" / out_split
    lbl_dir = Path(out_root) / "labels" / out_split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_box = 0
    for im in images:
        img8 = to_8bit(read_thermal(src / im["file_name"]))
        h, w = img8.shape
        stem = Path(im["file_name"]).stem
        cv2.imwrite(str(img_dir / f"{stem}.png"), img8)
        lines = []
        for c, (x, y, bw, bh) in anns_by_img[im["id"]]:
            if bw < 2 or bh < 2:
                continue
            xc, yc = (x + bw / 2) / w, (y + bh / 2) / h
            lines.append(f"{c} {min(max(xc, 0), 1):.6f} {min(max(yc, 0), 1):.6f} {min(bw / w, 1):.6f} {min(bh / h, 1):.6f}")
        n_box += len(lines)
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
    print(f"{split}: {len(images)} görüntü, {n_box} kutu -> {img_dir}")


def write_yaml(path, root, train, val, classes):
    lines = [f"path: {Path(root).resolve()}", f"train: {train}", f"val: {val}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(classes)]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flir", required=True, help="FLIR_ADAS_v2 kök klasörü")
    ap.add_argument("--out", default="datasets/flir_yolo")
    ap.add_argument("--classes", default="person,bike,car")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    convert_split(a.flir, "train", a.out, "train", classes, a.max_train, a.seed)
    convert_split(a.flir, "val", a.out, "val", classes, a.max_val, a.seed)
    write_yaml(Path(a.out) / "data.yaml", a.out, "images/train", "images/val", classes)
    print(f"YOLO veri tanımı: {Path(a.out) / 'data.yaml'}")


if __name__ == "__main__":
    main()
