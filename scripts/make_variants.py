# Test setleri: her koşul için bozuk ve iyileştirilmiş kopyalar üretir
"""Doğrulama (val) setinin bozulmuş ve iyileştirilmiş kopyalarını üretir.

Her kopya kendi klasöründe, aynı etiketlerle tutulur, böylece aynı YOLO
modeli her koşulda ayrı ayrı test edilebilir:

    datasets/flir_yolo/varyantlar/
        temiz/                 images/ labels/ data.yaml
        fog_bozuk/             ...
        fog_clahe_sabit/       ...
        fog_uyarlamali/        ...

Kullanım:
    python scripts/make_variants.py --yolo datasets/flir_yolo --spec fog:0.5,smoke:0.6,noise:0.4,night:0.6
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal import degrade, METHODS  # noqa: E402
from thermal.degrade import parse_spec  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="datasets/flir_yolo")
    ap.add_argument("--spec", default="fog:0.5,smoke:0.6,noise:0.4,lowcontrast:0.6,night:0.6")
    ap.add_argument("--methods", default="bozuk,histeq,clahe_sabit,uyarlamali")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.yolo)
    val_imgs = sorted((root / "images" / "val").glob("*.png"))
    val_lbls = root / "labels" / "val"
    names_block = (root / "data.yaml").read_text().split("names:")[1]
    methods = [m.strip() for m in a.methods.split(",")]

    jobs = [("temiz", None, 0.0, "bozuk")]
    for kind, level in parse_spec(a.spec):
        jobs += [(f"{kind}_{m}", kind, level, m) for m in methods]

    for name, kind, level, method in jobs:
        vdir = root / "varyantlar" / name
        (vdir / "images").mkdir(parents=True, exist_ok=True)
        if (vdir / "labels").exists():
            shutil.rmtree(vdir / "labels")
        shutil.copytree(val_lbls, vdir / "labels")
        for i, p in enumerate(val_imgs):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if kind:
                img = degrade(img, kind, level, seed=a.seed + i)
            img = METHODS[method](img)
            cv2.imwrite(str(vdir / "images" / p.name), img)
        (vdir / "data.yaml").write_text(
            f"path: {vdir.resolve()}\ntrain: images\nval: images\nnames:{names_block}")
        print(f"{name}: {len(val_imgs)} görüntü")


if __name__ == "__main__":
    main()
