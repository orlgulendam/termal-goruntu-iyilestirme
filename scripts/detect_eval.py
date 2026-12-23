# Hedef tespiti: YOLO eğitimi ve her koşulda mAP ölçümü
"""YOLO ile hedef tespiti: (isteğe bağlı) eğitim + her varyantta değerlendirme.

Kullanım:
    # 1) Temiz FLIR termal görüntülerde YOLO eğit (Colab GPU önerilir)
    python scripts/detect_eval.py --data datasets/flir_yolo/data.yaml --train --epochs 30
    # 2) Eğitilmiş modelle tüm varyantları değerlendir
    python scripts/detect_eval.py --weights runs/termal/egitim/weights/best.pt \\
        --variants datasets/flir_yolo/varyantlar --out sonuclar_tespit

Çıktılar: tespit_sonuclari.csv / .md, mAP50 grafiği, örnek tespit görselleri.
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="Eğitim için data.yaml")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--model", default="yolov8n.pt", help="Başlangıç ağırlıkları")
    ap.add_argument("--weights", help="Hazır eğitilmiş ağırlık (eğitim yapılmayacaksa)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="ör. 0 (GPU) veya cpu")
    ap.add_argument("--variants", help="make_variants.py çıktı klasörü")
    ap.add_argument("--out", default="sonuclar_tespit")
    a = ap.parse_args()

    from ultralytics import YOLO

    weights = a.weights
    if a.train:
        model = YOLO(a.model)
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    project="runs/termal", name="egitim", exist_ok=True, plots=True)
        weights = str(Path(model.trainer.save_dir) / "weights" / "best.pt")
        print(f"En iyi ağırlık: {weights}")
    if not a.variants:
        return
    if not weights:
        raise SystemExit("--weights verin ya da --train kullanın")

    model = YOLO(weights)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for vdir in sorted(Path(a.variants).iterdir()):
        y = vdir / "data.yaml"
        if not y.exists():
            continue
        r = model.val(data=str(y), split="val", imgsz=a.imgsz, batch=a.batch, device=a.device,
                      project="runs/termal", name=f"val_{vdir.name}", exist_ok=True, plots=False, verbose=False)
        kind, _, method = vdir.name.partition("_")
        rows.append({"varyant": vdir.name, "bozulma": kind, "yontem": method or "orijinal",
                     "mAP50": r.box.map50, "mAP50-95": r.box.map, "precision": r.box.mp, "recall": r.box.mr})
        print(f"{vdir.name:28s} mAP50={r.box.map50:.3f}")
        # Örnek tespit görselleri (ilk 3 görüntü)
        imgs = sorted((vdir / "images").glob("*.png"))[:3]
        if imgs:
            for res, p in zip(model.predict([str(i) for i in imgs], imgsz=a.imgsz, verbose=False, device=a.device), imgs):
                (out / "ornek_tespitler").mkdir(exist_ok=True)
                res.save(filename=str(out / "ornek_tespitler" / f"{vdir.name}__{p.stem}.jpg"))

    df = pd.DataFrame(rows)
    df.to_csv(out / "tespit_sonuclari.csv", index=False)
    (out / "tespit_sonuclari.md").write_text(df.round(3).to_markdown(index=False) + "\n", encoding="utf-8")
    print(df.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = df[df.bozulma != "temiz"]
    if not sub.empty:
        piv = sub.pivot(index="bozulma", columns="yontem", values="mAP50")
        ax = piv.plot(kind="bar", figsize=(9, 4.5), rot=0, width=0.8)
        clean = df[df.bozulma == "temiz"]["mAP50"]
        if len(clean):
            ax.axhline(float(clean.iloc[0]), ls="--", c="k", lw=1, label="temiz görüntü")
        ax.set_ylabel("mAP@0.5")
        ax.set_title("Koşullara göre tespit başarımı")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "mAP50.png", dpi=130)


if __name__ == "__main__":
    main()
