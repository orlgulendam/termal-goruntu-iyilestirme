# İyileştirme deneyi: boz, iyileştir, ölç ve önce/sonra görselleri üret
"""Toplu deney: temiz görüntüleri boz, yöntemlerle iyileştir, ölç, görselleştir.

Kullanım:
    python scripts/run_enhance.py --input data/gercek_ornek --out sonuclar
    python scripts/run_enhance.py --input FLIR/images_thermal_val/data --out sonuclar_flir --limit 200

Çıktılar (out klasöründe):
    olcumler.csv          her görüntü × bozulma × yöntem için ölçütler
    ozet.csv / ozet.md    bozulma × yöntem ortalamaları
    kosul_tespiti.csv     otonom analiz hangi koşulu buldu, hangi adımları uyguladı
    karsilastirma/*.png   önce/sonra görsel ızgaraları
    grafikler/*.png       ortalama PSNR / SSIM / gradyan çubuk grafikleri
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal import read_thermal, to_8bit, list_images, degrade, assess, METHODS, all_metrics  # noqa: E402
from thermal.enhance import adaptive_enhance  # noqa: E402
from thermal.degrade import parse_spec  # noqa: E402

DEFAULT_SPEC = "temiz:0,fog:0.5,smoke:0.6,noise:0.4,lowcontrast:0.6,night:0.6"

# Enjekte edilen bozulmanın, analizde hangi koşul olarak görünmesi beklenir
EXPECTED = {
    "temiz": {"normal"},
    "fog": {"haze"},
    "smoke": {"haze"},
    "noise": {"noise", "stripe"},
    "lowcontrast": {"lowcontrast", "haze"},
    "night": {"dark"},
}


def label(img, text):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def bar_charts(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for metric in ["PSNR", "SSIM", "ort_gradyan", "entropi"]:
        if metric not in summary.columns:
            continue
        piv = summary.pivot(index="bozulma", columns="yontem", values=metric)
        piv = piv[[m for m in METHODS if m in piv.columns]]
        ax = piv.plot(kind="bar", figsize=(9, 4.5), width=0.8, rot=0)
        ax.set_title(f"Ortalama {metric}")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="yöntem", fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{metric}.png", dpi=130)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Temiz termal görüntü klasörü (16-bit veya 8-bit)")
    ap.add_argument("--out", default="sonuclar")
    ap.add_argument("--spec", default=DEFAULT_SPEC, help="ör. 'temiz:0,fog:0.5,noise:0.4'")
    ap.add_argument("--limit", type=int, default=0, help="En fazla bu kadar görüntü kullan (0 = hepsi)")
    ap.add_argument("--grids", type=int, default=3, help="Kaç görüntü için görsel ızgara kaydedilsin")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "karsilastirma").mkdir(parents=True, exist_ok=True)
    paths = list_images(a.input)
    if a.limit:
        paths = paths[: a.limit]
    if not paths:
        sys.exit(f"Görüntü bulunamadı: {a.input}")
    spec = parse_spec(a.spec)

    rows, cond_rows = [], []
    for i, p in enumerate(paths):
        clean = to_8bit(read_thermal(p))
        grid_rows = []
        for kind, level in spec:
            bad = clean if kind == "temiz" else degrade(clean, kind, level, seed=a.seed + i)
            outs = {}
            for name, fn in METHODS.items():
                if name == "uyarlamali":
                    res, rep = adaptive_enhance(bad)
                    cond_rows.append({
                        "goruntu": p.name, "bozulma": kind, "seviye": level,
                        "bulunan": rep["label"], "aktif": "+".join(rep["active"]) or "normal",
                        "dogru": bool(set(rep["active"] or ["normal"]) & EXPECTED.get(kind, set())),
                        "adimlar": " > ".join(rep["steps"]),
                        **{f"siddet_{k}": round(v, 3) for k, v in rep["severity"].items()},
                    })
                else:
                    res = fn(bad)
                outs[name] = res
                m = all_metrics(res, ref=clean)
                rows.append({"goruntu": p.name, "bozulma": kind, "seviye": level, "yontem": name, **m})
            if i < a.grids:
                tiles = [label(clean, "orijinal")] + [label(v, k) for k, v in outs.items()]
                grid_rows.append(np.hstack(tiles))
        if grid_rows:
            grid = np.vstack(grid_rows)
            scale = min(1.0, 2400 / grid.shape[1])
            cv2.imwrite(str(out / "karsilastirma" / f"{p.stem}.png"),
                        cv2.resize(grid, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        print(f"[{i + 1}/{len(paths)}] {p.name}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "olcumler.csv", index=False)
    cond = pd.DataFrame(cond_rows)
    cond.to_csv(out / "kosul_tespiti.csv", index=False)

    metric_cols = [c for c in ["PSNR", "SSIM", "entropi", "kontrast", "ort_gradyan", "EME"] if c in df]
    summary = df.groupby(["bozulma", "yontem"], sort=False)[metric_cols].mean().reset_index()
    summary.to_csv(out / "ozet.csv", index=False)
    acc = cond.groupby("bozulma", sort=False)["dogru"].mean().rename("kosul_tespit_dogrulugu")

    with open(out / "ozet.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Sonuç özeti ({len(paths)} görüntü)\n\n")
        fh.write("## Bozulma × yöntem ortalamaları\n\n")
        fh.write(summary.round(3).to_markdown(index=False))
        fh.write("\n\n## Otonom koşul tespiti doğruluğu\n\n")
        fh.write(acc.round(3).to_frame().to_markdown())
        fh.write("\n\n## Uyarlamalı yöntemin en sık seçtiği adımlar\n\n")
        top = cond.groupby(["bozulma", "adimlar"]).size().rename("adet").reset_index()
        top = top.sort_values(["bozulma", "adet"], ascending=[True, False]).groupby("bozulma").head(2)
        fh.write(top.to_markdown(index=False))
        fh.write("\n")
    bar_charts(summary, out / "grafikler")
    print((out / "ozet.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
