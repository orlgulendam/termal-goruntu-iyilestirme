# Deneme arayüzü: görüntü yükle, iyileştir ve tespit sonucunu canlı gör
"""Termal görüntü iyileştirme - deneme arayüzü (Gradio).

Colab'da çalıştırma:
    %cd /content/termal_proje
    !pip install -q gradio
    !python app.py

Ekrana çıkan "public URL" (https://....gradio.live) bağlantısına tıklayın.
"""
import argparse
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from thermal import read_thermal, to_8bit, degrade, adaptive_enhance

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "data" / "gercek_ornek"
DEFAULT_WEIGHTS = [
    ROOT / "agirliklar/best.pt",
    ROOT / "runs/detect/runs/termal/egitim/weights/best.pt",
    ROOT / "runs/termal/egitim/weights/best.pt",
]

BOZULMALAR = {
    "Yok (görüntüyü olduğu gibi kullan)": None,
    "Sis": "fog",
    "Duman": "smoke",
    "Gürültü": "noise",
    "Gece / karanlık": "night",
    "Düşük kontrast": "lowcontrast",
}
KOSUL_TR = {
    "normal": "Normal (temiz)",
    "noise": "Gürültü",
    "stripe": "Dikey çizgi gürültüsü",
    "haze": "Sis / duman",
    "lowcontrast": "Düşük kontrast",
    "dark": "Karanlık / gece",
}

_model = None


def load_model(weights):
    global _model
    if _model is None and weights:
        from ultralytics import YOLO
        _model = YOLO(str(weights))
    return _model


def detect(model, img8):
    """8-bit gri görüntüde YOLO çalıştırır, kutulu RGB görüntü ve nesne sayısı döner."""
    bgr = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    res = model.predict(bgr, imgsz=640, conf=0.25, verbose=False)[0]
    drawn = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
    names = res.names
    counts = {}
    for c in res.boxes.cls.tolist():
        n = names[int(c)]
        counts[n] = counts.get(n, 0) + 1
    return drawn, counts


def fmt_counts(counts):
    if not counts:
        return "hiç nesne bulunamadı"
    total = sum(counts.values())
    detail = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    return f"**{total}** nesne ({detail})"


def calistir(dosya, ornek, bozulma, siddet, tespit_ac):
    # 1) Görüntüyü oku
    if dosya is not None:
        yol = dosya if isinstance(dosya, str) else dosya.name
    elif ornek:
        yol = str(SAMPLE_DIR / ornek)
    else:
        raise gr.Error("Lütfen bir görüntü yükleyin veya örneklerden birini seçin.")
    ham = read_thermal(yol)
    bit = "16-bit" if ham.dtype == np.uint16 else "8-bit"
    img = to_8bit(ham)

    # 2) İsteğe bağlı yapay bozulma
    kind = BOZULMALAR.get(bozulma)
    bozuk = degrade(img, kind, float(siddet)) if kind else img

    # 3) Otonom iyileştirme
    iyi, rep = adaptive_enhance(bozuk)

    sev = rep["severity"]
    satirlar = [
        f"**Görüntü:** {Path(yol).name} ({bit}, {img.shape[1]}x{img.shape[0]})",
        f"**Bulunan koşul:** {KOSUL_TR.get(rep['label'], rep['label'])}",
        "**Uygulanan adımlar:** " + " → ".join(rep["steps"]),
        "",
        "| Koşul | Şiddet (0-1) |",
        "|---|---|",
    ]
    for k, v in sorted(sev.items(), key=lambda kv: -kv[1]):
        satirlar.append(f"| {KOSUL_TR.get(k, k)} | {v:.2f}{' ✅' if v >= 0.25 else ''} |")

    # 4) İsteğe bağlı nesne tespiti
    t_bozuk = t_iyi = None
    if tespit_ac:
        model = load_model(ARGS_WEIGHTS)
        if model is None:
            satirlar += ["", "⚠️ YOLO ağırlığı (best.pt) bulunamadı, tespit atlandı."]
        else:
            t_bozuk, c1 = detect(model, bozuk)
            t_iyi, c2 = detect(model, iyi)
            satirlar += ["", "### Nesne tespiti (YOLO)",
                         f"- İyileştirmeden önce: {fmt_counts(c1)}",
                         f"- İyileştirmeden sonra: {fmt_counts(c2)}"]

    return img, bozuk, iyi, t_bozuk, t_iyi, "\n".join(satirlar)


def build_ui(weights):
    ornekler = sorted(p.name for p in SAMPLE_DIR.glob("*.tif*")) if SAMPLE_DIR.exists() else []
    with gr.Blocks(title="Termal Görüntü İyileştirme") as demo:
        gr.Markdown(
            "# 🔥 Termal Görüntü İyileştirme - Deneme\n"
            "1) Bir görüntü yükleyin **veya** örneklerden birini seçin. "
            "2) İsterseniz yapay sis/duman/gece ekleyin. 3) **Çalıştır**'a basın."
        )
        with gr.Row():
            with gr.Column(scale=1):
                dosya = gr.File(label="Görüntü yükle (tiff / png / jpg, 8 veya 16-bit)",
                                file_types=[".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"])
                ornek = gr.Dropdown(ornekler, value=ornekler[0] if ornekler else None,
                                    label="...veya hazır örnek seç (yükleme yoksa bu kullanılır)")
                bozulma = gr.Radio(list(BOZULMALAR), value="Sis", label="Yapay bozulma ekle")
                siddet = gr.Slider(0.1, 1.0, value=0.6, step=0.05, label="Bozulma şiddeti")
                tespit = gr.Checkbox(value=weights is not None,
                                     label="Nesne tespiti yap (YOLO)" + ("" if weights else " - ağırlık bulunamadı"),
                                     interactive=weights is not None)
                btn = gr.Button("▶ Çalıştır", variant="primary")
            with gr.Column(scale=2):
                rapor = gr.Markdown()
        with gr.Row():
            o1 = gr.Image(label="1. Orijinal", type="numpy")
            o2 = gr.Image(label="2. Bozulmuş (iyileştirme öncesi)", type="numpy")
            o3 = gr.Image(label="3. Uyarlamalı iyileştirme sonrası", type="numpy")
        with gr.Row():
            d1 = gr.Image(label="Tespit: iyileştirme öncesi", type="numpy")
            d2 = gr.Image(label="Tespit: iyileştirme sonrası", type="numpy")
        btn.click(calistir, [dosya, ornek, bozulma, siddet, tespit], [o1, o2, o3, d1, d2, rapor])
    return demo


ARGS_WEIGHTS = None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="YOLO best.pt yolu (verilmezse otomatik aranır)")
    ap.add_argument("--no-share", action="store_true", help="Herkese açık link oluşturma")
    a = ap.parse_args()
    if a.weights and Path(a.weights).exists():
        ARGS_WEIGHTS = Path(a.weights)
    else:
        ARGS_WEIGHTS = next((p for p in DEFAULT_WEIGHTS if p.exists()), None)
    print("YOLO ağırlığı:", ARGS_WEIGHTS or "bulunamadı (tespit kapalı)")
    build_ui(ARGS_WEIGHTS).launch(share=not a.no_share, debug=False)
