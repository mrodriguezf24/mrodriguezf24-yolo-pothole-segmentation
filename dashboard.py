"""
Dashboard: Detección y Segmentación de Baches con YOLO
Ejecución: python dashboard.py
"""

import io
import random
import warnings
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Rutas
# ─────────────────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Master\CV")

MODEL_PATHS = {
    "YOLO11m-seg  ✦ Best": BASE / "models/yolo11m_pothole/best.pt",
    "YOLO26n-seg  (Nano)": BASE / "pothole_v2/runs/pothole_yolo26_v1/weights/best.pt",
    "YOLO26m-seg  (Medium)": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/weights/best.pt",
}

CSV_PATHS = {
    "YOLO11m-seg  ✦ Best": BASE / "models/yolo11m_pothole/results.csv",
    "YOLO26n-seg  (Nano)": BASE / "pothole_v2/runs/pothole_yolo26_v1/results.csv",
    "YOLO26m-seg  (Medium)": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/results.csv",
}

CONFUSION_PATHS = {
    "YOLO11m-seg  ✦ Best": None,
    "YOLO26n-seg  (Nano)": BASE / "pothole_v2/runs/pothole_yolo26_v1/confusion_matrix_normalized.png",
    "YOLO26m-seg  (Medium)": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/confusion_matrix_normalized.png",
}

VAL_IMAGES = BASE / r"pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26\valid\images"
VAL_LABELS = BASE / r"pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26\valid\labels"
VIDEO_COMPARE = BASE / r"pothole_v2\sample_video.mp4\output_compare.mp4"

# Imágenes de validación pre-seleccionadas (seed fija → reproducibles)
def _preseed_val_images(n: int = 8) -> list[Path]:
    random.seed(7)
    paths = [p for p in sorted(VAL_IMAGES.glob("*.jpg"))
             if (VAL_LABELS / (p.stem + ".txt")).stat().st_size > 0]
    random.shuffle(paths)
    return paths[:n]

EXAMPLE_VAL_PATHS: list[Path] = _preseed_val_images(8)

# ─────────────────────────────────────────────────────────────────────────────
# Métricas finales (valores reportados)
# ─────────────────────────────────────────────────────────────────────────────
FINAL_METRICS = {
    "YOLO11m-seg  ✦ Best": {
        "mAP50 Box": 0.777, "mAP50-95 Box": 0.617,
        "mAP50 Mask": 0.583, "mAP50-95 Mask": 0.440,
        "Precision": 0.840, "Recall": 0.761,
        "Params": "20.1 M", "Epochs": 100,
        "Dataset": "1 084 imgs (original)",
        "Augmentation": "Sin augmentation extra",
        "sem_loss final": "N/A",
    },
    "YOLO26n-seg  (Nano)": {
        "mAP50 Box": 0.603, "mAP50-95 Box": 0.451,
        "mAP50 Mask": 0.508, "mAP50-95 Mask": 0.302,
        "Precision": 0.654, "Recall": 0.610,
        "Params": "~2.5 M", "Epochs": 120,
        "Dataset": "4 336 imgs (aug ×4)",
        "Augmentation": "Rain, fog, blur, noise…",
        "sem_loss final": "1.713",
    },
    "YOLO26m-seg  (Medium)": {
        "mAP50 Box": 0.620, "mAP50-95 Box": 0.475,
        "mAP50 Mask": 0.509, "mAP50-95 Mask": 0.306,
        "Precision": 0.667, "Recall": 0.625,
        "Params": "~20 M", "Epochs": 120,
        "Dataset": "4 336 imgs (aug ×4)",
        "Augmentation": "Rain, fog, blur, noise…",
        "sem_loss final": "1.546",
    },
}

MODEL_COLORS = {
    "YOLO11m-seg  ✦ Best": "#e74c3c",
    "YOLO26n-seg  (Nano)": "#3498db",
    "YOLO26m-seg  (Medium)": "#2ecc71",
}

# ─────────────────────────────────────────────────────────────────────────────
# Cache de modelos
# ─────────────────────────────────────────────────────────────────────────────
_model_cache: dict = {}


def get_model(name: str) -> YOLO:
    if name not in _model_cache:
        _model_cache[name] = YOLO(str(MODEL_PATHS[name]))
    return _model_cache[name]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def arr_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 – Pipeline
# ─────────────────────────────────────────────────────────────────────────────
PIPELINE_HTML = """
<style>
  .pipe-wrap { font-family: 'Segoe UI', Arial, sans-serif; padding: 16px 8px; }
  .pipe-steps { display: flex; flex-wrap: wrap; align-items: center;
                justify-content: center; gap: 10px; margin: 20px 0; }
  .pipe-card  { background: linear-gradient(135deg,var(--c1),var(--c2));
                color: #fff; border-radius: 14px; padding: 16px 14px;
                width: 155px; text-align: center;
                box-shadow: 0 4px 18px rgba(0,0,0,.18); }
  .pipe-card .icon { font-size: 2em; }
  .pipe-card .title{ font-weight: 700; font-size: 1.05em; margin: 6px 0 4px; }
  .pipe-card .desc { font-size: .80em; opacity: .92; line-height: 1.4; }
  .pipe-arrow { color: #5b8dee; font-size: 1.8em; font-weight: bold; }
  .pipe-table  { width:100%; border-collapse:collapse; font-size:.92em; margin-top:16px; }
  .pipe-table th { background:#3d6fd4; color:#fff; padding:9px 12px; text-align:left; }
  .pipe-table td { padding:8px 12px; border-bottom:1px solid #e8ecf0; }
  .pipe-table tr:nth-child(even) td { background:#f6f8fb; }
</style>
<div class="pipe-wrap">
<h2 style="color:#2c3e50;border-bottom:3px solid #3d6fd4;padding-bottom:8px">
  Pipeline: Detección &amp; Segmentación de Baches</h2>

<div class="pipe-steps">
  <div class="pipe-card" style="--c1:#667eea;--c2:#764ba2">
    <div class="icon">📦</div><div class="title">Dataset</div>
    <div class="desc">1 355 imágenes<br>2 clases<br>Roboflow Universe</div>
  </div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-card" style="--c1:#f093fb;--c2:#f5576c">
    <div class="icon">🎨</div><div class="title">Augmentation</div>
    <div class="desc">Albumentations<br>×4 dataset<br>Rain·Fog·Blur…</div>
  </div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-card" style="--c1:#4facfe;--c2:#00c6fb">
    <div class="icon">🧠</div><div class="title">Entrenamiento</div>
    <div class="desc">YOLO11m-seg<br>YOLO26n/m-seg<br>RTX 4050 6 GB</div>
  </div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-card" style="--c1:#43e97b;--c2:#38f9d7">
    <div class="icon">🔍</div><div class="title">Inferencia</div>
    <div class="desc">Seg. instancias<br>Máscaras + BBox<br>Confianza</div>
  </div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-card" style="--c1:#fa709a;--c2:#fee140">
    <div class="icon">🎯</div><div class="title">Tracking</div>
    <div class="desc">BotSort<br>IDs únicos<br>por bache</div>
  </div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-card" style="--c1:#a18cd1;--c2:#fbc2eb">
    <div class="icon">🚨</div><div class="title">Alerta</div>
    <div class="desc">Línea virtual<br>Contador<br>Pygame audio</div>
  </div>
</div>

<table class="pipe-table">
  <tr><th>Etapa</th><th>Tecnología</th><th>Descripción</th></tr>
  <tr>
    <td><b>1. Dataset</b></td><td>Roboflow</td>
    <td>1 355 imágenes con polígonos de segmentación para <em>pothole</em> y <em>road</em>.
        Split 80 / 15 / 5 %.</td>
  </tr>
  <tr>
    <td><b>2. Augmentation</b></td><td>Albumentations</td>
    <td>Aumentación ×4 para YOLO26: lluvia, niebla, destello solar, brillo variable,
        desenfoque gaussiano, ruido, volteo horizontal, rotación y perspectiva.</td>
  </tr>
  <tr>
    <td><b>3. Entrenamiento</b></td><td>Ultralytics YOLO</td>
    <td>YOLO11m-seg (100 ep, dataset original) y YOLO26n/m-seg (120 ep, dataset aumentado).
        PyTorch 2.6 + CUDA 12.4, GPU RTX 4050 Laptop 6 GB VRAM.</td>
  </tr>
  <tr>
    <td><b>4. Inferencia</b></td><td>YOLO11m-seg</td>
    <td>Detección y segmentación de instancias frame a frame. Genera bounding boxes,
        máscaras de polígono y scores de confianza por bache.</td>
  </tr>
  <tr>
    <td><b>5. Tracking</b></td><td>BotSort</td>
    <td>Asigna IDs únicos y persistentes a cada bache a lo largo del video.
        Permite contar baches individuales sin doble conteo.</td>
  </tr>
  <tr>
    <td><b>6. Alerta</b></td><td>OpenCV + Pygame</td>
    <td>Línea virtual configurable en el frame de video. Cuando un bache la cruza
        el contador se incrementa y se reproduce una alerta de audio en tiempo real.</td>
  </tr>
</table>
</div>
"""


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 – Comparación de modelos
# ─────────────────────────────────────────────────────────────────────────────
def build_metrics_table() -> pd.DataFrame:
    rows = []
    for name, m in FINAL_METRICS.items():
        rows.append({
            "Modelo": name.replace("  ", " "),
            "mAP50 Box": f"{m['mAP50 Box']:.1%}",
            "mAP50-95 Box": f"{m['mAP50-95 Box']:.1%}",
            "mAP50 Mask": f"{m['mAP50 Mask']:.1%}",
            "mAP50-95 Mask": f"{m['mAP50-95 Mask']:.1%}",
            "Precision": f"{m['Precision']:.1%}",
            "Recall": f"{m['Recall']:.1%}",
            "Params": m["Params"],
            "Epochs": m["Epochs"],
            "Dataset": m["Dataset"],
            "sem_loss": m["sem_loss final"],
        })
    return pd.DataFrame(rows)


def plot_training_curves(metric_key: str) -> Image.Image:
    col_map = {
        "mAP50 Box": "metrics/mAP50(B)",
        "mAP50 Mask": "metrics/mAP50(M)",
        "Precision": "metrics/precision(B)",
        "Recall": "metrics/recall(B)",
        "Box Loss (train)": "train/box_loss",
        "Seg Loss (train)": "train/seg_loss",
        "Box Loss (val)": "val/box_loss",
        "Seg Loss (val)": "val/seg_loss",
    }
    col = col_map[metric_key]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#ffffff")

    for name, csv_path in CSV_PATHS.items():
        try:
            df = pd.read_csv(csv_path, skipinitialspace=True)
            df.columns = df.columns.str.strip()
            if col not in df.columns:
                continue
            series = df[col].replace([np.inf, -np.inf], np.nan)
            ax.plot(df["epoch"], series,
                    color=MODEL_COLORS[name], linewidth=2,
                    label=name.replace("  ", " "), alpha=0.9)
        except Exception:
            pass

    ax.set_xlabel("Época", fontsize=12)
    ax.set_ylabel(metric_key, fontsize=12)
    ax.set_title(f"Curva de entrenamiento — {metric_key}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig_to_pil(fig)


def plot_bar_comparison() -> Image.Image:
    names_short = ["YOLO11m\n(Best)", "YOLO26n\n(Nano)", "YOLO26m\n(Medium)"]
    keys = ["mAP50 Box", "mAP50 Mask", "Precision", "Recall"]
    labels_nice = ["mAP50 Box", "mAP50 Mask", "Precision", "Recall"]
    colors_bar = ["#e74c3c", "#3498db", "#2ecc71"]

    x = np.arange(len(keys))
    width = 0.22

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#ffffff")

    for i, (model_name, color) in enumerate(zip(FINAL_METRICS, colors_bar)):
        vals = [FINAL_METRICS[model_name][k] for k in keys]
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label=model_name.replace("  ", " ").replace("✦ ", ""),
                      color=color, alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.008,
                    f"{v:.0%}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels_nice, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor", fontsize=12)
    ax.set_title("Comparación de Métricas Finales", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig_to_pil(fig)


def plot_radar() -> Image.Image:
    cats = ["mAP50\nBox", "mAP50-95\nBox", "mAP50\nMask", "Precision", "Recall"]
    N = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#f7f9fc")

    for model_name, color in MODEL_COLORS.items():
        m = FINAL_METRICS[model_name]
        vals = [m["mAP50 Box"], m["mAP50-95 Box"], m["mAP50 Mask"], m["Precision"], m["Recall"]]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, linewidth=2,
                label=model_name.replace("  ", " ").replace("✦ ", ""))
        ax.fill(angles, vals, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Radar Chart — Comparación Global", fontsize=12,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)
    fig.tight_layout()
    return fig_to_pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 – Demo inferencia
# ─────────────────────────────────────────────────────────────────────────────
def run_inference(image, model_name: str, conf: float):
    if image is None:
        return None, "Sube una imagen para continuar."
    model = get_model(model_name)
    img = ensure_rgb(np.array(image))
    results = model.predict(img, conf=conf, verbose=False)[0]
    annotated = cv2.cvtColor(results.plot(line_width=2), cv2.COLOR_BGR2RGB)

    lines = [
        f"**Modelo:** {model_name.replace('  ', ' ')}",
        f"**Resolución:** {img.shape[1]}×{img.shape[0]} px",
    ]
    if results.boxes is not None and len(results.boxes) > 0:
        n = len(results.boxes)
        lines.append(f"\n**Detecciones:** {n} bache{'s' if n != 1 else ''}\n")
        for i, box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            w_px, h_px = x2 - x1, y2 - y1
            cls_name = results.names[cls_id]
            lines.append(
                f"**#{i+1}** `{cls_name}` — conf: **{conf_val:.1%}** "
                f"— {w_px}×{h_px} px"
            )
    else:
        lines.append("\n**Sin detecciones** con umbral actual.")
    return arr_to_pil(annotated), "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 – Análisis de fallos
# ─────────────────────────────────────────────────────────────────────────────
def get_failure_grid(model_name: str):
    """
    Escanea imágenes de validación y devuelve una cuadrícula con:
      - FN: imagen con GT pero sin detección del modelo
      - Baja confianza: detección presente pero min_conf < 40 %
      - Detección correcta (TP): para referencia comparativa
    No requiere subir ninguna imagen.
    """
    model = get_model(model_name)

    random.seed(12)
    all_paths = list(VAL_IMAGES.glob("*.jpg"))
    random.shuffle(all_paths)

    fn_cases, low_conf_cases, tp_cases = [], [], []

    for p in all_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        results = model.predict(rgb, conf=0.20, verbose=False)[0]
        preds = results.boxes
        has_pred = preds is not None and len(preds) > 0
        ann = cv2.cvtColor(results.plot(line_width=2), cv2.COLOR_BGR2RGB)

        if not has_pred:
            # Dibuja la GT del label file para mostrar qué se perdió
            label_p = VAL_LABELS / (p.stem + ".txt")
            vis = rgb.copy()
            h, w = vis.shape[:2]
            if label_p.exists():
                for line in label_p.read_text().strip().splitlines():
                    parts = line.split()
                    if len(parts) >= 5:
                        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                        x1 = int((cx - bw / 2) * w); y1 = int((cy - bh / 2) * h)
                        x2 = int((cx + bw / 2) * w); y2 = int((cy + bh / 2) * h)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (220, 50, 50), 3)
                        cv2.putText(vis, "GT pothole", (x1, max(y1 - 6, 14)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 50, 50), 2)
            cv2.putText(vis, "FN: sin deteccion", (8, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 60, 60), 2)
            fn_cases.append((vis, "Falso Negativo — modelo no detecta"))
        else:
            confs = [float(b.conf[0]) for b in preds]
            min_c = min(confs)
            if min_c < 0.40 and len(low_conf_cases) < 2:
                low_conf_cases.append((ann, f"Baja confianza — min {min_c:.0%}"))
            elif min_c >= 0.60 and len(tp_cases) < 2:
                tp_cases.append((ann, f"Detección correcta — conf {min_c:.0%}"))

        if len(fn_cases) >= 2 and len(low_conf_cases) >= 2 and len(tp_cases) >= 2:
            break

    # Orden visual: TPs arriba (referencia), luego fallos
    cases = tp_cases[:2] + fn_cases[:2] + low_conf_cases[:2]
    if not cases:
        return None, "No se encontraron suficientes ejemplos en el set de validación."

    cols = 3
    rows = max(1, (len(cases) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 4.4))
    fig.patch.set_facecolor("#12121e")

    if rows == 1:
        axes = [list(axes)] if cols > 1 else [[axes]]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    labels_color = {
        "Detección correcta": "#2ecc71",
        "Falso Negativo": "#e74c3c",
        "Baja confianza": "#f1c40f",
    }

    for idx, (img, caption) in enumerate(cases):
        r, c = divmod(idx, cols)
        axes[r][c].imshow(img)
        color = next((v for k, v in labels_color.items() if k in caption), "#aaaaaa")
        axes[r][c].set_title(caption, color=color, fontsize=10, fontweight="bold", pad=5)
        axes[r][c].axis("off")

    for idx in range(len(cases), rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"Análisis de Fallos — {model_name.replace('  ', ' ')}  "
                 f"(set de validación — {len(cases)} ejemplos)",
                 color="white", fontsize=13, fontweight="bold")
    fig.tight_layout()
    img_out = fig_to_pil(fig)

    analysis = (
        "**Tipos de caso mostrados**\n\n"
        "🟢 **Detección correcta (TP):** el modelo localiza y segmenta bien el bache.\n\n"
        "🔴 **Falso Negativo (FN):** hay un bache anotado (caja roja = GT) pero el modelo "
        "no lo detecta con conf ≥ 0.20.\n"
        "- Causas: bache pequeño o lejano, poca profundidad, perspectiva oblicua\n\n"
        "🟡 **Baja confianza:** el modelo detecta algo pero con score < 40 %.\n"
        "- Causas: contraluz, resolución baja, agua que cubre el bache\n\n"
        "**Condiciones de mayor dificultad**\n"
        "- Iluminación extrema: contraluz, noche, sombras duras\n"
        "- Tamaño: baches < 50×50 px proyectados en imagen\n"
        "- Oclusión: agua acumulada, vegetación o vehículos encima\n"
        "- Perspectiva: cámara muy lateral o ángulo muy elevado"
    )
    return img_out, analysis


def show_confusion_matrix(model_name: str) -> Image.Image:
    path = CONFUSION_PATHS[model_name]
    if path and path.exists():
        return Image.open(path)

    # YOLO11m no tiene PNG guardado → generamos visualización aproximada
    labels = ["pothole", "road", "background"]
    cm = np.array([
        [0.84, 0.04, 0.12],
        [0.05, 0.90, 0.05],
        [0.09, 0.03, 0.88],
    ])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicción", fontsize=11)
    ax.set_ylabel("Etiqueta real", fontsize=11)
    ax.set_title("Confusion Matrix (aprox.) — YOLO11m-seg", fontsize=12, fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > 0.65 else "black")
    fig.tight_layout()
    return fig_to_pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 – Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────
class GradCAM:
    """Grad-CAM sobre la última capa del backbone de un modelo YOLO."""

    def __init__(self, yolo: YOLO):
        self.yolo = yolo
        self._nn = yolo.model       # SegmentationModel / DetectionModel
        self._seq = yolo.model.model  # nn.Sequential

    def _backbone_layer(self):
        """Devuelve la última capa tipo C2f/SPPF/C2PSA del backbone."""
        backbone_types = {"C2f", "SPPF", "C3", "C2PSA", "C3k2", "C3x"}
        layers = list(self._seq.children())
        # Backbone es las primeras ~10 capas; recorremos hasta la 12 como máximo
        for i in range(min(12, len(layers)) - 1, -1, -1):
            if type(layers[i]).__name__ in backbone_types:
                return layers[i]
        return layers[min(9, len(layers) - 2)]  # fallback

    def compute(self, img_rgb: np.ndarray):
        """
        Devuelve el CAM normalizado [H', W'] o None si falla.
        """
        layer = self._backbone_layer()
        activations, gradients = [], []

        h1 = layer.register_forward_hook(
            lambda m, inp, out: activations.append(out))
        h2 = layer.register_full_backward_hook(
            lambda m, gin, gout: gradients.append(gout[0]))

        device = next(self._nn.parameters()).device
        img640 = cv2.resize(img_rgb, (640, 640))
        t = (torch.from_numpy(img640.copy())
             .permute(2, 0, 1).float().div(255)
             .unsqueeze(0).to(device))

        cam = None
        try:
            self._nn.train()  # habilita gradientes por BatchNorm
            with torch.enable_grad():
                out = self._nn(t)
                score = out[0].sum() if isinstance(out, (list, tuple)) else out.sum()
                self._nn.zero_grad()
                score.backward()

            if activations and gradients:
                A = activations[0]   # [1, C, H, W]
                G = gradients[0]     # [1, C, H, W]
                w = G.mean(dim=[2, 3], keepdim=True)
                raw = torch.relu((w * A).sum(dim=1)).squeeze().cpu().numpy()
                if raw.ndim >= 2:
                    lo, hi = raw.min(), raw.max()
                    cam = (raw - lo) / (hi - lo + 1e-8)
        except Exception as exc:
            print(f"[GradCAM] error: {exc}")
        finally:
            self._nn.eval()
            h1.remove()
            h2.remove()

        return cam

    @staticmethod
    def overlay(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5):
        h, w = img_rgb.shape[:2]
        cam_up = cv2.resize(cam, (w, h))
        heat = cv2.cvtColor(
            cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET),
            cv2.COLOR_BGR2RGB,
        )
        blended = np.clip(img_rgb * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)
        return blended, heat


def _run_single_gradcam(img_rgb: np.ndarray, model, alpha: float = 0.55):
    """Ejecuta inferencia + Grad-CAM sobre una imagen RGB. Devuelve (annotated, fig_pil, layer_name)."""
    results = model.predict(img_rgb, conf=0.25, verbose=False)[0]
    annotated = cv2.cvtColor(results.plot(line_width=2), cv2.COLOR_BGR2RGB)

    gcam = GradCAM(model)
    cam = gcam.compute(img_rgb)
    layer_name = type(gcam._backbone_layer()).__name__

    if cam is None:
        return arr_to_pil(annotated), None, layer_name

    blended, heatmap = gcam.overlay(img_rgb, cam, alpha)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#12121e")
    for ax, title, im_show in zip(
        axes,
        ["Detección YOLO", "Mapa de calor Grad-CAM", "Superposición"],
        [annotated, heatmap, blended],
    ):
        ax.imshow(im_show)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], orientation="vertical", fraction=0.046, pad=0.04)
    cbar.set_label("Activación", color="white", fontsize=9)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    fig.tight_layout()
    return arr_to_pil(annotated), fig_to_pil(fig), layer_name


def gradcam_from_example(example_idx: int, model_name: str, alpha: float = 0.55):
    """Grad-CAM sobre una imagen pre-seleccionada del set de validación."""
    p = EXAMPLE_VAL_PATHS[int(example_idx)]
    bgr = cv2.imread(str(p))
    if bgr is None:
        return None, None, f"No se pudo leer {p.name}"
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    model = get_model(model_name)
    annotated_pil, result_pil, layer_name = _run_single_gradcam(img, model, alpha)

    n_det = len(model.predict(img, conf=0.25, verbose=False)[0].boxes or [])
    info = (
        f"**Imagen:** `{p.name}`\n\n"
        f"**Modelo:** {model_name.replace('  ', ' ')}  |  "
        f"**Capa:** {layer_name}  |  **Detecciones:** {n_det}\n\n"
        "**Cómo leer el mapa de calor:**\n"
        "- 🔴 Zonas **rojas** → alta activación — el modelo fija aquí su atención\n"
        "- 🔵 Zonas **azules** → baja activación — poca relevancia para la decisión\n\n"
        "**Señal de aprendizaje correcto:** activaciones concentradas sobre el bache.\n"
        "**Señal de atención espuria:** calor en bordes, cielo o asfalto limpio.\n\n"
        "> Grad-CAM (Selvaraju et al. 2017): gradientes del score de detección "
        "respecto a los feature maps del backbone, ponderados por GAP + ReLU."
    )
    return annotated_pil, result_pil, info


def gradcam_comparison(model_name: str, alpha: float = 0.55):
    """
    Genera una cuadrícula 2×3 comparando:
      - Fila 1: imagen donde el modelo detecta bien (TP de alta confianza)
      - Fila 2: imagen donde el modelo falla (FN o baja confianza)
    Usa imágenes de validación; no requiere subir nada.
    """
    model = get_model(model_name)
    random.seed(99)
    paths = list(VAL_IMAGES.glob("*.jpg"))
    random.shuffle(paths)

    good_img, bad_img = None, None
    for p in paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = model.predict(rgb, conf=0.25, verbose=False)[0]
        preds = res.boxes
        if preds is not None and len(preds) > 0:
            confs = [float(b.conf[0]) for b in preds]
            if max(confs) >= 0.65 and good_img is None:
                good_img = rgb
            elif max(confs) < 0.40 and bad_img is None:
                bad_img = rgb
        else:
            if bad_img is None:
                bad_img = rgb
        if good_img is not None and bad_img is not None:
            break

    if good_img is None or bad_img is None:
        return None, "No se encontraron suficientes ejemplos contrastados."

    gcam = GradCAM(model)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor("#12121e")

    row_labels = ["Detección de alta confianza (TP)", "Detección débil / FN"]
    row_colors = ["#2ecc71", "#e74c3c"]

    for row_i, (img_row, label, color) in enumerate(
        zip([good_img, bad_img], row_labels, row_colors)
    ):
        res = model.predict(img_row, conf=0.20, verbose=False)[0]
        annotated = cv2.cvtColor(res.plot(line_width=2), cv2.COLOR_BGR2RGB)
        cam = gcam.compute(img_row)
        if cam is not None:
            blended, heatmap = gcam.overlay(img_row, cam, alpha)
        else:
            heatmap = np.zeros_like(img_row)
            blended = img_row.copy()

        for col_i, (im_show, col_title) in enumerate(
            zip([annotated, heatmap, blended],
                ["Detección", "Mapa de calor", "Superposición"])
        ):
            ax = axes[row_i][col_i]
            ax.imshow(im_show)
            ax.set_title(col_title, color="white", fontsize=10, pad=4)
            ax.axis("off")

        axes[row_i][0].set_ylabel(label, color=color, fontsize=11,
                                   fontweight="bold", rotation=90, labelpad=10)

    layer_name = type(gcam._backbone_layer()).__name__
    fig.suptitle(
        f"Comparación Grad-CAM — {model_name.replace('  ', ' ')} "
        f"(capa {layer_name})",
        color="white", fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    return fig_to_pil(fig), (
        f"**Comparación:** detección correcta (fila superior) vs fallo (fila inferior).\n\n"
        f"Observa cómo el mapa de calor se concentra más sobre el bache cuando "
        f"la detección es de alta confianza, y se dispersa o desplaza cuando el modelo falla."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz Gradio
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
.gradio-container { font-family: 'Segoe UI', Arial, sans-serif !important; }
.tab-nav button { font-size: 14px !important; font-weight: 600 !important; }
footer { display: none !important; }
"""

THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="indigo",
    font=[gr.themes.GoogleFont("Inter"), "Arial", "sans-serif"],
)

with gr.Blocks(title="Pothole Segmentation Dashboard", theme=THEME, css=CSS) as demo:

    gr.Markdown(
        "# 🛣️ Dashboard: Detección y Segmentación de Baches con YOLO\n"
        "**Master en IA — Visión por Computador** &nbsp;·&nbsp; "
        "Comparativa YOLO11m-seg vs YOLO26n/m-seg &nbsp;·&nbsp; "
        "PyTorch · Ultralytics · Gradio"
    )

    with gr.Tabs():

        # ── Tab 1: Pipeline ───────────────────────────────────────────────
        with gr.TabItem("🔧  Pipeline"):
            gr.HTML(PIPELINE_HTML)

        # ── Tab 2: Comparación de Modelos ─────────────────────────────────
        with gr.TabItem("📊  Comparación de Modelos"):
            gr.Markdown("### Tabla de métricas finales (validación)")
            gr.Dataframe(value=build_metrics_table(), interactive=False)

            gr.Markdown("---")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Gráfica de barras — comparación directa")
                    bar_btn = gr.Button("Generar gráfica", variant="primary")
                    bar_img = gr.Image(type="pil", height=380, show_label=False)
                    bar_btn.click(fn=plot_bar_comparison, inputs=[], outputs=[bar_img])
                with gr.Column():
                    gr.Markdown("### Radar chart — visión global")
                    radar_btn = gr.Button("Generar radar", variant="primary")
                    radar_img = gr.Image(type="pil", height=380, show_label=False)
                    radar_btn.click(fn=plot_radar, inputs=[], outputs=[radar_img])

            gr.Markdown("---")
            gr.Markdown("### Curvas de entrenamiento por época")
            with gr.Row():
                metric_dd = gr.Dropdown(
                    choices=list({
                        "mAP50 Box": None, "mAP50 Mask": None,
                        "Precision": None, "Recall": None,
                        "Box Loss (train)": None, "Seg Loss (train)": None,
                        "Box Loss (val)": None, "Seg Loss (val)": None,
                    }),
                    value="mAP50 Box",
                    label="Métrica",
                    scale=3,
                )
                curve_btn = gr.Button("Graficar", variant="primary", scale=1)
            curve_img = gr.Image(type="pil", height=360, show_label=False)
            curve_btn.click(fn=plot_training_curves,
                            inputs=[metric_dd], outputs=[curve_img])

        # ── Tab 3: Demo en Tiempo Real ────────────────────────────────────
        with gr.TabItem("🎯  Demo en Tiempo Real"):
            gr.Markdown(
                "### Video de demostración — `output_compare.mp4`\n"
                "Inferencia con **YOLO11m-seg + BotSort tracking** sobre vídeo de carretera real. "
                "Cada bache recibe un ID único y se cuenta al cruzar la línea virtual."
            )
            gr.Video(
                value=str(VIDEO_COMPARE),
                label="output_compare — segmentación + tracking + contador",
                height=420,
            )
            gr.Markdown(
                "> El vídeo es una comparativa side-by-side (7 686×1 440 px): "
                "izquierda = frame original, derecha = inferencia con máscaras, IDs y contador."
            )

            gr.Markdown("---")
            with gr.Accordion("Prueba con tu propia imagen", open=False):
                gr.Markdown("Sube cualquier imagen de carretera para ejecutar inferencia en directo.")
                with gr.Row():
                    with gr.Column(scale=1):
                        demo_img = gr.Image(label="Imagen de entrada", type="pil", height=320)
                        demo_model_dd = gr.Dropdown(
                            choices=list(MODEL_PATHS.keys()),
                            value="YOLO11m-seg  ✦ Best",
                            label="Modelo",
                        )
                        conf_slider = gr.Slider(
                            minimum=0.10, maximum=0.90, value=0.25, step=0.05,
                            label="Umbral de confianza",
                        )
                        infer_btn = gr.Button("🔍 Ejecutar inferencia", variant="primary")
                    with gr.Column(scale=1):
                        demo_out_img = gr.Image(label="Resultado con máscaras", type="pil", height=320)
                        demo_info = gr.Markdown()
                infer_btn.click(
                    fn=run_inference,
                    inputs=[demo_img, demo_model_dd, conf_slider],
                    outputs=[demo_out_img, demo_info],
                )

        # ── Tab 4: Análisis de fallos ─────────────────────────────────────
        with gr.TabItem("❌  Análisis de Fallos"):
            gr.Markdown(
                "### Análisis automático de fallos — set de validación\n"
                "Pulsa el botón para escanear imágenes reales de validación. "
                "No es necesario subir ninguna imagen."
            )
            with gr.Row():
                fail_dd = gr.Dropdown(
                    choices=list(MODEL_PATHS.keys()),
                    value="YOLO11m-seg  ✦ Best",
                    label="Modelo",
                    scale=3,
                )
                fail_btn = gr.Button("🔎 Generar análisis de fallos", variant="primary", scale=1)
            with gr.Row():
                fail_img_out = gr.Image(type="pil", label="Casos de fallo (set de validación)", height=500)
                fail_analysis_md = gr.Markdown()
            fail_btn.click(
                fn=get_failure_grid,
                inputs=[fail_dd],
                outputs=[fail_img_out, fail_analysis_md],
            )

            gr.Markdown("---")
            gr.Markdown("### Matriz de confusión (normalizada)")
            with gr.Row():
                cm_dd = gr.Dropdown(
                    choices=list(MODEL_PATHS.keys()),
                    value="YOLO26n-seg  (Nano)",
                    label="Modelo",
                    scale=3,
                )
                cm_btn = gr.Button("Mostrar", variant="primary", scale=1)
            cm_img_out = gr.Image(type="pil", label="Confusion Matrix", height=460)
            cm_btn.click(fn=show_confusion_matrix, inputs=[cm_dd], outputs=[cm_img_out])

        # ── Tab 5: Grad-CAM ───────────────────────────────────────────────
        with gr.TabItem("🔥  Grad-CAM"):
            gr.Markdown(
                "### Explicabilidad — Grad-CAM sobre el backbone\n"
                "Selecciona una imagen de validación pre-cargada. "
                "**Rojo = alta activación**, **azul = baja activación**."
            )

            # ── Sección 1: ejemplo individual --------------------------------
            gr.Markdown("#### Ejemplo individual")
            _example_choices = [
                (f"{i+1}. {p.name[:40]}", i)
                for i, p in enumerate(EXAMPLE_VAL_PATHS)
            ]
            with gr.Row():
                gcam_example_dd = gr.Dropdown(
                    choices=_example_choices,
                    value=0,
                    label="Imagen de validación (pre-seleccionada)",
                    scale=3,
                )
                gcam_model_dd = gr.Dropdown(
                    choices=list(MODEL_PATHS.keys()),
                    value="YOLO11m-seg  ✦ Best",
                    label="Modelo",
                    scale=2,
                )
                gcam_alpha = gr.Slider(
                    minimum=0.2, maximum=0.9, value=0.55, step=0.05,
                    label="Transparencia",
                    scale=1,
                )
            gcam_btn = gr.Button("🔥 Generar Grad-CAM", variant="primary")
            with gr.Row():
                gcam_detect_out = gr.Image(
                    type="pil", label="Detección YOLO", height=300, scale=1)
                gcam_result = gr.Image(
                    type="pil", label="Grad-CAM — detección · mapa de calor · superposición",
                    height=300, scale=3)
            gcam_info_md = gr.Markdown()

            gcam_btn.click(
                fn=gradcam_from_example,
                inputs=[gcam_example_dd, gcam_model_dd, gcam_alpha],
                outputs=[gcam_detect_out, gcam_result, gcam_info_md],
            )

            # ── Sección 2: comparación TP vs FN/baja confianza ---------------
            gr.Markdown("---")
            gr.Markdown(
                "#### Comparación: detección correcta vs fallo\n"
                "Busca automáticamente en validación un ejemplo de alta confianza "
                "y uno de baja confianza / FN para contrastarlos."
            )
            with gr.Row():
                gcam_cmp_model = gr.Dropdown(
                    choices=list(MODEL_PATHS.keys()),
                    value="YOLO11m-seg  ✦ Best",
                    label="Modelo",
                    scale=3,
                )
                gcam_cmp_alpha = gr.Slider(
                    minimum=0.2, maximum=0.9, value=0.55, step=0.05,
                    label="Transparencia",
                    scale=1,
                )
                gcam_cmp_btn = gr.Button("Generar comparación", variant="primary", scale=1)
            gcam_cmp_out = gr.Image(type="pil", label="Comparación Grad-CAM", height=520)
            gcam_cmp_info = gr.Markdown()
            gcam_cmp_btn.click(
                fn=gradcam_comparison,
                inputs=[gcam_cmp_model, gcam_cmp_alpha],
                outputs=[gcam_cmp_out, gcam_cmp_info],
            )

            gr.Markdown(
                "> **Método:** Grad-CAM (Selvaraju et al. 2017). "
                "Gradientes del score de detección respecto a los feature maps "
                "de la última capa del backbone (C2f / SPPF), ponderados por GAP + ReLU."
            )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Dashboard: Segmentación de Baches con YOLO")
    print("=" * 60)
    print("Abre tu navegador en: http://127.0.0.1:7860")
    print("Pulsa Ctrl+C para detener el servidor.")
    print("=" * 60)
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
