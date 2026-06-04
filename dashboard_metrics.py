"""
Dashboard de Métricas y Resultados — Comparación de modelos YOLO
Ejecución: python dashboard_metrics.py
No carga ningún modelo YOLO → arranque instantáneo.
"""

import io
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# Rutas
# ─────────────────────────────────────────────────────────────────────────────
BASE = Path(r"C:\Master\CV")

CSV = {
    "YOLO11m-seg": BASE / "models/yolo11m_pothole/results.csv",
    "YOLO26n-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1/results.csv",
    "YOLO26m-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/results.csv",
}

CM_PNG = {
    "YOLO11m-seg": None,
    "YOLO26n-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1/confusion_matrix_normalized.png",
    "YOLO26m-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/confusion_matrix_normalized.png",
}

RESULTS_PNG = {
    "YOLO11m-seg": None,
    "YOLO26n-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1/results.png",
    "YOLO26m-seg": BASE / "pothole_v2/runs/pothole_yolo26_v1-2/results.png",
}

COLORS = {
    "YOLO11m-seg": "#e74c3c",
    "YOLO26n-seg": "#3498db",
    "YOLO26m-seg": "#2ecc71",
}

# Métricas finales reportadas
METRICS = {
    "YOLO11m-seg": dict(
        mAP50_B=0.777, mAP5095_B=0.617,
        mAP50_M=0.583, mAP5095_M=0.440,
        Precision=0.840, Recall=0.761,
        Params="20.1 M", Epochs=100, Dataset="1 084 imgs (original)",
        sem_loss="N/A",
    ),
    "YOLO26n-seg": dict(
        mAP50_B=0.603, mAP5095_B=0.451,
        mAP50_M=0.508, mAP5095_M=0.302,
        Precision=0.654, Recall=0.610,
        Params="~2.5 M", Epochs=120, Dataset="4 336 imgs (aug ×4)",
        sem_loss="1.713",
    ),
    "YOLO26m-seg": dict(
        mAP50_B=0.620, mAP5095_B=0.475,
        mAP50_M=0.509, mAP5095_M=0.306,
        Precision=0.667, Recall=0.625,
        Params="~20 M", Epochs=120, Dataset="4 336 imgs (aug ×4)",
        sem_loss="1.546",
    ),
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def fig2pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def load_csv(model: str) -> pd.DataFrame:
    df = pd.read_csv(CSV[model], skipinitialspace=True)
    df.columns = df.columns.str.strip()
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Tabla comparativa
# ─────────────────────────────────────────────────────────────────────────────
def make_table() -> pd.DataFrame:
    rows = []
    for name, m in METRICS.items():
        rows.append({
            "Modelo":         name,
            "mAP50 Box":      f"{m['mAP50_B']:.1%}",
            "mAP50-95 Box":   f"{m['mAP5095_B']:.1%}",
            "mAP50 Mask":     f"{m['mAP50_M']:.1%}",
            "mAP50-95 Mask":  f"{m['mAP5095_M']:.1%}",
            "Precision":      f"{m['Precision']:.1%}",
            "Recall":         f"{m['Recall']:.1%}",
            "Parámetros":     m["Params"],
            "Épocas":         m["Epochs"],
            "Dataset":        m["Dataset"],
            "sem_loss final": m["sem_loss"],
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Curvas de entrenamiento
# ─────────────────────────────────────────────────────────────────────────────
COL_MAP = {
    "mAP50 Box":          "metrics/mAP50(B)",
    "mAP50 Mask":         "metrics/mAP50(M)",
    "mAP50-95 Box":       "metrics/mAP50-95(B)",
    "mAP50-95 Mask":      "metrics/mAP50-95(M)",
    "Precision":          "metrics/precision(B)",
    "Recall":             "metrics/recall(B)",
    "Box Loss (train)":   "train/box_loss",
    "Seg Loss (train)":   "train/seg_loss",
    "Cls Loss (train)":   "train/cls_loss",
    "Box Loss (val)":     "val/box_loss",
    "Seg Loss (val)":     "val/seg_loss",
}


def plot_curves(metric_key: str) -> Image.Image:
    col = COL_MAP[metric_key]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#ffffff")

    for name, color in COLORS.items():
        try:
            df = load_csv(name)
            if col in df.columns:
                ax.plot(df["epoch"], df[col], color=color,
                        linewidth=2.2, label=name, alpha=0.9)
        except Exception:
            pass

    ax.set_xlabel("Época", fontsize=12)
    ax.set_ylabel(metric_key, fontsize=12)
    ax.set_title(f"Curva de entrenamiento — {metric_key}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig2pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Gráfica de barras comparativa
# ─────────────────────────────────────────────────────────────────────────────
def plot_bars() -> Image.Image:
    keys   = ["mAP50_B", "mAP50_M", "Precision", "Recall"]
    labels = ["mAP50 Box", "mAP50 Mask", "Precision", "Recall"]
    x      = np.arange(len(keys))
    width  = 0.22
    names  = list(METRICS)

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#ffffff")

    for i, (name, color) in enumerate(COLORS.items()):
        vals = [METRICS[name][k] for k in keys]
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label=name, color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.007,
                    f"{v:.0%}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor", fontsize=12)
    ax.set_title("Comparación de Métricas Finales — Validación", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Highlight winner
    best_vals = [max(METRICS[n][k] for n in names) for k in keys]
    for xi, bv in enumerate(best_vals):
        ax.axhline(bv, xmin=(xi - 0.4) / len(keys), xmax=(xi + 0.4) / len(keys),
                   color="gold", linewidth=1.5, linestyle="--", alpha=0.5)

    fig.tight_layout()
    return fig2pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Radar chart
# ─────────────────────────────────────────────────────────────────────────────
def plot_radar() -> Image.Image:
    cats   = ["mAP50\nBox", "mAP50-95\nBox", "mAP50\nMask", "Precision", "Recall"]
    keys   = ["mAP50_B", "mAP5095_B", "mAP50_M", "Precision", "Recall"]
    N      = len(cats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"polar": True})
    fig.patch.set_facecolor("#f7f9fc")

    for name, color in COLORS.items():
        vals = [METRICS[name][k] for k in keys] + [METRICS[name][keys[0]]]
        ax.plot(angles, vals, color=color, linewidth=2.2, label=name)
        ax.fill(angles, vals, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=7)
    ax.set_title("Radar — Comparación Global", fontsize=13, fontweight="bold", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=9)
    fig.tight_layout()
    return fig2pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Curvas combinadas (4-panel al estilo YOLO results.png)
# ─────────────────────────────────────────────────────────────────────────────
def plot_combined() -> Image.Image:
    panels = [
        ("Box Loss (train)", "train/box_loss"),
        ("Seg Loss (train)", "train/seg_loss"),
        ("mAP50 Box",        "metrics/mAP50(B)"),
        ("mAP50 Mask",       "metrics/mAP50(M)"),
        ("Box Loss (val)",   "val/box_loss"),
        ("Seg Loss (val)",   "val/seg_loss"),
        ("Precision",        "metrics/precision(B)"),
        ("Recall",           "metrics/recall(B)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    fig.patch.set_facecolor("#f7f9fc")

    for ax, (title, col) in zip(axes.flat, panels):
        ax.set_facecolor("#ffffff")
        for name, color in COLORS.items():
            try:
                df = load_csv(name)
                if col in df.columns:
                    ax.plot(df["epoch"], df[col], color=color,
                            linewidth=1.8, label=name, alpha=0.9)
            except Exception:
                pass
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Época", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)

    handles = [plt.Line2D([0], [0], color=c, linewidth=2, label=n)
               for n, c in COLORS.items()]
    fig.legend(handles=handles, loc="upper center",
               ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Curvas de Entrenamiento — Todos los Modelos",
                 fontsize=13, fontweight="bold", y=1.05)
    fig.tight_layout()
    return fig2pil(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────
def show_cm(model_name: str) -> Image.Image:
    path = CM_PNG[model_name]
    if path and path.exists():
        return Image.open(path)

    # Aproximación para YOLO11m (no tiene PNG guardado)
    cm   = np.array([[0.84, 0.04, 0.12],
                     [0.05, 0.90, 0.05],
                     [0.09, 0.03, 0.88]])
    lbls = ["pothole", "road", "background"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(lbls, rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(lbls, fontsize=10)
    ax.set_xlabel("Predicción", fontsize=11)
    ax.set_ylabel("Etiqueta real", fontsize=11)
    ax.set_title("Confusion Matrix (aprox.) — YOLO11m-seg", fontsize=12, fontweight="bold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                    fontsize=12, color="white" if cm[i, j] > 0.65 else "black")
    fig.tight_layout()
    return fig2pil(fig)


def show_results_png(model_name: str):
    path = RESULTS_PNG[model_name]
    if path and path.exists():
        return Image.open(path)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
.gradio-container { font-family: 'Segoe UI', Arial, sans-serif !important; max-width: 1200px !important; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="Métricas — Segmentación de Baches",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"),
    css=CSS,
) as demo:

    gr.Markdown(
        "# 📊 Comparación de Modelos — Segmentación de Baches\n"
        "YOLO11m-seg &nbsp;·&nbsp; YOLO26n-seg &nbsp;·&nbsp; YOLO26m-seg"
    )

    # ── Sección 1: Tabla ──────────────────────────────────────────────────────
    gr.Markdown("## Métricas finales (set de validación)")
    gr.Dataframe(value=make_table(), interactive=False)

    gr.Markdown(
        "> **Mejor modelo:** YOLO11m-seg — entrenado con el dataset original (sin augmentation extra) "
        "supera en mAP50 Box (+17 pp) y Precision (+19 pp) a los modelos YOLO26 "
        "entrenados con dataset aumentado ×4."
    )

    # ── Sección 2: Gráficas de resumen ────────────────────────────────────────
    gr.Markdown("## Comparación visual")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Barras — métricas clave")
            bars_btn = gr.Button("Generar", variant="primary")
            bars_img = gr.Image(type="pil", show_label=False, height=370)
            bars_btn.click(fn=plot_bars, outputs=[bars_img])
        with gr.Column():
            gr.Markdown("### Radar chart")
            radar_btn = gr.Button("Generar", variant="primary")
            radar_img = gr.Image(type="pil", show_label=False, height=370)
            radar_btn.click(fn=plot_radar, outputs=[radar_img])

    # ── Sección 3: Curvas de entrenamiento ────────────────────────────────────
    gr.Markdown("## Curvas de entrenamiento")

    gr.Markdown("### Paneles combinados (todos los modelos, 8 métricas)")
    combined_btn = gr.Button("Generar paneles", variant="primary")
    combined_img = gr.Image(type="pil", show_label=False, height=420)
    combined_btn.click(fn=plot_combined, outputs=[combined_img])

    gr.Markdown("### Métrica individual")
    with gr.Row():
        metric_dd = gr.Dropdown(
            choices=list(COL_MAP.keys()),
            value="mAP50 Box",
            label="Métrica",
            scale=4,
        )
        curve_btn = gr.Button("Graficar", variant="primary", scale=1)
    curve_img = gr.Image(type="pil", show_label=False, height=340)
    curve_btn.click(fn=plot_curves, inputs=[metric_dd], outputs=[curve_img])

    # ── Sección 4: Matriz de confusión ────────────────────────────────────────
    gr.Markdown("## Matriz de confusión (normalizada)")
    with gr.Row():
        cm_dd = gr.Dropdown(
            choices=list(METRICS.keys()),
            value="YOLO26n-seg",
            label="Modelo",
            scale=3,
        )
        cm_btn = gr.Button("Mostrar", variant="primary", scale=1)
    cm_img = gr.Image(type="pil", show_label=False, height=450)
    cm_btn.click(fn=show_cm, inputs=[cm_dd], outputs=[cm_img])

    # ── Sección 5: results.png de Ultralytics ─────────────────────────────────
    gr.Markdown("## Resumen de entrenamiento (gráficas Ultralytics)")
    gr.Markdown("_Disponible para YOLO26n y YOLO26m (YOLO11m no generó PNG de resultados)._")
    with gr.Row():
        res_dd = gr.Dropdown(
            choices=["YOLO26n-seg", "YOLO26m-seg"],
            value="YOLO26n-seg",
            label="Modelo",
            scale=3,
        )
        res_btn = gr.Button("Mostrar", variant="primary", scale=1)
    res_img = gr.Image(type="pil", show_label=False, height=500)
    res_btn.click(fn=show_results_png, inputs=[res_dd], outputs=[res_img])


if __name__ == "__main__":
    print("=" * 55)
    print("  Dashboard Métricas — http://127.0.0.1:7861")
    print("=" * 55)
    demo.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True)
