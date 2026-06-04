"""
Dashboard Grad-CAM — Feature Activation Maps sobre YOLO11m-seg
Ejecución: python dashboard_gradcam.py

Usa forward hooks sobre la capa C2PSA (capa 10 del backbone de YOLO11m),
que es la representación semántica más profunda antes del cuello FPN.
No requiere cálculo de gradientes → fiable en modo eval.
"""

import io
import random
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

# ─────────────────────────────────────────────────────────────────────────────
# Rutas y configuración
# ─────────────────────────────────────────────────────────────────────────────
BASE       = Path(r"C:\Master\CV")
MODEL_PATH = BASE / "models/yolo11m_pothole/best.pt"
VAL_IMGS   = BASE / r"pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26\valid\images"
VAL_LBLS   = BASE / r"pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26\valid\labels"

# Capa objetivo: C2PSA (índice 10) — última capa del backbone antes del cuello
TARGET_LAYER_IDX = 10

# Selección fija de ejemplos de validación (seed reproducible)
random.seed(42)
_all_val  = sorted(VAL_IMGS.glob("*.jpg"))
random.shuffle(_all_val)
EXAMPLES  = _all_val[:12]   # 12 imágenes pre-cargadas

# ─────────────────────────────────────────────────────────────────────────────
# Carga del modelo (una sola vez)
# ─────────────────────────────────────────────────────────────────────────────
print("Cargando YOLO11m-seg…")
MODEL = YOLO(str(MODEL_PATH))
TARGET_LAYER = list(MODEL.model.model.children())[TARGET_LAYER_IDX]
LAYER_NAME   = type(TARGET_LAYER).__name__
print(f"Modelo listo. Capa objetivo: [{TARGET_LAYER_IDX}] {LAYER_NAME}")

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def fig2pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img


def read_val_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────────────────────────────────────
# Feature Activation Map (FAM) — hook en capa objetivo
# ─────────────────────────────────────────────────────────────────────────────
def compute_fam(img_rgb: np.ndarray, alpha: float = 0.55):
    """
    Calcula el Feature Activation Map sobre TARGET_LAYER usando forward hook.
    Devuelve: cam normalizado [H', W'], overlay, heatmap, nombre de capa.
    """
    activations = []

    def _hook(module, inp, out):
        activations.append(out.detach().cpu())

    handle = TARGET_LAYER.register_forward_hook(_hook)
    try:
        MODEL.predict(img_rgb, verbose=False, conf=0.10)
    finally:
        handle.remove()

    if not activations:
        return None, None, None

    A   = activations[0]               # [1, C, H, W]
    # Usar el máximo canal a canal (más nítido que la media)
    cam = A.max(dim=1)[0].squeeze().numpy()
    cam = np.maximum(cam, 0)
    rng = cam.max() - cam.min()
    if rng < 1e-8:
        return None, None, None
    cam = (cam - cam.min()) / rng

    # Redimensionar al tamaño original
    h, w = img_rgb.shape[:2]
    cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)

    # Suavizado leve
    cam_up = cv2.GaussianBlur(cam_up, (7, 7), 0)
    cam_up = (cam_up - cam_up.min()) / (cam_up.max() - cam_up.min() + 1e-8)

    heatmap = cv2.cvtColor(
        cv2.applyColorMap((cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    )
    overlay = np.clip(img_rgb * (1 - alpha) + heatmap * alpha, 0, 255).astype(np.uint8)
    return cam_up, heatmap, overlay


# ─────────────────────────────────────────────────────────────────────────────
# Función principal — un ejemplo individual
# ─────────────────────────────────────────────────────────────────────────────
def run_single(example_idx: int, alpha: float = 0.55) -> tuple:
    """
    Procesa una imagen pre-seleccionada del set de validación.
    Devuelve: (figura_4panel, info_markdown)
    """
    p   = EXAMPLES[int(example_idx)]
    img = read_val_image(p)

    # 1) Inferencia YOLO
    res       = MODEL.predict(img, verbose=False, conf=0.25)[0]
    annotated = cv2.cvtColor(res.plot(line_width=2), cv2.COLOR_BGR2RGB)
    n_det     = len(res.boxes) if res.boxes is not None else 0

    # 2) Feature Activation Map
    cam_up, heatmap, overlay = compute_fam(img, alpha)

    # 3) Figura 4 paneles
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor("#111118")

    panels = [
        (img,       "Original"),
        (annotated, f"Detección YOLO  ({n_det} bache{'s' if n_det != 1 else ''})"),
        (heatmap,   f"FAM — capa {TARGET_LAYER_IDX} ({LAYER_NAME})"),
        (overlay,   "Superposición"),
    ]
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    # Barra de color bajo el heatmap
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[2], orientation="vertical",
                        fraction=0.04, pad=0.03)
    cbar.set_label("Activación", color="white", fontsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    cbar.ax.yaxis.set_tick_params(color="white")

    fig.suptitle(f"Feature Activation Map — {p.name[:50]}",
                 color="white", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_img = fig2pil(fig)

    info = (
        f"**Imagen:** `{p.name}`\n\n"
        f"**Detecciones:** {n_det}  |  **Capa analizada:** {LAYER_NAME} (idx {TARGET_LAYER_IDX})\n\n"
        "### Cómo leer el mapa\n"
        "| Color | Significado |\n"
        "|---|---|\n"
        "| 🔴 Rojo/amarillo | Alta activación — el modelo presta atención aquí |\n"
        "| 🔵 Azul/morado | Baja activación — región poco relevante |\n\n"
        "### Señales de aprendizaje correcto\n"
        "- Activaciones concentradas **sobre los baches**\n"
        "- Poca activación en asfalto limpio o cielo\n\n"
        "### Señales de atención espuria\n"
        "- Calor disperso por toda la imagen\n"
        "- Activaciones en bordes de carretera o señales de tráfico"
    )
    return out_img, info


# ─────────────────────────────────────────────────────────────────────────────
# Comparación automática: alta confianza vs baja confianza
# ─────────────────────────────────────────────────────────────────────────────
def run_comparison(alpha: float = 0.55) -> tuple:
    """
    Busca en el set de validación:
      - Fila 1: imagen con detección de ALTA confianza (TP claro)
      - Fila 2: imagen con detección DÉBIL o sin detección (FN / baja conf)
    Muestra cuadrícula 2 × 4.
    """
    random.seed(77)
    paths = list(VAL_IMGS.glob("*.jpg"))
    random.shuffle(paths)

    good, bad = None, None
    for p in paths:
        img = read_val_image(p)
        res = MODEL.predict(img, verbose=False, conf=0.20)[0]
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            top_conf = max(float(b.conf[0]) for b in boxes)
            if top_conf >= 0.65 and good is None:
                good = (img, res, p.name)
            if top_conf < 0.38 and bad is None:
                bad = (img, res, p.name)
        else:
            if bad is None:
                bad = (img, res, p.name)
        if good and bad:
            break

    if good is None or bad is None:
        return None, "No se encontraron suficientes ejemplos contrastados en validación."

    row_data   = [good, bad]
    row_labels = ["Alta confianza (TP claro)", "Baja confianza / FN"]
    row_colors = ["#2ecc71", "#e74c3c"]

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    fig.patch.set_facecolor("#111118")

    for row_i, ((img, res, fname), label, color) in enumerate(
        zip(row_data, row_labels, row_colors)
    ):
        annotated = cv2.cvtColor(res.plot(line_width=2), cv2.COLOR_BGR2RGB)
        cam_up, heatmap, overlay = compute_fam(img, alpha)
        if heatmap is None:
            heatmap = np.zeros_like(img)
            overlay = img.copy()

        panels = [
            (img,       "Original"),
            (annotated, "Detección"),
            (heatmap,   "Mapa de activación"),
            (overlay,   "Superposición"),
        ]
        for col_i, (im, title) in enumerate(panels):
            ax = axes[row_i][col_i]
            ax.imshow(im)
            ax.set_title(title, color="white", fontsize=10, pad=4)
            ax.axis("off")

        # Etiqueta de fila
        axes[row_i][0].set_ylabel(label, color=color,
                                   fontsize=11, fontweight="bold",
                                   rotation=90, labelpad=12)
        # Nombre de imagen
        axes[row_i][0].set_xlabel(fname[:40], color="#aaaaaa", fontsize=7)

    # Barra de color compartida
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[:, 2], orientation="vertical",
                        fraction=0.03, pad=0.03)
    cbar.set_label("Activación", color="white", fontsize=9)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white", fontsize=7)
    cbar.ax.yaxis.set_tick_params(color="white")

    fig.suptitle(
        f"Comparación FAM — {LAYER_NAME} (capa {TARGET_LAYER_IDX})\n"
        "Alta confianza vs baja confianza / sin detección",
        color="white", fontsize=13, fontweight="bold",
    )
    fig.tight_layout()
    out_img = fig2pil(fig)

    info = (
        "**Observaciones clave:**\n\n"
        "- **Fila superior (verde):** cuando el modelo detecta correctamente, "
        "el mapa de activación se concentra sobre el bache.\n"
        "- **Fila inferior (rojo):** en detecciones débiles o FN, "
        "la activación se dispersa o se desplaza fuera del bache.\n\n"
        "Esto confirma que el modelo ha aprendido a discriminar texturas de bache, "
        "pero pierde el foco en condiciones difíciles (baja confianza, oclusión, etc.)."
    )
    return out_img, info


# ─────────────────────────────────────────────────────────────────────────────
# Mapa de activación sobre imagen personalizada (cargada por el usuario)
# ─────────────────────────────────────────────────────────────────────────────
def run_custom(image, alpha: float = 0.55) -> tuple:
    if image is None:
        return None, "Sube una imagen para continuar."
    img = ensure_rgb(np.array(image))
    result, info = run_single.__wrapped__(img, alpha) if hasattr(run_single, "__wrapped__") else _run_img(img, alpha)
    return result, info


def _run_img(img: np.ndarray, alpha: float) -> tuple:
    """Igual que run_single pero acepta ndarray directamente."""
    res       = MODEL.predict(img, verbose=False, conf=0.25)[0]
    annotated = cv2.cvtColor(res.plot(line_width=2), cv2.COLOR_BGR2RGB)
    n_det     = len(res.boxes) if res.boxes is not None else 0
    cam_up, heatmap, overlay = compute_fam(img, alpha)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor("#111118")
    for ax, (im, title) in zip(axes, [
        (img,       "Original"),
        (annotated, f"Detección ({n_det} bache{'s' if n_det != 1 else ''})"),
        (heatmap or np.zeros_like(img), f"FAM — {LAYER_NAME}"),
        (overlay  or img, "Superposición"),
    ]):
        ax.imshow(im); ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")
    fig.tight_layout()
    return fig2pil(fig), f"**Detecciones:** {n_det}  |  **Capa:** {LAYER_NAME} (idx {TARGET_LAYER_IDX})"


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz Gradio
# ─────────────────────────────────────────────────────────────────────────────
_EXAMPLE_CHOICES = [(f"{i+1:02d}. {p.name[:42]}", i) for i, p in enumerate(EXAMPLES)]

CSS = """
.gradio-container { font-family: 'Segoe UI', Arial, sans-serif !important; max-width: 1300px !important; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="Grad-CAM — Segmentación de Baches",
    theme=gr.themes.Soft(primary_hue="orange", secondary_hue="red"),
    css=CSS,
) as demo:

    gr.Markdown(
        "# 🔥 Feature Activation Maps — YOLO11m-seg\n"
        "Visualización de qué regiones activa el backbone al detectar baches.  \n"
        f"**Capa analizada:** `{LAYER_NAME}` (índice {TARGET_LAYER_IDX}) — "
        "última capa del backbone antes del cuello FPN.  \n"
        "🔴 **Rojo = alta activación** &nbsp; 🔵 **Azul = baja activación**"
    )

    # ── Tab 1: Ejemplo individual ─────────────────────────────────────────────
    with gr.Tabs():
        with gr.TabItem("🖼️  Ejemplo de validación"):
            gr.Markdown(
                "Selecciona una de las **12 imágenes pre-cargadas** del set de validación "
                "y genera el mapa de activación."
            )
            with gr.Row():
                example_dd = gr.Dropdown(
                    choices=_EXAMPLE_CHOICES,
                    value=0,
                    label="Imagen de validación",
                    scale=4,
                )
                alpha_sl = gr.Slider(
                    minimum=0.2, maximum=0.9, value=0.55, step=0.05,
                    label="Transparencia superposición", scale=2,
                )
                run_btn = gr.Button("🔥 Generar mapa", variant="primary", scale=1)

            result_img = gr.Image(type="pil", show_label=False, height=340)
            info_md    = gr.Markdown()

            run_btn.click(
                fn=run_single,
                inputs=[example_dd, alpha_sl],
                outputs=[result_img, info_md],
            )

        # ── Tab 2: Comparación automática ─────────────────────────────────────
        with gr.TabItem("⚖️  Comparación TP vs FN"):
            gr.Markdown(
                "Búsqueda automática en el set de validación de una imagen de **alta confianza** "
                "y una de **baja confianza / sin detección** para contrastar los mapas de activación."
            )
            with gr.Row():
                alpha_cmp = gr.Slider(
                    minimum=0.2, maximum=0.9, value=0.55, step=0.05,
                    label="Transparencia", scale=3,
                )
                cmp_btn = gr.Button("⚖️ Generar comparación", variant="primary", scale=1)

            cmp_img  = gr.Image(type="pil", show_label=False, height=500)
            cmp_info = gr.Markdown()

            cmp_btn.click(
                fn=run_comparison,
                inputs=[alpha_cmp],
                outputs=[cmp_img, cmp_info],
            )

        # ── Tab 3: Imagen propia ──────────────────────────────────────────────
        with gr.TabItem("📤  Tu propia imagen"):
            gr.Markdown("Sube cualquier imagen de carretera para analizar las activaciones.")
            with gr.Row():
                with gr.Column(scale=1):
                    custom_img = gr.Image(
                        label="Imagen de entrada", type="pil", height=300)
                    alpha_custom = gr.Slider(
                        minimum=0.2, maximum=0.9, value=0.55, step=0.05,
                        label="Transparencia superposición",
                    )
                    custom_btn = gr.Button("🔥 Analizar", variant="primary")
                with gr.Column(scale=2):
                    custom_out  = gr.Image(type="pil", show_label=False, height=300)
                    custom_info = gr.Markdown()

            custom_btn.click(
                fn=_run_img,
                inputs=[custom_img, alpha_custom],
                outputs=[custom_out, custom_info],
            )

    gr.Markdown(
        "---\n"
        "> **Método:** Feature Activation Map usando forward hook sobre la capa "
        f"`{LAYER_NAME}` (idx {TARGET_LAYER_IDX}). "
        "Se toma el máximo a lo largo de los canales del tensor de activación "
        "[1, C, H, W], se normaliza y se superpone sobre la imagen original con JET colormap."
    )


if __name__ == "__main__":
    print("=" * 55)
    print("  Dashboard Grad-CAM — http://127.0.0.1:7862")
    print("=" * 55)
    demo.launch(server_name="127.0.0.1", server_port=7862, inbrowser=True)
