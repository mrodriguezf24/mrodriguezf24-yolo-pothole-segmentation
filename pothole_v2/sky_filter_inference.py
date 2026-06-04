import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

# ── RUTAS ────────────────────────────────────────────────────────────────────
MODEL  = r"C:\Master\CV\models\yolo11m_pothole\best.pt"
VIDEO  = r"C:\Master\CV\pothole_v2\sample_video.mp4\x_mp_.mp4"
OUTPUT = r"C:\Master\CV\pothole_v2\sample_video.mp4\output_sky_filtered2.mp4"

# ── CARGAR SEGFORMER-B0 (descarga ~15MB automático) ──────────────────────────
print("Cargando SegFormer-B0...")
processor  = AutoImageProcessor.from_pretrained(
    "nvidia/segformer-b0-finetuned-cityscapes-768-768"
)
seg_model  = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-cityscapes-768-768"
)
seg_model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
seg_model = seg_model.to(device)
print(f"SegFormer listo en {device} ✅")

# ── CARGAR YOLO11m ────────────────────────────────────────────────────────────
print("Cargando YOLO11m...")
pothole_model = YOLO(MODEL)
print("YOLO11m listo ✅")

# Cityscapes: 0=road, 1=sidewalk, 10=sky
# Conservamos road(0) y sidewalk(1), eliminamos todo lo demás
KEEP_CLASSES = {0, 1}
SEG_EVERY_N  = 5   # actualizar máscara cada 5 frames


def get_road_mask(frame_bgr, h, w):
    """Devuelve máscara binaria: 1=carretera, 0=eliminar."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(frame_rgb)

    inputs = processor(images=image_pil, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = seg_model(**inputs)

    seg_map = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(h, w)]
    )[0].cpu().numpy()

    # Máscara: conservar solo road + sidewalk
    road_mask = np.isin(seg_map, list(KEEP_CLASSES)).astype(np.uint8)

    # Dilatar para no cortar bordes de baches
    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    road_mask = cv2.dilate(road_mask, kernel, iterations=2)

    return road_mask


# ── VIDEO LOOP ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO)
w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)

road_mask   = np.ones((h, w), dtype=np.uint8)
frame_count = 0
print("\nProcesando video... (Q=salir  SPACE=pausar)")

while cap.isOpened():
    ret, frame = cap.read()

    # Loop infinito
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Actualizar máscara de carretera cada N frames
    if frame_count % SEG_EVERY_N == 0:
        road_mask = get_road_mask(frame, h, w)

    # Aplicar máscara — poner negro lo que no es carretera
    filtered          = frame.copy()
    filtered[road_mask == 0] = 0

    # Detectar baches en la región de carretera
    results  = pothole_model(filtered, conf=0.35, iou=0.45, verbose=False)
    annotated = results[0].plot()

    # Overlay verde semitransparente en zona de carretera
    green_layer = annotated.copy()
    green_layer[road_mask == 1] = (
        green_layer[road_mask == 1] * 0.85 +
        np.array([0, 40, 0]) * 0.15
    ).astype(np.uint8)

    # Info en pantalla
    cv2.putText(green_layer, f"Frame: {frame_count}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    cv2.putText(green_layer, "SegFormer-B0 + YOLO11m",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    n_potholes = len(results[0].boxes)
    cv2.putText(green_layer, f"Baches: {n_potholes}",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

    writer.write(green_layer)
    cv2.imshow("Deteccion Baches - Filtro Cielo | Q=salir", green_layer)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        cv2.waitKey(0)

    frame_count += 1
    if frame_count % 50 == 0:
        print(f"  Frames procesados: {frame_count}")

cap.release()
writer.release()
cv2.destroyAllWindows()
print(f"\n✅ Video guardado en: {OUTPUT}")