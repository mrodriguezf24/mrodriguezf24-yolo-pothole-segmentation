import cv2
import numpy as np
import torch
import threading
from ultralytics import YOLO
import pygame

# ── RUTAS ────────────────────────────────────────────────────────────────────
MODEL  = r"C:\Master\CV\models\yolo11m_pothole\best.pt"
VIDEO  = r"C:\Master\CV\pothole_v2\sample_video.mp4\sample_video.mp4"
OUTPUT = r"C:\Master\CV\pothole_v2\sample_video.mp4\output_v2.mp4"
AUDIO  = r"C:\Master\CV\audio.mp3"

# ── CONFIGURACIÓN LÍNEA DE CONTEO ─────────────────────────────────────────────
LINE_POSITION = 0.4  # 60% desde arriba (ajusta según necesites)

# ── INICIALIZAR AUDIO ─────────────────────────────────────────────────────────
pygame.mixer.init()
alert_sound = pygame.mixer.Sound(AUDIO)

def play_alert():
    threading.Thread(target=alert_sound.play, daemon=True).start()

# ── CARGAR YOLO11m ────────────────────────────────────────────────────────────
print("Cargando YOLO11m...")
pothole_model = YOLO(MODEL)
print("YOLO11m listo ✅")

# ── VIDEO LOOP ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO)
w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

writer = cv2.VideoWriter(
    OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
)

LINE_Y        = int(h * LINE_POSITION)
frame_count   = 0
pothole_count = 0
crossed_ids   = set()
prev_centers  = {}

print(f"Línea de conteo en Y={LINE_Y}px ({int(LINE_POSITION*100)}% del frame)")
print("Procesando video... (Q=salir  SPACE=pausar)\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # ── Detección con tracking ────────────────────────────────────────────────
    results   = pothole_model.track(
        frame, conf=0.35, iou=0.45,
        tracker="botsort.yaml", persist=True, verbose=False
    )
    annotated = results[0].plot()

    # ── Línea de conteo ───────────────────────────────────────────────────────
    line_color = (0, 255, 255)   # amarillo por defecto
    cv2.line(annotated, (0, LINE_Y), (w, LINE_Y), line_color, 2)
    cv2.putText(annotated, "LINEA DE CONTEO",
                (w // 2 - 100, LINE_Y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 2)

    # ── Lógica de cruce ───────────────────────────────────────────────────────
    flash_line = False
    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Punto central del bache
            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)

            # Cruce de línea de arriba hacia abajo
            prev_y = prev_centers.get(track_id, center_y)
            if (prev_y < LINE_Y <= center_y) and track_id not in crossed_ids:
                crossed_ids.add(track_id)
                pothole_count += 1
                flash_line = True
                play_alert()
                print(f"  🚨 Bache #{pothole_count} cruzó la línea (ID={track_id})")

            prev_centers[track_id] = center_y

    # Flash rojo en la línea al detectar cruce
    if flash_line:
        cv2.line(annotated, (0, LINE_Y), (w, LINE_Y), (0, 0, 255), 4)

    # ── HUD ───────────────────────────────────────────────────────────────────
    overlay = annotated.copy()
    cv2.rectangle(overlay, (5, 5), (260, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)

    n_frame = len(results[0].boxes) if results[0].boxes else 0
    cv2.putText(annotated, f"Baches en frame: {n_frame}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
    cv2.putText(annotated, f"Total cruzaron linea: {pothole_count}",
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(annotated, f"Frame: {frame_count}",
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    writer.write(annotated)
    cv2.imshow("Deteccion Baches v2 | Q=salir SPACE=pausa", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord(' '):
        cv2.waitKey(0)

    frame_count += 1
    if frame_count % 50 == 0:
        print(f"  Frames: {frame_count} | Baches contados: {pothole_count}")

cap.release()
writer.release()
cv2.destroyAllWindows()
pygame.mixer.quit()

print(f"\n{'='*45}")
print(f"  ✅ Video guardado: {OUTPUT}")
print(f"  🚨 Total baches que cruzaron línea: {pothole_count}")
print(f"{'='*45}")