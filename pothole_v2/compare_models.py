import cv2
import numpy as np
import torch
import threading
from ultralytics import YOLO
import pygame

# ── RUTAS ────────────────────────────────────────────────────────────────────
MODEL_YOLO11m = r"C:\Master\CV\models\yolo11m_pothole\best.pt"
MODEL_YOLO26n = r"C:\Master\CV\pothole_v2\runs\pothole_yolo26_v1\weights\best.pt"
MODEL_YOLO26m = r"C:\Master\CV\pothole_v2\runs\pothole_yolo26_v1-2\weights\best.pt"
VIDEO         = r"C:\Master\CV\pothole_v2\sample_video.mp4\sample_video.mp4"
OUTPUT_11m    = r"C:\Master\CV\pothole_v2\sample_video.mp4\output_yolo11m.mp4"
OUTPUT_26n    = r"C:\Master\CV\pothole_v2\sample_video.mp4\output_yolo26n.mp4"
OUTPUT_26m    = r"C:\Master\CV\pothole_v2\sample_video.mp4\output_yolo26m.mp4"
AUDIO         = r"C:\Master\CV\audio.mp3"

LINE_POSITION = 0.4

# ── AUDIO ─────────────────────────────────────────────────────────────────────
pygame.mixer.init()
alert_sound = pygame.mixer.Sound(AUDIO)

def play_alert():
    threading.Thread(target=alert_sound.play, daemon=True).start()

# ── CARGAR MODELOS ────────────────────────────────────────────────────────────
print("Cargando modelos...")
models = {
    "YOLO11m": YOLO(MODEL_YOLO11m),
    "YOLO26n": YOLO(MODEL_YOLO26n),
    "YOLO26m": YOLO(MODEL_YOLO26m),
}
print("✅ Los 3 modelos listos")

# ── CONFIGURACIÓN VIDEO ───────────────────────────────────────────────────────
cap_probe = cv2.VideoCapture(VIDEO)
w   = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap_probe.get(cv2.CAP_PROP_FPS)
cap_probe.release()

writers = {
    "YOLO11m": cv2.VideoWriter(OUTPUT_11m, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)),
    "YOLO26n": cv2.VideoWriter(OUTPUT_26n, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)),
    "YOLO26m": cv2.VideoWriter(OUTPUT_26m, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)),
}

LINE_Y = int(h * LINE_POSITION)

counters     = {"YOLO11m": 0, "YOLO26n": 0, "YOLO26m": 0}
crossed_ids  = {"YOLO11m": set(), "YOLO26n": set(), "YOLO26m": set()}
prev_centers = {"YOLO11m": {}, "YOLO26n": {}, "YOLO26m": {}}

COLORS = {
    "YOLO11m": (255, 100,   0),
    "YOLO26n": (  0, 200, 100),
    "YOLO26m": (  0, 100, 255),
}

MODEL_ORDER = ["YOLO11m", "YOLO26n", "YOLO26m"]


def process_model(frame, model_name, model, frame_count):
    results   = model.track(
        frame, conf=0.35, iou=0.45,
        tracker="botsort.yaml", persist=True, verbose=False
    )
    annotated = results[0].plot()
    color     = COLORS[model_name]
    flash     = False

    cv2.line(annotated, (0, LINE_Y), (w, LINE_Y), (0, 255, 255), 2)
    cv2.putText(annotated, "LINEA DE CONTEO",
                (w // 2 - 100, LINE_Y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)

            prev_y = prev_centers[model_name].get(track_id, center_y)
            if (prev_y < LINE_Y <= center_y) and \
               track_id not in crossed_ids[model_name]:
                crossed_ids[model_name].add(track_id)
                counters[model_name] += 1
                flash = True
                play_alert()
                print(f"  🚨 [{model_name}] Bache #{counters[model_name]} "
                      f"cruzó línea (ID={track_id})")

            prev_centers[model_name][track_id] = center_y

    if flash:
        cv2.line(annotated, (0, LINE_Y), (w, LINE_Y), (0, 0, 255), 4)

    # HUD
    overlay = annotated.copy()
    cv2.rectangle(overlay, (5, 5), (w - 5, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, annotated)

    cv2.putText(annotated, model_name,
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    n_frame = len(results[0].boxes) if results[0].boxes else 0
    cv2.putText(annotated, f"En frame : {n_frame}",
                (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
    cv2.putText(annotated, f"Cruzaron : {counters[model_name]}",
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    cv2.putText(annotated, f"Frame: {frame_count}",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), color, 3)

    return annotated


def run_model_loop(name, model, writer):
    """Procesa el video completo para un modelo. Devuelve True si el usuario quiso salir."""
    win = f"{name} | Q=salir SPACE=pausa"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.moveWindow(win, 100, 50)
    cv2.resizeWindow(win, 640, 480)

    cap = cv2.VideoCapture(VIDEO)
    frame_count = 0
    user_quit = False

    print(f"\n▶  [{name}] Iniciando... (Q=salir SPACE=pausa)")

    while True:
        ret, frame = cap.read()
        if not ret:
            # fin del video — espera una tecla antes de cerrar
            print(f"  [{name}] Video terminado. Presiona cualquier tecla para continuar...")
            cv2.waitKey(0)
            break

        annotated = process_model(frame, name, model, frame_count)
        writer.write(annotated)
        cv2.imshow(win, annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            user_quit = True
            break
        elif key == ord(' '):
            cv2.waitKey(0)

        frame_count += 1
        if frame_count % 50 == 0:
            print(f"  [{name}] Frame {frame_count} | Baches: {counters[name]}")

    cap.release()
    cv2.destroyWindow(win)
    return user_quit


# ── LOOP SECUENCIAL ───────────────────────────────────────────────────────────
for name in MODEL_ORDER:
    quit_all = run_model_loop(name, models[name], writers[name])
    writers[name].release()
    if quit_all:
        print("  ⏹ Salida anticipada por el usuario.")
        # liberar writers restantes
        for remaining in MODEL_ORDER[MODEL_ORDER.index(name) + 1:]:
            writers[remaining].release()
        break

cv2.destroyAllWindows()
pygame.mixer.quit()

print(f"\n{'='*50}")
print(f"  ✅ Videos guardados:")
print(f"     {OUTPUT_11m}")
print(f"     {OUTPUT_26n}")
print(f"     {OUTPUT_26m}")
print(f"  {'Modelo':<12} {'Baches contados':>15}")
print(f"  {'-'*30}")
for name, count in counters.items():
    print(f"  {name:<12} {count:>15}")
print(f"{'='*50}")
