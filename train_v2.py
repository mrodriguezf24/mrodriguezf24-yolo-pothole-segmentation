from ultralytics import YOLO
from pathlib import Path

if __name__ == '__main__':

    DATA    = r"C:\Master\CV\pothole_v2\dataset_v2\data.yaml"
    PROJECT = r"C:\Master\CV\pothole_v2\runs"
    NAME    = "pothole_yolo26_v1"

    print("=" * 55)
    print("  ENTRENAMIENTO — YOLO26n-seg + Dataset Aumentado")
    print("=" * 55)
    print(f"  Dataset : {DATA}")
    print(f"  Salida  : {PROJECT}\\{NAME}")
    print("=" * 55)

    model = YOLO("yolo26m-seg.pt")

    results = model.train(
        data        = DATA,
        epochs      = 120,
        imgsz       = 640,
        batch       = 8,
        device      = 0,
        patience    = 25,
        workers     = 2,

        # ── Optimizer ──────────────────────────────────────
        optimizer        = "auto",
        lr0              = 0.001,
        lrf              = 0.01,
        cos_lr           = True,
        warmup_epochs    = 3,
        warmup_momentum  = 0.8,
        weight_decay     = 0.0005,

        # ── Augmentation nativo YOLO ────────────────────────
        mosaic      = 1.0,
        mixup       = 0.15,
        copy_paste  = 0.3,
        degrees     = 10.0,
        fliplr      = 0.5,
        flipud      = 0.0,
        hsv_h       = 0.015,
        hsv_s       = 0.7,
        hsv_v       = 0.4,
        scale       = 0.5,
        translate   = 0.1,
        erasing     = 0.4,

        # ── Configuración ───────────────────────────────────
        amp         = True,
        plots       = True,
        save        = True,
        exist_ok    = False,
        verbose     = True,
        name        = NAME,
        project     = PROJECT,
    )

    print("\n" + "=" * 55)
    print("  ✅ Entrenamiento completado")
    print(f"  Mejor modelo : {results.save_dir}\\weights\\best.pt")
    print(f"  mAP50 (box)  : {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"  mAP50 (mask) : {results.results_dict.get('metrics/mAP50(M)', 'N/A'):.4f}")
    print("=" * 55)