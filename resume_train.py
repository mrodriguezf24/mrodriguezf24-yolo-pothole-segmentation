from ultralytics import YOLO

if __name__ == '__main__':
    # Reanudar desde el último checkpoint guardado
    model = YOLO(r"C:\Master\CV\pothole_v2\runs\pothole_yolo26_v1-2\weights\last.pt")

    results = model.train(
        resume=True   # ← esto es todo lo que necesitas
    )

    print(f"\n✅ Entrenamiento reanudado y completado")
    print(f"Mejor modelo: {results.save_dir}\\weights\\best.pt")