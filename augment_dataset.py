import cv2
import shutil
import numpy as np
import albumentations as A
from pathlib import Path

# ── RUTAS ────────────────────────────────────────────────────────────────────
SRC_DIR    = r"C:\Master\CV\pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26"
DST_DIR    = r"C:\Master\CV\pothole_v2\dataset_v2"
MULTIPLIER = 3  # 3 versiones aumentadas + 1 original = x4

# ── PIPELINE DE AUGMENTACIÓN ─────────────────────────────────────────────────
augment_pipeline = A.Compose([
    A.RandomRain(slant_range=(-10, 10),
                 drop_length=15, drop_width=1,
                 drop_color=(200, 200, 200),
                 blur_value=3,
                 brightness_coefficient=0.9, p=0.3),
    A.RandomFog(fog_coef_range=(0.1, 0.3),
                alpha_coef=0.1, p=0.2),
    A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5),
                     angle_range=(0, 1), p=0.15),
    A.RandomBrightnessContrast(brightness_limit=0.3,
                               contrast_limit=0.3, p=0.5),
    A.HueSaturationValue(hue_shift_limit=15,
                         sat_shift_limit=30,
                         val_shift_limit=20, p=0.4),
    A.GaussNoise(std_range=(0.05, 0.1), p=0.3),
    A.MotionBlur(blur_limit=7, p=0.2),
    A.ImageCompression(quality_range=(70, 100), p=0.2),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=10, p=0.3),
    A.Perspective(scale=(0.05, 0.1), p=0.3),
    A.RandomScale(scale_limit=0.2, p=0.3),
])


def read_yolo_labels(label_path):
    if not label_path.exists():
        return []
    with open(label_path, 'r') as f:
        return f.read().strip().splitlines()


def augment_split(split_name):
    src_img = Path(SRC_DIR) / split_name / "images"
    src_lbl = Path(SRC_DIR) / split_name / "labels"
    dst_img = Path(DST_DIR) / split_name / "images"
    dst_lbl = Path(DST_DIR) / split_name / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(list(src_img.glob("*.jpg")) +
                    list(src_img.glob("*.jpeg")) +
                    list(src_img.glob("*.png")))

    if not images:
        print(f"  ⚠️  No se encontraron imágenes en {src_img}")
        return

    print(f"\n[{split_name}] {len(images)} originales "
          f"→ ~{len(images) * (MULTIPLIER + 1)} con augmentation")

    for idx, img_path in enumerate(images):
        lbl_path = src_lbl / (img_path.stem + ".txt")
        labels   = read_yolo_labels(lbl_path)

        # Copiar original
        shutil.copy(img_path, dst_img / img_path.name)
        if labels:
            with open(dst_lbl / (img_path.stem + ".txt"), 'w') as f:
                f.write("\n".join(labels))

        # Generar versiones aumentadas
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for i in range(MULTIPLIER):
            try:
                aug    = augment_pipeline(image=img_rgb)
                result = cv2.cvtColor(aug['image'], cv2.COLOR_RGB2BGR)

                aug_name = f"{img_path.stem}_aug{i}"
                cv2.imwrite(str(dst_img / f"{aug_name}.jpg"), result,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                if labels:
                    with open(dst_lbl / f"{aug_name}.txt", 'w') as f:
                        f.write("\n".join(labels))

            except Exception as e:
                print(f"  ⚠️  Error en {img_path.name} aug{i}: {e}")

        if (idx + 1) % 100 == 0:
            print(f"  Procesadas {idx + 1}/{len(images)}...")

    total = len(list(dst_img.glob("*.jpg"))) + len(list(dst_img.glob("*.png")))
    print(f"  ✅ [{split_name}] Total final: {total} imágenes")


if __name__ == '__main__':
    print("=" * 55)
    print("  DATA AUGMENTATION — Pothole Segmentation v2")
    print("=" * 55)

    for split in ["train", "valid", "test"]:
        augment_split(split)

    # Generar data.yaml
    yaml_content = (
        f"train: {DST_DIR}\\train\\images\n"
        f"val: {DST_DIR}\\valid\\images\n"
        f"test: {DST_DIR}\\test\\images\n\n"
        f"nc: 2\n"
        f"names: ['pothole', 'road']\n"
    )
    yaml_path = Path(DST_DIR) / "data.yaml"
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print("\n" + "=" * 55)
    print("  ✅ Augmentation completado")
    print(f"  📄 data.yaml → {yaml_path}")
    print("=" * 55)