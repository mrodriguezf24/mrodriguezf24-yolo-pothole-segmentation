import os
import shutil
import random
from pathlib import Path

DATASET_PATH = r"C:\Master\CV\pothole_v2\dataset\Potholes and Roads Instance Segmentation.yolo26"

TRAIN_RATIO = 0.80
VALID_RATIO = 0.15
TEST_RATIO  = 0.05

random.seed(42)

src_images = Path(DATASET_PATH) / "train" / "images"
src_labels = Path(DATASET_PATH) / "train" / "labels"

# Mover train a carpeta temporal
tmp_images = Path(DATASET_PATH) / "_tmp" / "images"
tmp_labels = Path(DATASET_PATH) / "_tmp" / "labels"
tmp_images.mkdir(parents=True, exist_ok=True)
tmp_labels.mkdir(parents=True, exist_ok=True)

shutil.copytree(src_images, tmp_images, dirs_exist_ok=True)
shutil.copytree(src_labels, tmp_labels, dirs_exist_ok=True)

images = sorted(list(tmp_images.glob("*.jpg")) +
                list(tmp_images.glob("*.jpeg")) +
                list(tmp_images.glob("*.png")))

random.shuffle(images)

n_total = len(images)
n_train = int(n_total * TRAIN_RATIO)
n_valid = int(n_total * VALID_RATIO)

splits = {
    "train": images[:n_train],
    "valid": images[n_train:n_train + n_valid],
    "test":  images[n_train + n_valid:]
}

print(f"Total imágenes : {n_total}")
print(f"Train          : {len(splits['train'])}")
print(f"Valid          : {len(splits['valid'])}")
print(f"Test           : {len(splits['test'])}")

# Limpiar carpetas destino
for split_name in ["train", "valid", "test"]:
    shutil.rmtree(Path(DATASET_PATH) / split_name, ignore_errors=True)

# Copiar desde temporal a destino final
for split_name, split_images in splits.items():
    img_dst = Path(DATASET_PATH) / split_name / "images"
    lbl_dst = Path(DATASET_PATH) / split_name / "labels"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)

    for img_path in split_images:
        lbl_path = tmp_labels / (img_path.stem + ".txt")
        shutil.copy(img_path, img_dst / img_path.name)
        if lbl_path.exists():
            shutil.copy(lbl_path, lbl_dst / lbl_path.name)

# Limpiar temporal
shutil.rmtree(Path(DATASET_PATH) / "_tmp")

print("\n✅ Dataset dividido correctamente.")