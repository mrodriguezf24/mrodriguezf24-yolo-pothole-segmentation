import os
from roboflow import Roboflow

os.makedirs(r"C:\Master\CV\pothole_v2\dataset", exist_ok=True)
os.chdir(r"C:\Master\CV\pothole_v2\dataset")

rf      = Roboflow(api_key="kKkQZSzMOW2kMM3p9WLY")
project = rf.workspace("miguel-angel-rodriguez-flores").project("potholes-and-roads-instance-segmentation")
dataset = project.version(5).download("yolov11")

print(f"\n✅ Dataset descargado en: {dataset.location}")