import os
import shutil
import torch
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO

load_dotenv()
api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise ValueError("Lipsește ROBOFLOW_API_KEY în .env!")

rf = Roboflow(api_key=api_key)
project = rf.workspace("flashxyz").project("jerseydetection")
dataset = project.version(1).download("yolov11")

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = YOLO("yolo11n.pt")
model.train(
    data=os.path.join(dataset.location, "data.yaml"),
    epochs=30,
    imgsz=320,
    batch=32,
    device=device,
    project="runs_jersey",
    name="jersey_num"
)

os.makedirs("models", exist_ok=True)
best_pt = os.path.join("runs_jersey", "jersey_num", "weights", "best.pt")
if not os.path.exists(best_pt):
    best_pt = os.path.join("runs", "detect", "runs_jersey", "jersey_num", "weights", "best.pt")

shutil.copy2(best_pt, "models/jersey_number.pt")
print("✅ Modelul real models/jersey_number.pt a fost salvat!")