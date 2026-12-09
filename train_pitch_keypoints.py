import os
import shutil
import torch
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO

load_dotenv()  # Încarcă variabilele din fișierul local .env

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise ValueError(
        "Lipsește ROBOFLOW_API_KEY! Adaugă ROBOFLOW_API_KEY=cheia_ta în fișierul local .env."
    )

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("roboflow-jvuqo").project("football-field-detection-f07vi")
version = project.version(15)
dataset = version.download("yolov8")

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"🚀 Pornire antrenare YOLOv8n-pose pe dispozitivul: {device.upper()}")

model = YOLO("yolov8n-pose.pt")
model.train(
    data=os.path.join(dataset.location, "data.yaml"),
    epochs=50,
    imgsz=640,
    batch=16,
    device=device,
    project="runs_pitch",
    name="pitch_keypoints_32"
)

os.makedirs("models", exist_ok=True)
best_weights = os.path.join("runs_pitch", "pitch_keypoints_32", "weights", "best.pt")
target_path = os.path.join("models", "football_pitch_keypoints.pt")

if os.path.exists(best_weights):
    shutil.copy2(best_weights, target_path)
    print(f"✅ Model antrenat și salvat la: {target_path}")