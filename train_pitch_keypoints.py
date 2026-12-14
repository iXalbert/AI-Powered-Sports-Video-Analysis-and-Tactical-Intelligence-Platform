import os
import shutil
from pathlib import Path
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO
import numpy as np

load_dotenv()

def get_roboflow_api_key() -> str:
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        try:
            from google.colab import userdata
            api_key = (userdata.get("ROBOFLOW_API_KEY") or "").strip()
        except Exception:
            pass
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY lipseste. Seteaza variabila de mediu ROBOFLOW_API_KEY in .env sau in Colab Secrets."
        )
    return api_key

def train_pitch_model(epochs: int = 80, imgsz: int = 640, batch: int = 16):
    api_key = get_roboflow_api_key()
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("roboflow-jvuqo").project("football-field-detection-f07vi")
    version = project.version(15)
    dataset = version.download("yolov8")

    data_yaml = os.path.join(dataset.location, "data.yaml")
    print(f"Dataset descarcat in: {dataset.location}")

    model = YOLO("yolov8n-pose.pt")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=5.0,
        scale=0.25,
        project="runs/pose",
        name="football_pitch_32kp",
        exist_ok=True,
        patience=20,
        verbose=True,
    )

    best_weights = Path("runs/pose/football_pitch_32kp/weights/best.pt")
    if not best_weights.exists():
        raise FileNotFoundError(f"Nu s-a gasit fisierul antrenat la {best_weights}")

    os.makedirs("models", exist_ok=True)
    target_path = Path("models/football_pitch_keypoints.pt")
    shutil.copy2(best_weights, target_path)
    print(f"Model salvat cu succes la: {target_path.resolve()}")

    val_model = YOLO(str(target_path))
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
    pred = val_model.predict(dummy_img, verbose=False)[0]
    kpt_shape = tuple(pred.keypoints.data.shape) if pred.keypoints is not None else None
    print(f"Verificare tensor iesire keypoints (dummy): {kpt_shape}")
    return str(target_path)

if __name__ == "__main__":
    train_pitch_model(epochs=80, imgsz=640, batch=16)