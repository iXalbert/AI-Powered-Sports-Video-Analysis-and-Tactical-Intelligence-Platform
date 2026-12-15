import os
import sys
import shutil
import argparse
from pathlib import Path
from dotenv import load_dotenv
from roboflow import Roboflow
from ultralytics import YOLO
import numpy as np

load_dotenv()

SPORT_SEARCH_QUERIES = {
    "football": [
        ("roboflow-jvuqo", "football-field-detection-f07vi", None),  # ia ultima versiune (cea mai mare)
        ("football-field-detection", None, None),
    ],
    "basketball": [
        ("basketball-court-keypoints", None, None),
        ("basketball-court-detection", None, None),
    ],
    "handball": [
        ("handball-court-keypoints", None, None),
        ("handball-court", None, None),
    ],
    "tennis": [
        ("tennis-court-keypoints", None, None),
        ("tennis-court-detection", None, None),
    ],
    "volleyball": [
        ("volleyball-court-keypoints", None, None),
        ("volleyball-court", None, None),
    ],
    "hockey": [
        ("ice-hockey-rink-keypoints", None, None),
        ("hockey-rink", None, None),
    ],
    "rugby": [
        ("rugby-pitch-keypoints", None, None),
        ("rugby-field", None, None),
    ],
}

TARGET_MODEL_MAP = {
    "football": "models/football_pitch_keypoints.pt",
    "basketball": "models/basketball_court_keypoints.pt",
    "handball": "models/handball_court_keypoints.pt",
    "tennis": "models/tennis_court_keypoints.pt",
    "volleyball": "models/volleyball_court_keypoints.pt",
    "hockey": "models/hockey_rink_keypoints.pt",
    "rugby": "models/rugby_pitch_keypoints.pt",
}


def get_roboflow_api_key() -> str:
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        try:
            from google.colab import userdata
            api_key = (userdata.get("ROBOFLOW_API_KEY") or "").strip()
        except Exception:
            pass
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY lipsește din .env sau Colab Secrets.")
    return api_key


def find_and_download_best_dataset(rf: Roboflow, sport: str) -> str:
    """Caută și descarcă cea mai mare versiune disponibilă pe Roboflow pentru sportul cerut."""
    candidates = SPORT_SEARCH_QUERIES.get(sport, [])
    for ws, proj_name, ver_num in candidates:
        if proj_name is not None:
            try:
                project = rf.workspace(ws).project(proj_name)
                versions = project.versions()
                if not versions:
                    continue
                # Alegem versiunea cu cele mai multe imagini
                best_ver = max(versions, key=lambda v: getattr(v, "images", 0) or 0)
                if ver_num is not None:
                    best_ver = project.version(ver_num)
                print(f"📦 Descărcare {ws}/{proj_name} v{best_ver.version} ({getattr(best_ver, 'images', '?')} imagini)...")
                ds = best_ver.download("yolov8")
                return os.path.join(ds.location, "data.yaml")
            except Exception as e:
                print(f"⚠️ Nu am putut descărca {ws}/{proj_name}: {e}")

    raise RuntimeError(
        f"Nu s-a găsit automat un dataset public cu keypoints pentru '{sport}'. "
        f"Poți pasa manual calea către un data.yaml cu --data cale/catre/data.yaml"
    )


def train_sport_keypoints(
    sport: str = "football",
    data_yaml: str = None,
    base_model: str = "yolov8m-pose.pt",
    epochs: int = 150,
    imgsz: int = 960,
    batch: int = 8,
    patience: int = 35,
):
    sport = sport.lower().strip()
    if sport not in TARGET_MODEL_MAP:
        raise ValueError(f"Sport necunoscut: {sport}. Alege din: {list(TARGET_MODEL_MAP.keys())}")

    if not data_yaml:
        rf = Roboflow(api_key=get_roboflow_api_key())
        data_yaml = find_and_download_best_dataset(rf, sport)

    print(f"\n🚀 Pornire antrenare {sport.upper()} | Model: {base_model} | imgsz={imgsz} | epochs={epochs} (patience={patience})")
    model = YOLO(base_model)
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        mosaic=0.6,
        mixup=0.0,
        copy_paste=0.0,
        degrees=6.0,
        translate=0.08,
        scale=0.35,
        perspective=0.0006,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        project="runs/pose",
        name=f"{sport}_pitch_kp",
        exist_ok=True,
        patience=patience,
        verbose=True,
    )

    best_weights = Path(f"runs/pose/{sport}_pitch_kp/weights/best.pt")
    if not best_weights.exists():
        raise FileNotFoundError(f"Nu s-a găsit modelul antrenat la {best_weights}")

    os.makedirs("models", exist_ok=True)
    target_path = Path(TARGET_MODEL_MAP[sport])
    shutil.copy2(best_weights, target_path)
    print(f"✅ Model salvat cu succes la: {target_path.resolve()}")

    val_model = YOLO(str(target_path))
    pred = val_model.predict(np.zeros((imgsz, imgsz, 3), dtype=np.uint8), verbose=False)[0]
    kpt_shape = tuple(pred.keypoints.data.shape) if pred.keypoints is not None else None
    print(f"✅ Verificare tensor keypoints ({sport}): {kpt_shape}")
    return str(target_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sport", type=str, default="football", help="football, basketball, handball, tennis, volleyball, hockey, rugby")
    parser.add_argument("--data", type=str, default=None, help="Cale opțională către un data.yaml local")
    parser.add_argument("--model", type=str, default="yolov8m-pose.pt", help="Model bază (ex: yolov8m-pose.pt, yolo11m-pose.pt)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    train_sport_keypoints(
        sport=args.sport,
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
