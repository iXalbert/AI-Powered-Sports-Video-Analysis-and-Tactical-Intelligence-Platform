import os
import shutil
import urllib.request

os.makedirs("models", exist_ok=True)

# 1. Modelul de detecție jucători / portari / arbitri / minge
players_path = os.path.join("models", "football_yolov8.pt")
if not os.path.exists(players_path):
    urllib.request.urlretrieve(
        "https://huggingface.co/uisikdag/yolo-v8-football-players-detection/resolve/main/best.pt",
        players_path
    )
    print("✅ football_yolov8.pt descărcat.")
else:
    print("ℹ️ football_yolov8.pt există deja.")

# 2. Modelul de detecție 32 keypoints teren (Roboflow Sports)
kp_path = os.path.join("models", "football_pitch_keypoints.pt")
API_KEY = "PUNE_CHEIA_TA_ROBOFLOW_AICI"

if not os.path.exists(kp_path):
    if API_KEY == "PUNE_CHEIA_TA_ROBOFLOW_AICI":
        print("⚠️ Setează ROBOFLOW_API_KEY în download_models.py pentru a descărca modelul de keypoints.")
    else:
        from roboflow import Roboflow
        rf = Roboflow(api_key=API_KEY)
        project = rf.workspace("roboflow-jvuqo").project("football-field-detection-f07vi")
        version = project.version(15)
        dataset = version.download("yolov8")
        print(f"✅ Dataset descărcat în {dataset.location}. Poți antrena cu:")
        print(f"yolo pose train data={dataset.location}/data.yaml model=yolov8n-pose.pt epochs=50 imgsz=640")