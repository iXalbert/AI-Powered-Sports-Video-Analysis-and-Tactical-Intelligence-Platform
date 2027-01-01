from dataclasses import dataclass
import numpy as np
from backend.pitch_radar import (
    SOCCER_PITCH_32_KEYPOINTS_NORM,
    SPORT_KEYPOINT_REGISTRY,
    SPORT_DIMENSIONS_METERS,
    resolve_sport_key,
)


@dataclass(frozen=True)
class SportCourtConfig:
    sport_key: str
    display_name: str
    length_m: float
    width_m: float
    has_keypoint_model: bool
    keypoint_model_path: str | None
    default_homography_mode: str
    detection_model_path: str | None = None
    keypoints_norm: np.ndarray | None = None
    target_classes: tuple[str, ...] = ("person", "sports ball")
    max_active_players: int = 22
    notes: str = ""


SPORTS_CONFIG: dict[str, SportCourtConfig] = {
    "football": SportCourtConfig(
        sport_key="football",
        display_name="Fotbal (Football)",
        length_m=105.0,
        width_m=68.0,
        has_keypoint_model=True,
        keypoint_model_path="models/football_pitch_keypoints.pt",
        detection_model_path="models/football_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SOCCER_PITCH_32_KEYPOINTS_NORM,
        target_classes=("player", "goalkeeper", "referee", "ball", "person", "sports ball"),
        max_active_players=25,
        notes="32 keypoints FIFA (105m x 68m).",
    ),
    "basketball": SportCourtConfig(
        sport_key="basketball",
        display_name="Baschet (Basketball)",
        length_m=28.0,
        width_m=15.0,
        has_keypoint_model=True,
        keypoint_model_path="models/basketball_court_keypoints.pt",
        detection_model_path="models/basketball_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["basketball"]["keypoints_norm"],
        target_classes=("player", "referee", "ball", "basketball", "person", "sports ball"),
        max_active_players=13,
        notes="Dimensiuni FIBA (28m x 15m) + model AI keypoints.",
    ),
    "handball": SportCourtConfig(
        sport_key="handball",
        display_name="Handbal (Handball)",
        length_m=40.0,
        width_m=20.0,
        has_keypoint_model=True,
        keypoint_model_path="models/handball_court_keypoints.pt",
        detection_model_path="models/handball_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["handball"]["keypoints_norm"],
        target_classes=("player", "goalkeeper", "referee", "ball", "person", "sports ball"),
        max_active_players=16,
        notes="Dimensiuni IHF (40m x 20m) + model AI keypoints.",
    ),
    "volleyball": SportCourtConfig(
        sport_key="volleyball",
        display_name="Volei (Volleyball)",
        length_m=18.0,
        width_m=9.0,
        has_keypoint_model=True,
        keypoint_model_path="models/volleyball_court_keypoints.pt",
        detection_model_path="models/volleyball_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["volleyball"]["keypoints_norm"],
        max_active_players=14,
        notes="Dimensiuni FIVB (18m x 9m) + model AI keypoints.",
    ),
    "tennis": SportCourtConfig(
        sport_key="tennis",
        display_name="Tenis (Tennis)",
        length_m=23.77,
        width_m=10.97,
        has_keypoint_model=True,
        keypoint_model_path="models/tennis_court_keypoints.pt",
        detection_model_path="models/tennis_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["tennis"]["keypoints_norm"],
        max_active_players=6,
        notes="Dimensiuni ITF (23.77m x 10.97m) + model AI keypoints.",
    ),
    "hockey": SportCourtConfig(
        sport_key="hockey",
        display_name="Hochei pe gheață (Ice Hockey)",
        length_m=60.0,
        width_m=30.0,
        has_keypoint_model=True,
        keypoint_model_path="models/hockey_rink_keypoints.pt",
        detection_model_path="models/hockey_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["hockey"]["keypoints_norm"],
        max_active_players=15,
        notes="Dimensiuni IIHF (60m x 30m) + model AI keypoints.",
    ),
    "rugby": SportCourtConfig(
        sport_key="rugby",
        display_name="Rugby (Rugby)",
        length_m=100.0,
        width_m=70.0,
        has_keypoint_model=True,
        keypoint_model_path="models/rugby_pitch_keypoints.pt",
        detection_model_path="models/rugby_yolov8.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SPORT_KEYPOINT_REGISTRY["rugby"]["keypoints_norm"],
        max_active_players=32,
        notes="Dimensiuni World Rugby (100m x 70m) + model AI keypoints.",
    ),
}


def get_sport_config(sport_name: str) -> SportCourtConfig:
    key = resolve_sport_key(sport_name)
    return SPORTS_CONFIG.get(key, SPORTS_CONFIG["football"])


def norm_to_meters(nx: float, ny: float, sport_name: str = "football") -> tuple[float, float]:
    cfg = get_sport_config(sport_name)
    return float(nx) * cfg.length_m, float(ny) * cfg.width_m
