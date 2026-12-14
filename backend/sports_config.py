from dataclasses import dataclass, field
import numpy as np
from backend.pitch_radar import SOCCER_PITCH_32_KEYPOINTS_NORM, resolve_sport_key


@dataclass(frozen=True)
class SportCourtConfig:
    sport_key: str
    display_name: str
    length_m: float
    width_m: float
    has_keypoint_model: bool
    keypoint_model_path: str | None
    default_homography_mode: str  # "auto_keypoints" | "manual_4point_optical_flow"
    keypoints_norm: np.ndarray | None = None
    target_classes: tuple[str, ...] = ("person", "sports ball")
    notes: str = ""


SPORTS_CONFIG: dict[str, SportCourtConfig] = {
    "football": SportCourtConfig(
        sport_key="football",
        display_name="Fotbal (Football)",
        length_m=105.0,
        width_m=68.0,
        has_keypoint_model=True,
        keypoint_model_path="models/football_pitch_keypoints.pt",
        default_homography_mode="auto_keypoints",
        keypoints_norm=SOCCER_PITCH_32_KEYPOINTS_NORM,
        target_classes=("player", "goalkeeper", "referee", "ball", "person", "sports ball"),
        notes="Sport principal de evaluare (benchmark complet + 32 keypoints FIFA).",
    ),
    "basketball": SportCourtConfig(
        sport_key="basketball",
        display_name="Baschet (Basketball)",
        length_m=28.0,
        width_m=15.0,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard FIBA (28m x 15m). Calibrare 4 puncte + Optical Flow.",
    ),
    "handball": SportCourtConfig(
        sport_key="handball",
        display_name="Handbal (Handball)",
        length_m=40.0,
        width_m=20.0,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard IHF (40m x 20m). Calibrare 4 puncte + Optical Flow.",
    ),
    "volleyball": SportCourtConfig(
        sport_key="volleyball",
        display_name="Volei (Volleyball)",
        length_m=18.0,
        width_m=9.0,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard FIVB (18m x 9m). Calibrare 4 puncte + Optical Flow.",
    ),
    "tennis": SportCourtConfig(
        sport_key="tennis",
        display_name="Tenis (Tennis)",
        length_m=23.77,
        width_m=10.97,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard ITF dublu (23.77m x 10.97m). Calibrare 4 puncte + Optical Flow.",
    ),
    "hockey": SportCourtConfig(
        sport_key="hockey",
        display_name="Hochei pe gheață (Ice Hockey)",
        length_m=60.0,
        width_m=30.0,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard IIHF (60m x 30m). Calibrare 4 puncte + Optical Flow.",
    ),
    "rugby": SportCourtConfig(
        sport_key="rugby",
        display_name="Rugby (Rugby)",
        length_m=100.0,
        width_m=70.0,
        has_keypoint_model=False,
        keypoint_model_path=None,
        default_homography_mode="manual_4point_optical_flow",
        target_classes=("person", "sports ball"),
        notes="Dimensiuni standard World Rugby (100m x 70m între buturi). Calibrare 4 puncte + Optical Flow.",
    ),
}


def get_sport_config(sport_name: str) -> SportCourtConfig:
    key = resolve_sport_key(sport_name)
    return SPORTS_CONFIG.get(key, SPORTS_CONFIG["football"])


def norm_to_meters(nx: float, ny: float, sport_name: str = "football") -> tuple[float, float]:
    cfg = get_sport_config(sport_name)
    return float(nx) * cfg.length_m, float(ny) * cfg.width_m