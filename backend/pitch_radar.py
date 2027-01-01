import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO


SUPPORTED_SPORTS = [
    "Fotbal (Football)",
    "Baschet (Basketball)",
    "Handbal (Handball)",
    "Volei (Volleyball)",
    "Tenis (Tennis)",
    "Rugby (Rugby)",
    "Hochei pe gheață (Ice Hockey)",
    "Tenis de masă / Badminton"
]

# Dimensiuni reale în metri (lungime, lățime) pentru fiecare sport suportat
SPORT_DIMENSIONS_METERS = {
    "football": (105.0, 68.0),
    "basketball": (28.0, 15.0),
    "handball": (40.0, 20.0),
    "volleyball": (18.0, 9.0),
    "tennis": (23.77, 10.97),
    "hockey": (60.0, 30.0),
    "rugby": (100.0, 70.0),
}

# Coordonate normalizate [0..1, 0..1] exacte pentru dataset-ul Roboflow football-field-detection-f07vi (32 keypoints)
SOCCER_PITCH_32_KEYPOINTS_NORM = np.float32([
    [0.0000, 0.0000],   # 0: Colț stânga-sus teren
    [0.0000, 0.2035],   # 1: Exterior stânga-sus careu 16m
    [0.0000, 0.3653],   # 2: Exterior stânga-sus careu 6m
    [0.0000, 0.6347],   # 3: Exterior stânga-jos careu 6m
    [0.0000, 0.7965],   # 4: Exterior stânga-jos careu 16m
    [0.0000, 1.0000],   # 5: Colț stânga-jos teren
    [0.0524, 0.3653],   # 6: Interior stânga-sus careu 6m
    [0.0524, 0.6347],   # 7: Interior stânga-jos careu 6m
    [0.1048, 0.5000],   # 8: Punct penalty stânga (11m)
    [0.1571, 0.2035],   # 9: Interior stânga-sus careu 16m
    [0.1571, 0.3924],   # 10: Intersecție arc 16m sus stânga
    [0.1571, 0.6076],   # 11: Intersecție arc 16m jos stânga
    [0.1571, 0.7965],   # 12: Interior stânga-jos careu 16m
    [0.5000, 0.0000],   # 13: Linie mediană sus
    [0.5000, 0.3654],   # 14: Cerc median sus
    [0.5000, 0.6346],   # 15: Cerc median jos
    [0.5000, 1.0000],   # 16: Linie mediană jos
    [0.8429, 0.2035],   # 17: Interior dreapta-sus careu 16m
    [0.8429, 0.3924],   # 18: Intersecție arc 16m sus dreapta
    [0.8429, 0.6076],   # 19: Intersecție arc 16m jos dreapta
    [0.8429, 0.7965],   # 20: Interior dreapta-jos careu 16m
    [0.8952, 0.5000],   # 21: Punct penalty dreapta (11m)
    [0.9476, 0.3653],   # 22: Interior dreapta-sus careu 6m
    [0.9476, 0.6347],   # 23: Interior dreapta-jos careu 6m
    [1.0000, 0.0000],   # 24: Colț dreapta-sus teren
    [1.0000, 0.2035],   # 25: Exterior dreapta-sus careu 16m
    [1.0000, 0.3653],   # 26: Exterior dreapta-sus careu 6m
    [1.0000, 0.6347],   # 27: Exterior dreapta-jos careu 6m
    [1.0000, 0.7965],   # 28: Exterior dreapta-jos careu 16m
    [1.0000, 1.0000],   # 29: Colț dreapta-jos teren
    [0.4129, 0.5000],   # 30: Cerc median extremitate stânga
    [0.5871, 0.5000],   # 31: Cerc median extremitate dreapta
])

from generate_synthetic_courts import COURT_KEYPOINTS_NORM

SPORT_KEYPOINT_REGISTRY = {
    "football": {
        "model_path": "models/football_pitch_keypoints.pt",
        "keypoints_norm": SOCCER_PITCH_32_KEYPOINTS_NORM,
    },
    "basketball": {"model_path": "models/basketball_court_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["basketball"]},
    "tennis": {"model_path": "models/tennis_court_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["tennis"]},
    "handball": {"model_path": "models/handball_court_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["handball"]},
    "volleyball": {"model_path": "models/volleyball_court_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["volleyball"]},
    "hockey": {"model_path": "models/hockey_rink_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["hockey"]},
    "rugby": {"model_path": "models/rugby_pitch_keypoints.pt", "keypoints_norm": COURT_KEYPOINTS_NORM["rugby"]},
}


def resolve_sport_key(sport: str) -> str:
    s = sport.lower()
    if "baschet" in s or "basketball" in s:
        return "basketball"
    if "handbal" in s or "handball" in s:
        return "handball"
    if "volei" in s or "volleyball" in s:
        return "volleyball"
    if "tenis" in s or "tennis" in s or "badminton" in s:
        return "tennis"
    if "hochei" in s or "hockey" in s:
        return "hockey"
    if "rugby" in s:
        return "rugby"
    return "football"


class PitchHomographyMapper:
    """
    Transformă coordonatele pixel din perspectiva camerei TV în coordonate normalizate 2D [0..1, 0..1]
    pe terenul de joc folosind o matrice de homografie H (3x3).
    """
    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        top_left_pct: tuple[float, float] = (18.0, 22.0),
        top_right_pct: tuple[float, float] = (82.0, 22.0),
        bottom_right_pct: tuple[float, float] = (98.0, 94.0),
        bottom_left_pct: tuple[float, float] = (2.0, 94.0),
        dst_x_range: tuple[float, float] = (0.0, 1.0),
        dst_y_range: tuple[float, float] = (0.0, 1.0),
    ):
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.src_corners = np.float32([
            [frame_w * (top_left_pct[0] / 100.0), frame_h * (top_left_pct[1] / 100.0)],
            [frame_w * (top_right_pct[0] / 100.0), frame_h * (top_right_pct[1] / 100.0)],
            [frame_w * (bottom_right_pct[0] / 100.0), frame_h * (bottom_right_pct[1] / 100.0)],
            [frame_w * (bottom_left_pct[0] / 100.0), frame_h * (bottom_left_pct[1] / 100.0)],
        ])
        x0, x1 = dst_x_range
        y0, y1 = dst_y_range
        self.dst_corners = np.float32([
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1]
        ])
        self.H = cv2.getPerspectiveTransform(self.src_corners, self.dst_corners)
        self.method_used = "static_4point"

        # Statistici de calitate per sesiune (Task 1C)
        self.total_tactical_frames = 0
        self.valid_homography_frames = 0
        self.reprojection_errors_px: list[float] = []
        self.total_mapped_players = 0
        self.inside_pitch_players = 0

    def update_from_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int | None = None,
        player_boxes: np.ndarray | None = None
    ) -> list[tuple[int, int]]:
        self.total_tactical_frames += 1
        self.valid_homography_frames += 1
        return []

    def map_point_raw(self, px: float, py: float) -> tuple[float, float]:
        pt = np.array([[[px, py]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(mapped[0]), float(mapped[1])

    def map_point(self, px: float, py: float) -> tuple[float, float]:
        rx, ry = self.map_point_raw(px, py)
        self.total_mapped_players += 1
        if -0.02 <= rx <= 1.02 and -0.02 <= ry <= 1.02:
            self.inside_pitch_players += 1
        nx = float(np.clip(rx, 0.0, 1.0))
        ny = float(np.clip(ry, 0.0, 1.0))
        return nx, ny

    def is_inside_court(self, px: float, py: float, margin_norm_x: float = 0.04, margin_norm_y: float = 0.05) -> bool:
        """Verifică dacă picioarele jucătorului sunt pe teren (exclude spectatorii și banca de rezerve)."""
        rx, ry = self.map_point_raw(px, py)
        return (-margin_norm_x <= rx <= 1.0 + margin_norm_x) and (-margin_norm_y <= ry <= 1.0 + margin_norm_y)

    def get_quality_metrics(self) -> dict:
        valid_pct = round((self.valid_homography_frames / max(1, self.total_tactical_frames)) * 100.0, 1)
        inside_pct = round((self.inside_pitch_players / max(1, self.total_mapped_players)) * 100.0, 1)
        mean_err = round(float(np.mean(self.reprojection_errors_px)), 2) if self.reprojection_errors_px else None
        return {
            "homography_method": self.method_used,
            "valid_homography_pct": valid_pct,
            "mean_reprojection_error_px": mean_err,
            "players_inside_pitch_pct": inside_pct,
            "tactical_frames_evaluated": self.total_tactical_frames,
        }


class InteractiveOpticalFlowMapper(PitchHomographyMapper):
    """
    Calibrare exactă în 4 puncte la orice secundă (calib_frame_idx) — chiar dacă începutul
    videoclipului este un prim-plan cu un jucător.
    Urmărește strict textura statică a terenului (excluzând jucătorii) și propagă homografia
    atât înainte, cât și înapoi în timp, aplicând efectiv matricea precalculată pe fiecare cadru.
    """
    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        top_left_pct: tuple[float, float] = (18.0, 22.0),
        top_right_pct: tuple[float, float] = (82.0, 22.0),
        bottom_right_pct: tuple[float, float] = (98.0, 94.0),
        bottom_left_pct: tuple[float, float] = (2.0, 94.0),
        dst_x_range: tuple[float, float] = (0.0, 1.0),
        dst_y_range: tuple[float, float] = (0.0, 1.0),
        track_camera_motion: bool = True,
        calib_frame_idx: int = 0,
    ):
        super().__init__(
            frame_w=frame_w,
            frame_h=frame_h,
            top_left_pct=top_left_pct,
            top_right_pct=top_right_pct,
            bottom_right_pct=bottom_right_pct,
            bottom_left_pct=bottom_left_pct,
            dst_x_range=dst_x_range,
            dst_y_range=dst_y_range,
        )
        self.track_camera_motion = track_camera_motion
        self.calib_frame_idx = calib_frame_idx
        self.H_anchor = self.H.copy()
        self.anchor_corners = self.src_corners.copy()
        self.prev_gray = None
        self.current_corners = self.src_corners.copy()
        self.precomputed_H: dict[int, np.ndarray] = {}
        self.method_used = "manual_4point_optical_flow" if track_camera_motion else "manual_4point_static"

    def _build_static_pitch_mask(self, gray: np.ndarray, player_boxes: np.ndarray | None = None) -> np.ndarray:
        mask = np.zeros_like(gray)
        h, w = gray.shape
        mask[int(h * 0.14):int(h * 0.96), int(w * 0.03):int(w * 0.97)] = 255
        if player_boxes is not None and len(player_boxes) > 0:
            sx = w / float(self.frame_w)
            sy = h / float(self.frame_h)
            for box in player_boxes:
                x1 = int(box[0] * sx) - 8
                y1 = int(box[1] * sy) - 8
                x2 = int(box[2] * sx) + 8
                y2 = int(box[3] * sy) + 8
                cv2.rectangle(mask, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), 0, -1)
        return mask

    def _build_line_feature_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        white_lines = cv2.inRange(hsv, (0, 0, 165), (180, 75, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dilated_lines = cv2.dilate(white_lines, kernel, iterations=2)

        roi = np.zeros_like(dilated_lines)
        h, w = dilated_lines.shape
        roi[int(h * 0.14):int(h * 0.96), int(w * 0.03):int(w * 0.97)] = 255
        return cv2.bitwise_and(dilated_lines, roi)

    def _step_optical_flow(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        corners: np.ndarray,
        mask: np.ndarray
    ) -> np.ndarray:
        feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.02, minDistance=14, mask=mask)
        if feats is None or len(feats) < 8:
            fallback_mask = np.zeros_like(prev_gray)
            h, w = prev_gray.shape
            fallback_mask[int(h * 0.14):int(h * 0.96), int(w * 0.03):int(w * 0.97)] = 255
            feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.02, minDistance=14, mask=fallback_mask)
        if feats is None or len(feats) < 8:
            return corners

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, feats, None, winSize=(21, 21), maxLevel=3)
        if next_pts is None or status is None:
            return corners
        good_old = feats[status.flatten() == 1]
        good_new = next_pts[status.flatten() == 1]
        if len(good_old) < 8:
            return corners

        M_aff, _ = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M_aff is None:
            return corners
        scale = float(np.hypot(M_aff[0, 0], M_aff[1, 0]))
        if not (0.90 <= scale <= 1.11):
            return corners
        moved = cv2.transform(corners.reshape(-1, 1, 2), M_aff).reshape(-1, 2)
        return moved.astype(np.float32)

    def precompute_bidirectional(self, video_path: str, start_frame: int, end_frame: int, stride: int):
        if not self.track_camera_motion:
            return

        anchor = min(max(start_frame, self.calib_frame_idx), max(start_frame, end_frame - 1))
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return

        sampled_gray: dict[int, np.ndarray] = {}
        sampled_mask: dict[int, np.ndarray] = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        scale_x = 480.0 / float(self.frame_w)
        new_h = max(160, int(self.frame_h * scale_x))

        for f_idx in range(start_frame, end_frame):
            ret, frm = cap.read()
            if not ret:
                break
            if (f_idx - start_frame) % stride == 0 or f_idx == anchor:
                small_bgr = cv2.resize(frm, (480, new_h), interpolation=cv2.INTER_AREA)
                sampled_gray[f_idx] = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
                sampled_mask[f_idx] = self._build_line_feature_mask(small_bgr)
        cap.release()

        if not sampled_gray:
            return

        anchor_key = min(sampled_gray.keys(), key=lambda k: abs(k - anchor))
        sorted_keys = sorted(sampled_gray.keys())
        anchor_pos = sorted_keys.index(anchor_key)

        self.precomputed_H[anchor_key] = self.H_anchor.copy()
        scaled_anchor_corners = self.anchor_corners * np.float32([scale_x, new_h / float(self.frame_h)])
        inv_scale = np.float32([1.0 / scale_x, float(self.frame_h) / new_h])

        # 1. Propagare ÎNAINTE: anchor -> end
        curr_gray = sampled_gray[anchor_key]
        curr_mask = sampled_mask[anchor_key]
        curr_corners = scaled_anchor_corners.copy()
        for k in sorted_keys[anchor_pos + 1:]:
            nxt_gray = sampled_gray[k]
            curr_corners = self._step_optical_flow(curr_gray, nxt_gray, curr_corners, curr_mask)
            full_corners = (curr_corners * inv_scale).astype(np.float32)
            self.precomputed_H[k] = cv2.getPerspectiveTransform(full_corners, self.dst_corners)
            curr_gray = nxt_gray
            curr_mask = sampled_mask[k]

        # 2. Propagare ÎNAPOI: anchor -> start
        curr_gray = sampled_gray[anchor_key]
        curr_mask = sampled_mask[anchor_key]
        curr_corners = scaled_anchor_corners.copy()
        for k in reversed(sorted_keys[:anchor_pos]):
            prev_g = sampled_gray[k]
            curr_corners = self._step_optical_flow(curr_gray, prev_g, curr_corners, curr_mask)
            full_corners = (curr_corners * inv_scale).astype(np.float32)
            self.precomputed_H[k] = cv2.getPerspectiveTransform(full_corners, self.dst_corners)
            curr_gray = prev_g
            curr_mask = sampled_mask[k]

    def update_from_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int | None = None,
        player_boxes: np.ndarray | None = None
    ) -> list[tuple[int, int]]:
        self.total_tactical_frames += 1
        if not self.track_camera_motion:
            self.H = self.H_anchor.copy()
            self.valid_homography_frames += 1
            return []

        # 1. Folosim matricea precalculată bidirecțional pentru frame_idx
        if frame_idx is not None and self.precomputed_H:
            nearest_k = min(self.precomputed_H.keys(), key=lambda k: abs(k - frame_idx))
            if abs(nearest_k - frame_idx) <= 5:
                self.H = self.precomputed_H[nearest_k].copy()
                self.valid_homography_frames += 1
                return []

        # 2. Fallback online Optical Flow cu mascarea jucătorilor
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None:
            mask = self._build_static_pitch_mask(self.prev_gray, player_boxes)
            self.current_corners = self._step_optical_flow(self.prev_gray, gray, self.current_corners, mask)
            self.H = cv2.getPerspectiveTransform(self.current_corners, self.dst_corners)
        self.prev_gray = gray
        self.valid_homography_frames += 1
        return []


class AutoPitchHomographyMapper(PitchHomographyMapper):
    """
    Calculează dinamic matricea de homografie H multi-sport cadru-cu-cadru folosind:
    1) Modelul YOLOv8-pose specific sportului (din SPORT_KEYPOINT_REGISTRY) + RANSAC + filtrare eroare reproiecție + EMA.
    2) Fallback online Optical Flow din ultima homografie validă atunci când unele marcaje ies temporar din cadru.
    3) Fallback geometric adaptat suprafeței de joc (când modelul .pt de keypoints nu este disponibil).
    """
    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        sport: str = "Fotbal (Football)",
        keypoint_model_path: str | None = None,
        device: str = "cpu",
        conf_threshold: float = 0.28,
        ema_alpha: float = 0.55,
        max_reproj_error_px: float = 14.0,
        **fallback_kwargs
    ):
        super().__init__(frame_w=frame_w, frame_h=frame_h, **fallback_kwargs)
        self.sport_key = resolve_sport_key(sport)
        self.sport = sport.lower()
        self.device = device
        self.conf_threshold = conf_threshold
        self.ema_alpha = ema_alpha
        self.max_reproj_error_px = max_reproj_error_px
        self.has_dynamic_lock = False
        self.last_valid_H = self.H.copy()
        self.prev_gray_flow = None

        reg = SPORT_KEYPOINT_REGISTRY.get(self.sport_key, {})
        model_path = keypoint_model_path or reg.get("model_path", "")
        self.target_keypoints_norm = reg.get("keypoints_norm")
        self.pitch_length_m, self.pitch_width_m = SPORT_DIMENSIONS_METERS.get(self.sport_key, (105.0, 68.0))

        self.kp_model = (
            YOLO(model_path)
            if (
                model_path
                and self.target_keypoints_norm is not None
                and os.path.exists(model_path)
                and os.path.getsize(model_path) > 500_000
            )
            else None
        )
        self.method_used = "ai_keypoints_ransac" if self.kp_model is not None else "heuristic_surface_fallback"

    def _compute_reprojection_error_px(
        self,
        H_img_to_pitch: np.ndarray,
        src_pts: np.ndarray,
        dst_pts: np.ndarray
    ) -> float:
        try:
            H_inv = np.linalg.inv(H_img_to_pitch)
        except np.linalg.LinAlgError:
            return 9999.0
        reproj = cv2.perspectiveTransform(dst_pts.reshape(-1, 1, 2), H_inv).reshape(-1, 2)
        errs = np.linalg.norm(src_pts - reproj, axis=1)
        return float(np.mean(errs))

    def _is_valid_homography(self, H_cand: np.ndarray) -> bool:
        if H_cand is None or abs(H_cand[2, 2]) < 1e-6:
            return False
        H_norm = H_cand / H_cand[2, 2]
        # Verificăm determinantul submatricei afine (evităm matrici singulare sau oglindite)
        det_aff = float(np.linalg.det(H_norm[:2, :2]))
        if abs(det_aff) < 1e-8 or abs(det_aff) > 1.0:
            return False

        test_pts = np.array([
            [[self.frame_w * 0.25, self.frame_h * 0.55]],
            [[self.frame_w * 0.75, self.frame_h * 0.55]],
            [[self.frame_w * 0.50, self.frame_h * 0.35]],
            [[self.frame_w * 0.50, self.frame_h * 0.80]],
        ], dtype=np.float32)
        mapped = cv2.perspectiveTransform(test_pts, H_norm).reshape(-1, 2)
        if mapped[1][0] <= mapped[0][0] + 0.04:
            return False
        if mapped[3][1] <= mapped[2][1] + 0.04:
            return False
        cx_m = (mapped[0][0] + mapped[1][0]) * 0.5
        cy_m = (mapped[2][1] + mapped[3][1]) * 0.5
        return (-0.10 <= cx_m <= 1.10) and (-0.10 <= cy_m <= 1.10)

        #return (-0.30 <= cx_m <= 1.30) and (-0.30 <= cy_m <= 1.30)

    def _propagate_last_H_via_optical_flow(
        self,
        frame_bgr: np.ndarray,
        player_boxes: np.ndarray | None = None
    ) -> bool:
        """Propagă ultima homografie validă folosind mișcarea camerei pe gazon (excluzând jucătorii)."""
        small = cv2.resize(frame_bgr, (480, max(160, int(self.frame_h * (480.0 / self.frame_w)))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray_flow is None:
            self.prev_gray_flow = gray
            return False

        mask = np.zeros_like(gray)
        sh, sw = gray.shape
        mask[int(sh * 0.14):int(sh * 0.96), int(sw * 0.03):int(sw * 0.97)] = 255
        if player_boxes is not None and len(player_boxes) > 0:
            sx = sw / float(self.frame_w)
            sy = sh / float(self.frame_h)
            for b in player_boxes:
                cv2.rectangle(
                    mask,
                    (max(0, int(b[0] * sx) - 6), max(0, int(b[1] * sy) - 6)),
                    (min(sw, int(b[2] * sx) + 6), min(sh, int(b[3] * sy) + 6)),
                    0,
                    -1,
                )

        feats = cv2.goodFeaturesToTrack(self.prev_gray_flow, maxCorners=150, qualityLevel=0.02, minDistance=14, mask=mask)
        if feats is None or len(feats) < 8:
            self.prev_gray_flow = gray
            return False

        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_flow, gray, feats, None, winSize=(21, 21), maxLevel=3)
        self.prev_gray_flow = gray
        if nxt is None or st is None:
            return False

        good_old = feats[st.flatten() == 1]
        good_new = nxt[st.flatten() == 1]
        if len(good_old) < 8:
            return False

        M_aff, _ = cv2.estimateAffinePartial2D(good_old, good_new, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M_aff is None:
            return False

        # Convertim transformarea afină din rezoluția redusă în rezoluția nativă a cadrului
        sx = self.frame_w / float(sw)
        sy = self.frame_h / float(sh)
        M_full = np.array([
            [M_aff[0, 0], M_aff[0, 1] * (sx / sy), M_aff[0, 2] * sx],
            [M_aff[1, 0] * (sy / sx), M_aff[1, 1], M_aff[1, 2] * sy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

        try:
            H_prop = self.last_valid_H @ np.linalg.inv(M_full)
            if self._is_valid_homography(H_prop):
                H_prop = H_prop / H_prop[2, 2]
                self.H = H_prop
                self.last_valid_H = H_prop.copy()
                return True
        except np.linalg.LinAlgError:
            pass
        return False

    def _build_surface_mask(self, hsv: np.ndarray) -> np.ndarray:
        if self.sport_key == "hockey":
            mask = cv2.inRange(hsv, (0, 0, 155), (180, 70, 255))
        elif self.sport_key in ("basketball", "handball", "volleyball"):
            wood_mask = cv2.inRange(hsv, (5, 35, 50), (32, 240, 255))
            blue_court = cv2.inRange(hsv, (90, 45, 50), (135, 255, 255))
            mask = cv2.bitwise_or(wood_mask, blue_court)
        elif self.sport_key == "tennis":
            clay = cv2.inRange(hsv, (3, 50, 50), (25, 255, 255))
            hard = cv2.inRange(hsv, (85, 40, 40), (140, 255, 255))
            grass = cv2.inRange(hsv, (25, 25, 30), (95, 255, 255))
            mask = cv2.bitwise_or(cv2.bitwise_or(clay, hard), grass)
        else:
            mask = cv2.inRange(hsv, (25, 25, 30), (95, 255, 255))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _estimate_court_from_lines(self, frame_bgr: np.ndarray) -> list[tuple[int, int]]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        surface_mask = self._build_surface_mask(hsv)

        contours, _ = cv2.findContours(surface_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pitch_top_y = self.frame_h * 0.20
        pitch_bot_y = self.frame_h * 0.96
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > (self.frame_w * self.frame_h * 0.15):
                _, by, _, bh = cv2.boundingRect(largest)
                pitch_top_y = max(self.frame_h * 0.12, float(by))
                pitch_bot_y = min(self.frame_h * 0.98, float(by + bh))

        eroded_surface = cv2.erode(surface_mask, np.ones((9, 9), np.uint8), iterations=1)
        if self.sport_key == "hockey":
            line_mask = cv2.inRange(hsv, (95, 60, 40), (135, 255, 230))
        else:
            white_mask = cv2.inRange(hsv, (0, 0, 160), (180, 80, 255))
            line_mask = cv2.bitwise_and(white_mask, eroded_surface)

        edges = cv2.Canny(line_mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=55, minLineLength=int(self.frame_w * 0.08), maxLineGap=25)

        left_diag, right_diag, top_ys, bot_ys = 0, 0, [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                dx, dy = (x2 - x1), (y2 - y1)
                angle = abs(np.degrees(np.arctan2(dy, dx)))
                mid_x = (x1 + x2) / 2.0
                mid_y = (y1 + y2) / 2.0
                if angle < 18.0 or angle > 162.0:
                    if mid_y < (pitch_top_y + pitch_bot_y) * 0.45:
                        top_ys.append(mid_y)
                    elif mid_y > (pitch_top_y + pitch_bot_y) * 0.65:
                        bot_ys.append(mid_y)
                elif 22.0 < angle < 158.0:
                    if mid_x < self.frame_w * 0.45:
                        left_diag += 1
                    elif mid_x > self.frame_w * 0.55:
                        right_diag += 1

        y_top = float(np.median(top_ys)) if top_ys else pitch_top_y
        y_bot = float(np.median(bot_ys)) if bot_ys else pitch_bot_y
        if (y_bot - y_top) < self.frame_h * 0.25:
            y_top, y_bot = pitch_top_y, pitch_bot_y

        if self.sport_key in ("football", "rugby"):
            if left_diag > right_diag:
                x_norm_start, x_norm_end = 0.02, 0.54
            elif right_diag > left_diag:
                x_norm_start, x_norm_end = 0.46, 0.98
            else:
                x_norm_start, x_norm_end = 0.24, 0.76
        else:
            x_norm_start, x_norm_end = 0.04, 0.96

        src_pts = np.float32([
            [self.frame_w * 0.14, y_top],
            [self.frame_w * 0.86, y_top],
            [self.frame_w * 0.98, y_bot],
            [self.frame_w * 0.02, y_bot]
        ])
        dst_pts = np.float32([
            [x_norm_start, 0.04],
            [x_norm_end, 0.04],
            [x_norm_end, 0.96],
            [x_norm_start, 0.96]
        ])

        H_new = cv2.getPerspectiveTransform(src_pts, dst_pts)
        if self._is_valid_homography(H_new):
            H_new = H_new / H_new[2, 2]
            if not self.has_dynamic_lock:
                self.H = H_new
            else:
                self.H = (1.0 - self.ema_alpha) * self.H + self.ema_alpha * H_new
            self.last_valid_H = self.H.copy()

        return []

    def update_from_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int | None = None,
        player_boxes: np.ndarray | None = None
    ) -> list[tuple[int, int]]:
        self.total_tactical_frames += 1

        # 1. Calea principală: Detecție automată Keypoints (YOLOv8-pose) + RANSAC în metri + Validare Inlieri + EMA
        if self.kp_model is not None and self.target_keypoints_norm is not None:
            kp_conf_min = max(self.conf_threshold, 0.35)
            res = self.kp_model(frame_bgr, imgsz=640, conf=0.25, device=self.device, verbose=False)[0]
            if res.keypoints is not None and res.keypoints.xy is not None and len(res.keypoints.xy) > 0:
                xy = res.keypoints.xy[0].cpu().numpy()
                confs = (
                    res.keypoints.conf[0].cpu().numpy()
                    if res.keypoints.conf is not None
                    else np.ones(len(xy), dtype=np.float32)
                )

                max_kps = min(len(xy), len(self.target_keypoints_norm))
                src_list, dst_list, detected_pixels = [], [], []

                for idx in range(max_kps):
                    px, py = float(xy[idx][0]), float(xy[idx][1])
                    if (
                        confs[idx] >= kp_conf_min
                        and 4.0 <= px <= (self.frame_w - 4.0)
                        and 4.0 <= py <= (self.frame_h - 4.0)
                    ):
                        src_list.append([px, py])
                        dst_list.append(self.target_keypoints_norm[idx])
                        detected_pixels.append((int(px), int(py)))

                if len(src_list) >= 6:
                    src_pts = np.float32(src_list)
                    dst_pts = np.float32(dst_list)
                    scale_m = np.array(
                        [
                            getattr(self, "pitch_length_m", 105.0),
                            getattr(self, "pitch_width_m", 68.0),
                        ],
                        dtype=np.float32,
                    )
                    dst_m = dst_pts * scale_m
                    H_m, inlier_mask = cv2.findHomography(
                        src_pts, dst_m, cv2.RANSAC, 2.5
                    )
                    if H_m is not None and inlier_mask is not None:
                        inliers = inlier_mask.ravel().astype(bool)
                        if int(np.sum(inliers)) >= 6:
                            S_inv = np.diag([
                                1.0 / getattr(self, "pitch_length_m", 105.0),
                                1.0 / getattr(self, "pitch_width_m", 68.0),
                                1.0,
                            ]).astype(np.float32)
                            H_new = S_inv @ H_m
                            if self._is_valid_homography(H_new):
                                H_new = H_new / H_new[2, 2]
                                err_px = self._compute_reprojection_error_px(
                                    H_new, src_pts[inliers], dst_pts[inliers]
                                )
                                if err_px <= self.max_reproj_error_px:
                                    # Filtru de salt maxim (max 15m deplasare a centrului cadrului între 2 cadre)
                                    jump_ok = True
                                    if self.has_dynamic_lock and self.H is not None:
                                        center_pt = np.float32(
                                            [[[self.frame_w * 0.5, self.frame_h * 0.5]]]
                                        )
                                        old_c = cv2.perspectiveTransform(center_pt, self.H)[
                                            0, 0
                                        ]
                                        new_c = cv2.perspectiveTransform(center_pt, H_new)[
                                            0, 0
                                        ]
                                        dist_m = float(np.linalg.norm((new_c - old_c) * scale_m))
                                        if dist_m > 10.0:
                                            jump_ok = False

                                    if jump_ok:
                                        self.reprojection_errors_px.append(err_px)
                                        if self.sport_key == "basketball" and self.has_dynamic_lock:
                                            alpha = 0.35
                                            self.H = (1.0 - alpha) * self.H + alpha * H_new
                                            self.H = self.H / self.H[2, 2]
                                        else:
                                            self.H = H_new
                                        self.has_dynamic_lock = True
                                        self.last_valid_H = self.H.copy()
                                        self.valid_homography_frames += 1
                                        small_g = cv2.resize(
                                            frame_bgr,
                                            (
                                                480,
                                                max(
                                                    160,
                                                    int(self.frame_h * (480.0 / self.frame_w)),
                                                ),
                                            ),
                                        )
                                        self.prev_gray_flow = cv2.cvtColor(
                                            small_g, cv2.COLOR_BGR2GRAY
                                        )
                                        inlier_pixels = [
                                            detected_pixels[i]
                                            for i, ok in enumerate(inliers)
                                            if ok
                                        ]
                                        return inlier_pixels

        # 2. Fallback intermediar: propagare prin Optical Flow din ultima homografie validă
        if self.has_dynamic_lock and self.kp_model is not None:
            if self._propagate_last_H_via_optical_flow(frame_bgr, player_boxes):
                self.valid_homography_frames += 1
            else:
                self.H = self.last_valid_H.copy()
            return []

        # 3. Fallback geometric când modelul .pt de keypoints nu este prezent
        return self._estimate_court_from_lines(frame_bgr)


def get_sport_palette(sport: str) -> dict:
    s = sport.lower()
    if "baschet" in s or "basketball" in s:
        return {"bg_bgr": (75, 130, 195), "stripe_bgr": (85, 142, 208), "hex": "#c3824b", "type": "basketball"}
    if "handbal" in s or "handball" in s:
        return {"bg_bgr": (180, 115, 45), "stripe_bgr": (192, 126, 54), "hex": "#2d73b4", "type": "handball"}
    if "volei" in s or "volleyball" in s:
        return {"bg_bgr": (65, 135, 215), "stripe_bgr": (75, 145, 225), "hex": "#d78741", "type": "volleyball"}
    if "tenis (" in s or "tennis" in s:
        return {"bg_bgr": (145, 95, 55), "stripe_bgr": (155, 105, 65), "hex": "#375f91", "type": "tennis"}
    if "hochei" in s or "hockey" in s:
        return {"bg_bgr": (235, 225, 215), "stripe_bgr": (242, 232, 222), "hex": "#d7e1eb", "type": "hockey"}
    if "rugby" in s:
        return {"bg_bgr": (42, 118, 46), "stripe_bgr": (50, 132, 54), "hex": "#2e762a", "type": "rugby"}
    if "masă" in s or "badminton" in s:
        return {"bg_bgr": (110, 85, 45), "stripe_bgr": (120, 95, 55), "hex": "#2d556e", "type": "net_court"}
    return {"bg_bgr": (46, 125, 50), "stripe_bgr": (56, 142, 60), "hex": "#2e7d32", "type": "football"}


def draw_2d_pitch_canvas(width: int = 800, height: int = 300, sport: str = "Fotbal (Football)") -> np.ndarray:
    pal = get_sport_palette(sport)
    ctype = pal["type"]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = pal["bg_bgr"]

    stripe_w = max(1, width // 12)
    for i in range(0, 12, 2):
        canvas[:, i * stripe_w:(i + 1) * stripe_w] = pal["stripe_bgr"]

    line_col = (60, 60, 60) if ctype == "hockey" else (240, 240, 240)
    m_x, m_y = 26, 28
    mid_x, mid_y = width // 2, height // 2

    cv2.rectangle(canvas, (m_x, m_y), (width - m_x, height - m_y), line_col, 2)
    cv2.line(canvas, (mid_x, m_y), (mid_x, height - m_y), line_col, 2)

    if ctype in ("football", "rugby"):
        rad = max(22, int((height - 2 * m_y) * 0.18))
        cv2.circle(canvas, (mid_x, mid_y), rad, line_col, 2)
        box_w = int((width - 2 * m_x) * 0.16)
        box_h = int((height - 2 * m_y) * 0.58)
        by1 = (height - box_h) // 2
        cv2.rectangle(canvas, (m_x, by1), (m_x + box_w, by1 + box_h), line_col, 2)
        cv2.rectangle(canvas, (width - m_x - box_w, by1), (width - m_x, by1 + box_h), line_col, 2)
        if ctype == "rugby":
            l22 = int((width - 2 * m_x) * 0.22)
            cv2.line(canvas, (m_x + l22, m_y), (m_x + l22, height - m_y), line_col, 1)
            cv2.line(canvas, (width - m_x - l22, m_y), (width - m_x - l22, height - m_y), line_col, 1)

    elif ctype == "basketball":
        rad = max(20, int((height - 2 * m_y) * 0.16))
        cv2.circle(canvas, (mid_x, mid_y), rad, line_col, 2)
        key_w = int((width - 2 * m_x) * 0.19)
        key_h = int((height - 2 * m_y) * 0.36)
        ky1 = (height - key_h) // 2
        cv2.rectangle(canvas, (m_x, ky1), (m_x + key_w, ky1 + key_h), line_col, 2)
        cv2.rectangle(canvas, (width - m_x - key_w, ky1), (width - m_x, ky1 + key_h), line_col, 2)
        arc_r = int((height - 2 * m_y) * 0.42)
        cv2.ellipse(canvas, (m_x + 15, mid_y), (arc_r, arc_r), 0, -85, 85, line_col, 2)
        cv2.ellipse(canvas, (width - m_x - 15, mid_y), (arc_r, arc_r), 0, 95, 265, line_col, 2)

    elif ctype == "handball":
        rad_6 = int((height - 2 * m_y) * 0.32)
        rad_9 = int((height - 2 * m_y) * 0.46)
        cv2.ellipse(canvas, (m_x, mid_y), (rad_6, rad_6), 0, -90, 90, line_col, 2)
        cv2.ellipse(canvas, (width - m_x, mid_y), (rad_6, rad_6), 0, 90, 270, line_col, 2)
        cv2.ellipse(canvas, (m_x, mid_y), (rad_9, rad_9), 0, -90, 90, line_col, 1)
        cv2.ellipse(canvas, (width - m_x, mid_y), (rad_9, rad_9), 0, 90, 270, line_col, 1)

    elif ctype in ("volleyball", "tennis", "net_court"):
        cv2.line(canvas, (mid_x, m_y - 4), (mid_x, height - m_y + 4), (0, 230, 255), 3)
        off = int((width - 2 * m_x) * 0.17)
        cv2.line(canvas, (mid_x - off, m_y), (mid_x - off, height - m_y), line_col, 1)
        cv2.line(canvas, (mid_x + off, m_y), (mid_x + off, height - m_y), line_col, 1)
        if ctype == "tennis":
            alley = int((height - 2 * m_y) * 0.13)
            cv2.line(canvas, (m_x, m_y + alley), (width - m_x, m_y + alley), line_col, 1)
            cv2.line(canvas, (m_x, height - m_y - alley), (width - m_x, height - m_y - alley), line_col, 1)

    elif ctype == "hockey":
        blue_line = int((width - 2 * m_x) * 0.34)
        cv2.line(canvas, (m_x + blue_line, m_y), (m_x + blue_line, height - m_y), (220, 80, 40), 2)
        cv2.line(canvas, (width - m_x - blue_line, m_y), (width - m_x - blue_line, height - m_y), (220, 80, 40), 2)
        cv2.circle(canvas, (mid_x, mid_y), 30, (40, 40, 220), 2)

    return canvas


def render_live_radar_frame(
    base_pitch: np.ndarray,
    players: list[dict],
    ball_norm_pos: tuple[float, float] | None,
    team_colors_bgr: dict,
    team_names: tuple[str, str],
    attacking_team: str | None,
    is_tactical: bool = True,
    pause_reason: str = ""
) -> np.ndarray:
    radar = base_pitch.copy()
    rh, rw, _ = radar.shape
    m_x, m_y = 26, 28

    for p in players:
        tid = p.get("team_id", -1)
        nx, ny = p.get("pitch_norm", (0.5, 0.5))

        rx = int(m_x + nx * (rw - 2 * m_x))
        ry = int(m_y + ny * (rh - 2 * m_y))

        if tid in (0, 1):
            color = team_colors_bgr.get(tid, (255, 255, 255))
            cv2.circle(radar, (rx, ry), 9, color, -1)
            cv2.circle(radar, (rx, ry), 9, (255, 255, 255), 1)
            lbl = p.get("jersey_number") or (str(p["track_id"]) if p.get("track_id") is not None else None)
            if lbl:
                cv2.putText(radar, str(lbl), (rx - 7, ry - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        else:
            cv2.circle(radar, (rx, ry), 6, (180, 180, 180), -1)

    if ball_norm_pos is not None:
        bx = int(m_x + ball_norm_pos[0] * (rw - 2 * m_x))
        by = int(m_y + ball_norm_pos[1] * (rh - 2 * m_y))
        cv2.circle(radar, (bx, by), 7, (0, 230, 255), -1)
        cv2.circle(radar, (bx, by), 9, (0, 0, 0), 2)

    cv2.rectangle(radar, (0, 0), (rw, 22), (20, 20, 20), -1)
    c0 = team_colors_bgr.get(0, (255, 255, 255))
    c1 = team_colors_bgr.get(1, (255, 255, 255))
    cv2.circle(radar, (18, 11), 6, c0, -1)
    cv2.putText(radar, team_names[0][:18], (30, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.circle(radar, (225, 11), 6, c1, -1)
    cv2.putText(radar, team_names[1][:18], (237, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.putText(radar, "Flanc Stg", (rw - 72, m_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 230, 230), 1)
    cv2.putText(radar, "Flanc Drp", (rw - 72, rh - m_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (230, 230, 230), 1)

    if not is_tactical:
        overlay = radar.copy()
        cv2.rectangle(overlay, (m_x, m_y), (rw - m_x, rh - m_y), (15, 15, 15), -1)
        radar = cv2.addWeighted(overlay, 0.45, radar, 0.55, 0)
        msg = f"PAUZA RADAR ({pause_reason})  Pozitii inghetate"
        cv2.putText(radar, msg, (rw // 2 - 220, rh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 255), 2)
    elif attacking_team:
        cv2.putText(radar, f"FAZA ATAC: {attacking_team[:18]}", (rw - 295, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 255), 1)

    return radar


def generate_2d_tactical_pitch_map(
    norm_x_list: list[float],
    norm_y_list: list[float],
    team_name: str,
    sport: str,
    save_path: str
):
    pal = get_sport_palette(sport)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_facecolor(pal["hex"])

    pitch_w, pitch_h = 100.0, 68.0
    line_c = "#333333" if pal["type"] == "hockey" else "white"

    ax.add_patch(patches.Rectangle((0, 0), pitch_w, pitch_h, fill=False, edgecolor=line_c, linewidth=2))
    ax.plot([50, 50], [0, pitch_h], color=line_c, linewidth=1.8)
    ax.add_patch(patches.Circle((50, 34), 9.15, fill=False, edgecolor=line_c, linewidth=1.8))

    ax.axhline(22.6, color=line_c, linestyle="--", alpha=0.35, linewidth=1)
    ax.axhline(45.3, color=line_c, linestyle="--", alpha=0.35, linewidth=1)
    ax.text(2, 56, "Flanc Stânga", color=line_c, fontsize=8, alpha=0.8)
    ax.text(2, 33, "Zonă Centrală", color=line_c, fontsize=8, alpha=0.8)
    ax.text(2, 10, "Flanc Dreapta", color=line_c, fontsize=8, alpha=0.8)

    if norm_x_list and norm_y_list:
        nx = np.clip(np.array(norm_x_list), 0.0, 1.0) * pitch_w
        ny = (1.0 - np.clip(np.array(norm_y_list), 0.0, 1.0)) * pitch_h

        hb = ax.hexbin(nx, ny, gridsize=22, cmap="YlOrRd", alpha=0.68, mincnt=1, extent=[0, pitch_w, 0, pitch_h])
        plt.colorbar(hb, ax=ax, label="Densitate Pozițională")

        mean_x, mean_y = float(np.mean(nx)), float(np.mean(ny))
        ax.scatter([mean_x], [mean_y], color="cyan", edgecolor="black", s=160, zorder=5, label="Centru Greutate Echipă")
        ax.legend(loc="upper right")

    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 70)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Hartă Tactică 2D ({sport}) — {team_name}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

_ball_reject_streak = 0

def filter_ball_outlier(
    prev_norm: tuple[float, float] | None,
    curr_norm: tuple[float, float] | None,
    pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0,
    max_step_m: float = 5.5,
    max_rejects: int = 3,
) -> tuple[float, float] | None:
    """Ignoră spike-urile izolate ale mingii, dar acceptă noua poziție după 3 cadre consecutive."""
    global _ball_reject_streak
    if curr_norm is None:
        _ball_reject_streak = 0
        return None
    if prev_norm is None:
        _ball_reject_streak = 0
        return curr_norm
    dx = (curr_norm[0] - prev_norm[0]) * pitch_length_m
    dy = (curr_norm[1] - prev_norm[1]) * pitch_width_m
    dist_m = float(np.hypot(dx, dy))
    if dist_m > max_step_m:
        _ball_reject_streak += 1
        if _ball_reject_streak >= max_rejects:
            _ball_reject_streak = 0
            return curr_norm
        return prev_norm
    _ball_reject_streak = 0
    return curr_norm
