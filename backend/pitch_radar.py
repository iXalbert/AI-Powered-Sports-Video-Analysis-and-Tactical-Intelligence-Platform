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

# Coordonate normalizate [0..1, 0..1] exacte pentru dataset-ul Roboflow football-field-detection-f07vi (v15)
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

SPORT_KEYPOINT_REGISTRY = {
    "football": {
        "model_path": "models/football_pitch_keypoints.pt",
        "keypoints_norm": SOCCER_PITCH_32_KEYPOINTS_NORM,
    },
    "basketball": {"model_path": "models/basketball_court_keypoints.pt", "keypoints_norm": None},
    "tennis": {"model_path": "models/tennis_court_keypoints.pt", "keypoints_norm": None},
    "handball": {"model_path": "models/handball_court_keypoints.pt", "keypoints_norm": None},
    "volleyball": {"model_path": "models/volleyball_court_keypoints.pt", "keypoints_norm": None},
    "hockey": {"model_path": "models/hockey_rink_keypoints.pt", "keypoints_norm": None},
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
    pe terenul de joc folosind o matrice de omografie (cv2.getPerspectiveTransform).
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

    def update_from_frame(self, frame_bgr: np.ndarray) -> list[tuple[int, int]]:
        return []

    def map_point(self, px: float, py: float) -> tuple[float, float]:
        pt = np.array([[[px, py]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
        nx = float(np.clip(mapped[0], 0.0, 1.0))
        ny = float(np.clip(mapped[1], 0.0, 1.0))
        return nx, ny


class InteractiveOpticalFlowMapper(PitchHomographyMapper):
    """
    Calibrare exactă în 4 puncte la orice secundă (calib_frame_idx) — chiar dacă începutul
    videoclipului este un prim-plan cu un jucător.
    Urmărește strict textura statică a terenului (excluzând jucătorii) și propagă homografia
    atât înainte, cât și înapoi în timp.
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
        self.prev_features = None
        self.current_corners = self.src_corners.copy()
        self.precomputed_H: dict[int, np.ndarray] = {}

    def _build_static_pitch_mask(self, gray: np.ndarray, player_boxes: np.ndarray | None = None) -> np.ndarray:
        mask = np.zeros_like(gray)
        mask[int(self.frame_h * 0.14):int(self.frame_h * 0.96), int(self.frame_w * 0.03):int(self.frame_w * 0.97)] = 255
        if player_boxes is not None and len(player_boxes) > 0:
            for box in player_boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(mask, (max(0, x1 - 8), max(0, y1 - 8)), (min(self.frame_w, x2 + 8), min(self.frame_h, y2 + 8)), 0, -1)
        return mask

    def _build_line_feature_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Creează o mască doar pe liniile albe ale terenului (singurele repere cu contrast real),
        ignorând iarba uniformă și banda de scor de sus.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        white_lines = cv2.inRange(hsv, (0, 0, 165), (180, 75, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dilated_lines = cv2.dilate(white_lines, kernel, iterations=2)

        roi = np.zeros_like(dilated_lines)
        h, w = dilated_lines.shape
        roi[int(h * 0.14):int(h * 0.96), int(w * 0.03):int(w * 0.97)] = 255
        return cv2.bitwise_and(dilated_lines, roi)

    def _step_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray, corners: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=180, qualityLevel=0.02, minDistance=14, mask=mask)
        if feats is None or len(feats) < 8:
            # Fallback pe toată zona terenului dacă nu sunt suficiente linii albe în cadru
            fallback_mask = np.zeros_like(prev_gray)
            h, w = prev_gray.shape
            fallback_mask[int(h * 0.14):int(h * 0.96), int(w * 0.03):int(w * 0.97)] = 255
            feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=180, qualityLevel=0.02, minDistance=14, mask=fallback_mask)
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

class AutoPitchHomographyMapper(PitchHomographyMapper):
    """
    Calculează dinamic matricea de homografie H multi-sport cadru-cu-cadru folosind:
    1) Modelul YOLOv8-pose specific sportului (din SPORT_KEYPOINT_REGISTRY) la imgsz=1280 + RANSAC
       + verificare de orientare + netezire EMA.
    2) Fallback geometric adaptat suprafeței de joc (gazon / parchet / gheață).
    """
    def __init__(
        self,
        frame_w: int,
        frame_h: int,
        sport: str = "Fotbal (Football)",
        keypoint_model_path: str | None = None,
        device: str = "cpu",
        conf_threshold: float = 0.28,
        ema_alpha: float = 0.25,
        **fallback_kwargs
    ):
        super().__init__(frame_w=frame_w, frame_h=frame_h, **fallback_kwargs)
        self.sport_key = resolve_sport_key(sport)
        self.sport = sport.lower()
        self.device = device
        self.conf_threshold = conf_threshold
        self.ema_alpha = ema_alpha
        self.has_dynamic_lock = False
        self.last_valid_H = self.H.copy()

        reg = SPORT_KEYPOINT_REGISTRY.get(self.sport_key, {})
        model_path = keypoint_model_path or reg.get("model_path", "")
        self.target_keypoints_norm = reg.get("keypoints_norm")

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

    def _is_valid_homography(self, H_cand: np.ndarray) -> bool:
        if H_cand is None or abs(H_cand[2, 2]) < 1e-6:
            return False
        H_norm = H_cand / H_cand[2, 2]
        test_pts = np.array([
            [[self.frame_w * 0.25, self.frame_h * 0.55]],
            [[self.frame_w * 0.75, self.frame_h * 0.55]],
            [[self.frame_w * 0.50, self.frame_h * 0.35]],
            [[self.frame_w * 0.50, self.frame_h * 0.80]],
        ], dtype=np.float32)
        mapped = cv2.perspectiveTransform(test_pts, H_norm).reshape(-1, 2)
        if mapped[1][0] <= mapped[0][0] + 0.05:
            return False
        if mapped[3][1] <= mapped[2][1] + 0.05:
            return False
        cx_m, cy_m = (mapped[0][0] + mapped[1][0]) * 0.5, (mapped[2][1] + mapped[3][1]) * 0.5
        return (-0.25 <= cx_m <= 1.25) and (-0.25 <= cy_m <= 1.25)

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
                self.has_dynamic_lock = True
            else:
                self.H = (1.0 - self.ema_alpha) * self.H + self.ema_alpha * H_new
            self.last_valid_H = self.H.copy()

        return []

    def update_from_frame(self, frame_bgr: np.ndarray) -> list[tuple[int, int]]:
        if self.kp_model is not None and self.target_keypoints_norm is not None:
            res = self.kp_model(frame_bgr, imgsz=1280, conf=self.conf_threshold, device=self.device, verbose=False)[0]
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
                    if confs[idx] >= self.conf_threshold and px > 2.0 and py > 2.0:
                        src_list.append([px, py])
                        dst_list.append(self.target_keypoints_norm[idx])
                        detected_pixels.append((int(px), int(py)))

                if len(src_list) >= 4:
                    src_pts = np.float32(src_list)
                    dst_pts = np.float32(dst_list)
                    H_new, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 6.0)
                    if self._is_valid_homography(H_new):
                        H_new = H_new / H_new[2, 2]
                        if not self.has_dynamic_lock:
                            self.H = H_new
                            self.has_dynamic_lock = True
                        else:
                            self.H = (1.0 - self.ema_alpha) * self.H + self.ema_alpha * H_new
                        self.last_valid_H = self.H.copy()
                        return detected_pixels

        if self.has_dynamic_lock and self.kp_model is not None:
            self.H = self.last_valid_H.copy()
            return []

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
        msg = f"PAUZA RADAR ({pause_reason}) — Pozitii inghetate"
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