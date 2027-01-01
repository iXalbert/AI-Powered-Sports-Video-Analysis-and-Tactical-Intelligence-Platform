import cv2
import numpy as np


class TacticalCameraFilter:
    """
    Distinge cadrele tactice largi (broadcast main camera) de:
    - close-up-uri pe un singur jucător / portar / antrenor,
    - ecrane de introducere / tranziții grafice TV (ex. logo UCL),
    - reluări din spatele porții (unde perspectiva terenului este rotită cu ~90°).
    """
    def __init__(self, sport: str = "Fotbal (Football)"):
        self.sport = sport.lower()

    def _compute_pitch_coverage(self, frame_bgr: np.ndarray) -> float:
        small = cv2.resize(frame_bgr, (320, 180))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        if "handbal" in self.sport or "handball" in self.sport or "tenis (" in self.sport:
            mask = (hue >= 85) & (hue <= 135) & (sat >= 45) & (val >= 45)
        elif "baschet" in self.sport or "basketball" in self.sport or "volei" in self.sport:
            # Prinde atât parchetul galben/portocaliu/vopsit, cât și lemnul deschis/bej (sat mică, luminozitate mare)
            wood_or_yellow = (hue >= 5) & (hue <= 36) & (sat >= 12) & (val >= 110)
            # Include și vopseaua albastră/verzuie din anumite săli
            painted_blue = (hue >= 85) & (hue <= 130) & (sat >= 45) & (val >= 60)
            mask = wood_or_yellow | painted_blue
        elif "hochei" in self.sport or "hockey" in self.sport:
            mask = (sat <= 55) & (val >= 165)
        else:
            mask = (hue >= 32) & (hue <= 88) & (sat >= 38) & (val >= 35)

        return float(np.count_nonzero(mask)) / float(320 * 180)

    def _is_behind_goal_angle(self, frame_bgr: np.ndarray) -> bool:
        """
        Într-o cameră TV laterală normală, liniile lungi ale terenului sunt orizontale/diagonale ușoare (0°..38°).
        Într-o reluare din spatele porții, liniile tușelor și ale careului devin aproape verticale (55°..90°).
        """
        small = cv2.resize(frame_bgr, (320, 180))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=55, minLineLength=45, maxLineGap=10)
        if lines is None or len(lines) < 4:
            return False

        steep_count = 0
        total = 0
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx == 0 and dy == 0:
                continue
            angle_deg = float(np.degrees(np.arctan2(dy, dx)))
            total += 1
            if angle_deg >= 55.0:
                steep_count += 1

        return total >= 4 and (steep_count / total) > 0.62

    def classify_frame(
            self, frame_bgr: np.ndarray, player_bboxes: np.ndarray
    ) -> tuple[bool, str]:
        frame_h = frame_bgr.shape[0]
        pitch_ratio = self._compute_pitch_coverage(frame_bgr)

        # Inițializăm contorul de debounce o singură dată
        if not hasattr(self, "_low_player_streak"):
            self._low_player_streak = 0

        is_indoor = any(k in self.sport for k in ("baschet", "basketball", "volei", "handbal", "handball"))
        min_pitch_ratio = 0.16 if is_indoor else 0.28

        # 1. Prea puțin teren vizibil (grafică TV, tranziție scor/logo, tribune, bancă rezerve)
        if pitch_ratio < min_pitch_ratio:
            self._low_player_streak = 0
            return False, "Grafica TV / Margine teren"

        # 2. Prea puțini jucători detectați (cu debounce de 8 cadre ca să nu pâlpâie la faza din careu)
        num_players = len(player_bboxes)
        if num_players < 4:
            self._low_player_streak += 1
            if self._low_player_streak >= 8:
                return False, "Cadru izolat (<4 jucatori)"
        else:
            self._low_player_streak = 0

        # 3. Verificăm dimensiunea jucătorilor în cadru (Close-up / Zoom pe jucător sau portar)
        if num_players > 0:
            heights_pct = [
                (xyxy[3] - xyxy[1]) / float(frame_h) for xyxy in player_bboxes
            ]
            median_h = float(np.median(heights_pct))
            max_h = float(np.max(heights_pct))

            if median_h > 0.22 or max_h > 0.38:
                return False, "Close-up Jucator / Celebrare"

        # 4. Verificăm unghiul din spatele porții (reluare)
        if self._is_behind_goal_angle(frame_bgr):
            return False, "Reluare unghi poarta"

        return True, "TACTICAL_WIDE"
