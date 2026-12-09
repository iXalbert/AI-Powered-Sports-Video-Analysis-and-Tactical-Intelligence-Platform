import os
import cv2
import numpy as np
from collections import Counter
from ultralytics import YOLO


class JerseyNumberRecognizer:
    """
    Detectează numărul de pe tricoul jucătorilor folosind îmbunătățire CLAHE + Gamma
    pe decupajul trunchiului și stabilizare prin vot majoritar per track_id.
    """
    def __init__(
        self,
        model_path: str = "models/jersey_number.pt",
        device: str = "cpu",
        conf: float = 0.42,
        gamma: float = 1.35
    ):
        self.device = device
        self.conf = conf
        self.gamma = gamma
        self.enabled = False
        self.model = None
        self.track_number_votes: dict[int, list[str]] = {}

        if os.path.exists(model_path) and os.path.getsize(model_path) > 500_000:
            try:
                self.model = YOLO(model_path)
                self.enabled = True
            except Exception as e:
                print(f"⚠️ Model jersey_number indisponibil ({e}), se folosește track_id.")

        inv_gamma = 1.0 / self.gamma
        self.gamma_lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8
        )
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def enhance_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = self.clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2BGR)
        return cv2.LUT(enhanced, self.gamma_lut)

    def detect_and_vote(self, frame: np.ndarray, xyxy, track_id: int | None) -> str | None:
        if not self.enabled or self.model is None:
            return None

        if track_id is not None and len(self.track_number_votes.get(track_id, [])) >= 8:
            return Counter(self.track_number_votes[track_id]).most_common(1)[0][0]

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, xyxy)
        # Decupăm strict zona spatelui/pieptului (20% -> 62% din înălțimea jucătorului)
        torso_y1 = y1 + int((y2 - y1) * 0.18)
        torso_y2 = y1 + int((y2 - y1) * 0.62)
        x1, torso_y1 = max(0, x1), max(0, torso_y1)
        x2, torso_y2 = min(w, x2), min(h, torso_y2)

        if (x2 - x1) < 16 or (torso_y2 - torso_y1) < 16:
            return self.get_stable_number(track_id)

        crop = frame[torso_y1:torso_y2, x1:x2]
        enhanced_crop = self.enhance_crop(crop)

        results = self.model.predict(
            enhanced_crop, conf=0.50, imgsz=160, device=self.device, verbose=False
        )
        if results and len(results[0].boxes) > 0:
            digit_boxes = []
            for b in results[0].boxes:
                if float(b.conf) >= 0.50:
                    cls_id = int(b.cls)
                    label = str(self.model.names[cls_id]).strip()
                    if label.isdigit():
                        bx1 = float(b.xyxy[0][0])
                        digit_boxes.append((bx1, label))

            if digit_boxes:
                # Sortăm cifrele de la stânga la dreapta și le concatenăm (ex: '8' + '2' -> '82')
                digit_boxes.sort(key=lambda item: item[0])
                full_number = "".join(d[1] for d in digit_boxes[:2])
                if 1 <= int(full_number) <= 99 and track_id is not None:
                    self.track_number_votes.setdefault(track_id, []).append(full_number)

        return self.get_stable_number(track_id)

    def get_stable_number(self, track_id: int | None) -> str | None:
        if track_id is None or track_id not in self.track_number_votes:
            return None
        votes = self.track_number_votes[track_id]
        if not votes:
            return None
        return Counter(votes).most_common(1)[0][0]