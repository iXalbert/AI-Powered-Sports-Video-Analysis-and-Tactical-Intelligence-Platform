import cv2
import numpy as np
from sklearn.cluster import KMeans

try:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, SiglipVisionModel
    import umap
    _HAS_SIGLIP = True
except ImportError:
    _HAS_SIGLIP = False


COLOR_HINTS_LAB = {
    "Alb": np.array([235.0, 128.0, 128.0]),
    "Negru": np.array([35.0, 128.0, 128.0]),
    "Roșu": np.array([135.0, 195.0, 170.0]),
    "Albastru": np.array([110.0, 145.0, 75.0]),
    "Galben": np.array([215.0, 115.0, 195.0]),
    "Verde": np.array([150.0, 80.0, 165.0]),
    "Portocaliu": np.array([175.0, 165.0, 185.0]),
    "Mov": np.array([105.0, 170.0, 95.0]),
}


class TeamClassifier:
    def __init__(
        self,
        outlier_threshold: float = 72.0,
        sport: str = "Fotbal (Football)",
        method: str = "cielab",
        device: str | None = None,
        siglip_model_id: str = "google/siglip-base-patch16-224",
    ):
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        self.calibration_samples = []
        self.calibration_crops = []
        self.calibration_lab_samples = []
        self.is_calibrated = False
        self.team_colors_bgr = {0: (255, 140, 0), 1: (0, 215, 255)}
        self.outlier_threshold = outlier_threshold
        self.sport = sport.lower()

        self.requested_method = method.lower().strip()
        self.active_method = "cielab"
        self.device = device or ("cuda" if (_HAS_SIGLIP and torch.cuda.is_available()) else "cpu")
        self.siglip_model_id = siglip_model_id
        self._processor = None
        self._vision_model = None
        self._umap_reducer = None

        if self.requested_method == "siglip" and _HAS_SIGLIP:
            try:
                self._processor = AutoProcessor.from_pretrained(self.siglip_model_id)
                self._vision_model = SiglipVisionModel.from_pretrained(self.siglip_model_id).to(self.device)
                self._vision_model.eval()
                self.active_method = "siglip"
            except Exception as e:
                print(f"[TeamClassifier] Fallback automat pe CIELAB ({e})")
                self.active_method = "cielab"

    def _crop_torso(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        h, w, _ = frame.shape
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        box_w = x2 - x1
        box_h = y2 - y1
        if box_w < 8 or box_h < 14:
            return None

        ty1 = y1 + int(box_h * 0.16)
        ty2 = y1 + int(box_h * 0.52)
        tx1 = x1 + int(box_w * 0.25)
        tx2 = x2 - int(box_w * 0.25)
        crop = frame[ty1:ty2, tx1:tx2]
        return crop if crop.size > 0 else None

    def extract_jersey_lab(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        torso_crop = self._crop_torso(frame, bbox)
        if torso_crop is None:
            return None

        hsv_crop = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2HSV)
        lab_crop = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2LAB)

        if any(k in self.sport for k in ("fotbal", "football", "rugby")):
            bg_mask = (hsv_crop[:, :, 0] >= 32) & (hsv_crop[:, :, 0] <= 88) & (hsv_crop[:, :, 1] >= 40)
        elif "hochei" in self.sport or "hockey" in self.sport:
            bg_mask = (hsv_crop[:, :, 1] <= 35) & (hsv_crop[:, :, 2] >= 180)
        else:
            bg_mask = np.zeros(hsv_crop.shape[:2], dtype=bool)

        fg_pixels = lab_crop[~bg_mask]
        if len(fg_pixels) < 12:
            fg_pixels = lab_crop.reshape(-1, 3)

        return np.median(fg_pixels.astype(np.float32), axis=0)

    def _embed_crops(self, crops_bgr: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(crops_bgr), batch_size):
                batch = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[i:i + batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt").to(self.device)
                out = self._vision_model(**inputs)
                emb = out.pooler_output.cpu().numpy()
                feats.append(emb)
        return np.vstack(feats) if feats else np.empty((0, 768), dtype=np.float32)

    def collect_sample(self, frame: np.ndarray, bbox: np.ndarray):
        lab_feat = self.extract_jersey_lab(frame, bbox)
        if lab_feat is None:
            return
        self.calibration_lab_samples.append(lab_feat)
        if self.active_method == "siglip":
            crop = self._crop_torso(frame, bbox)
            if crop is not None:
                self.calibration_crops.append(crop)
        else:
            self.calibration_samples.append(lab_feat)

    def _align_clusters_to_hints(
        self,
        lab_centers: np.ndarray,
        color_hint_0: str,
        color_hint_1: str,
        scoreboard_lab_0: np.ndarray | None,
        scoreboard_lab_1: np.ndarray | None,
    ) -> bool:
        c0, c1 = lab_centers[0], lab_centers[1]
        target0 = scoreboard_lab_0 if scoreboard_lab_0 is not None else COLOR_HINTS_LAB.get(color_hint_0)
        target1 = scoreboard_lab_1 if scoreboard_lab_1 is not None else COLOR_HINTS_LAB.get(color_hint_1)

        if target0 is not None and target1 is not None:
            cost_direct = np.linalg.norm(c0 - target0) + np.linalg.norm(c1 - target1)
            cost_swapped = np.linalg.norm(c0 - target1) + np.linalg.norm(c1 - target0)
            return cost_swapped < cost_direct
        if target0 is not None:
            return np.linalg.norm(c1 - target0) < np.linalg.norm(c0 - target0)
        if target1 is not None:
            return np.linalg.norm(c0 - target1) < np.linalg.norm(c1 - target1)
        return False

    def fit(
        self,
        color_hint_0: str = "Auto-detect",
        color_hint_1: str = "Auto-detect",
        scoreboard_lab_0: np.ndarray | None = None,
        scoreboard_lab_1: np.ndarray | None = None,
    ) -> bool:
        if self.active_method == "siglip" and len(self.calibration_crops) >= 6:
            try:
                embs = self._embed_crops(self.calibration_crops)
                n_neighbors = min(15, max(2, len(embs) - 1))
                self._umap_reducer = umap.UMAP(
                    n_components=3, n_neighbors=n_neighbors, min_dist=0.1, random_state=42
                )
                proj = self._umap_reducer.fit_transform(embs)
                self.calibration_samples = proj.tolist()
                self.kmeans.fit(proj)

                lab_arr = np.array(self.calibration_lab_samples)
                lab_c0 = np.median(lab_arr[self.kmeans.labels_ == 0], axis=0) if np.any(self.kmeans.labels_ == 0) else np.array([128.0, 128.0, 128.0])
                lab_c1 = np.median(lab_arr[self.kmeans.labels_ == 1], axis=0) if np.any(self.kmeans.labels_ == 1) else np.array([128.0, 128.0, 128.0])
                lab_centers = np.array([lab_c0, lab_c1])

                if self._align_clusters_to_hints(lab_centers, color_hint_0, color_hint_1, scoreboard_lab_0, scoreboard_lab_1):
                    self.kmeans.cluster_centers_ = np.array([self.kmeans.cluster_centers_[1], self.kmeans.cluster_centers_[0]])
                    self.kmeans.labels_ = 1 - self.kmeans.labels_
                    lab_centers = np.array([lab_c1, lab_c0])

                for idx in (0, 1):
                    bgr = cv2.cvtColor(np.uint8([[lab_centers[idx]]]), cv2.COLOR_LAB2BGR)[0][0]
                    self.team_colors_bgr[idx] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

                self.is_calibrated = True
                return True
            except Exception as e:
                print(f"[TeamClassifier] SigLIP fit eșuat, fallback pe CIELAB ({e})")
                self.active_method = "cielab"

        if len(self.calibration_lab_samples) < 6:
            return False

        samples = np.array(self.calibration_lab_samples)
        self.calibration_samples = self.calibration_lab_samples
        self.kmeans.fit(samples)

        lab_centers = self.kmeans.cluster_centers_.copy()
        if self._align_clusters_to_hints(lab_centers, color_hint_0, color_hint_1, scoreboard_lab_0, scoreboard_lab_1):
            self.kmeans.cluster_centers_ = np.array([lab_centers[1], lab_centers[0]])
            self.kmeans.labels_ = 1 - self.kmeans.labels_
            lab_centers = self.kmeans.cluster_centers_

        for idx in (0, 1):
            bgr = cv2.cvtColor(np.uint8([[lab_centers[idx]]]), cv2.COLOR_LAB2BGR)[0][0]
            self.team_colors_bgr[idx] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        self.is_calibrated = True
        return True

    def predict(self, frame: np.ndarray, bbox: np.ndarray) -> tuple[int, tuple[int, int, int]]:
        if not self.is_calibrated:
            return 0, self.team_colors_bgr[0]

        if self.active_method == "siglip" and self._umap_reducer is not None:
            crop = self._crop_torso(frame, bbox)
            if crop is None:
                return -1, (160, 160, 160)
            emb = self._embed_crops([crop])
            proj = self._umap_reducer.transform(emb)[0]
            centers = self.kmeans.cluster_centers_
            d0 = float(np.linalg.norm(proj - centers[0]))
            d1 = float(np.linalg.norm(proj - centers[1]))
            team_id = 0 if d0 <= d1 else 1
            return team_id, self.team_colors_bgr[team_id]

        feat = self.extract_jersey_lab(frame, bbox)
        if feat is None:
            return -1, (160, 160, 160)

        centers = self.kmeans.cluster_centers_
        d0 = float(np.linalg.norm(feat - centers[0]))
        d1 = float(np.linalg.norm(feat - centers[1]))
        if min(d0, d1) > self.outlier_threshold:
            return -1, (160, 160, 160)

        team_id = 0 if d0 <= d1 else 1
        return team_id, self.team_colors_bgr[team_id]
