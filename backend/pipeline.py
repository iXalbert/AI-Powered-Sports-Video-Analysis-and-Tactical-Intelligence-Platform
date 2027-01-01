import os
import gc
import cv2
import json
import pickle
import hashlib
import subprocess
import torch
import numpy as np
import supervision as sv
from ultralytics import YOLO, RTDETR
from backend.team_classifier import TeamClassifier
from backend.scoreboard_reader import ScoreboardReader
from backend.camera_classifier import TacticalCameraFilter
from backend.jersey_recognizer import JerseyNumberRecognizer
from backend.sports_config import get_sport_config
from backend.pitch_radar import (
    PitchHomographyMapper,
    AutoPitchHomographyMapper,
    InteractiveOpticalFlowMapper,
    draw_2d_pitch_canvas,
    render_live_radar_frame,
    filter_ball_outlier,
)


class FFmpegVideoWriter:
    """Scrie cadrele direct în H.264 optimizat pentru streaming web (Linux/Colab și macOS)."""
    def __init__(self, output_path: str, fps: float, width: int, height: int):
        self.even_w = width if width % 2 == 0 else width + 1
        self.even_h = height if height % 2 == 0 else height + 1
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{self.even_w}x{self.even_h}",
            "-pix_fmt", "bgr24",
            "-r", str(round(fps, 3)),
            "-i", "-",
            "-an",
            "-vf", "scale='min(960,iw)':-2",
            "-c:v", "libx264",
            "-crf", "28",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write(self, frame: np.ndarray):
        if self.proc and self.proc.stdin:
            if frame.shape[1] != self.even_w or frame.shape[0] != self.even_h:
                frame = cv2.resize(frame, (self.even_w, self.even_h))
            try:
                self.proc.stdin.write(frame.tobytes())
            except BrokenPipeError:
                pass

    def release(self):
        if self.proc:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
                print("✅ FFmpegVideoWriter: encodare MP4 finalizată curat.")
            except Exception as e:
                print(f"⚠️ FFmpegVideoWriter timeout/eroare la închidere ({e}), terminare forțată...")
                try:
                    self.proc.kill()
                except Exception:
                    pass


def get_sport_event_labels(sport: str) -> dict:
    s = sport.lower()
    if "baschet" in s or "basketball" in s:
        return {"pass": "Pasă", "shot": "Aruncare la coș", "chance": "Pătrundere / Ocazie coș"}
    if "handbal" in s or "handball" in s:
        return {"pass": "Pasă", "shot": "Aruncare spre poartă", "chance": "Atac 6m / Ocazie gol"}
    if "volei" in s or "volleyball" in s or "tenis" in s or "badminton" in s:
        return {"pass": "Schimb / Preluare", "shot": "Lovitură atac / Smash", "chance": "Raliu intens"}
    if "hochei" in s or "hockey" in s:
        return {"pass": "Pasă puc", "shot": "Șut spre poartă", "chance": "Presiune în zona ofensivă"}
    if "rugby" in s:
        return {"pass": "Pasă", "shot": "Șut / Pătrundere", "chance": "Avans în 22m"}
    return {"pass": "Pasă", "shot": "Șut spre poartă", "chance": "Ocazie / Fază periculoasă"}


def get_sport_pitch_dimensions(sport: str) -> tuple[float, float]:
    s = sport.lower()
    if "baschet" in s or "basketball" in s:
        return (28.0, 15.0)
    if "handbal" in s or "handball" in s:
        return (40.0, 20.0)
    if "volei" in s or "volleyball" in s:
        return (18.0, 9.0)
    if "tenis" in s and "mas" not in s:
        return (23.77, 10.97)
    if "hochei" in s or "hockey" in s:
        return (60.0, 30.0)
    if "rugby" in s:
        return (100.0, 70.0)
    return (105.0, 68.0)


def get_sport_kinematic_thresholds(sport: str) -> dict:
    """Praguri fizice adaptate dimensiunilor și dinamicii fiecărui sport."""
    s = sport.lower()
    if "baschet" in s or "basketball" in s:
        return {"sprint_kmh": 17.5, "control_m": 1.8, "min_pass_m": 2.0, "prog_pass_m": 6.5, "shot_mps": 7.5, "max_human_kmh": 29.0}
    if "handbal" in s or "handball" in s:
        return {"sprint_kmh": 19.5, "control_m": 2.0, "min_pass_m": 2.4, "prog_pass_m": 8.0, "shot_mps": 11.0, "max_human_kmh": 31.0}
    if "volei" in s or "volleyball" in s or "tenis" in s or "badminton" in s:
        return {"sprint_kmh": 15.0, "control_m": 2.2, "min_pass_m": 2.5, "prog_pass_m": 7.0, "shot_mps": 9.0, "max_human_kmh": 27.0}
    if "hochei" in s or "hockey" in s:
        return {"sprint_kmh": 26.0, "control_m": 2.4, "min_pass_m": 3.0, "prog_pass_m": 11.0, "shot_mps": 15.0, "max_human_kmh": 42.0}
    if "rugby" in s:
        return {"sprint_kmh": 23.0, "control_m": 2.6, "min_pass_m": 3.0, "prog_pass_m": 11.0, "shot_mps": 13.0, "max_human_kmh": 37.0}
    return {"sprint_kmh": 24.0, "control_m": 2.6, "min_pass_m": 3.5, "prog_pass_m": 13.0, "shot_mps": 14.0, "max_human_kmh": 38.0}


def resolve_sport_class_ids(model) -> tuple[list[int], list[int]]:
    names = {int(k): str(v).lower().strip() for k, v in model.names.items()}
    player_ids = [
        cid for cid, name in names.items()
        if name in ("person", "player", "goalkeeper", "players")
    ]
    ball_ids = [
        cid for cid, name in names.items()
        if name in ("sports ball", "ball", "football", "soccer ball")
    ]
    if not player_ids:
        player_ids = [0]
    if not ball_ids:
        ball_ids = [32]
    return player_ids, ball_ids


def format_player_badge(track_id: int | None, jersey_num: str | None) -> str | None:
    """Formatează eticheta jucătorului ca #id(nr_tricou) sau #id."""
    if track_id is None and not jersey_num:
        return None
    if track_id is not None and jersey_num:
        return f"#{track_id}({jersey_num})"
    if track_id is not None:
        return f"#{track_id}"
    return f"({jersey_num})"


def draw_broadcast_player_ellipse(frame: np.ndarray, xyxy, color_bgr: tuple, label_id: str | None = None):
    """Desenează elipsă tactică la picioarele jucătorului + ecuson #id(nr_tricou)."""
    x1, y1, x2, y2 = map(int, xyxy)
    x_center = (x1 + x2) // 2
    width = max(14, x2 - x1)

    cv2.ellipse(
        frame,
        center=(x_center, y2),
        axes=(int(width * 0.55), int(width * 0.22)),
        angle=0.0,
        startAngle=-45,
        endAngle=235,
        color=color_bgr,
        thickness=2,
        lineType=cv2.LINE_AA
    )

    if label_id:
        rect_w = max(32, len(label_id) * 8 + 10)
        rect_h = 18
        rx1 = x_center - rect_w // 2
        ry1 = y2 + 4
        cv2.rectangle(frame, (rx1, ry1), (rx1 + rect_w, ry1 + rect_h), color_bgr, cv2.FILLED)
        lum = 0.299 * color_bgr[2] + 0.587 * color_bgr[1] + 0.114 * color_bgr[0]
        txt_col = (15, 15, 15) if lum > 140 else (255, 255, 255)
        cv2.putText(
            frame,
            label_id,
            (rx1 + 5, ry1 + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            txt_col,
            1,
            cv2.LINE_AA
        )


def draw_pointer_triangle(frame: np.ndarray, x_center: int, y_top: int, color_bgr: tuple):
    """Desenează un indicator triunghiular deasupra mingii sau a jucătorului cu posesie."""
    pts = np.array([
        [x_center, max(4, y_top - 4)],
        [x_center - 8, max(0, y_top - 18)],
        [x_center + 8, max(0, y_top - 18)]
    ], dtype=np.int32)
    cv2.drawContours(frame, [pts], 0, color_bgr, cv2.FILLED)
    cv2.drawContours(frame, [pts], 0, (0, 0, 0), 1, cv2.LINE_AA)

def interpolate_ball_positions(tracking_records: list[dict], max_gap_frames: int = 18) -> int:
    """Umple golurile scurte unde mingea nu a fost detectată prin interpolare liniară."""
    n = len(tracking_records)
    filled = 0
    last_idx = None

    for i in range(n):
        rec = tracking_records[i]
        if rec.get("ball_position") is not None and rec.get("ball_norm") is not None:
            if last_idx is not None and 1 < (i - last_idx) <= max_gap_frames:
                p0 = tracking_records[last_idx]["ball_position"]
                p1 = rec["ball_position"]
                n0 = tracking_records[last_idx]["ball_norm"]
                n1 = rec["ball_norm"]
                span = i - last_idx
                for k in range(1, span):
                    alpha = k / span
                    mid = tracking_records[last_idx + k]
                    mid["ball_position"] = [
                        round(p0[0] + alpha * (p1[0] - p0[0]), 2),
                        round(p0[1] + alpha * (p1[1] - p0[1]), 2),
                    ]
                    mid["ball_norm"] = [
                        round(n0[0] + alpha * (n1[0] - n0[0]), 4),
                        round(n0[1] + alpha * (n1[1] - n0[1]), 4),
                    ]
                    mid["ball_interpolated"] = True
                    filled += 1
            last_idx = i
    return filled


class VideoAnalysisPipeline:
    def __init__(self, model_name: str = "yolov8n.pt"):
        if model_name.startswith("models/") and not os.path.exists(model_name):
            model_name = "yolov8n.pt"

        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.current_model_name = model_name
        self.model = self._load_detector(model_name)
        self.scoreboard_reader = ScoreboardReader()
        self.cache_dir = os.path.join("storage", "cache")
        os.makedirs(self.cache_dir, exist_ok=True)

    def _load_detector(self, model_name: str):
        if "rtdetr" in model_name.lower():
            return RTDETR(model_name)
        return YOLO(model_name)

    def _get_cache_path(
        self,
        input_path: str,
        start_frame: int,
        end_frame: int,
        stride: int,
        model_name: str,
        tracker_name: str,
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.50
    ) -> str:
        stat = os.stat(input_path)
        sig = (
            f"{os.path.basename(input_path)}_{stat.st_size}_{start_frame}_{end_frame}_"
            f"{stride}_{model_name}_{tracker_name}_{round(conf_thresh, 2)}_{round(iou_thresh, 2)}_v4"
        )
        digest = hashlib.md5(sig.encode()).hexdigest()[:14]
        return os.path.join(self.cache_dir, f"tracks_{digest}.pkl")

    def _calibrate_teams(
            self,
            input_path: str,
            start_frame: int,
            end_frame: int,
            cam_filter: TacticalCameraFilter,
            sport: str = "Fotbal (Football)",
            color_hint_0: str = "Auto-detect",
            color_hint_1: str = "Auto-detect",
            scoreboard_lab_0: np.ndarray | None = None,
            scoreboard_lab_1: np.ndarray | None = None,
            filter_non_tactical: bool = True,
            max_sample_frames: int = 15
    ) -> TeamClassifier:
        classifier = TeamClassifier(outlier_threshold=72.0, sport=sport)
        cap = cv2.VideoCapture(input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        span = max(1, end_frame - start_frame)
        step = max(1, span // max_sample_frames)
        player_class_ids, _ = resolve_sport_class_ids(self.model)

        current_frame = start_frame
        sampled = 0
        while cap.isOpened() and current_frame < end_frame and sampled < max_sample_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if (current_frame - start_frame) % step == 0:
                results = self.model(frame, classes=player_class_ids, imgsz=640, device=self.device, verbose=False)[0]
                detections = sv.Detections.from_ultralytics(results)
                if filter_non_tactical:
                    is_tact, _ = cam_filter.classify_frame(frame, detections.xyxy)
                else:
                    is_tact = True
                if is_tact:
                    for xyxy in detections.xyxy:
                        classifier.collect_sample(frame, xyxy)
                    sampled += 1
            current_frame += 1

        #print(f"🔎 PASS DEBUG: {pass_dbg}", flush=True)
        cap.release()
        classifier.fit(
            color_hint_0=color_hint_0,
            color_hint_1=color_hint_1,
            scoreboard_lab_0=scoreboard_lab_0,
            scoreboard_lab_1=scoreboard_lab_1
        )

        return classifier

    #@staticmethod
    #def reconcile_goals_with_scoreboard(
    #        timeline_events: list[dict],
    #        team_metrics: dict,
    #        resolved_names: tuple[str, str],
    #        score_timeline: list[tuple[float, int, int]],
    #        window_after_sec: float = 25.0
    #) -> list[dict]:

    @staticmethod
    def reconcile_goals_with_scoreboard(
            timeline_events: list[dict],
            team_metrics: dict,
            resolved_names: tuple[str, str],
            score_timeline: list[tuple[float, int, int]],
            window_after_sec: float = 25.0
    ) -> list[dict]:
        if len(score_timeline) < 2:
            return timeline_events

        # 1. Verifică golurile detectate vizual — dacă scorul nu crește, le trece ca anulate
        verified_events = []
        for ev in timeline_events:
            if "GOL" in str(ev.get("label", "")) or str(ev.get("event_type", "")).lower() == "goal":
                t_ev = float(ev.get("timestamp_sec", 0.0))
                att_name = ev.get("attacking_team")
                att_id = 0 if att_name == resolved_names[0] else 1

                before = [s for s in score_timeline if s[0] <= t_ev + 1.0]
                after = [s for s in score_timeline if t_ev + 2.0 <= s[0] <= t_ev + window_after_sec]
                if before and after:
                    b_s = before[-1][1 + att_id]
                    a_s = max(s[1 + att_id] for s in after)
                    if a_s <= b_s:
                        ev["event_type"] = "Gol anulat / Ocazie mare"
                        ev["label"] = f"⚠️ GOL ANULAT ({t_ev}s) — {att_name} (scor neschimbat)"
                        if team_metrics[att_id].get("goals", 0) > 0:
                            team_metrics[att_id]["goals"] -= 1
            verified_events.append(ev)

        # 2. Recuperează golurile ratate de detector atunci când scorul crește pe tabelă
        for i in range(1, len(score_timeline)):
            t_prev, p0, p1 = score_timeline[i - 1]
            t_curr, c0, c1 = score_timeline[i]
            for att_id, (old_s, new_s) in enumerate(((p0, c0), (p1, c1))):
                if new_s == old_s + 1:
                    already_has_goal = any(
                        ("GOL" in str(e.get("label", "")) and "ANULAT" not in str(e.get("label", "")))
                        and t_prev - 5.0 <= float(e.get("timestamp_sec", 0.0)) <= t_curr + 2.0
                        and e.get("attacking_team") == resolved_names[att_id]
                        for e in verified_events
                    )
                    if not already_has_goal:
                        # Caută ultimul șut al echipei în interval ca timestamp de referință
                        cand_shots = [
                            e for e in verified_events
                            if "șut" in str(e.get("event_type", "")).lower()
                               and t_prev - 5.0 <= float(e.get("timestamp_sec", 0.0)) <= t_curr
                               and e.get("attacking_team") == resolved_names[att_id]
                        ]
                        t_goal = cand_shots[-1]["timestamp_sec"] if cand_shots else round((t_prev + t_curr) * 0.5,
                                                                                          2)
                        team_metrics[att_id]["goals"] = team_metrics[att_id].get("goals", 0) + 1
                        verified_events.append({
                            "event_id": len(verified_events) + 1,
                            "event_type": "Goal",
                            "frame_index": 0,
                            "timestamp_sec": t_goal,
                            "attacking_team": resolved_names[att_id],
                            "defending_team": resolved_names[1 - att_id],
                            "flank": "Centru",
                            "players_count": 0,
                            "label": f"⚽ GOL confirmat de tabelă ({t_goal}s) — {resolved_names[att_id]} ({c0}-{c1})"
                        })

        verified_events.sort(key=lambda e: float(e.get("timestamp_sec", 0.0)))
        return verified_events

    def process_video(
        self,
        input_path: str,
        session_dir: str,
        team_names: tuple[str, str] = ("Team A", "Team B"),
        color_hints: tuple[str, str] = ("Auto-detect", "Auto-detect"),
        sport: str = "Fotbal (Football)",
        homography_corners: dict | None = None,
        start_sec: float = 0.0,
        duration_sec: float | None = None,
        model_name: str = "yolov8n.pt",
        tracker_name: str = "bytetrack.yaml",
        conf_thresh: float = 0.15,
        iou_thresh: float = 0.50,
        frame_skip: int = 0,
        filter_non_tactical: bool = True,
        progress_callback=None
    ) -> dict:

        if model_name.startswith("models/") and not os.path.exists(model_name):
            print(f"[WARN] Modelul custom {model_name} nu a fost găsit; se folosește fallback yolov8n.pt.")
            model_name = "yolov8n.pt"

        if model_name != self.current_model_name:
            self.model = self._load_detector(model_name)
            self.current_model_name = model_name

        if progress_callback:
            progress_callback(6)

        video_info = sv.VideoInfo.from_video_path(input_path)
        fps = video_info.fps or 25.0

        start_frame = int(max(0, start_sec * fps))
        if duration_sec and duration_sec > 0:
            end_frame = int(min(video_info.total_frames, start_frame + duration_sec * fps))
        else:
            end_frame = int(min(video_info.total_frames, start_frame + fps * 60 * 15))

        total_target_frames = max(1, end_frame - start_frame)
        frame_stride = max(1, int(frame_skip)) if frame_skip and frame_skip > 0 else 1

        # 1. Citire automată a tabelei de scor
        sb_info = self.scoreboard_reader.detect_from_video(input_path, start_frame, end_frame)
        t0_name, t1_name = team_names
        c0_hint, c1_hint = color_hints
        sb_lab0, sb_lab1 = None, None
        scoreboard_detected_meta = None

        if sb_info:
            scoreboard_detected_meta = {
                "source": sb_info["source"],
                "team_0_abbr": sb_info["team_0_abbr"],
                "team_1_abbr": sb_info["team_1_abbr"]
            }
            if t0_name.lower().startswith("auto") or t0_name == "Team A":
                t0_name = sb_info["team_0_name"]
            if t1_name.lower().startswith("auto") or t1_name == "Team B":
                t1_name = sb_info["team_1_name"]

            sb_c0 = sb_info.get("team_0_color_hint", "Auto-detect")
            sb_c1 = sb_info.get("team_1_color_hint", "Auto-detect")
            # Dacă ambele echipe au aceeași culoare pe tabelă/siglă, lăsăm auto-detect pe teren
            if sb_c0 != "Auto-detect" and sb_c0 == sb_c1:
                sb_c0, sb_c1 = "Auto-detect", "Auto-detect"

            if c0_hint == "Auto-detect":
                c0_hint = sb_c0
                sb_lab0 = sb_info.get("team_0_lab")
            if c1_hint == "Auto-detect":
                c1_hint = sb_c1
                sb_lab1 = sb_info.get("team_1_lab")

        if t0_name.lower().startswith("auto"):
            t0_name = "Team A"
        if t1_name.lower().startswith("auto"):
            t1_name = "Team B"
        resolved_names = (t0_name, t1_name)

        if progress_callback:
            progress_callback(12)

        cam_filter = TacticalCameraFilter(sport=sport)
        team_classifier = self._calibrate_teams(
            input_path,
            start_frame,
            end_frame,
            cam_filter=cam_filter,
            sport=sport,
            color_hint_0=c0_hint,
            color_hint_1=c1_hint,
            scoreboard_lab_0=sb_lab0,
            scoreboard_lab_1=sb_lab1,
            filter_non_tactical=filter_non_tactical
        )
        if progress_callback:
            progress_callback(20)

        hc = homography_corners or {}
        use_auto_h = hc.get("auto_homography", True)
        sport_cfg = get_sport_config(sport)
        kp_model_path = sport_cfg.keypoint_model_path

        if use_auto_h:
            mapper = AutoPitchHomographyMapper(
                frame_w=video_info.width,
                frame_h=video_info.height,
                sport=sport,
                keypoint_model_path=kp_model_path,
                device=self.device,
                top_left_pct=(hc.get("tl_x", 18.0), hc.get("tl_y", 22.0)),
                top_right_pct=(hc.get("tr_x", 82.0), hc.get("tr_y", 22.0)),
                bottom_right_pct=(hc.get("br_x", 98.0), hc.get("br_y", 94.0)),
                bottom_left_pct=(hc.get("bl_x", 2.0), hc.get("bl_y", 94.0)),
            )
        else:
            calib_sec = float(hc.get("calib_sec", start_sec))
            calib_frame_idx = int(max(0, calib_sec * fps))
            mapper = InteractiveOpticalFlowMapper(
                frame_w=video_info.width,
                frame_h=video_info.height,
                top_left_pct=(hc.get("tl_x", 18.0), hc.get("tl_y", 22.0)),
                top_right_pct=(hc.get("tr_x", 82.0), hc.get("tr_y", 22.0)),
                bottom_right_pct=(hc.get("br_x", 98.0), hc.get("br_y", 94.0)),
                bottom_left_pct=(hc.get("bl_x", 2.0), hc.get("bl_y", 94.0)),
                dst_x_range=(float(hc.get("dst_x0", 0.0)), float(hc.get("dst_x1", 1.0))),
                dst_y_range=(float(hc.get("dst_y0", 0.0)), float(hc.get("dst_y1", 1.0))),
                track_camera_motion=bool(hc.get("track_camera_motion", True)),
                calib_frame_idx=calib_frame_idx,
            )
            mapper.precompute_bidirectional(input_path, start_frame, end_frame, frame_stride)

        jersey_recognizer = JerseyNumberRecognizer(
            model_path=os.path.join("models", "jersey_number.pt"),
            device=self.device
        )

        # Prag de confidență adaptat sporturilor indoor (unde spectatorii sunt foarte aproape de teren)
        s_low = sport.lower()
        effective_conf = (
            max(conf_thresh, 0.32)
            if ("baschet" in s_low or "basketball" in s_low or "handbal" in s_low or "handball" in s_low or "volei" in s_low or "volleyball" in s_low)
            else conf_thresh
        )

        # Cache de tracking salvat per configurație
        cache_path = self._get_cache_path(
            input_path, start_frame, end_frame, frame_stride, model_name, tracker_name, effective_conf, iou_thresh
        )
        cached_tracks = None
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as cf:
                    cached_tracks = pickle.load(cf)
            except Exception:
                cached_tracks = None
        new_cache_data = {}

        output_video_path = os.path.join(session_dir, "annotated_video.mp4")
        metadata_path = os.path.join(session_dir, "tracking_data.json")

        radar_w = video_info.width
        radar_h = max(230, int(video_info.height * 0.42))
        base_pitch = draw_2d_pitch_canvas(width=radar_w, height=radar_h, sport=sport)
        combined_h = video_info.height + radar_h

        tracking_records = []
        track_team_votes = {}
        clean_id_map = {}
        last_positions = {}
        smooth_positions = {}
        ema_alpha = 0.35
        def_actions_count = {0: 0, 1: 0}
        last_def_action_frame = {0: -9999, 1: -9999}
        last_sprint_frame = {}
        pitch_len_m, pitch_wid_m = get_sport_pitch_dimensions(sport)
        kin_cfg = get_sport_kinematic_thresholds(sport)
        dt_sec = frame_stride / max(1.0, fps)

        ball_detections_count = 0
        tactical_frames_count = 0
        ignored_closeup_frames_count = 0

        pass_dbg = {"ctrl": 0, "same_team": 0, "diff_tid": 0, "dist_ok": 0}


        last_ball_pos = None
        last_ball_norm = None
        ball_missing_streak = 0

        frozen_radar_players = []
        frozen_radar_ball = None
        frozen_attacking_team = None

        ev_labels = get_sport_event_labels(sport)
        last_ball_owner = None
        last_event_frame = {"pass": -999, "shot": -999, "chance": -999}
        prev_ball_norm = None

        team_metrics = {
            0: {
                "name": resolved_names[0],
                "zone_counts": {"left": 0, "center": 0, "right": 0},
                "player_distances": {},
                "norm_x_positions": [],
                "attacking_frames": 0,
                "passes": 0,
                "line_breaking_passes": 0,
                "shots": 0,
                "sprints": 0
            },
            1: {
                "name": resolved_names[1],
                "zone_counts": {"left": 0, "center": 0, "right": 0},
                "player_distances": {},
                "norm_x_positions": [],
                "attacking_frames": 0,
                "passes": 0,
                "line_breaking_passes": 0,
                "shots": 0,
                "sprints": 0
            }
        }
        timeline_events = []

        cap = cv2.VideoCapture(input_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        out_fps = fps / frame_stride
        out = FFmpegVideoWriter(output_video_path, out_fps, video_info.width, combined_h)
        out_w, out_h = out.even_w, out.even_h

        player_class_ids, ball_class_ids = resolve_sport_class_ids(self.model)
        target_classes = player_class_ids + ball_class_ids

        frame_idx = start_frame
        processed_count = 0

        while cap.isOpened() and frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_idx - start_frame) % frame_stride != 0:
                frame_idx += 1
                continue

            if cached_tracks is not None and frame_idx in cached_tracks:
                p_xyxy_arr, p_tids_arr, b_xyxy_arr, b_conf_arr = cached_tracks[frame_idx]
            else:
                ball_conf_floor = min(effective_conf, 0.08)
                player_conf_floor = max(effective_conf, 0.22)

                results = self.model.track(
                    frame,
                    persist=True,
                    tracker=tracker_name,
                    classes=target_classes,
                    imgsz=1280,
                    conf=ball_conf_floor,
                    iou=iou_thresh,
                    device=self.device,
                    verbose=False
                )[0]
                all_dets = sv.Detections.from_ultralytics(results)

                confs = all_dets.confidence if all_dets.confidence is not None else np.ones(len(all_dets))
                p_mask = np.isin(all_dets.class_id, player_class_ids) & (confs >= player_conf_floor)
                b_mask = np.isin(all_dets.class_id, ball_class_ids) & (confs >= ball_conf_floor)

                p_dets = all_dets[p_mask]
                b_dets = all_dets[b_mask]

                p_xyxy_arr = p_dets.xyxy
                p_tids_arr = p_dets.tracker_id if p_dets.tracker_id is not None else np.array([None] * len(p_xyxy_arr))
                b_xyxy_arr = b_dets.xyxy
                b_conf_arr = b_dets.confidence if b_dets.confidence is not None else np.ones(len(b_xyxy_arr))
                new_cache_data[frame_idx] = (p_xyxy_arr, p_tids_arr, b_xyxy_arr, b_conf_arr)

            if filter_non_tactical:
                is_tactical, cam_reason = cam_filter.classify_frame(frame, p_xyxy_arr)
            else:
                is_tactical, cam_reason = True, "TACTICAL_FORCED"

            detected_pitch_kps = []
            if is_tactical:
                tactical_frames_count += 1
                try:
                    detected_pitch_kps = mapper.update_from_frame(frame, frame_idx=frame_idx, player_boxes=p_xyxy_arr)
                except TypeError:
                    detected_pitch_kps = mapper.update_from_frame(frame)
            else:
                ignored_closeup_frames_count += 1

            current_ball_pos = None
            current_ball_bbox = None
            current_ball_norm = None
            if len(b_xyxy_arr) > 0:
                best_b_idx = int(np.argmax(b_conf_arr))
                b_xyxy = b_xyxy_arr[best_b_idx]
                current_ball_bbox = b_xyxy
                bx = float((b_xyxy[0] + b_xyxy[2]) / 2)
                by = float((b_xyxy[1] + b_xyxy[3]) / 2)
                current_ball_pos = (bx, by)
                if is_tactical:
                    raw_ball_norm = mapper.map_point(bx, by)
                    current_ball_norm = filter_ball_outlier(
                        last_ball_norm,
                        raw_ball_norm,
                        pitch_length_m=pitch_len_m,
                        pitch_width_m=pitch_wid_m,
                        max_step_m=7.5,
                    )
                    last_ball_pos = current_ball_pos
                    last_ball_norm = current_ball_norm
                    ball_missing_streak = 0
                    ball_detections_count += 1
            elif is_tactical and last_ball_pos is not None and ball_missing_streak < 12:
                # Fallback mini-SAHI: crop 640x640 centrat pe ultima poziție a mingii
                cx_b, cy_b = int(last_ball_pos[0]), int(last_ball_pos[1])
                half = 320
                x1 = max(0, cx_b - half)
                y1 = max(0, cy_b - half)
                x2 = min(video_info.width, cx_b + half)
                y2 = min(video_info.height, cy_b + half)
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    crop_res = self.model.predict(
                    crop,
                    classes=ball_class_ids,
                    imgsz=640,
                    conf=0.05,
                    device=self.device,
                    verbose=False
                    )[0]
                    c_dets = sv.Detections.from_ultralytics(crop_res)
                    if len(c_dets) > 0:
                        best_ci = int(np.argmax(c_dets.confidence))
                        bx1, by1, bx2, by2 = c_dets.xyxy[best_ci]
                        # Ignoră false positive uriașe (nu poate fi o minge > 45px în 720p)
                        if (bx2 - bx1) < 45 and (by2 - by1) < 45:
                            fx = float((bx1 + bx2) / 2 + x1)
                            fy = float((by1 + by2) / 2 + y1)
                            raw_b_norm = mapper.map_point(fx, fy)
                            current_ball_pos = (fx, fy)
                            current_ball_bbox = np.array([bx1 + x1, by1 + y1, bx2 + x1, by2 + y1])
                            current_ball_norm = filter_ball_outlier(
                                last_ball_norm, raw_b_norm,
                                pitch_length_m=pitch_len_m, pitch_width_m=pitch_wid_m, max_step_m=7.5
                            )
                            last_ball_pos = current_ball_pos
                            last_ball_norm = current_ball_norm
                            ball_missing_streak = 0
                            ball_detections_count += 1
                if current_ball_pos is None:
                    current_ball_pos = last_ball_pos
                    current_ball_norm = last_ball_norm
                    ball_missing_streak += 1

            ts_sec = round(frame_idx / fps, 2)
            frame_record = {
                "frame_index": frame_idx,
                "timestamp_sec": ts_sec,
                "is_tactical": is_tactical,
                "camera_state": cam_reason,
                "attacking_team": None,
                "defending_team": None,
                "attack_flank": None,
                "ball_position": [round(current_ball_pos[0], 2), round(current_ball_pos[1], 2)] if current_ball_pos else None,
                "ball_norm": [round(current_ball_norm[0], 4), round(current_ball_norm[1], 4)] if current_ball_norm else None,
                "players": []
            }

            team_norm_x = {0: [], 1: []}
            team_norm_y = {0: [], 1: []}
            team_pixel_players = {0: [], 1: []}
            annotated = frame.copy()

            for kx, ky in detected_pitch_kps:
                cv2.circle(annotated, (kx, ky), 4, (0, 255, 120), -1)

            ball_holder_tid = None
            if is_tactical and current_ball_pos is not None and len(p_xyxy_arr) > 0:
                min_d = 75.0
                for idx_p, p_box in enumerate(p_xyxy_arr):
                    px_f = float((p_box[0] + p_box[2]) / 2)
                    py_f = float(p_box[3])
                    if getattr(mapper, "has_dynamic_lock", False) and not mapper.is_inside_court(px_f, py_f):
                        continue
                    d = np.hypot(px_f - current_ball_pos[0], py_f - current_ball_pos[1])
                    if d < min_d and p_tids_arr[idx_p] is not None:
                        min_d = d
                        raw_h_tid = int(p_tids_arr[idx_p])
                        ball_holder_tid = clean_id_map.setdefault(raw_h_tid, len(clean_id_map) + 1)

            for i, xyxy in enumerate(p_xyxy_arr):
                cx = float((xyxy[0] + xyxy[2]) / 2)
                by = float(xyxy[3])

                # Elimină spectatorii, antrenorii și banca de rezerve atunci când terenul este calibrat
                if is_tactical and getattr(mapper, "has_dynamic_lock", False):
                    is_indoor = any(k in sport.lower() for k in
                                    ("baschet", "basketball", "handbal", "handball", "volei", "volleyball"))
                    margin_x = 0.12 if is_indoor else 0.05
                    margin_y = 0.12 if is_indoor else 0.06

                    # Elimină spectatorii, antrenorii și banca de rezerve atunci când terenul este calibrat
                    if is_tactical and getattr(mapper, "has_dynamic_lock", False):
                        if not mapper.is_inside_court(cx, by, margin_norm_x=margin_x, margin_norm_y=margin_y):
                            continue

                raw_tid = int(p_tids_arr[i]) if p_tids_arr[i] is not None else None
                tid = clean_id_map.setdefault(raw_tid, len(clean_id_map) + 1) if raw_tid is not None else None
                raw_team, color_bgr = team_classifier.predict(frame, xyxy)

                if tid is not None:
                    votes = track_team_votes.setdefault(tid, {0: 0, 1: 0, -1: 0})
                    votes[raw_team] += 1
                    stable_team = max(votes, key=votes.get)
                    if stable_team in (0, 1) and team_classifier.is_calibrated:
                        color_bgr = team_classifier.team_colors_bgr[stable_team]
                    else:
                        color_bgr = (160, 160, 160)
                else:
                    stable_team = raw_team

                jersey_num = jersey_recognizer.detect_and_vote(frame, xyxy, tid) if is_tactical else None
                display_badge = format_player_badge(tid, jersey_num)

                raw_nx, raw_ny = mapper.map_point(cx, by)
                if tid is not None and is_tactical:
                    if tid in smooth_positions:
                        prev_sx, prev_sy = smooth_positions[tid]
                        nx = ema_alpha * raw_nx + (1.0 - ema_alpha) * prev_sx
                        ny = ema_alpha * raw_ny + (1.0 - ema_alpha) * prev_sy
                    else:
                        nx, ny = raw_nx, raw_ny
                    smooth_positions[tid] = (nx, ny)
                else:
                    nx, ny = raw_nx, raw_ny

                if is_tactical and stable_team in (0, 1):
                    team_norm_x[stable_team].append(nx)
                    team_norm_y[stable_team].append(ny)
                    team_pixel_players[stable_team].append((tid, cx, by, nx, ny))
                    team_metrics[stable_team]["norm_x_positions"].append(nx)

                    if tid is not None:
                        if tid in last_positions:
                            dx_m = (nx - last_positions[tid][0]) * pitch_len_m
                            dy_m = (ny - last_positions[tid][1]) * pitch_wid_m
                            dist_m = float(np.hypot(dx_m, dy_m))
                            speed_kmh = (dist_m / max(0.05, dt_sec)) * 3.6
                            if dist_m < 14.0 and speed_kmh < kin_cfg["max_human_kmh"]:
                                p_dists = team_metrics[stable_team]["player_distances"]
                                p_dists[tid] = p_dists.get(tid, 0.0) + dist_m
                                if speed_kmh >= kin_cfg["sprint_kmh"] and dist_m >= 0.45:
                                    if (frame_idx - last_sprint_frame.get(tid, -9999)) >= int(fps * 3.0):
                                        team_metrics[stable_team]["sprints"] += 1
                                        last_sprint_frame[tid] = frame_idx
                        last_positions[tid] = (nx, ny)

                team_tag = resolved_names[stable_team] if stable_team in (0, 1) else "Ref/GK"

                draw_broadcast_player_ellipse(annotated, xyxy, color_bgr, label_id=display_badge)
                if tid is not None and tid == ball_holder_tid:
                    draw_pointer_triangle(annotated, int(cx), int(xyxy[1]), (0, 0, 255))

                frame_record["players"].append({
                    "track_id": tid,
                    "jersey_number": jersey_num,
                    "team_id": stable_team,
                    "team_name": team_tag,
                    "bbox": [round(float(c), 2) for c in xyxy],
                    "position": [round(cx, 2), round(by, 2)],
                    "pitch_norm": [round(nx, 4), round(ny, 4)]
                })

            if current_ball_pos is not None:
                bx_i, by_i = int(current_ball_pos[0]), int(current_ball_pos[1])
                top_y_b = int(current_ball_bbox[1]) if current_ball_bbox is not None else (by_i - 8)
                draw_pointer_triangle(annotated, bx_i, top_y_b, (0, 235, 80))

            if is_tactical:
                att_id = None
                if current_ball_pos is not None and (team_pixel_players[0] or team_pixel_players[1]):
                    candidates = []
                    for t_id in (0, 1):
                        for tid, px, py, nx, ny in team_pixel_players[t_id]:
                            d_px = np.hypot(px - current_ball_pos[0], py - current_ball_pos[1])
                            candidates.append((d_px, t_id, tid, nx, ny))
                    candidates.sort(key=lambda item: item[0])
                    best_d, best_team, best_tid, b_nx, b_ny = candidates[0]
                    att_id = best_team

                    dist_ball_player_m = 99.0
                    if current_ball_norm is not None:
                        dist_ball_player_m = float(np.hypot(
                            (b_nx - current_ball_norm[0]) * pitch_len_m,
                            (b_ny - current_ball_norm[1]) * pitch_wid_m
                        ))
                    if getattr(mapper, "has_dynamic_lock", False) and current_ball_norm is not None:
                        has_ball_control = dist_ball_player_m <= kin_cfg["control_m"]
                    else:
                        has_ball_control = (
                            (dist_ball_player_m <= max(kin_cfg["control_m"] * 1.4, 3.2))
                            or (best_d < max(65.0, video_info.width * 0.065))
                        )

                    # Acțiuni defensive reale pentru PPDA (pressing la < 2.8m de purtătorul mingii)
                    if has_ball_control and best_team in (0, 1) and current_ball_norm is not None:
                        def_team = 1 - best_team
                        if (frame_idx - last_def_action_frame[def_team]) >= int(fps * 1.5):
                            for _, _, _, d_nx, d_ny in team_pixel_players[def_team]:
                                d_to_ball_m = float(np.hypot(
                                    (d_nx - current_ball_norm[0]) * pitch_len_m,
                                    (d_ny - current_ball_norm[1]) * pitch_wid_m
                                ))
                                if d_to_ball_m <= 2.8:
                                    def_actions_count[def_team] += 1
                                    last_def_action_frame[def_team] = frame_idx
                                    break

                    if has_ball_control and best_tid is not None:
                        pass_dbg["ctrl"] += 1
                        if last_ball_owner is not None:
                            prev_team, prev_tid, prev_f, prev_ox, prev_oy = last_ball_owner
                            if prev_team == best_team:
                                pass_dbg["same_team"] += 1
                                if prev_tid != best_tid:
                                    pass_dbg["diff_tid_only"] = pass_dbg.get("diff_tid_only", 0) + 1
                                    if (frame_idx - prev_f) >= 1:
                                        pass_dbg["diff_tid"] += 1
                                        pass_dist_m = float(
                                            np.hypot((b_nx - prev_ox) * pitch_len_m, (b_ny - prev_oy) * pitch_wid_m))
                                        if pass_dist_m >= min(kin_cfg["min_pass_m"], 1.0):
                                            pass_dbg["dist_ok"] += 1
                                            team_metrics[best_team]["passes"] += 1
                                            long_gain_m = abs(b_nx - prev_ox) * pitch_len_m
                                            if long_gain_m >= kin_cfg["prog_pass_m"] or pass_dist_m >= (
                                                    kin_cfg["prog_pass_m"] * 1.35):
                                                team_metrics[best_team]["line_breaking_passes"] += 1
                                            if (frame_idx - last_event_frame["pass"]) >= int(fps * 0.6):
                                                flk = "Stânga" if b_ny < 0.33 else (
                                                    "Centru" if b_ny < 0.67 else "Dreapta")
                                                timeline_events.append({
                                                    "event_id": len(timeline_events) + 1,
                                                    "event_type": ev_labels["pass"],
                                                    "frame_index": frame_idx,
                                                    "timestamp_sec": ts_sec,
                                                    "attacking_team": resolved_names[best_team],
                                                    "defending_team": resolved_names[1 - best_team],
                                                    "flank": flk,
                                                    "players_count": len(team_norm_x[0]) + len(team_norm_x[1]),
                                                    "label": f"{ev_labels['pass']} ({ts_sec}s, {round(pass_dist_m, 1)}m) — {resolved_names[best_team]} pe {flk}"
                                                })
                                                last_event_frame["pass"] = frame_idx
                        last_ball_owner = (best_team, best_tid, frame_idx, b_nx, b_ny)

                    if prev_ball_norm is not None and current_ball_norm is not None:
                        dx_m = (current_ball_norm[0] - prev_ball_norm[0]) * pitch_len_m
                        dy_m = (current_ball_norm[1] - prev_ball_norm[1]) * pitch_wid_m
                        ball_speed_mps = float(np.hypot(dx_m, dy_m)) / max(0.02, dt_sec)

                        in_goal_zone = (current_ball_norm[0] < 0.17 or current_ball_norm[0] > 0.83)
                        goal_x = 0.0 if current_ball_norm[0] < 0.5 else 1.0
                        vec_ball = np.array([dx_m, dy_m], dtype=np.float32)
                        vec_goal = np.array([
                            (goal_x - prev_ball_norm[0]) * pitch_len_m,
                            (0.5 - prev_ball_norm[1]) * pitch_wid_m
                        ], dtype=np.float32)
                        norm_b = float(np.linalg.norm(vec_ball))
                        norm_g = float(np.linalg.norm(vec_goal))
                        cos_angle = float(np.dot(vec_ball, vec_goal) / (norm_b * norm_g)) if (
                                    norm_b > 1e-3 and norm_g > 1e-3) else 0.0

                        moving_toward_goal = cos_angle >= 0.72
                        in_central_corridor = (0.25 <= current_ball_norm[1] <= 0.75)
                        shot_speed_ok = ball_speed_mps >= kin_cfg["shot_mps"]

                        if shot_speed_ok and in_goal_zone and moving_toward_goal and in_central_corridor and (
                                frame_idx - last_event_frame["shot"]) >= int(fps * 3.0):
                            team_metrics[att_id]["shots"] += 1
                            flk = "Stânga" if current_ball_norm[1] < 0.33 else (
                                "Centru" if current_ball_norm[1] < 0.67 else "Dreapta")
                            timeline_events.append({
                                "event_id": len(timeline_events) + 1,
                                "event_type": ev_labels["shot"],
                                "frame_index": frame_idx,
                                "timestamp_sec": ts_sec,
                                "attacking_team": resolved_names[att_id],
                                "defending_team": resolved_names[1 - att_id],
                                "flank": flk,
                                "players_count": len(team_norm_x[0]) + len(team_norm_x[1]),
                                "label": f"🔥 {ev_labels['shot']} ({ts_sec}s) — {resolved_names[att_id]} ({flk})"
                            })
                            last_event_frame["shot"] = frame_idx

                            in_goal_mouth = (current_ball_norm[0] <= 0.05 or current_ball_norm[0] >= 0.95) and (
                                        0.35 <= current_ball_norm[1] <= 0.65)
                            if in_goal_mouth:
                                team_metrics[att_id]["goals"] = team_metrics[att_id].get("goals", 0) + 1
                                timeline_events.append({
                                    "event_id": len(timeline_events) + 1,
                                    "event_type": ev_labels.get("goal", "Goal"),
                                    "frame_index": frame_idx,
                                    "timestamp_sec": ts_sec,
                                    "attacking_team": resolved_names[att_id],
                                    "defending_team": resolved_names[1 - att_id],
                                    "flank": "Centru",
                                    "players_count": len(team_norm_x[0]) + len(team_norm_x[1]),
                                    "label": f"⚽ GOL ({ts_sec}s) — {resolved_names[att_id]}"
                                })
                            last_event_frame["shot"] = frame_idx

                elif team_norm_x[0] and team_norm_x[1]:
                    spread_0 = max(team_norm_x[0]) - min(team_norm_x[0])
                    spread_1 = max(team_norm_x[1]) - min(team_norm_x[1])
                    att_id = 0 if spread_0 >= spread_1 else 1

                prev_ball_norm = current_ball_norm

                if att_id is not None:
                    def_id = 1 - att_id
                    team_metrics[att_id]["attacking_frames"] += 1
                    frame_record["attacking_team"] = resolved_names[att_id]
                    frame_record["defending_team"] = resolved_names[def_id]

                ref_ny = current_ball_norm[1] if current_ball_norm is not None else (
                    float(np.mean(team_norm_y[att_id])) if (att_id is not None and team_norm_y[att_id]) else None
                )
                if ref_ny is not None:
                    if ref_ny < 0.33:
                        frame_record["attack_flank"] = "Stânga"
                    elif ref_ny < 0.67:
                        frame_record["attack_flank"] = "Centru"
                    else:
                        frame_record["attack_flank"] = "Dreapta"

                for t_id in (0, 1):
                    if team_norm_y[t_id]:
                        ty = float(np.mean(team_norm_y[t_id]))
                        if ty < 0.33:
                            team_metrics[t_id]["zone_counts"]["left"] += 1
                        elif ty < 0.67:
                            team_metrics[t_id]["zone_counts"]["center"] += 1
                        else:
                            team_metrics[t_id]["zone_counts"]["right"] += 1

                total_players_frame = len(team_norm_x[0]) + len(team_norm_x[1])
                if total_players_frame >= 4 and (frame_idx - last_event_frame["chance"]) >= int(fps * 4) and frame_record["attacking_team"]:
                    flank_str = frame_record["attack_flank"] or "Centru"
                    timeline_events.append({
                        "event_id": len(timeline_events) + 1,
                        "event_type": ev_labels["chance"],
                        "frame_index": frame_idx,
                        "timestamp_sec": ts_sec,
                        "attacking_team": frame_record["attacking_team"],
                        "defending_team": frame_record["defending_team"],
                        "flank": flank_str,
                        "players_count": total_players_frame,
                        "label": f"{ev_labels['chance']} ({ts_sec}s) — {frame_record['attacking_team']} pe {flank_str}"
                    })
                    last_event_frame["chance"] = frame_idx

                frozen_radar_players = frame_record["players"]
                #frozen_radar_ball = current_ball_norm
                if current_ball_norm is not None:
                    frozen_radar_ball = current_ball_norm
                elif ball_missing_streak > 15:
                    frozen_radar_ball = None
                frozen_attacking_team = frame_record["attacking_team"]

                if frame_record["attacking_team"]:
                    flank_txt = (frame_record["attack_flank"] or "-").replace("â", "a").replace("ă", "a").replace("î", "i").replace("ș", "s").replace("ț", "t")
                    phase_banner = f"[{sport.split(' ')[0].upper()}] ATAC: {frame_record['attacking_team']} ({flank_txt})"
                    cv2.rectangle(annotated, (10, 10), (590, 42), (20, 20, 20), -1)
                    cv2.putText(annotated, phase_banner, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
            else:
                last_positions.clear()
                prev_ball_norm = None
                cv2.rectangle(annotated, (10, 10), (460, 42), (30, 30, 140), -1)
                cv2.putText(annotated, f"CADRU NON-TACTIC: {cam_reason}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

            radar_frame = render_live_radar_frame(
                base_pitch=base_pitch,
                players=frozen_radar_players,
                ball_norm_pos=frozen_radar_ball,
                team_colors_bgr=team_classifier.team_colors_bgr,
                team_names=resolved_names,
                attacking_team=frozen_attacking_team,
                is_tactical=is_tactical,
                pause_reason=cam_reason
            )
            combined_frame = np.vstack((annotated, radar_frame))
            if combined_frame.shape[1] != out_w or combined_frame.shape[0] != out_h:
                combined_frame = cv2.resize(combined_frame, (out_w, out_h))
            out.write(combined_frame)

            tracking_records.append(frame_record)
            frame_idx += 1
            processed_count += 1
            if progress_callback and processed_count % 15 == 0:
                progress_callback(20 + int(((frame_idx - start_frame) / total_target_frames) * 70))

        print(f"🔎 PASS DEBUG: {pass_dbg}", flush=True)
        cap.release()
        out.release()

        filled_ball = interpolate_ball_positions(tracking_records, max_gap_frames=18)
        print(
            f"⚽ Ball frames: {ball_detections_count} detectate + {filled_ball} interpolate / {tactical_frames_count} cadre tactice",
            flush=True)

        score_timeline = self.scoreboard_reader.read_score_timeline(
            input_path, start_frame, end_frame, sample_every_sec=5.0
        )
        timeline_events = self.reconcile_goals_with_scoreboard(
            timeline_events, team_metrics, resolved_names, score_timeline
        )


        if cached_tracks is None and new_cache_data:
            try:
                with open(cache_path, "wb") as cf:
                    pickle.dump(new_cache_data, cf)
            except Exception:
                pass

        total_phase_frames = (team_metrics[0]["attacking_frames"] + team_metrics[1]["attacking_frames"]) or 1
        teams_summary = {}

        for t_id in (0, 1):
            tm = team_metrics[t_id]
            z_total = sum(tm["zone_counts"].values()) or 1
            top_p = sorted(tm["player_distances"].items(), key=lambda x: x[1], reverse=True)[:5]
            avg_line_pct = round(float(np.mean(tm["norm_x_positions"])) * 100.0, 1) if tm["norm_x_positions"] else 50.0
            bgr = team_classifier.team_colors_bgr.get(t_id, (200, 200, 200))
            hex_color = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"

            total_dist_m = sum(tm["player_distances"].values())
            opp_passes = max(1, team_metrics[1 - t_id]["passes"])
            def_actions = max(1, def_actions_count[t_id])
            ppda_val = round(opp_passes / def_actions, 2)

            teams_summary[str(t_id)] = {
                "name": tm["name"],
                "jersey_hex": hex_color,
                "bgr": list(bgr),
                "attacking_share_pct": round((tm["attacking_frames"] / total_phase_frames) * 100, 1),
                "avg_line_height_pct": avg_line_pct,
                "estimated_passes": tm["passes"],
                "line_breaking_passes": tm["line_breaking_passes"],
                "estimated_shots": tm["shots"],
                "total_distance_km": round(total_dist_m / 1000.0, 2),
                "sprint_count": tm["sprints"],
                "ppda_index": ppda_val,
                "estimated_shots": tm["shots"],
                "goals": tm.get("goals", 0),
                "attacking_distribution_pct": {
                    "left": round((tm["zone_counts"]["left"] / z_total) * 100, 1),
                    "center": round((tm["zone_counts"]["center"] / z_total) * 100, 1),
                    "right": round((tm["zone_counts"]["right"] / z_total) * 100, 1)
                },
                "top_active_players": [{"track_id": pid, "movement_score": round(dist, 1)} for pid, dist in top_p]
            }

        summary_stats = {
            "sport": sport,
            "scoreboard_detected": scoreboard_detected_meta,
            "event_labels": ev_labels,
            "radar_quality": mapper.get_quality_metrics(),
            "video_info": {
                "width": video_info.width,
                "height": video_info.height,
                "fps": fps,
                "frame_stride": frame_stride,
                "start_sec": round(start_frame / fps, 1),
                "end_sec": round(frame_idx / fps, 1),
                "analyzed_seconds": round((frame_idx - start_frame) / fps, 1),
                "ball_detected_frames": ball_detections_count,
                "tactical_frames": tactical_frames_count,
                "filtered_closeup_frames": ignored_closeup_frames_count
            },
            "teams": teams_summary,
            "flashscore_stats": build_flashscore_tiered_stats(teams_summary, ev_labels, scoreboard_detected_meta),
            "timeline_events": timeline_events,
            "frames": tracking_records
        }

        with open(metadata_path, "w") as f:
            json.dump(summary_stats, f, indent=2)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        return summary_stats


def build_flashscore_tiered_stats(teams_summary: dict, ev_labels: dict, scoreboard_meta: dict | None = None) -> list[dict]:
    """Construiește comparația stil Flashscore organizată pe niveluri de încredere (A / B / C)."""
    t0 = teams_summary.get("0", {})
    t1 = teams_summary.get("1", {})
    pass_lbl = ev_labels.get("pass", "Pase")
    shot_lbl = ev_labels.get("shot", "Șuturi")

    stats_list = [
        {
            "key": "possession",
            "label": "Posesie / Control Teritorial",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("attacking_share_pct", 50.0)),
            "away_val": float(t1.get("attacking_share_pct", 50.0)),
            "unit": "%",
            "note": "Calculat determinist din proximitatea mingii și poziția jucătorilor proiectată 2D."
        },
        {
            "key": "distance_km",
            "label": "Distanță Totală Parcursă",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("total_distance_km", 0.0)),
            "away_val": float(t1.get("total_distance_km", 0.0)),
            "unit": "km",
            "note": "Integrare metrică a deplasărilor tuturor jucătorilor urmăriți pe terenul 2D."
        },
        {
            "key": "sprints",
            "label": "Sprinturi (> 24 km/h)",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": int(t0.get("sprint_count", 0)),
            "away_val": int(t1.get("sprint_count", 0)),
            "unit": "",
            "note": "Numărul intervalelor în care viteza instantanee 2D depășește pragul de 24 km/h."
        },
        {
            "key": "line_height",
            "label": "Înălțime Medie Bloc Echipă",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("avg_line_height_pct", 50.0)),
            "away_val": float(t1.get("avg_line_height_pct", 50.0)),
            "unit": "%",
            "note": "Poziția medie pe axa longitudinală a terenului a jucătorilor de câmp."
        },
        {
            "key": "passes",
            "label": f"{pass_lbl} Estimate",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": int(t0.get("estimated_passes", 0)),
            "away_val": int(t1.get("estimated_passes", 0)),
            "unit": "",
            "note": "Detectat prin transferul posesiei mingii între coechipieri pe traiectoria 2D."
        },
        {
            "key": "line_breaking_passes",
            "label": f"{pass_lbl} Care Sparg Liniile",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": int(t0.get("line_breaking_passes", 0)),
            "away_val": int(t1.get("line_breaking_passes", 0)),
            "unit": "",
            "note": "Pase progresive care depășesc cel puțin o linie defensivă adversă."
        },
        {
            "key": "ppda",
            "label": "Indice Pressing (PPDA)",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": float(t0.get("ppda_index", 0.0)),
            "away_val": float(t1.get("ppda_index", 0.0)),
            "unit": "",
            "note": "Pase adverse permise per acțiune defensivă (valoare mai mică = pressing mai agresiv)."
        },
        {
            "key": "shots",
            "label": f"{shot_lbl} Estimate",
            "tier": "C",
            "tier_label": "Nivel C • Asistat VLM / Heuristic",
            "home_val": int(t0.get("estimated_shots", 0)),
            "away_val": int(t1.get("estimated_shots", 0)),
            "unit": "",
            "note": "Necesită confirmare vizuală VLM/arbitraj pentru diferențierea șut pe poartă vs blocat."
        },
        {
            "key": "goals",
            "label": "Goluri",
            "tier": "C",
            "tier_label": "Nivel C • Validat CV + Tabelă Scor",
            "home_val": int(t0.get("goals", 0)),
            "away_val": int(t1.get("goals", 0)),
            "unit": "",
            "note": "Detectat vizual pe traiectoria mingii și reconciliat cu tabela de scor TV."
        },
    ]

    if scoreboard_meta and scoreboard_meta.get("score_0") is not None and scoreboard_meta.get("score_1") is not None:
        stats_list.insert(0, {
            "key": "tv_score",
            "label": f"Scor Oficial TV ({scoreboard_meta.get('source', 'OCR')})",
            "tier": "C",
            "tier_label": "Nivel C • Extras OCR Tabelă TV",
            "home_val": scoreboard_meta.get("score_0"),
            "away_val": scoreboard_meta.get("score_1"),
            "unit": "",
            "note": "Citit automat din grafica tabelei de scor a transmisiunii TV."
        })

    return stats_list


def rerender_swapped_video(input_path: str, session_dir: str) -> dict:
    metadata_path = os.path.join(session_dir, "tracking_data.json")
    output_video_path = os.path.join(session_dir, "annotated_video.mp4")

    with open(metadata_path, "r") as f:
        stats = json.load(f)

    sport = stats.get("sport", "Fotbal (Football)")
    v_info = stats["video_info"]
    fps = v_info["fps"]
    frame_stride = v_info.get("frame_stride", 1)

    t0 = stats["teams"]["0"]
    t1 = stats["teams"]["1"]
    stats["teams"]["0"], stats["teams"]["1"] = t1, t0

    new_names = (stats["teams"]["0"]["name"], stats["teams"]["1"]["name"])
    new_colors_bgr = {
        0: tuple(stats["teams"]["0"].get("bgr", (255, 140, 0))),
        1: tuple(stats["teams"]["1"].get("bgr", (0, 215, 255)))
    }

    old_n0, old_n1 = t0["name"], t1["name"]

    for ev in stats.get("timeline_events", []):
        if ev.get("attacking_team") == old_n0:
            ev["attacking_team"] = old_n1
            ev["defending_team"] = old_n0
        elif ev.get("attacking_team") == old_n1:
            ev["attacking_team"] = old_n0
            ev["defending_team"] = old_n1
        if "label" in ev:
            ev["label"] = (
                ev["label"]
                .replace(old_n0, "__TMP__")
                .replace(old_n1, old_n0)
                .replace("__TMP__", old_n1)
            )

    radar_w = v_info["width"]
    radar_h = max(230, int(v_info["height"] * 0.42))
    base_pitch = draw_2d_pitch_canvas(width=radar_w, height=radar_h, sport=sport)
    combined_h = v_info["height"] + radar_h

    cap = cv2.VideoCapture(input_path)
    out_fps = fps / frame_stride
    out = FFmpegVideoWriter(output_video_path, out_fps, v_info["width"], combined_h)
    out_w, out_h = out.even_w, out.even_h

    frozen_players = []
    frozen_ball = None
    frozen_att = None

    for rec in stats["frames"]:
        f_idx = rec["frame_index"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break

        is_tactical = rec.get("is_tactical", True)
        cam_reason = rec.get("camera_state", "TACTICAL_WIDE")

        if rec.get("attacking_team") == old_n0:
            rec["attacking_team"] = old_n1
            rec["defending_team"] = old_n0
        elif rec.get("attacking_team") == old_n1:
            rec["attacking_team"] = old_n0
            rec["defending_team"] = old_n1

        annotated = frame.copy()
        for p in rec["players"]:
            tid = p.get("team_id", -1)
            if tid in (0, 1):
                new_tid = 1 - tid
                p["team_id"] = new_tid
                p["team_name"] = new_names[new_tid]
                color_bgr = new_colors_bgr[new_tid]
            else:
                color_bgr = (160, 160, 160)

            lbl_badge = format_player_badge(p.get("track_id"), p.get("jersey_number"))
            draw_broadcast_player_ellipse(annotated, p["bbox"], color_bgr, label_id=lbl_badge)

        b_pos = rec.get("ball_position")
        b_norm = tuple(rec["ball_norm"]) if rec.get("ball_norm") else None
        if b_pos:
            draw_pointer_triangle(annotated, int(b_pos[0]), int(b_pos[1]) - 6, (0, 235, 80))

        if is_tactical:
            frozen_players = rec["players"]
            frozen_ball = b_norm
            frozen_att = rec.get("attacking_team")
            if rec.get("attacking_team"):
                flank_txt = (rec.get("attack_flank") or "-").replace("â", "a").replace("ă", "a").replace("î", "i").replace("ș", "s").replace("ț", "t")
                phase_banner = f"[{sport.split(' ')[0].upper()}] ATAC: {rec['attacking_team']} ({flank_txt})"
                cv2.rectangle(annotated, (10, 10), (590, 42), (20, 20, 20), -1)
                cv2.putText(annotated, phase_banner, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        else:
            cv2.rectangle(annotated, (10, 10), (460, 42), (30, 30, 140), -1)
            cv2.putText(annotated, f"CADRU NON-TACTIC: {cam_reason}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)

        radar_frame = render_live_radar_frame(
            base_pitch=base_pitch,
            players=frozen_players,
            ball_norm_pos=frozen_ball,
            team_colors_bgr=new_colors_bgr,
            team_names=new_names,
            attacking_team=frozen_att,
            is_tactical=is_tactical,
            pause_reason=cam_reason
        )
        combined = np.vstack((annotated, radar_frame))
        if combined.shape[1] != out_w or combined.shape[0] != out_h:
            combined = cv2.resize(combined, (out_w, out_h))
        out.write(combined)
    #print(f"🔎 PASS DEBUG: {pass_dbg}", flush=True)
    cap.release()
    out.release()

    stats["flashscore_stats"] = build_flashscore_tiered_stats(stats["teams"], stats.get("event_labels", {}), stats.get("scoreboard_detected"))
    with open(metadata_path, "w") as f:
        json.dump(stats, f, indent=2)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return stats
