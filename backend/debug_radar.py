import os
import sys
import json
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from backend.pitch_radar import (
    AutoPitchHomographyMapper,
    SOCCER_PITCH_32_KEYPOINTS_NORM,
    draw_2d_pitch_canvas,
)
from backend.pipeline import resolve_sport_class_ids


# Segmentele terenului de fotbal în coordonate normalizate [0..1, 0..1] pentru verificarea vizuală a reproiecției
PITCH_TEMPLATE_LINES = [
    # Contur exterior teren
    ((0.0, 0.0), (1.0, 0.0)),
    ((1.0, 0.0), (1.0, 1.0)),
    ((1.0, 1.0), (0.0, 1.0)),
    ((0.0, 1.0), (0.0, 0.0)),
    # Linie mediană
    ((0.5, 0.0), (0.5, 1.0)),
    # Careu 16m stânga
    ((0.0, 0.2035), (0.1571, 0.2035)),
    ((0.1571, 0.2035), (0.1571, 0.7965)),
    ((0.1571, 0.7965), (0.0, 0.7965)),
    # Careu 6m stânga
    ((0.0, 0.3653), (0.0524, 0.3653)),
    ((0.0524, 0.3653), (0.0524, 0.6347)),
    ((0.0524, 0.6347), (0.0, 0.6347)),
    # Careu 16m dreapta
    ((1.0, 0.2035), (0.8429, 0.2035)),
    ((0.8429, 0.2035), (0.8429, 0.7965)),
    ((0.8429, 0.7965), (1.0, 0.7965)),
    # Careu 6m dreapta
    ((1.0, 0.3653), (0.9476, 0.3653)),
    ((0.9476, 0.3653), (0.9476, 0.6347)),
    ((0.9476, 0.6347), (1.0, 0.6347)),
]


def draw_reprojected_pitch_overlay(frame_bgr: np.ndarray, H_img_to_pitch: np.ndarray) -> np.ndarray:
    """Proiectează liniile template-ului 2D înapoi pe cadrul camerei (folosind H^-1) pentru validare vizuală."""
    out = frame_bgr.copy()
    try:
        H_inv = np.linalg.inv(H_img_to_pitch)
    except np.linalg.LinAlgError:
        return out

    h, w = out.shape[:2]
    for p1_norm, p2_norm in PITCH_TEMPLATE_LINES:
        pts_pitch = np.array([[p1_norm], [p2_norm]], dtype=np.float32)
        pts_img = cv2.perspectiveTransform(pts_pitch, H_inv).reshape(-1, 2)
        x1, y1 = int(round(pts_img[0][0])), int(round(pts_img[0][1]))
        x2, y2 = int(round(pts_img[1][0])), int(round(pts_img[1][1]))
        if (-w <= x1 <= 2 * w) and (-h <= y1 <= 2 * h) and (-w <= x2 <= 2 * w) and (-h <= y2 <= 2 * h):
            cv2.line(out, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)
    return out


def run_radar_diagnostic(
    video_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 15.0,
    sample_count: int = 6,
    out_dir: str = os.path.join("storage", "debug_radar"),
):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nu pot deschide videoclipul: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_f = int(max(0, start_sec * fps))
    end_f = int(min(total_frames, start_f + max(1.0, duration_sec) * fps))
    step = max(1, (end_f - start_f) // max(1, sample_count))

    kp_path = os.path.join("models", "football_pitch_keypoints.pt")
    kp_exists = os.path.exists(kp_path)
    kp_size_kb = round(os.path.getsize(kp_path) / 1024.0, 1) if kp_exists else 0.0

    mapper = AutoPitchHomographyMapper(
        frame_w=w,
        frame_h=h,
        sport="Fotbal (Football)",
        keypoint_model_path=kp_path,
        device=device,
        conf_threshold=0.25,
    )
    det_model = YOLO("yolov8n.pt")
    player_ids, _ = resolve_sport_class_ids(det_model)

    print("=" * 72)
    print(f"DIAGNOZĂ RADAR 2D | Device: {device} | Rezoluție video: {w}x{h} @ {fps:.1f} FPS")
    print(f"Model keypoints: {kp_path} | Există: {kp_exists} ({kp_size_kb} KB) | Încărcat: {mapper.kp_model is not None}")
    print(f"Interval analizat: {start_sec}s -> {round(end_f / fps, 1)}s (cadrele {start_f}..{end_f})")
    print("=" * 72)

    report_frames = []
    base_pitch = draw_2d_pitch_canvas(width=800, height=520, sport="Fotbal (Football)")

    for idx_sample, f_idx in enumerate(range(start_f, end_f, step)):
        if idx_sample >= sample_count:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break

        raw_kps_above_thresh = 0
        reproj_err_px = None
        kp_vis = frame.copy()

        # 1. Inspectăm output-ul brut al modelului de keypoints (dacă există)
        if mapper.kp_model is not None:
            res_kp = mapper.kp_model(frame, imgsz=1280, conf=0.25, device=device, verbose=False)[0]
            if res_kp.keypoints is not None and len(res_kp.keypoints.xy) > 0:
                xy = res_kp.keypoints.xy[0].cpu().numpy()
                confs = (
                    res_kp.keypoints.conf[0].cpu().numpy()
                    if res_kp.keypoints.conf is not None
                    else np.ones(len(xy), dtype=np.float32)
                )
                src_pts, dst_pts = [], []
                for k_i in range(min(len(xy), len(SOCCER_PITCH_32_KEYPOINTS_NORM))):
                    px, py = float(xy[k_i][0]), float(xy[k_i][1])
                    c = float(confs[k_i])
                    if c >= 0.25 and px > 2.0 and py > 2.0:
                        raw_kps_above_thresh += 1
                        src_pts.append([px, py])
                        dst_pts.append(SOCCER_PITCH_32_KEYPOINTS_NORM[k_i])
                        cv2.circle(kp_vis, (int(px), int(py)), 6, (0, 255, 0), -1)
                        cv2.putText(
                            kp_vis,
                            f"{k_i}:{c:.2f}",
                            (int(px) + 6, int(py) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )

                if len(src_pts) >= 4:
                    H_test, _ = cv2.findHomography(np.float32(src_pts), np.float32(dst_pts), cv2.RANSAC, 6.0)
                    if H_test is not None and abs(H_test[2, 2]) > 1e-6:
                        H_inv = np.linalg.inv(H_test)
                        reproj_pts = cv2.perspectiveTransform(
                            np.float32(dst_pts).reshape(-1, 1, 2), H_inv
                        ).reshape(-1, 2)
                        errs = np.linalg.norm(np.float32(src_pts) - reproj_pts, axis=1)
                        reproj_err_px = round(float(np.mean(errs)), 2)

        # 2. Rulăm update-ul efectiv al mapper-ului
        _ = mapper.update_from_frame(frame)
        H_cur = mapper.H.copy()
        det_affine = round(float(np.linalg.det(H_cur[:2, :2])), 6)

        # 3. Reproiectăm liniile terenului peste cadru
        overlay_vis = draw_reprojected_pitch_overlay(kp_vis, H_cur)

        # 4. Detectăm jucătorii și verificăm unde cad picioarele lor pe terenul 2D (FĂRĂ clip!)
        det_res = det_model(frame, classes=player_ids, imgsz=640, conf=0.25, device=device, verbose=False)[0]
        boxes = det_res.boxes.xyxy.cpu().numpy() if det_res.boxes is not None else np.empty((0, 4))

        radar_vis = base_pitch.copy()
        rh, rw = radar_vis.shape[:2]
        inside_count = 0
        raw_mapped_sample = []

        for box in boxes:
            foot_x = float((box[0] + box[2]) * 0.5)
            foot_y = float(box[3])
            pt_raw = cv2.perspectiveTransform(np.array([[[foot_x, foot_y]]], dtype=np.float32), H_cur)[0][0]
            rx_norm, ry_norm = float(pt_raw[0]), float(pt_raw[1])
            is_inside = (-0.02 <= rx_norm <= 1.02) and (-0.02 <= ry_norm <= 1.02)
            if is_inside:
                inside_count += 1
            raw_mapped_sample.append([round(rx_norm, 3), round(ry_norm, 3)])

            px_2d = int(np.clip(rx_norm, 0.0, 1.0) * (rw - 52) + 26)
            py_2d = int(np.clip(ry_norm, 0.0, 1.0) * (rh - 56) + 28)
            col = (0, 255, 0) if is_inside else (0, 0, 255)
            cv2.circle(radar_vis, (px_2d, py_2d), 8, col, -1)

        inside_pct = round((inside_count / max(1, len(boxes))) * 100.0, 1)

        # Salvăm imaginea combinată (stânga: cadru + keypoints + reproiecție | dreapta: radar 2D)
        radar_resized = cv2.resize(radar_vis, (int(h * (rw / rh)), h))
        combined = np.hstack((overlay_vis, radar_resized))
        out_img_path = os.path.join(out_dir, f"diag_frame_{f_idx}.jpg")
        cv2.imwrite(out_img_path, combined)

        row_info = {
            "frame_idx": f_idx,
            "timestamp_sec": round(f_idx / fps, 2),
            "kps_above_025": raw_kps_above_thresh,
            "dynamic_lock": mapper.has_dynamic_lock,
            "det_H_affine": det_affine,
            "reproj_error_px": reproj_err_px,
            "players_detected": len(boxes),
            "players_inside_pitch_pct": inside_pct,
            "sample_raw_coords": raw_mapped_sample[:4],
            "image_saved": out_img_path,
        }
        report_frames.append(row_info)
        print(
            f"[Cadru {f_idx} | {row_info['timestamp_sec']}s] "
            f"KPs>=0.25: {raw_kps_above_thresh} | Lock: {mapper.has_dynamic_lock} | "
            f"ReprojErr: {reproj_err_px}px | Jucători în teren: {inside_pct}% ({inside_count}/{len(boxes)}) | "
            f"Exemplu coords: {raw_mapped_sample[:2]}"
        )

    cap.release()
    summary_path = os.path.join(out_dir, "diagnostic_report.json")
    with open(summary_path, "w") as f:
        json.dump(report_frames, f, indent=2)
    print(f"\n✅ Raport JSON și imagini de control salvate în: {out_dir}/")


if __name__ == "__main__":
    vid = sys.argv[1] if len(sys.argv) > 1 else ""
    s_sec = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    d_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
    if not vid:
        print("Utilizare: python3 -m backend.debug_radar <cale_video> [start_sec] [duration_sec]")
        sys.exit(1)
    run_radar_diagnostic(vid, start_sec=s_sec, duration_sec=d_sec)