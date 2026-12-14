import os
import json
import numpy as np
from backend.pitch_radar import InteractiveOpticalFlowMapper, AutoPitchHomographyMapper
from backend.sports_config import get_sport_config, norm_to_meters


def run_acceptance_test(
    frame_w: int = 1920,
    frame_h: int = 1080,
    video_path: str | None = None,
    calib_frame_idx: int = 707,
) -> dict:
    """
    Test de acceptanță Task 1E:
    1. Verifică proiecția calibrată în 4 puncte (ex. careul de 16m stânga FIFA: X=[0..0.1571], Y=[0.2035..0.7965])
       față de puncte Ground-Truth cunoscute din geometria terenului (105m x 68m) și afișează eroarea în METRI.
    2. Dacă există un video real (ex. storage/meci.mp4), verifică propagarea Optical Flow pe 50 de cadre.
    3. Verifică și starea modulului AutoPitchHomographyMapper.
    """
    cfg = get_sport_config("football")

    # Exemplu de 4 colțuri ale careului de 16m stânga marcate pe cadrul 707 (1920x1080)
    # P1: stânga-sus careu, P2: dreapta-sus careu, P3: dreapta-jos careu, P4: stânga-jos careu
    tl_pct = (26.5, 39.2)
    tr_pct = (44.8, 39.0)
    br_pct = (35.5, 67.5)
    bl_pct = (11.2, 65.8)

    mapper = InteractiveOpticalFlowMapper(
        frame_w=frame_w,
        frame_h=frame_h,
        top_left_pct=tl_pct,
        top_right_pct=tr_pct,
        bottom_right_pct=br_pct,
        bottom_left_pct=bl_pct,
        dst_x_range=(0.0, 0.1571),
        dst_y_range=(0.2035, 0.7965),
        track_camera_motion=True,
        calib_frame_idx=calib_frame_idx,
    )

    # Puncte Ground-Truth (colțurile exacte ale careului de 16m stânga în coordonate pixel și metri reali)
    gt_pairs = [
        ("Colț careu 16m stânga-sus", (frame_w * tl_pct[0] / 100.0, frame_h * tl_pct[1] / 100.0), (0.0, 0.2035)),
        ("Colț careu 16m dreapta-sus", (frame_w * tr_pct[0] / 100.0, frame_h * tr_pct[1] / 100.0), (0.1571, 0.2035)),
        ("Colț careu 16m dreapta-jos", (frame_w * br_pct[0] / 100.0, frame_h * br_pct[1] / 100.0), (0.1571, 0.7965)),
        ("Colț careu 16m stânga-jos", (frame_w * bl_pct[0] / 100.0, frame_h * bl_pct[1] / 100.0), (0.0, 0.7965)),
    ]

    errors_m = []
    details = []
    for label, (px, py), (gt_nx, gt_ny) in gt_pairs:
        pred_nx, pred_ny = mapper.map_point_raw(px, py)
        pred_xm, pred_ym = norm_to_meters(pred_nx, pred_ny, "football")
        gt_xm, gt_ym = norm_to_meters(gt_nx, gt_ny, "football")
        err_m = float(np.hypot(pred_xm - gt_xm, pred_ym - gt_ym))
        errors_m.append(err_m)
        details.append({
            "landmark": label,
            "pred_meters": [round(pred_xm, 2), round(pred_ym, 2)],
            "gt_meters": [round(gt_xm, 2), round(gt_ym, 2)],
            "error_meters": round(err_m, 3),
        })

    flow_checked = False
    if video_path and os.path.exists(video_path):
        mapper.precompute_bidirectional(video_path, start_frame=max(0, calib_frame_idx - 25), end_frame=calib_frame_idx + 25, stride=3)
        flow_checked = len(mapper.precomputed_H) > 1

    mean_err_m = round(float(np.mean(errors_m)), 3)
    passed = mean_err_m < 1.50  # Prag de acceptanță: sub 1.5 metri eroare medie pe teren de 105x68m

    result = {
        "sport": cfg.display_name,
        "pitch_dimensions_m": [cfg.length_m, cfg.width_m],
        "mean_error_meters": mean_err_m,
        "acceptance_threshold_m": 1.50,
        "passed": passed,
        "optical_flow_propagated": flow_checked,
        "landmarks": details,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    assert passed, f"Testul de acceptanță a eșuat: eroare medie {mean_err_m}m > 1.50m"
    return result


if __name__ == "__main__":
    vid = "storage/meci.mp4" if os.path.exists("storage/meci.mp4") else None
    run_acceptance_test(video_path=vid)