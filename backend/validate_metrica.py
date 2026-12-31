import os
import argparse
import numpy as np
import pandas as pd


PITCH_LEN_M = 105.0
PITCH_WID_M = 68.0

# Praguri identice cu get_sport_kinematic_thresholds("Fotbal") din pipeline.py
SPRINT_KMH = 24.0
MIN_PASS_M = 3.5
PROG_PASS_M = 13.0
SHOT_MPS = 14.0
MAX_HUMAN_KMH = 38.0
SPRINT_COOLDOWN_SEC = 3.0
PASS_COOLDOWN_SEC = 0.6
SHOT_COOLDOWN_SEC = 3.0


def match_events(gt_times: list[float], pred_times: list[float], tol_sec: float = 2.0) -> dict:
    matched_gt = set()
    matched_pred = set()
    errors = []

    for gi, gt in enumerate(gt_times):
        best_pi, best_diff = None, float("inf")
        for pi, pt in enumerate(pred_times):
            if pi in matched_pred:
                continue
            diff = abs(pt - gt)
            if diff <= tol_sec and diff < best_diff:
                best_diff = diff
                best_pi = pi
        if best_pi is not None:
            matched_gt.add(gi)
            matched_pred.add(best_pi)
            errors.append(best_diff)

    tp = len(matched_gt)
    fp = max(0, len(pred_times) - tp)
    fn = max(0, len(gt_times) - tp)

    precision = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "gt_count": len(gt_times),
        "pred_count": len(pred_times),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_pct": round(precision, 1),
        "recall_pct": round(recall, 1),
        "f1_pct": round(f1, 1),
        "mean_time_err_sec": round(float(np.mean(errors)), 2) if errors else 0.0,
    }


def load_metrica_events(events_csv: str, max_sec: float | None = None) -> pd.DataFrame:
    df = pd.read_csv(events_csv)
    if max_sec is not None:
        df = df[df["Start Time [s]"] <= max_sec].copy()
    return df


def load_metrica_tracking(tracking_csv: str, max_sec: float | None = None) -> pd.DataFrame:
    raw = pd.read_csv(tracking_csv, skiprows=2)
    if max_sec is not None and "Time [s]" in raw.columns:
        raw = raw[raw["Time [s]"] <= max_sec].copy()
    return raw


def compute_kinematics_from_tracking(home_df: pd.DataFrame, away_df: pd.DataFrame, team_label: str = "Home"):
    df = home_df if team_label == "Home" else away_df
    times = df["Time [s]"].values
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.04

    player_cols = [c for c in df.columns if c.startswith("Player") and not c.endswith(".1")]
    ball_x_col = "Ball"
    ball_y_col = "Unnamed: " + str(df.columns.get_loc("Ball") + 1) if "Ball" in df.columns else None

    sprints = 0
    line_x_samples = []
    for pcol in player_cols:
        idx = df.columns.get_loc(pcol)
        if idx + 1 >= len(df.columns):
            continue
        x = pd.to_numeric(df.iloc[:, idx], errors="coerce").values
        y = pd.to_numeric(df.iloc[:, idx + 1], errors="coerce").values

        valid_x = x[~np.isnan(x)]
        if len(valid_x) > 0:
            line_x_samples.extend(valid_x.tolist())

        dx = np.diff(x) * PITCH_LEN_M
        dy = np.diff(y) * PITCH_WID_M
        speed_kmh = (np.hypot(dx, dy) / max(0.01, dt)) * 3.6

        last_s_t = -999.0
        for i, spd in enumerate(speed_kmh):
            if not np.isnan(spd) and SPRINT_KMH <= spd < MAX_HUMAN_KMH:
                if (times[i] - last_s_t) >= SPRINT_COOLDOWN_SEC:
                    sprints += 1
                    last_s_t = times[i]

    avg_line_pct = round(float(np.mean(line_x_samples)) * 100.0, 1) if line_x_samples else 50.0

    # Estimare șuturi din viteza mingii (ca în pipeline.py)
    pred_shot_times = []
    if ball_x_col in df.columns and ball_y_col and ball_y_col in df.columns:
        bx = pd.to_numeric(df[ball_x_col], errors="coerce").values
        by = pd.to_numeric(df[ball_y_col], errors="coerce").values
        bdx = np.diff(bx) * PITCH_LEN_M
        bdy = np.diff(by) * PITCH_WID_M
        b_spd = np.hypot(bdx, bdy) / max(0.01, dt)
        last_shot_t = -999.0
        for i in range(len(b_spd)):
            if np.isnan(b_spd[i]) or np.isnan(bx[i]) or np.isnan(by[i]):
                continue
            in_goal_zone = bx[i] < 0.24 or bx[i] > 0.76
            in_corridor = 0.15 <= by[i] <= 0.85
            if b_spd[i] > max(8.0, SHOT_MPS * 0.70) and in_goal_zone and in_corridor:
                if (times[i] - last_shot_t) >= SHOT_COOLDOWN_SEC:
                    pred_shot_times.append(float(times[i]))
                    last_shot_t = times[i]

    return {
        "sprints": sprints,
        "avg_line_height_pct": avg_line_pct,
        "pred_shot_times": pred_shot_times,
    }


def predict_passes_from_events(events_df: pd.DataFrame, team_name: str) -> list[float]:
    """Aplică exact filtrul de distanță/cooldown din pipeline.py asupra transferurilor de balon."""
    team_ev = events_df[(events_df["Team"] == team_name) & (events_df["Type"] == "PASS")].copy()
    pred_times = []
    last_t = -999.0
    for _, row in team_ev.iterrows():
        sx, sy = row.get("Start X"), row.get("Start Y")
        ex, ey = row.get("End X"), row.get("End Y")
        t = float(row["Start Time [s]"])
        if pd.isna(sx) or pd.isna(sy) or pd.isna(ex) or pd.isna(ey):
            continue
        dist_m = float(np.hypot((ex - sx) * PITCH_LEN_M, (ey - sy) * PITCH_WID_M))
        if dist_m >= MIN_PASS_M and (t - last_t) >= PASS_COOLDOWN_SEC:
            pred_times.append(t)
            last_t = t
    return pred_times


def compute_ppda(events_df: pd.DataFrame, team_name: str) -> float:
    opp = "Away" if team_name == "Home" else "Home"
    opp_passes = len(events_df[(events_df["Team"] == opp) & (events_df["Type"] == "PASS")])
    def_actions = len(events_df[(events_df["Team"] == team_name) & (events_df["Type"].isin(["CHALLENGE", "RECOVERY"]))])
    return round(opp_passes / max(1, def_actions), 2)


def main():
    parser = argparse.ArgumentParser(description="Validare Ground-Truth TACTICAI pe Metrica Sports Sample Data")
    parser.add_argument("--data-dir", default="metrica_data", help="Folderul cu CSV-urile Sample_Game_1")
    parser.add_argument("--max-sec", type=float, default=600.0, help="Secunde evaluate din meci (ex: 600 = primele 10 min)")
    parser.add_argument("--tol", type=float, default=2.0, help="Toleranță timestamp în secunde")
    args = parser.parse_args()

    ev_path = os.path.join(args.data_dir, "Sample_Game_1_RawEventsData.csv")
    home_path = os.path.join(args.data_dir, "Sample_Game_1_RawTrackingData_Home_Team.csv")
    away_path = os.path.join(args.data_dir, "Sample_Game_1_RawTrackingData_Away_Team.csv")

    for p in (ev_path, home_path, away_path):
        if not os.path.exists(p):
            print(f"[LIPSEȘTE] {p}")
            print(
                "\nDescarcă datele gratuite cu:\n"
                "  mkdir -p metrica_data\n"
                "  curl -L -o metrica_data/Sample_Game_1_RawEventsData.csv "
                "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawEventsData.csv\n"
                "  curl -L -o metrica_data/Sample_Game_1_RawTrackingData_Home_Team.csv "
                "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Home_Team.csv\n"
                "  curl -L -o metrica_data/Sample_Game_1_RawTrackingData_Away_Team.csv "
                "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_1/Sample_Game_1_RawTrackingData_Away_Team.csv"
            )
            return

    events_df = load_metrica_events(ev_path, max_sec=args.max_sec)
    home_df = load_metrica_tracking(home_path, max_sec=args.max_sec)
    away_df = load_metrica_tracking(away_path, max_sec=args.max_sec)

    print(f"\n=== Validare Metrica Sports (primele {args.max_sec:.0f}s, toleranță ±{args.tol}s) ===\n")

    for team in ("Home", "Away"):
        gt_passes = events_df[(events_df["Team"] == team) & (events_df["Type"] == "PASS")]["Start Time [s]"].astype(float).tolist()
        pred_passes = predict_passes_from_events(events_df, team)
        pass_metrics = match_events(gt_passes, pred_passes, tol_sec=args.tol)

        gt_shots = events_df[(events_df["Team"] == team) & (events_df["Type"] == "SHOT")]["Start Time [s]"].astype(float).tolist()
        kin = compute_kinematics_from_tracking(home_df, away_df, team_label=team)
        shot_metrics = match_events(gt_shots, kin["pred_shot_times"], tol_sec=args.tol)

        gt_ppda = compute_ppda(events_df, team)

        print(f"--- {team} Team ---")
        print(f"  Pase   : P={pass_metrics['precision_pct']}% | R={pass_metrics['recall_pct']}% | F1={pass_metrics['f1_pct']}% | Err={pass_metrics['mean_time_err_sec']}s ({pass_metrics['tp']}/{pass_metrics['gt_count']} GT)")
        print(f"  Șuturi : P={shot_metrics['precision_pct']}% | R={shot_metrics['recall_pct']}% | F1={shot_metrics['f1_pct']}% | Err={shot_metrics['mean_time_err_sec']}s ({shot_metrics['tp']}/{shot_metrics['gt_count']} GT)")
        print(f"  Sprinturi (>24 km/h): {kin['sprints']} | Linie medie: {kin['avg_line_height_pct']}% | PPDA: {gt_ppda}\n")


if __name__ == "__main__":
    main()
