import os
import cv2
import math
import yaml
import random
import argparse
import numpy as np
from pathlib import Path

# Scheme canonice normalizate [0..1, 0..1] pentru fiecare sport
COURT_KEYPOINTS_NORM = {
    "handball": np.float32([
        [0.00, 0.00], [0.00, 0.20], [0.00, 0.35], [0.00, 0.65], [0.00, 0.80], [0.00, 1.00], # 0-5 linia de fund stanga
        [0.15, 0.35], [0.15, 0.50], [0.15, 0.65],                                           # 6-8 semicerc 6m stanga
        [0.225, 0.25], [0.225, 0.50], [0.225, 0.75],                                        # 9-11 linie 9m stanga
        [0.50, 0.00], [0.50, 0.50], [0.50, 1.00],                                           # 12-14 linie centru
        [0.775, 0.25], [0.775, 0.50], [0.775, 0.75],                                        # 15-17 linie 9m dreapta
        [0.85, 0.35], [0.85, 0.50], [0.85, 0.65],                                           # 18-20 semicerc 6m dreapta
        [1.00, 0.00], [1.00, 0.20], [1.00, 0.35], [1.00, 0.65], [1.00, 0.80], [1.00, 1.00], # 21-26 linia de fund dreapta
    ]),
    "basketball": np.float32([
        [0.00, 0.00], [0.00, 0.34], [0.00, 0.66], [0.00, 1.00],                             # 0-3 fund stanga
        [0.207, 0.34], [0.207, 0.50], [0.207, 0.66],                                        # 4-6 caciula / aruncari libere stanga
        [0.24, 0.10], [0.28, 0.50], [0.24, 0.90],                                           # 7-9 arc 3 puncte stanga
        [0.50, 0.00], [0.50, 0.38], [0.50, 0.50], [0.50, 0.62], [0.50, 1.00],               # 10-14 centru + cerc
        [0.76, 0.10], [0.72, 0.50], [0.76, 0.90],                                           # 15-17 arc 3 puncte dreapta
        [0.793, 0.34], [0.793, 0.50], [0.793, 0.66],                                        # 18-20 caciula dreapta
        [1.00, 0.00], [1.00, 0.34], [1.00, 0.66], [1.00, 1.00],                             # 21-24 fund dreapta
    ]),
    "tennis": np.float32([
        [0.00, 0.00], [0.00, 0.125], [0.00, 0.50], [0.00, 0.875], [0.00, 1.00],             # 0-4 baseline stanga
        [0.23, 0.125], [0.23, 0.50], [0.23, 0.875],                                         # 5-7 service line stanga
        [0.50, 0.00], [0.50, 0.125], [0.50, 0.50], [0.50, 0.875], [0.50, 1.00],             # 8-12 fileu
        [0.77, 0.125], [0.77, 0.50], [0.77, 0.875],                                         # 13-15 service line dreapta
        [1.00, 0.00], [1.00, 0.125], [1.00, 0.50], [1.00, 0.875], [1.00, 1.00],             # 16-20 baseline dreapta
    ]),
    "volleyball": np.float32([
        [0.00, 0.00], [0.00, 0.50], [0.00, 1.00],                                           # 0-2 fund stanga
        [0.333, 0.00], [0.333, 0.50], [0.333, 1.00],                                        # 3-5 linie atac 3m stanga
        [0.50, 0.00], [0.50, 0.50], [0.50, 1.00],                                           # 6-8 centru / fileu
        [0.667, 0.00], [0.667, 0.50], [0.667, 1.00],                                        # 9-11 linie atac 3m dreapta
        [1.00, 0.00], [1.00, 0.50], [1.00, 1.00],                                           # 12-14 fund dreapta
    ]),
    "hockey": np.float32([
        [0.06, 0.00], [0.06, 0.35], [0.06, 0.65], [0.06, 1.00],                             # 0-3 linie poarta stanga
        [0.20, 0.25], [0.20, 0.75],                                                         # 4-5 buline angajament stanga
        [0.35, 0.00], [0.35, 0.50], [0.35, 1.00],                                           # 6-8 linie albastra stanga
        [0.50, 0.00], [0.50, 0.50], [0.50, 1.00],                                           # 9-11 linie rosie centru
        [0.65, 0.00], [0.65, 0.50], [0.65, 1.00],                                           # 12-14 linie albastra dreapta
        [0.80, 0.25], [0.80, 0.75],                                                         # 15-16 buline angajament dreapta
        [0.94, 0.00], [0.94, 0.35], [0.94, 0.65], [0.94, 1.00],                             # 17-20 linie poarta dreapta
    ]),
    "rugby": np.float32([
        [0.00, 0.00], [0.00, 0.50], [0.00, 1.00],                                           # 0-2 try line stanga
        [0.22, 0.00], [0.22, 0.50], [0.22, 1.00],                                           # 3-5 linie 22m stanga
        [0.40, 0.00], [0.40, 0.50], [0.40, 1.00],                                           # 6-8 linie 10m stanga
        [0.50, 0.00], [0.50, 0.50], [0.50, 1.00],                                           # 9-11 centru
        [0.60, 0.00], [0.60, 0.50], [0.60, 1.00],                                           # 12-14 linie 10m dreapta
        [0.78, 0.00], [0.78, 0.50], [0.78, 1.00],                                           # 15-17 linie 22m dreapta
        [1.00, 0.00], [1.00, 0.50], [1.00, 1.00],                                           # 18-20 try line dreapta
    ]),
}


def render_base_court(sport: str, w: int = 1200, h: int = 600) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if sport == "handball":
        # Parchet / Taraflex albastru-portocaliu
        bg = random.choice([(175, 110, 40), (140, 95, 45), (90, 130, 185)])
        outer = random.choice([(65, 115, 195), (50, 90, 150)])
        img[:] = outer
        cv2.rectangle(img, (60, 40), (w - 60, h - 40), bg, -1)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw, ch = x1 - x0, y1 - y0
        cv2.rectangle(img, (x0, y0), (x1, y1), (245, 245, 245), 4)
        cv2.line(img, (w // 2, y0), (w // 2, y1), (245, 245, 245), 4)
        r6, r9 = int(cw * 0.15), int(cw * 0.225)
        cv2.ellipse(img, (x0, h // 2), (r6, int(ch * 0.32)), 0, -90, 90, (245, 245, 245), 4)
        cv2.ellipse(img, (x1, h // 2), (r6, int(ch * 0.32)), 0, 90, 270, (245, 245, 245), 4)
        cv2.ellipse(img, (x0, h // 2), (r9, int(ch * 0.45)), 0, -90, 90, (245, 245, 245), 2)
        cv2.ellipse(img, (x1, h // 2), (r9, int(ch * 0.45)), 0, 90, 270, (245, 245, 245), 2)
    elif sport == "basketball":
        bg = random.choice([(85, 145, 205), (95, 155, 215), (75, 125, 185)])
        img[:] = (45, 65, 110)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw, ch = x1 - x0, y1 - y0
        cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (245, 245, 245), 4)
        cv2.line(img, (w // 2, y0), (w // 2, y1), (245, 245, 245), 4)
        cv2.circle(img, (w // 2, h // 2), int(ch * 0.12), (245, 245, 245), 4)
        kw = int(cw * 0.207)
        ky0, ky1 = y0 + int(ch * 0.34), y0 + int(ch * 0.66)
        cv2.rectangle(img, (x0, ky0), (x0 + kw, ky1), (245, 245, 245), 4)
        cv2.rectangle(img, (x1 - kw, ky0), (x1, ky1), (245, 245, 245), 4)
        cv2.ellipse(img, (x0 + 30, h // 2), (int(cw * 0.24), int(ch * 0.40)), 0, -85, 85, (245, 245, 245), 4)
        cv2.ellipse(img, (x1 - 30, h // 2), (int(cw * 0.24), int(ch * 0.40)), 0, 95, 265, (245, 245, 245), 4)
    elif sport == "tennis":
        bg = random.choice([(155, 95, 45), (55, 105, 195), (60, 135, 70)])
        img[:] = (50, 85, 65)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw, ch = x1 - x0, y1 - y0
        cv2.rectangle(img, (x0, y0), (x1, y1), bg, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (250, 250, 250), 4)
        sy0, sy1 = y0 + int(ch * 0.125), y0 + int(ch * 0.875)
        cv2.line(img, (x0, sy0), (x1, sy0), (250, 250, 250), 3)
        cv2.line(img, (x0, sy1), (x1, sy1), (250, 250, 250), 3)
        sx0, sx1 = x0 + int(cw * 0.23), x0 + int(cw * 0.77)
        cv2.line(img, (sx0, sy0), (sx0, sy1), (250, 250, 250), 3)
        cv2.line(img, (sx1, sy0), (sx1, sy1), (250, 250, 250), 3)
        cv2.line(img, (sx0, h // 2), (sx1, h // 2), (250, 250, 250), 3)
        cv2.line(img, (w // 2, y0 - 10), (w // 2, y1 + 10), (220, 220, 220), 5)
    elif sport == "volleyball":
        img[:] = (165, 95, 45)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw = x1 - x0
        cv2.rectangle(img, (x0, y0), (x1, y1), (75, 145, 220), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (250, 250, 250), 4)
        cv2.line(img, (x0 + int(cw * 0.333), y0), (x0 + int(cw * 0.333), y1), (250, 250, 250), 3)
        cv2.line(img, (x0 + int(cw * 0.667), y0), (x0 + int(cw * 0.667), y1), (250, 250, 250), 3)
        cv2.line(img, (w // 2, y0 - 10), (w // 2, y1 + 10), (245, 245, 245), 5)
    elif sport == "hockey":
        img[:] = (50, 50, 60)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw, ch = x1 - x0, y1 - y0
        cv2.rectangle(img, (x0, y0), (x1, y1), (238, 232, 226), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (30, 30, 30), 4)
        cv2.line(img, (x0 + int(cw * 0.06), y0), (x0 + int(cw * 0.06), y1), (40, 40, 210), 3)
        cv2.line(img, (x0 + int(cw * 0.94), y0), (x0 + int(cw * 0.94), y1), (40, 40, 210), 3)
        cv2.line(img, (x0 + int(cw * 0.35), y0), (x0 + int(cw * 0.35), y1), (200, 70, 30), 5)
        cv2.line(img, (x0 + int(cw * 0.65), y0), (x0 + int(cw * 0.65), y1), (200, 70, 30), 5)
        cv2.line(img, (w // 2, y0), (w // 2, y1), (40, 40, 210), 5)
    else:  # rugby
        img[:] = (35, 95, 40)
        x0, y0, x1, y1 = 60, 40, w - 60, h - 40
        cw = x1 - x0
        cv2.rectangle(img, (x0, y0), (x1, y1), (46, 130, 52), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (245, 245, 245), 4)
        for frac in [0.22, 0.40, 0.50, 0.60, 0.78]:
            cv2.line(img, (x0 + int(cw * frac), y0), (x0 + int(cw * frac), y1), (245, 245, 245), 3)

    # Adaugam ocluzii simulate (jucatori/umbre) ca modelul sa invete sa generalizeze
    for _ in range(random.randint(8, 16)):
        px = random.randint(80, w - 80)
        py = random.randint(60, h - 60)
        col = (random.randint(20, 240), random.randint(20, 240), random.randint(20, 240))
        cv2.ellipse(img, (px, py), (10, 24), 0, 0, 360, col, -1)

    return img, (60, 40, w - 60, h - 40)


def generate_dataset(sport: str, num_images: int = 2500, out_root: str = "datasets_synth"):
    sport = sport.lower().strip()
    if sport not in COURT_KEYPOINTS_NORM:
        raise ValueError(f"Sport nesuportat: {sport}")

    kpts_norm = COURT_KEYPOINTS_NORM[sport]
    num_kpts = len(kpts_norm)
    ds_dir = Path(out_root) / f"{sport}_court_2500"
    for split in ["train", "val"]:
        (ds_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (ds_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    out_w, out_h = 960, 540
    n_train = int(num_images * 0.85)

    for idx in range(num_images):
        split = "train" if idx < n_train else "val"
        base_img, (x0, y0, x1, y1) = render_base_court(sport, 1200, 600)
        cw, ch = x1 - x0, y1 - y0

        # Coordonate pixel in imaginea ortografica
        pts_src = np.float32([[x0 + kx * cw, y0 + ky * ch] for kx, ky in kpts_norm])

        # Simulam camera TV (perspectiva trapezoidala + pan + zoom)
        zoom = random.uniform(0.65, 1.35)
        pan_x = random.uniform(-180, 180)
        pan_y = random.uniform(-90, 90)
        top_squeeze = random.uniform(0.14, 0.34) * out_w

        src_quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        dst_quad = np.float32([
            [top_squeeze + pan_x, out_h * 0.16 + pan_y],
            [out_w - top_squeeze + pan_x, out_h * 0.16 + pan_y],
            [out_w * 0.98 * zoom + pan_x, out_h * 0.92 + pan_y],
            [out_w * 0.02 + pan_x, out_h * 0.92 + pan_y],
        ])
        M = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped = cv2.warpPerspective(base_img, M, (out_w, out_h), borderValue=(25, 30, 38))

        # Iluminare & zgomot realist
        alpha = random.uniform(0.8, 1.2)
        beta = random.randint(-20, 20)
        warped = cv2.convertScaleAbs(warped, alpha=alpha, beta=beta)

        pts_dst = cv2.perspectiveTransform(pts_src.reshape(-1, 1, 2), M).reshape(-1, 2)

        kpt_tokens = []
        vis_pts = []
        for px, py in pts_dst:
            if 0 <= px < out_w and 0 <= py < out_h:
                kpt_tokens.append(f"{px / out_w:.6f} {py / out_h:.6f} 2")
                vis_pts.append((px, py))
            else:
                kpt_tokens.append("0.000000 0.000000 0")

        img_name = f"{sport}_{idx:05d}.jpg"
        lbl_name = f"{sport}_{idx:05d}.txt"
        cv2.imwrite(str(ds_dir / split / "images" / img_name), warped, [cv2.IMWRITE_JPEG_QUALITY, 90])

        with open(ds_dir / split / "labels" / lbl_name, "w") as lf:
            if len(vis_pts) >= 4:
                xs = [p[0] for p in vis_pts]
                ys = [p[1] for p in vis_pts]
                bx1, by1 = max(0.0, min(xs) - 10), max(0.0, min(ys) - 10)
                bx2, by2 = min(float(out_w), max(xs) + 10), min(float(out_h), max(ys) + 10)
                cx = ((bx1 + bx2) / 2.0) / out_w
                cy = ((by1 + by2) / 2.0) / out_h
                bw = (bx2 - bx1) / out_w
                bh = (by2 - by1) / out_h
                lf.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(kpt_tokens) + "\n")

    data_yaml_path = ds_dir / "data.yaml"
    yaml_content = {
        "path": str(ds_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "kpt_shape": [num_kpts, 3],
        "names": {0: f"{sport}_court"},
    }
    with open(data_yaml_path, "w") as yf:
        yaml.safe_dump(yaml_content, yf, sort_keys=False)

    print(f"✅ Generat dataset {sport.upper()} cu {num_images} imagini și {num_kpts} keypoints la: {data_yaml_path}")
    return str(data_yaml_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sport", type=str, default="all", help="handball, basketball, tennis, volleyball, hockey, rugby sau all")
    parser.add_argument("--count", type=int, default=2500)
    args = parser.parse_args()

    sports = list(COURT_KEYPOINTS_NORM.keys()) if args.sport == "all" else [args.sport]
    for sp in sports:
        generate_dataset(sp, num_images=args.count)
