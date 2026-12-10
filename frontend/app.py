import os
import math
import uuid
import json
import time
import base64
import cv2
import numpy as np
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("TACTICAL_API_URL", "http://127.0.0.1:8000")

SPORTS_LIST = [
    "Fotbal (Football)",
    "Baschet (Basketball)",
    "Handbal (Handball)",
    "Volei (Volleyball)",
    "Tenis (Tennis)",
    "Rugby (Rugby)",
    "Hochei pe gheață (Ice Hockey)",
    "Tenis de masă / Badminton"
]

COLOR_OPTIONS = ["Auto-detect", "Alb", "Negru", "Roșu", "Albastru", "Galben", "Verde", "Portocaliu", "Mov"]

PITCH_REGION_PRESETS = {
    "Tot terenul (X: 0% → 100%, Y: 0% → 100%) — Baschet / Handbal / Tenis / Volei / Hochei": (0.0, 1.0, 0.0, 1.0),
    "Careul de 16m Stânga FIFA (X: 0% → 15.7%, Y: 20.3% → 79.6%) — extrapolează TOT terenul!": (0.0, 0.1571, 0.2035, 0.7965),
    "Careul de 16m Dreapta FIFA (X: 84.3% → 100%, Y: 20.3% → 79.6%) — extrapolează TOT terenul!": (0.8429, 1.0, 0.2035, 0.7965),
    "Jumătatea Stângă a Terenului (X: 0% → 50%, Y: 0% → 100%) — Fotbal / Rugby": (0.0, 0.50, 0.0, 1.0),
    "Jumătatea Dreaptă a Terenului (X: 50% → 100%, Y: 0% → 100%) — Fotbal / Rugby": (0.50, 1.0, 0.0, 1.0),
    "Căciula / Paint Stânga FIBA (X: 0% → 20.7%, Y: 33.7% → 66.3%) — Baschet": (0.0, 0.207, 0.337, 0.663),
    "Căciula / Paint Dreapta FIBA (X: 79.3% → 100%, Y: 33.7% → 66.3%) — Baschet": (0.793, 1.0, 0.337, 0.663),
}

st.set_page_config(
    page_title="Tactical AI",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
        .stButton > button {
            min-height: 46px;
            border-radius: 10px;
            font-weight: 600;
        }
        video {
            width: 100% !important;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


def upload_large_file_chunked(uploaded_file) -> str | None:
    """Urcă fișiere de 150-500+ MB pe bucăți de 5 MB cu bară de progres, o singură dată."""
    file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("uploaded_file_sig") == file_sig and st.session_state.get("uploaded_file_id"):
        return st.session_state["uploaded_file_id"]

    chunk_size = 5 * 1024 * 1024  # 5 MB per cerere
    total_size = uploaded_file.size
    total_chunks = max(1, math.ceil(total_size / chunk_size))
    upload_id = str(uuid.uuid4())[:12]

    prog = st.progress(0, text=f"Se încarcă {uploaded_file.name} ({round(total_size / (1024*1024), 1)} MB) pe serverul GPU...")
    uploaded_file.seek(0)
    file_id = None

    for idx in range(total_chunks):
        chunk_bytes = uploaded_file.read(chunk_size)
        files = {"chunk": ("chunk.bin", chunk_bytes, "application/octet-stream")}
        data = {
            "upload_id": upload_id,
            "chunk_index": str(idx),
            "total_chunks": str(total_chunks),
            "filename": uploaded_file.name,
        }
        r = requests.post(f"{API_URL}/api/upload_chunk", files=files, data=data, timeout=60)
        if not r.ok:
            prog.empty()
            st.error(f"Eroare la încărcarea bucății {idx+1}/{total_chunks}: HTTP {r.status_code}")
            return None
        resp = r.json()
        pct = int(((idx + 1) / total_chunks) * 100)
        prog.progress(pct, text=f"Încărcare pe GPU: {pct}% ({idx+1}/{total_chunks} pachete)")
        if resp.get("status") == "completed":
            file_id = resp.get("file_id")

    prog.empty()
    if file_id:
        st.session_state["uploaded_file_sig"] = file_sig
        st.session_state["uploaded_file_id"] = file_id
    return file_id


def render_backend_video(relative_url: str):
    if not relative_url:
        return
    full_url = f"{API_URL}{relative_url}"
    # Redare nativă prin HTTP Range Streaming (nu încarcă tot fișierul în RAM-ul Python și nu lovește limita Cloudflare)
    st.video(full_url)
    st.caption(f"🎬 Streaming direct H.264 | [Deschide / Descarcă Video în tab nou]({full_url})")


def render_backend_image(relative_url: str, caption: str = None):
    if not relative_url:
        return
    try:
        r = requests.get(f"{API_URL}{relative_url}", timeout=20)
        if r.status_code == 200:
            st.image(r.content, caption=caption, use_container_width=True)
    except Exception as e:
        st.error(f"Nu s-a putut încărca imaginea: {e}")


def draw_4point_calibration_overlay(img_rgb: np.ndarray, tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y) -> np.ndarray:
    canvas = img_rgb.copy()
    h, w, _ = canvas.shape
    pts = [
        (int(w * tl_x / 100.0), int(h * tl_y / 100.0), "1: Stanga-Sus"),
        (int(w * tr_x / 100.0), int(h * tr_y / 100.0), "2: Dreapta-Sus"),
        (int(w * br_x / 100.0), int(h * br_y / 100.0), "3: Dreapta-Jos"),
        (int(w * bl_x / 100.0), int(h * bl_y / 100.0), "4: Stanga-Jos"),
    ]
    poly = np.array([[p[0], p[1]] for p in pts], dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [poly], (0, 230, 120))
    canvas = cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)
    cv2.polylines(canvas, [poly], isClosed=True, color=(0, 255, 100), thickness=3)

    for px, py, lbl in pts:
        cv2.circle(canvas, (px, py), 9, (255, 50, 50), -1)
        cv2.circle(canvas, (px, py), 10, (255, 255, 255), 2)
        tx = min(max(10, px - 45), w - 160)
        ty = max(25, py - 14)
        cv2.rectangle(canvas, (tx - 4, ty - 16), (tx + 145, ty + 5), (20, 20, 20), -1)
        cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    return canvas


st.title("🏆 AI Sports Video Analysis & Tactical Intelligence")

with st.sidebar:
    st.header("🗂️ Istoric Meciuri Analizate")
    try:
        saved_sessions = requests.get(f"{API_URL}/api/sessions", timeout=4).json()
    except Exception:
        saved_sessions = []

    if saved_sessions:
        session_map = {s["label"]: s["session_id"] for s in saved_sessions}
        labels_list = list(session_map.keys())
        chosen_label = st.selectbox("Încarcă o analiză salvată:", labels_list, index=0)
        if st.button("📂 Deschide Analiza", type="primary", use_container_width=True):
            sid = session_map[chosen_label]
            r_res = requests.get(f"{API_URL}/api/results/{sid}", timeout=15)
            if r_res.status_code == 200:
                st.session_state["results"] = r_res.json()
                st.session_state["last_session_id"] = sid
                st.session_state.pop("active_phase_clip", None)
                st.rerun()
    else:
        st.caption("Nicio analiză salvată încă.")

tab_match, tab_bench = st.tabs(["🎥 Analiză Tactică Multi-Sport", "📊 Benchmark & Evaluare Licență"])

with tab_match:
    selected_sport = st.selectbox("🏅 Selectează sportul din videoclip:", SPORTS_LIST, index=0)

    col_in1, col_col1, col_in2, col_col2 = st.columns([2, 1, 2, 1])
    with col_in1:
        team_a_input = st.text_input("Nume Echipa 1 (sau 'Auto' din tabela scor)", value="Auto (Tabela Scor)")
    with col_col1:
        color_a_input = st.selectbox("Culoare 1:", COLOR_OPTIONS, index=0)
    with col_in2:
        team_b_input = st.text_input("Nume Echipa 2 (sau 'Auto' din tabela scor)", value="Auto (Tabela Scor)")
    with col_col2:
        color_b_input = st.selectbox("Culoare 2:", COLOR_OPTIONS, index=0)

    source_type = st.radio(
        "Alege sursa videoclipului:",
        ["📁 Încarcă fișier video (MP4 / AVI / MOV — suportă 200+ MB)", "▶️ Link YouTube (URL)"],
        horizontal=True
    )

    uploaded_file = None
    youtube_url = ""
    cached_file_id = None

    if source_type.startswith("📁"):
        uploaded_file = st.file_uploader("Selectează clipul video", type=["mp4", "avi", "mov"], key="match_uploader")
        if uploaded_file is not None:
            cached_file_id = upload_large_file_chunked(uploaded_file)
            if cached_file_id:
                st.success(f"✅ Fișier pregătit pe GPU: `{uploaded_file.name}` ({round(uploaded_file.size / (1024*1024), 1)} MB)")
    else:
        youtube_url = st.text_input("Lipește link-ul YouTube al meciului/rezumatului:", placeholder="https://www.youtube.com/watch?v=...")

    with st.expander("⚙️ Opțiuni avansate: Interval timp, Model AI & Calibrare Radar 2D", expanded=True):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            start_sec = st.number_input("Secunda de start", min_value=0, value=0, step=5)
        with t_col2:
            duration_sec = st.number_input("Durată analizată (secunde, 0 = tot clipul / max 15 min)", min_value=0, value=0, step=10)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            selected_match_model = st.selectbox(
                "Model Detecție:",
                ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11s.pt", "yolov5su.pt", "rtdetr-l.pt", "models/football_yolov8.pt"],
                index=7
            )
        with m_col2:
            selected_match_tracker = st.selectbox(
                "Algoritm Tracking:",
                ["bytetrack.yaml", "botsort.yaml"],
                index=0
            )

        st.markdown("**📐 Mod Calibrare Radar 2D (Homografie):**")
        calib_mode = st.radio(
            "Alege modul de calibrare a terenului:",
            [
                "🤖 Automată (AI Pitch Keypoints / Detecție Linii Teren)",
                "🎯 Calibrare Exactă în 4 Puncte + Optical Flow (100% Precizie Multi-Sport)"
            ],
            horizontal=True
        )
        auto_homography = calib_mode.startswith("🤖")

        tl_x, tl_y = 18.0, 22.0
        tr_x, tr_y = 82.0, 22.0
        bl_x, bl_y = 2.0, 94.0
        br_x, br_y = 98.0, 94.0
        dst_x0, dst_x1, dst_y0, dst_y1 = 0.0, 1.0, 0.0, 1.0
        track_camera_motion = True

        calib_sec = float(start_sec)
        if not auto_homography:
            default_preset_idx = 0 if "fotbal" not in selected_sport.lower() else 1
            region_label = st.selectbox(
                "🗺️ Ce reper exact reprezintă cele 4 puncte selectate pe teren?",
                list(PITCH_REGION_PRESETS.keys()),
                index=default_preset_idx
            )
            dst_x0, dst_x1, dst_y0, dst_y1 = PITCH_REGION_PRESETS[region_label]

            c_sec_col, c_btn_col = st.columns([3, 1])
            with c_sec_col:
                calib_sec = st.number_input(
                    "⏱️ Secunda cadrului de calibrare:",
                    min_value=0.0,
                    value=float(start_sec),
                    step=1.0
                )
            with c_btn_col:
                st.write("")
                load_frame_clicked = st.button("🖼️ Încarcă Cadrul", use_container_width=True)

            if load_frame_clicked or (cached_file_id is not None and st.session_state.get("last_calib_sec") != calib_sec):
                with st.spinner("Se extrage cadrul de calibrare..."):
                    if cached_file_id is not None:
                        r_prev = requests.post(f"{API_URL}/api/preview_frame", data={"sec": str(calib_sec), "file_id": cached_file_id})
                    elif youtube_url.strip():
                        r_prev = requests.post(f"{API_URL}/api/preview_frame", data={"sec": str(calib_sec), "youtube_url": youtube_url.strip()})
                    else:
                        r_prev = None

                    if r_prev is not None and r_prev.status_code == 200 and "image_b64" in r_prev.json():
                        raw_jpg = base64.b64decode(r_prev.json()["image_b64"])
                        arr = np.frombuffer(raw_jpg, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        st.session_state["calib_preview_rgb"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        st.session_state["last_calib_sec"] = calib_sec
                    elif r_prev is not None:
                        st.warning(r_prev.json().get("error", "Nu s-a putut extrage cadrul."))

            track_camera_motion = st.checkbox(
                "🎥 Urmărește automat mișcarea camerei TV înainte și înapoi (Bidirectional Optical Flow)",
                value=True
            )

            h_c1, h_c2, h_c3, h_c4 = st.columns(4)
            with h_c1:
                tl_x = st.slider("1. Stânga-Sus X%", 0.0, 100.0, 18.0, 0.5)
                tl_y = st.slider("1. Stânga-Sus Y%", 0.0, 100.0, 22.0, 0.5)
            with h_c2:
                tr_x = st.slider("2. Dreapta-Sus X%", 0.0, 100.0, 82.0, 0.5)
                tr_y = st.slider("2. Dreapta-Sus Y%", 0.0, 100.0, 22.0, 0.5)
            with h_c3:
                br_x = st.slider("3. Dreapta-Jos X%", 0.0, 100.0, 98.0, 0.5)
                br_y = st.slider("3. Dreapta-Jos Y%", 0.0, 100.0, 94.0, 0.5)
            with h_c4:
                bl_x = st.slider("4. Stânga-Jos X%", 0.0, 100.0, 2.0, 0.5)
                bl_y = st.slider("4. Stânga-Jos Y%", 0.0, 100.0, 94.0, 0.5)

            if "calib_preview_rgb" in st.session_state:
                overlay_img = draw_4point_calibration_overlay(
                    st.session_state["calib_preview_rgb"], tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y
                )
                st.image(overlay_img, caption=f"Cadru calibrare (secunda {calib_sec}s)", use_container_width=True)

    can_start = (cached_file_id is not None) or (len(youtube_url.strip()) > 0)

    if can_start and st.button("Pornește Analiza Tactică", type="primary"):
        with st.spinner("Se inițializează sesiunea de analiză..."):
            homography_cfg = {
                "auto_homography": auto_homography,
                "tl_x": tl_x, "tl_y": tl_y,
                "tr_x": tr_x, "tr_y": tr_y,
                "bl_x": bl_x, "bl_y": bl_y,
                "br_x": br_x, "br_y": br_y,
                "dst_x0": dst_x0,
                "dst_x1": dst_x1,
                "dst_y0": 0.0,
                "dst_y1": 1.0,
                "track_camera_motion": track_camera_motion,
                "calib_sec": calib_sec
            }
            payload = {
                "team_a": team_a_input,
                "team_b": team_b_input,
                "color_a": color_a_input,
                "color_b": color_b_input,
                "sport": selected_sport,
                "homography_json": json.dumps(homography_cfg),
                "start_sec": str(start_sec),
                "duration_sec": str(duration_sec),
                "model_name": selected_match_model,
                "tracker_name": selected_match_tracker
            }
            if cached_file_id is not None:
                payload["file_id"] = cached_file_id
                payload["original_filename"] = uploaded_file.name if uploaded_file else "video.mp4"
                res = requests.post(f"{API_URL}/api/analyze", data=payload)
            else:
                payload["youtube_url"] = youtube_url.strip()
                res = requests.post(f"{API_URL}/api/analyze", data=payload)

            if res.ok and res.text.strip():
                data = res.json()
                session_id = data["session_id"]
            else:
                st.error(f"Eroare Backend (Status {res.status_code}): {res.text[:500]}")
                st.stop()
            st.session_state["last_session_id"] = session_id

        progress_bar = st.progress(0)
        status_text = st.empty()

        while True:
            status_res = requests.get(f"{API_URL}/api/status/{session_id}").json()
            state = status_res["status"]
            pct = status_res.get("progress", 0)
            progress_bar.progress(pct)
            status_text.text(f"Status procesare: {state.upper()} ({pct}%)")

            if state == "completed":
                st.session_state["results"] = requests.get(f"{API_URL}/api/results/{session_id}").json()
                st.session_state.pop("active_phase_clip", None)
                st.rerun()
            elif state == "failed":
                st.error(f"Eroare la procesare: {status_res.get('error')}")
                break
            time.sleep(2)

    if "results" in st.session_state:
        data = st.session_state["results"]
        stats = data["stats"]
        visuals = data["visuals"]
        report = data["tactical_report"]
        sid = data["session_id"]
        sp_label = data.get("sport", stats.get("sport", "Fotbal (Football)"))

        st.divider()
        ball_frames = stats["video_info"].get("ball_detected_frames", 0)
        model_tag = data.get("model_used", "yolov8n.pt")
        tracker_tag = data.get("tracker_used", "bytetrack.yaml")
        st.markdown(
            f"### 📋 [{sp_label}] **{data.get('video_title', 'Match Clip')}** "
            f"(ID: `{sid}` | Model: `{model_tag}` | Tracker: `{tracker_tag}` | Minge: `{ball_frames}` cadre)"
        )

        sb_det = stats.get("scoreboard_detected")
        tact_f = stats["video_info"].get("tactical_frames", 0)
        filt_f = stats["video_info"].get("filtered_closeup_frames", 0)
        if sb_det:
            st.success(
                f"📺 **Tabelă de scor citită automat ({sb_det['source']}):** "
                f"`{sb_det['team_0_abbr']}` vs `{sb_det['team_1_abbr']}` | "
                f"Cadre tactice valide: `{tact_f}` (filtrate `{filt_f}` cadre close-up/reluări)"
            )
        else:
            st.caption(f"Cadre tactice valide: `{tact_f}` | Cadre close-up/reluări filtrate din radar: `{filt_f}`")

        st.subheader("🎥 Tracking Live + Radar Tactic 2D Homografic Orizontal")
        render_backend_video(visuals["video_url"])

        st.divider()

        st.subheader("🎬 Explorer Evenimente & Faze (Secvențe de 10s: 5s înainte + 5s după)")
        events = stats.get("timeline_events", [])
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            search_query = st.text_input(
                "🔎 Caută în evenimente (ex. 'pasă', 'șut', 'dreapta', 'stânga' sau numele echipei):",
                placeholder="ex: șut pe dreapta..."
            ).strip().lower()
        with f_col2:
            flank_filter = st.selectbox("Filtru rapid flanc:", ["Toate flancurile", "Stânga", "Centru", "Dreapta"])

        filtered_events = []
        for ev in events:
            lbl = ev.get("label", "").lower()
            flk = ev.get("flank", "")
            if flank_filter != "Toate flancurile" and flk != flank_filter:
                continue
            if search_query:
                words = [w for w in search_query.split() if w not in ("pe", "de", "la", "din")]
                if words and not any(w in lbl for w in words):
                    continue
            filtered_events.append(ev)

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**1️⃣ Alege un eveniment detectat automat:**")
            if filtered_events:
                ev_map = {e["label"]: e["timestamp_sec"] for e in filtered_events}
                chosen_ev = st.selectbox("Evenimente filtrate:", list(ev_map.keys()))
                if st.button("▶️ Vezi Faza Selectată (10s)"):
                    r = requests.post(f"{API_URL}/api/extract_phase/{sid}", data={"timestamp_sec": str(ev_map[chosen_ev])})
                    if r.status_code == 200:
                        st.session_state["active_phase_clip"] = r.json()
            else:
                st.info("Niciun eveniment nu corespunde filtrului curent.")

        with p_col2:
            st.markdown("**2️⃣ Sau sari la orice secundă din meci (Gol / Coș / Fault / Raliu):**")
            v_start = float(stats["video_info"].get("start_sec", 0.0))
            v_end = float(stats["video_info"].get("end_sec", 30.0))
            custom_sec = st.slider(
                "Selectează secunda evenimentului (se decupează ±5s):",
                min_value=v_start,
                max_value=max(v_start + 1.0, v_end),
                value=round((v_start + v_end) / 2, 1),
                step=0.5
            )
            if st.button("✂️ Extrage Faza de 10s din jurul acestei secunde"):
                r = requests.post(f"{API_URL}/api/extract_phase/{sid}", data={"timestamp_sec": str(custom_sec)})
                if r.status_code == 200:
                    st.session_state["active_phase_clip"] = r.json()

        if "active_phase_clip" in st.session_state:
            clip_info = st.session_state["active_phase_clip"]
            st.success(f"Secvență extrasă: **{clip_info['window_start']}s — {clip_info['window_end']}s** (5s înainte + 5s după)")
            render_backend_video(clip_info["clip_url"])

        if visuals["key_frames"]:
            with st.expander("🏆 Top 3 Momente Cheie Extrase Automat (Clipuri 10s)", expanded=False):
                kf_cols = st.columns(len(visuals["key_frames"]))
                for idx, kf in enumerate(visuals["key_frames"]):
                    with kf_cols[idx]:
                        st.markdown(f"**Moment #{idx+1} — Sec {kf['timestamp_sec']}s** ({kf['attacking_team']} | {kf.get('flank', '')})")
                        if kf.get("clip_url"):
                            render_backend_video(kf["clip_url"])
                        else:
                            render_backend_image(kf["url"])

        st.divider()

        top_ctrl1, top_ctrl2 = st.columns([3, 1])
        with top_ctrl2:
            st.write("")
            if st.button("🔄 Inversează Echipele (inclusiv în Video)"):
                with st.spinner("Se inversează echipele și se re-randează videoclipul + radarul 2D..."):
                    r_swap = requests.post(f"{API_URL}/api/swap_teams/{sid}")
                    if r_swap.status_code == 200:
                        st.session_state["results"] = r_swap.json()
                        st.rerun()

        t0 = stats["teams"]["0"]
        t1 = stats["teams"]["1"]
        h0_url = visuals["heatmap_team_0_url"]
        h1_url = visuals["heatmap_team_1_url"]
        ev_lbls = stats.get("event_labels", {"pass": "Pase", "shot": "Șuturi"})

        with top_ctrl1:
            view_mode = st.selectbox(
                "🔍 Selectează modul de vizualizare a statisticilor tactice:",
                [
                    f"Comparație: {t0['name']} vs. {t1['name']}",
                    f"Doar {t0['name']}",
                    f"Doar {t1['name']}"
                ]
            )

        def render_team_card(team_data, pitch_map_url):
            st.markdown(
                f"### {team_data['name']} "
                f"<span style='background-color:{team_data['jersey_hex']};padding:2px 12px;border-radius:4px;border:1px solid #888;'>&nbsp;</span>",
                unsafe_allow_html=True
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Timp pe Atac", f"{team_data['attacking_share_pct']}%")
            m2.metric("Avans Teren", f"{team_data['avg_line_height_pct']}%")
            m3.metric(f"{ev_lbls.get('pass', 'Pase')} est.", f"{team_data.get('estimated_passes', 0)}")
            m4.metric(f"{ev_lbls.get('shot', 'Șuturi')} est.", f"{team_data.get('estimated_shots', 0)}")

            dist = team_data["attacking_distribution_pct"]
            st.write("**Distribuția Reală pe Flancuri (Stânga / Centru / Dreapta terenului):**")
            d1, d2, d3 = st.columns(3)
            d1.metric("Flanc Stânga", f"{dist['left']}%")
            d2.metric("Zonă Centrală", f"{dist['center']}%")
            d3.metric("Flanc Dreapta", f"{dist['right']}%")

            render_backend_image(pitch_map_url, caption=f"Hartă Tactică 2D Teren — {team_data['name']}")

            st.write("**Top Jucători Activi:**")
            for p in team_data["top_active_players"]:
                st.write(f"• Jucător **#{p['track_id']}** — Indice deplasare 2D: `{p['movement_score']}`")

        if view_mode.startswith("Comparație"):
            c_left, c_right = st.columns(2)
            with c_left:
                render_team_card(t0, h0_url)
            with c_right:
                render_team_card(t1, h1_url)
        elif view_mode == f"Doar {t0['name']}":
            render_team_card(t0, h0_url)
        else:
            render_team_card(t1, h1_url)

        st.divider()
        st.subheader("📈 Timeline Dinamică Atac / Apărare")
        render_backend_image(visuals["timeline_url"])

        st.divider()
        st.subheader("🧠 Raport Tactic Comparativ")
        st.info(f"**Strategie Dominantă:** {report.get('dominant_strategy')}")
        for obs in report.get("key_observations", []):
            st.write(f"- {obs}")
        st.write(f"**Recomandare Antrenor:** {report.get('tactical_recommendation')}")

with tab_bench:
    st.subheader("🔬 Evaluare Cantitativă & Studiu de Ablație")
    b_col1, b_col2 = st.columns(2)
    with b_col1:
        selected_models = st.multiselect(
            "Modele de Detecție:",
            ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolo11n.pt", "yolo11s.pt", "yolov5su.pt", "rtdetr-l.pt", "models/football_yolov8.pt"],
            default=["yolov8n.pt", "yolov8s.pt", "yolo11n.pt", "rtdetr-l.pt"]
        )
    with b_col2:
        selected_trackers = st.multiselect(
            "Algoritmi Tracking:",
            ["bytetrack.yaml", "botsort.yaml"],
            default=["bytetrack.yaml", "botsort.yaml"]
        )

    b_col3, b_col4 = st.columns(2)
    with b_col3:
        selected_devices = st.multiselect("Dispozitive Hardware:", ["cuda", "mps", "cpu"], default=["cuda"])
    with b_col4:
        eval_frames = st.slider("Număr cadre evaluate:", min_value=60, max_value=240, value=90, step=30)

    bench_file = st.file_uploader("Încarcă un clip de referință", type=["mp4", "avi", "mov"], key="bench_uploader")
    last_sid = st.session_state.get("last_session_id", "")

    if st.button("🚀 Rulează Benchmark Comparativ", type="primary"):
        if not bench_file and not last_sid:
            st.warning("Încarcă un clip video aici sau analizează mai întâi un clip.")
        else:
            data_payload = {
                "models": ",".join(selected_models),
                "trackers": ",".join(selected_trackers),
                "devices": ",".join(selected_devices),
                "max_frames": str(eval_frames),
                "session_id": last_sid
            }
            if bench_file is not None:
                files = {"file": (bench_file.name, bench_file.getvalue(), "video/mp4")}
                res = requests.post(f"{API_URL}/api/benchmark", files=files, data=data_payload)
            else:
                res = requests.post(f"{API_URL}/api/benchmark", data=data_payload)

            bench_id = res.json()["bench_id"]
            b_prog = st.progress(0)
            b_msg = st.empty()

            while True:
                st_res = requests.get(f"{API_URL}/api/benchmark/status/{bench_id}").json()
                b_prog.progress(st_res.get("progress", 0))
                b_msg.text(st_res.get("message", ""))

                if st_res["status"] == "completed":
                    st.session_state["bench_output"] = st_res
                    break
                elif st_res["status"] == "failed":
                    st.error(f"Eroare benchmark: {st_res.get('error')}")
                    break
                time.sleep(2)

    if "bench_output" in st.session_state:
        b_out = st.session_state["bench_output"]
        df = pd.DataFrame(b_out["results"])
        st.dataframe(df, use_container_width=True)
        render_backend_image(b_out["urls"]["perf_chart"])
        render_backend_image(b_out["urls"]["acc_chart"])