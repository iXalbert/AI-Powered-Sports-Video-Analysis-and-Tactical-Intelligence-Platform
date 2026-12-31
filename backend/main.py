import os
import uuid
import json
import shutil
import base64
import hashlib
from typing import Optional
import cv2
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from backend.pipeline import VideoAnalysisPipeline, rerender_swapped_video
from backend.analytics import generate_visual_analytics, extract_10s_clip
from backend.llm_service import generate_tactical_report, answer_tactical_question
from backend.youtube_service import download_youtube_video
from backend.benchmark import run_full_benchmark, evaluate_events_against_ground_truth, BENCHMARK_DIR


from backend.cloud_services import enqueue_analysis_job, upload_file_to_r2, get_redis_queue

from backend.cloud_services import init_sentry, upload_file_to_r2
import sentry_sdk

load_dotenv()
init_sentry()


app = FastAPI(title="AI Sports Tactical Analysis API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STORAGE_DIR = "storage"
UPLOADS_CACHE_DIR = os.path.join(STORAGE_DIR, "uploads_cache")
os.makedirs(STORAGE_DIR, exist_ok=True)
os.makedirs(UPLOADS_CACHE_DIR, exist_ok=True)
os.makedirs(BENCHMARK_DIR, exist_ok=True)

app.mount("/files", StaticFiles(directory=STORAGE_DIR), name="files")
app.mount("/benchmarks", StaticFiles(directory=BENCHMARK_DIR), name="benchmarks")

jobs_status = {}
benchmark_jobs = {}
pipeline = VideoAnalysisPipeline(model_name="yolov8n.pt")


@app.get("/api/health")
def health_check():
    return {"status": "ok"}

@app.post("/api/upload_chunk")
async def upload_video_chunk(
    upload_id: str = Form(...),
    chunk_index: int = Form(...),
    total_chunks: int = Form(...),
    filename: str = Form(...),
    chunk: UploadFile = File(...)
):
    """Primește fișiere mari (150-500+ MB) în bucăți de 5 MB, fără limitări de proxy/tunel."""
    safe_id = "".join(c for c in upload_id if c.isalnum() or c in ("-", "_"))[:40]
    ext = os.path.splitext(filename)[1] or ".mp4"
    temp_path = os.path.join(UPLOADS_CACHE_DIR, f"{safe_id}.part")
    final_path = os.path.join(UPLOADS_CACHE_DIR, f"{safe_id}{ext}")

    mode = "wb" if chunk_index == 0 else "ab"
    data = await chunk.read()
    with open(temp_path, mode) as f:
        f.write(data)

    if chunk_index + 1 >= total_chunks:
        os.replace(temp_path, final_path)
        return {
            "status": "completed",
            "file_id": f"{safe_id}{ext}",
            "size_mb": round(os.path.getsize(final_path) / (1024 * 1024), 2)
        }

    return {"status": "uploading", "chunk_index": chunk_index}


def run_analysis_job(
    session_id: str,
    input_path: str,
    session_dir: str,
    team_a: str,
    team_b: str,
    color_a: str,
    color_b: str,
    sport: str,
    homography_corners: dict,
    youtube_url: Optional[str],
    video_title: str,
    start_sec: float,
    duration_sec: Optional[float],
    model_name: str,
    tracker_name: str,
    conf_thresh: float = 0.15,
    iou_thresh: float = 0.50,
    frame_skip: int = 0,
    filter_non_tactical: bool = True
):
    try:
        if youtube_url:
            jobs_status[session_id] = {"status": "downloading_youtube", "progress": 3}
            url_hash = hashlib.md5(youtube_url.encode("utf-8")).hexdigest()[:12]
            cached_yt = os.path.join(STORAGE_DIR, "preview_cache", f"yt_{url_hash}.mp4")
            if os.path.exists(cached_yt) and os.path.getsize(cached_yt) > 50_000:
                shutil.copy2(cached_yt, input_path)
                video_title = f"YouTube Clip ({url_hash[:6]})"
            else:
                video_title = download_youtube_video(youtube_url, input_path)

        jobs_status[session_id] = {"status": "processing", "progress": 8}

        def update_progress(pct: int):
            jobs_status[session_id]["progress"] = pct

        stats = pipeline.process_video(
            input_path,
            session_dir,
            team_names=(team_a, team_b),
            color_hints=(color_a, color_b),
            sport=sport,
            homography_corners=homography_corners,
            start_sec=start_sec,
            duration_sec=duration_sec,
            model_name=model_name,
            tracker_name=tracker_name,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            frame_skip=frame_skip,
            filter_non_tactical=filter_non_tactical,
            progress_callback=update_progress
        )
        jobs_status[session_id]["progress"] = 90

        visuals = generate_visual_analytics(stats, input_path, session_dir)
        jobs_status[session_id]["progress"] = 95

        report = generate_tactical_report(stats, visuals["key_frames"], session_dir)

        video_public_url = f"/files/{session_id}/annotated_video.mp4"
        r2_video = upload_file_to_r2(
            os.path.join(session_dir, "annotated_video.mp4"),
            f"sessions/{session_id}/annotated_video.mp4",
            "video/mp4"
        )
        if r2_video:
            video_public_url = r2_video

        result_payload = {
            "session_id": session_id,
            "video_title": video_title,
            "sport": sport,
            "model_used": model_name,
            "tracker_used": tracker_name,
            "stats": {k: v for k, v in stats.items() if k != "frames"},
            "visuals": {
                "video_url": video_public_url,
                "heatmap_team_0_url": f"/files/{session_id}/{visuals['heatmap_team_0']}",
                "heatmap_team_1_url": f"/files/{session_id}/{visuals['heatmap_team_1']}",
                "timeline_url": f"/files/{session_id}/timeline.png",
                "key_frames": [
                    {
                        "url": f"/files/{session_id}/{kf['filename']}",
                        "clip_url": f"/files/{session_id}/{kf['clip_filename']}" if kf.get("clip_filename") else None,
                        "timestamp_sec": kf["timestamp_sec"],
                        "attacking_team": kf["attacking_team"],
                        "flank": kf.get("flank", "Centru"),
                        "players_count": kf["players_count"]
                    } for kf in visuals["key_frames"]
                ]
            },
            "tactical_report": report
        }

        with open(os.path.join(session_dir, "final_result.json"), "w") as f:
            json.dump(result_payload, f, indent=2)

        jobs_status[session_id] = {"status": "completed", "progress": 100}
    except Exception as e:
        import traceback
        traceback.print_exc()
        sentry_sdk.capture_exception(e)
        jobs_status[session_id] = {"status": "failed", "error": str(e)}


def execute_benchmark_task(
    bench_id: str,
    video_path: str,
    models: list[str],
    trackers: list[str],
    devices: list[str],
    team_methods: list[str],
    max_frames: int
):
    try:
        benchmark_jobs[bench_id] = {"status": "running", "progress": 5, "message": "Inițializare benchmark..."}

        def on_prog(pct: int, msg: str):
            benchmark_jobs[bench_id] = {"status": "running", "progress": pct, "message": msg}

        output = run_full_benchmark(
            video_path,
            models=models,
            trackers=trackers,
            devices=devices,
            team_methods=team_methods,
            max_frames=max_frames,
            progress_callback=on_prog
        )
        benchmark_jobs[bench_id] = {
            "status": "completed",
            "progress": 100,
            "message": "Evaluare finalizată!",
            "results": output["results"],
            "pr_curve": output.get("pr_curve", []),
            "confusion_matrix": output.get("confusion_matrix", {}),
            "urls": {
                "csv": "/benchmarks/benchmark_results.csv",
                "perf_chart": "/benchmarks/latency_fps_comparison.png",
                "acc_chart": "/benchmarks/detection_stability_comparison.png"
            }
        }
    except Exception as e:
        benchmark_jobs[bench_id] = {"status": "failed", "error": str(e)}


@app.post("/api/preview_frame")
async def get_preview_frame(
    sec: float = Form(0.0),
    youtube_url: str = Form(""),
    file_id: str = Form(""),
    file: Optional[UploadFile] = File(None)
):
    temp_dir = os.path.join(STORAGE_DIR, "preview_cache")
    os.makedirs(temp_dir, exist_ok=True)
    video_path = None

    try:
        if file_id and file_id.strip():
            candidate = os.path.join(UPLOADS_CACHE_DIR, os.path.basename(file_id.strip()))
            if os.path.exists(candidate):
                video_path = candidate
        elif file is not None and file.filename:
            safe_name = f"up_{os.path.basename(file.filename)}"
            video_path = os.path.join(temp_dir, safe_name)
            if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
                with open(video_path, "wb") as f:
                    shutil.copyfileobj(file.file, f)
        elif youtube_url and youtube_url.strip():
            clean_url = youtube_url.strip()
            url_hash = hashlib.md5(clean_url.encode("utf-8")).hexdigest()[:12]
            video_path = os.path.join(temp_dir, f"yt_{url_hash}.mp4")
            if not os.path.exists(video_path) or os.path.getsize(video_path) < 50_000:
                download_youtube_video(clean_url, video_path)
    except Exception as e:
        return {"error": f"Eroare la accesarea videoclipului: {e}"}

    if not video_path or not os.path.exists(video_path):
        return {"error": "Nu s-a putut accesa videoclipul."}

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = round(total_f / fps, 1) if total_f > 0 else 60.0
    target_f = min(max(0, int(sec * fps)), max(0, total_f - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return {"error": f"Nu s-a putut citi cadrul la secunda {sec}s (durata clipului este ~{duration}s)."}

    _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    b64 = base64.b64encode(buf).decode("utf-8")
    return {
        "image_b64": b64,
        "duration_sec": duration,
        "width": frame.shape[1],
        "height": frame.shape[0]
    }


@app.post("/api/analyze")
async def start_analysis(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    file_id: Optional[str] = Form(None),
    original_filename: Optional[str] = Form(None),
    youtube_url: Optional[str] = Form(None),
    team_a: str = Form("Team A"),
    team_b: str = Form("Team B"),
    color_a: str = Form("Auto-detect"),
    color_b: str = Form("Auto-detect"),
    sport: str = Form("Fotbal (Football)"),
    homography_json: str = Form("{}"),
    start_sec: float = Form(0.0),
    duration_sec: float = Form(0.0),
    model_name: str = Form("yolov8n.pt"),
    tracker_name: str = Form("bytetrack.yaml"),
    conf_thresh: float = Form(0.15),
    iou_thresh: float = Form(0.50),
    frame_skip: int = Form(0),
    filter_non_tactical: bool = Form(True)
):
    has_file_id = bool(file_id and file_id.strip())
    if not file and not has_file_id and not (youtube_url and youtube_url.strip()):
        raise HTTPException(status_code=400, detail="Încarcă un fișier video sau introdu un link YouTube.")

    session_id = str(uuid.uuid4())[:8]
    session_dir = os.path.join(STORAGE_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    input_path = os.path.join(session_dir, "input.mp4")
    video_title = original_filename or "Uploaded Clip"

    if has_file_id:
        cached_upload = os.path.join(UPLOADS_CACHE_DIR, os.path.basename(file_id.strip()))
        if not os.path.exists(cached_upload):
            raise HTTPException(status_code=404, detail="Fișierul încărcat nu a fost găsit pe server.")
        shutil.copy2(cached_upload, input_path)
        clean_url = None
    elif file and file.filename:
        video_title = file.filename
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        clean_url = None
    else:
        clean_url = youtube_url.strip()

    dur = duration_sec if duration_sec > 0 else None
    try:
        h_corners = json.loads(homography_json)
    except Exception:
        h_corners = {}

    jobs_status[session_id] = {"status": "queued", "progress": 0}

    use_queue = os.getenv("USE_UPSTASH_QUEUE", "false").lower() == "true"
    job_payload = {
        "session_id": session_id,
        "input_path": input_path,
        "session_dir": session_dir,
        "team_a": team_a.strip() or "Team A",
        "team_b": team_b.strip() or "Team B",
        "color_a": color_a,
        "color_b": color_b,
        "sport": sport,
        "homography_corners": h_corners,
        "youtube_url": clean_url,
        "video_title": video_title,
        "start_sec": max(0.0, start_sec),
        "duration_sec": dur,
        "model_name": model_name.strip() or "yolov8n.pt",
        "tracker_name": tracker_name.strip() or "bytetrack.yaml",
        "conf_thresh": float(conf_thresh),
        "iou_thresh": float(iou_thresh),
        "frame_skip": int(frame_skip),
        "filter_non_tactical": bool(filter_non_tactical),
    }

    use_queue = os.getenv("USE_UPSTASH_QUEUE", "false").lower() == "true"
    use_r2 = os.getenv("USE_R2_STORAGE", "false").lower() == "true"

    input_url = None
    if use_queue and use_r2 and not clean_url and os.path.exists(input_path):
        input_url = upload_file_to_r2(
            local_path=input_path,
            object_key=f"sessions/{session_id}/input.mp4",
            content_type="video/mp4",
        )

    job_payload = {
        "session_id": session_id,
        "input_path": input_path,
        "input_url": input_url,
        "session_dir": session_dir,
        "team_a": team_a.strip() or "Team A",
        "team_b": team_b.strip() or "Team B",
        "color_a": color_a,
        "color_b": color_b,
        "sport": sport,
        "homography_corners": h_corners,
        "youtube_url": clean_url,
        "video_title": video_title,
        "start_sec": max(0.0, start_sec),
        "duration_sec": dur,
        "model_name": model_name.strip() or "yolov8n.pt",
        "tracker_name": tracker_name.strip() or "bytetrack.yaml",
        "conf_thresh": float(conf_thresh),
        "iou_thresh": float(iou_thresh),
        "frame_skip": int(frame_skip),
        "filter_non_tactical": bool(filter_non_tactical),
    }

    if use_queue and (clean_url or input_url):
        ok = enqueue_analysis_job(job_payload)
        if ok:
            return {"session_id": session_id, "message": "Job queued for Colab worker"}


@app.post("/api/swap_teams/{session_id}")
def swap_teams_and_video(session_id: str):
    session_dir = os.path.join(STORAGE_DIR, session_id)
    input_path = os.path.join(session_dir, "input.mp4")
    result_file = os.path.join(session_dir, "final_result.json")

    if not os.path.exists(input_path) or not os.path.exists(result_file):
        raise HTTPException(status_code=404, detail="Sesiunea nu a fost găsită.")

    with open(result_file, "r") as f:
        old_payload = json.load(f)

    updated_stats = rerender_swapped_video(input_path, session_dir)
    visuals = generate_visual_analytics(updated_stats, input_path, session_dir)
    report = generate_tactical_report(updated_stats, visuals["key_frames"], session_dir)

    old_payload["stats"] = {k: v for k, v in updated_stats.items() if k != "frames"}
    old_payload["tactical_report"] = report
    old_payload["visuals"]["key_frames"] = [
        {
            "url": f"/files/{session_id}/{kf['filename']}",
            "clip_url": f"/files/{session_id}/{kf['clip_filename']}" if kf.get("clip_filename") else None,
            "timestamp_sec": kf["timestamp_sec"],
            "attacking_team": kf["attacking_team"],
            "flank": kf.get("flank", "Centru"),
            "players_count": kf["players_count"]
        } for kf in visuals["key_frames"]
    ]

    with open(result_file, "w") as f:
        json.dump(old_payload, f, indent=2)

    return old_payload


@app.get("/api/sessions")
def list_saved_sessions():
    sessions = []
    if not os.path.exists(STORAGE_DIR):
        return sessions
    for name in sorted(os.listdir(STORAGE_DIR), reverse=True):
        res_file = os.path.join(STORAGE_DIR, name, "final_result.json")
        if os.path.exists(res_file):
            try:
                with open(res_file, "r") as f:
                    d = json.load(f)
                t0 = d["stats"]["teams"]["0"]["name"]
                t1 = d["stats"]["teams"]["1"]["name"]
                sp = d.get("sport", "Sport").split(" ")[0]
                sessions.append({
                    "session_id": name,
                    "label": f"[{sp}] {d.get('video_title', 'Clip')} — {t0} vs {t1} ({name})"
                })
            except Exception:
                pass
    return sessions


@app.post("/api/extract_phase/{session_id}")
def extract_custom_phase_clip(session_id: str, timestamp_sec: float = Form(...)):
    session_dir = os.path.join(STORAGE_DIR, session_id)
    annotated_video = os.path.join(session_dir, "annotated_video.mp4")
    result_file = os.path.join(session_dir, "final_result.json")

    if not os.path.exists(annotated_video) or not os.path.exists(result_file):
        raise HTTPException(status_code=404, detail="Sesiunea nu a fost găsită.")

    with open(result_file, "r") as f:
        res_data = json.load(f)

    start_offset = res_data["stats"]["video_info"].get("start_sec", 0.0)
    rel_sec = max(0.0, timestamp_sec - start_offset)

    clip_name = f"phase_{int(timestamp_sec * 10)}.mp4"
    clip_path = os.path.join(session_dir, clip_name)

    if not os.path.exists(clip_path):
        ok = extract_10s_clip(annotated_video, rel_sec, clip_path, window_half=5.0)
        if not ok:
            raise HTTPException(status_code=400, detail="Nu s-a putut extrage secvența video.")

    return {
        "clip_url": f"/files/{session_id}/{clip_name}",
        "window_start": round(max(start_offset, timestamp_sec - 5.0), 1),
        "window_end": round(timestamp_sec + 5.0, 1)
    }

@app.get("/api/status/{session_id}")
def get_status(session_id: str):
    if os.getenv("USE_UPSTASH_QUEUE", "false").lower() == "true":
        redis = get_redis_queue()
        if redis:
            raw = redis.get(f"job_status:{session_id}")
            if raw:
                return json.loads(raw) if isinstance(raw, str) else raw
    if session_id not in jobs_status:
        raise HTTPException(status_code=404, detail="Session not found")
    return jobs_status[session_id]

@app.get("/api/results/{session_id}")
def get_results(session_id: str):
    result_file = os.path.join(STORAGE_DIR, session_id, "final_result.json")
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            return json.load(f)
    if os.getenv("USE_UPSTASH_QUEUE", "false").lower() == "true":
        redis = get_redis_queue()
        if redis:
            raw = redis.get(f"job_result:{session_id}")
            if raw:
                return json.loads(raw) if isinstance(raw, str) else raw
    raise HTTPException(status_code=404, detail="Results not ready")



@app.get("/api/tracking/{session_id}")
def get_session_tracking_frames(session_id: str):
    meta_file = os.path.join(STORAGE_DIR, session_id, "tracking_data.json")
    if not os.path.exists(meta_file):
        raise HTTPException(status_code=404, detail="Telemetria 2D nu a fost găsită.")
    with open(meta_file, "r") as f:
        data = json.load(f)
    return {
        "video_info": data.get("video_info", {}),
        "teams": data.get("teams", {}),
        "frames": data.get("frames", [])
    }


@app.post("/api/chat/{session_id}")
def chat_with_match(session_id: str, question: str = Form(...)):
    result_file = os.path.join(STORAGE_DIR, session_id, "final_result.json")
    if not os.path.exists(result_file):
        raise HTTPException(status_code=404, detail="Sesiunea nu a fost găsită.")
    with open(result_file, "r") as f:
        data = json.load(f)
    answer = answer_tactical_question(question, data["stats"], data.get("tactical_report"))
    return {"answer": answer}


@app.post("/api/benchmark")
async def start_benchmark(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    session_id: Optional[str] = Form(None),
    models: str = Form("yolov8n.pt,yolov8s.pt,yolo11n.pt,rtdetr-l.pt"),
    trackers: str = Form("bytetrack.yaml,botsort.yaml"),
    devices: str = Form("cuda"),
    max_frames: int = Form(90),
    team_methods: str = Form("cielab,siglip"),
):
    bench_id = str(uuid.uuid4())[:8]
    video_path = None

    if file and file.filename:
        temp_dir = os.path.join(STORAGE_DIR, f"bench_{bench_id}")
        os.makedirs(temp_dir, exist_ok=True)
        video_path = os.path.join(temp_dir, "bench_input.mp4")
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif session_id:
        candidate = os.path.join(STORAGE_DIR, session_id.strip(), "input.mp4")
        if os.path.exists(candidate):
            video_path = candidate

    if not video_path:
        raise HTTPException(status_code=400, detail="Încarcă un videoclip sau rulează mai întâi o analiză de meci.")

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    tracker_list = [t.strip() for t in trackers.split(",") if t.strip()]
    device_list = [d.strip().lower() for d in devices.split(",") if d.strip()]
    team_method_list = [x.strip().lower() for x in team_methods.split(",") if x.strip()] or ["cielab"]

    benchmark_jobs[bench_id] = {"status": "queued", "progress": 0, "message": "În așteptare..."}
    background_tasks.add_task(
        execute_benchmark_task,
        bench_id,
        video_path,
        model_list,
        tracker_list,
        device_list,
        team_method_list,
        max_frames
    )
    return {"bench_id": bench_id}


@app.get("/api/benchmark/status/{bench_id}")
def get_benchmark_status(bench_id: str):
    if bench_id not in benchmark_jobs:
        raise HTTPException(status_code=404, detail="Benchmark job not found")
    return benchmark_jobs[bench_id]


@app.post("/api/evaluate_ground_truth/{session_id}")
def evaluate_ground_truth_endpoint(
    session_id: str,
    ground_truth_json: str = Form(...),
    tolerance_sec: float = Form(3.0)
):
    result_file = os.path.join(STORAGE_DIR, session_id, "final_result.json")
    if not os.path.exists(result_file):
        raise HTTPException(status_code=404, detail="Sesiunea nu a fost găsită.")

    with open(result_file, "r") as f:
        res_data = json.load(f)

    detected_events = res_data["stats"].get("timeline_events", [])
    gt_events = json.loads(ground_truth_json)

    metrics = evaluate_events_against_ground_truth(
        detected_events=detected_events,
        ground_truth_events=gt_events,
        tolerance_sec=tolerance_sec
    )
    return metrics