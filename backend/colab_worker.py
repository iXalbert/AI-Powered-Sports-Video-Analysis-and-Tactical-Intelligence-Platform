import os
import time
import json
import traceback
from dotenv import load_dotenv

load_dotenv()

from backend.cloud_services import _get_r2_client, get_redis_queue, upload_file_to_r2
from backend.pipeline import VideoAnalysisPipeline
from backend.analytics import generate_visual_analytics
from backend.llm_service import generate_tactical_report
from backend.youtube_service import download_youtube_video

QUEUE_KEY = "sports_analysis_queue"
STORAGE_DIR = "storage"


def update_job_status(
    redis,
    session_id: str,
    status: str,
    progress: int = 0,
    error: str | None = None,
    video_url: str | None = None,
):
    payload = {"status": status, "progress": progress}
    if error:
        payload["error"] = error
    if video_url:
        payload["video_url"] = video_url
    redis.set(f"job_status:{session_id}", json.dumps(payload), ex=86400)


def process_queued_job(redis, pipeline: VideoAnalysisPipeline, job: dict):
    session_id = job["session_id"]
    session_dir = os.path.join(STORAGE_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    input_path = os.path.join(session_dir, "input.mp4")

    try:
        if job.get("youtube_url"):
            update_job_status(redis, session_id, "downloading_youtube", 5)
            download_youtube_video(job["youtube_url"], input_path)
        elif job.get("input_url"):
            update_job_status(redis, session_id, "downloading_input", 5)
            print(f"⬇️ Descarc din R2: sessions/{session_id}/input.mp4 ...", flush=True)
            r2 = _get_r2_client()
            bucket = os.getenv("R2_BUCKET_NAME")
            object_key = f"sessions/{session_id}/input.mp4"
            r2.download_file(bucket, object_key, input_path)
            print(
                f"✅ Descărcat în {input_path} ({os.path.getsize(input_path) / 1024 / 1024:.1f} MB)",
                flush=True,
            )

        update_job_status(redis, session_id, "processing", 10)

        def on_progress(pct: int):
            update_job_status(redis, session_id, "processing", pct)

        stats = pipeline.process_video(
            input_path=input_path,
            session_dir=session_dir,
            team_names=(job.get("team_a", "Team A"), job.get("team_b", "Team B")),
            color_hints=(job.get("color_a", "Auto-detect"), job.get("color_b", "Auto-detect")),
            sport=job.get("sport", "Fotbal (Football)"),
            homography_corners=job.get("homography_corners", {}),
            start_sec=float(job.get("start_sec", 0.0)),
            duration_sec=job.get("duration_sec"),
            model_name=job.get("model_name", "models/football_yolov8.pt"),
            tracker_name=job.get("tracker_name", "bytetrack.yaml"),
            conf_thresh=float(job.get("conf_thresh", 0.15)),
            iou_thresh=float(job.get("iou_thresh", 0.50)),
            frame_skip=int(job.get("frame_skip", 0)),
            filter_non_tactical=bool(job.get("filter_non_tactical", True)),
            progress_callback=on_progress,
        )

        visuals = generate_visual_analytics(stats, input_path, session_dir)
        report = generate_tactical_report(stats, visuals["key_frames"], session_dir)

        video_url = upload_file_to_r2(
            os.path.join(session_dir, "annotated_video.mp4"),
            f"sessions/{session_id}/annotated_video.mp4",
            "video/mp4",
        ) or f"/files/{session_id}/annotated_video.mp4"

        heatmap_0_url = upload_file_to_r2(
            os.path.join(session_dir, visuals["heatmap_team_0"]),
            f"sessions/{session_id}/{visuals['heatmap_team_0']}",
            "image/png",
        ) or f"/files/{session_id}/{visuals['heatmap_team_0']}"

        heatmap_1_url = upload_file_to_r2(
            os.path.join(session_dir, visuals["heatmap_team_1"]),
            f"sessions/{session_id}/{visuals['heatmap_team_1']}",
            "image/png",
        ) or f"/files/{session_id}/{visuals['heatmap_team_1']}"

        timeline_url = upload_file_to_r2(
            os.path.join(session_dir, "timeline.png"),
            f"sessions/{session_id}/timeline.png",
            "image/png",
        ) or f"/files/{session_id}/timeline.png"

        result_payload = {
            "session_id": session_id,
            "video_title": job.get("video_title", "Colab Processed Clip"),
            "sport": job.get("sport", "Fotbal (Football)"),
            "stats": {k: v for k, v in stats.items() if k != "frames"},
            "visuals": {
                "video_url": video_url,
                "heatmap_team_0_url": heatmap_0_url,
                "heatmap_team_1_url": heatmap_1_url,
                "timeline_url": timeline_url,
            },
            "tactical_report": report,
        }

        with open(os.path.join(session_dir, "final_result.json"), "w") as f:
            json.dump(result_payload, f, indent=2)

        redis.set(f"job_result:{session_id}", json.dumps(result_payload), ex=86400)
        update_job_status(redis, session_id, "completed", 100, video_url=video_url)
        print(f"✅ Job {session_id} finalizat!", flush=True)
    except Exception as e:
        traceback.print_exc()
        update_job_status(redis, session_id, "failed", 0, error=str(e))


def run_worker_loop(poll_interval_sec: float = 3.0):
    redis = get_redis_queue()
    if not redis:
        raise RuntimeError(
            "Upstash Redis nu este activat. Verifică USE_UPSTASH_QUEUE=true și cheile în .env."
        )

    pipeline = VideoAnalysisPipeline(model_name="models/football_yolov8.pt")
    print("🚀 Colab Worker pornit — ascultă coada Upstash Redis...", flush=True)

    while True:
        raw_job = redis.lpop(QUEUE_KEY)
        if raw_job:
            job = json.loads(raw_job) if isinstance(raw_job, str) else raw_job
            print(f"📥 Job primit: {job.get('session_id')} ({job.get('sport')})", flush=True)
            process_queued_job(redis, pipeline, job)
        else:
            time.sleep(poll_interval_sec)


if __name__ == "__main__":
    run_worker_loop()
