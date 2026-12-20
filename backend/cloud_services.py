import os
import json
import boto3
import sentry_sdk
from dotenv import load_dotenv

load_dotenv()


def init_sentry() -> bool:
    """Activează Sentry pentru FastAPI și erorile din pipeline (doar dacă SENTRY_DSN este setat)."""
    dsn = os.getenv("SENTRY_DSN", "").strip()
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=0.2,
        environment=os.getenv("APP_ENV", "development"),
    )
    print("✅ Sentry activat.")
    return True


def _get_r2_client():
    account_id = os.getenv("R2_ACCOUNT_ID")
    access_key = os.getenv("R2_ACCESS_KEY_ID")
    secret_key = os.getenv("R2_SECRET_ACCESS_KEY")
    if not all([account_id, access_key, secret_key]):
        return None
    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )


def upload_file_to_r2(local_path: str, object_key: str, content_type: str = "video/mp4") -> str | None:
    """Urcă un fișier în Cloudflare R2 și întoarce URL-ul public (sau None dacă R2 e dezactivat)."""
    if os.getenv("USE_R2_STORAGE", "false").lower() != "true":
        return None
    client = _get_r2_client()
    bucket = os.getenv("R2_BUCKET_NAME", "sports-analytics")
    public_url = os.getenv("R2_PUBLIC_URL", "").rstrip("/")
    if not client or not os.path.exists(local_path):
        return None

    client.upload_file(
        local_path,
        bucket,
        object_key,
        ExtraArgs={"ContentType": content_type},
    )
    return f"{public_url}/{object_key}" if public_url else object_key


def download_models_from_r2(local_models_dir: str = "models") -> int:
    """Descarcă toate modelele .pt din R2 în models/ (util la pornirea Google Colab)."""
    client = _get_r2_client()
    bucket = os.getenv("R2_BUCKET_NAME", "sports-analytics")
    if not client:
        return 0
    os.makedirs(local_models_dir, exist_ok=True)
    resp = client.list_objects_v2(Bucket=bucket, Prefix="models/")
    count = 0
    for obj in resp.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".pt"):
            dest = os.path.join(local_models_dir, os.path.basename(key))
            if not os.path.exists(dest):
                client.download_file(bucket, key, dest)
                count += 1
    return count


def get_redis_queue():
    if os.getenv("USE_UPSTASH_QUEUE", "false").lower() != "true":
        return None
    url = os.getenv("UPSTASH_REDIS_REST_URL")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN")
    if not url or not token:
        return None
    from upstash_redis import Redis
    return Redis(url=url, token=token)


def enqueue_analysis_job(job_payload: dict) -> bool:
    redis = get_redis_queue()
    if not redis:
        return False
    redis.rpush("sports_analysis_queue", json.dumps(job_payload))
    return True
