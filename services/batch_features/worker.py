import redis
import os
import json
import logging
from main import run_batch_features
from utils.logging_config import MinioLogHandler
import boto3
import signal
import sys
import time

# ------------------- Logger & S3 Setup -------------------
s3_client = boto3.client(
    "s3",
    endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
    aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
    aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin123"),
)

bucket_name=os.getenv("MINIO_BUCKET", "recsys")

logger = logging.getLogger("batch_worker")
logger.setLevel(logging.INFO)

# Console logging (flush immediately)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
logger.addHandler(console_handler)

# MinIO logging
minio_handler = MinioLogHandler(
    s3_client,
    bucket_name=os.getenv("MINIO_BUCKET", "recsys"),
    log_key="logs/batch_worker.log",
    local_folder="logs",
    upload_interval=10
)
# logger.addHandler(minio_handler)
# minio_handler.start_uploader_thread()  # Start background uploader

# ------------------- Redis Setup -------------------
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# ------------------- Graceful Shutdown -------------------
stop_worker = False

def graceful_exit(signum, frame):
    global stop_worker
    logger.info(f"Received signal {signum}, stopping worker...")
    stop_worker = True
    minio_handler.close()
    sys.exit(0)

signal.signal(signal.SIGINT, graceful_exit)
signal.signal(signal.SIGTERM, graceful_exit)

# ------------------- Worker Loop -------------------
def worker_loop():
    global stop_worker
    logger.info("Worker started, waiting for jobs...")
    sys.stdout.flush()

    while not stop_worker:
        try:
            item = r.brpop("batch_jobs", timeout=5)
            if not item:
                continue

            queue_name, job_data = item
            job = json.loads(job_data)
            job_id = job['job_id']
            status_key = f"job_status:{job_id}"
            
            logger.info(f"Picked job {job_id}")
            sys.stdout.flush()

            try:
                r.hset(status_key, mapping={"status": "running"})
                run_batch_features(s3_client=s3_client, bucket_name=bucket_name, logger=logger)
                r.hset(status_key, mapping={"status": "completed"})
                logger.info(f"Job {job_id} completed successfully")
            except Exception as e:
                r.hset(status_key, mapping={"status": "failed", "error": str(e)})
                logger.exception(f"Job {job_id} failed: {e}")
            finally:
                # Set expiry on status key (1 hour)
                r.expire(status_key, 3600)
                sys.stdout.flush()

        except redis.ConnectionError as e:
            logger.error(f"Redis connection error: {e}")
            time.sleep(2)
        except Exception as e:
            logger.exception(f"Worker error: {e}")
            time.sleep(2)
        finally:
            sys.stdout.flush()

# ------------------- Main -------------------
if __name__ == "__main__":
    worker_loop()