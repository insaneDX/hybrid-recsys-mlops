from fastapi import FastAPI, HTTPException
import redis
import json
import os
import logging
import time

app = FastAPI()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Redis connection
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

# Timeout for waiting on job completion (seconds)
JOB_TIMEOUT = int(os.getenv("BATCH_JOB_TIMEOUT", 600))  # 10 minutes default


@app.post("/run-feature-job")
def run_feature_job():
    """
    Schedule a batch feature job and wait for it to complete.
    This is a blocking call - it will not return until the job is done.
    """
    job_id = f"batch-{os.urandom(4).hex()}"
    job_data = {"job_id": job_id, "type": "batch_features"}
    
    # Schedule the job
    r.lpush("batch_jobs", json.dumps(job_data))
    logger.info(f"Scheduled batch job {job_id}, waiting for completion...")
    
    # Poll for job completion
    status_key = f"job_status:{job_id}"
    start_time = time.time()
    
    while True:
        elapsed = time.time() - start_time
        if elapsed > JOB_TIMEOUT:
            logger.error(f"Job {job_id} timed out after {JOB_TIMEOUT}s")
            raise HTTPException(status_code=504, detail=f"Job {job_id} timed out")
        
        status = r.hgetall(status_key)
        if status:
            if status.get("status") == "completed":
                logger.info(f"Job {job_id} completed successfully")
                return {"status": "success", "job_id": job_id}
            elif status.get("status") == "failed":
                error_msg = status.get("error", "Unknown error")
                logger.error(f"Job {job_id} failed: {error_msg}")
                raise HTTPException(status_code=500, detail=f"Job failed: {error_msg}")
        
        time.sleep(2)  # Poll every 2 seconds


@app.get("/")
def root():
    return {"status": "ok"}