from fastapi import FastAPI
from main import run_faiss_job

app = FastAPI()

@app.post("/run-faiss-job")
def trigger_faiss_job():
    run_faiss_job()
    return {"status": "success"}
