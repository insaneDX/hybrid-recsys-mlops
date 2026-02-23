from fastapi import FastAPI
from main import run_ranker_training

app = FastAPI()

@app.post("/run-ranker-training")
def trigger_ranker_training():
    """Trigger the ranker training job."""
    run_ranker_training()
    return {"status": "success", "message": "Ranker training completed."}
