from fastapi import FastAPI, BackgroundTasks
import os
import threading
from main import UserEventSimulator

app = FastAPI()

# Track simulation status
simulation_status = {"running": False, "events_generated": 0}


def run_simulation_background(events_per_second: int, duration_hours: int):
    """Run simulation in background and update status."""
    global simulation_status
    simulation_status["running"] = True
    simulation_status["events_generated"] = 0
    
    try:
        kafka_bootstrap_servers = os.getenv('KAFKA_BOOTSTRAP', 'redpanda:9092')
        simulator = UserEventSimulator(kafka_bootstrap=kafka_bootstrap_servers)
        os.makedirs('/app/data/ml-1m', exist_ok=True)
        simulator.run_simulation(events_per_second=events_per_second, duration_hours=duration_hours)
    finally:
        simulation_status["running"] = False


@app.post("/run-event-simulation")
def trigger_event_simulation(
    background_tasks: BackgroundTasks,
    events_per_second: int = 5, 
    duration_hours: int = 1
):
    """Start event simulation in the background."""
    if simulation_status["running"]:
        return {"status": "already_running", "message": "Simulation is already in progress"}
    
    background_tasks.add_task(run_simulation_background, events_per_second, duration_hours)
    return {
        "status": "started", 
        "events_per_second": events_per_second, 
        "duration_hours": duration_hours,
        "message": "Simulation started in background"
    }


@app.get("/simulation-status")
def get_simulation_status():
    """Get current simulation status."""
    return simulation_status


@app.get("/")
def health():
    return {"status": "ok"}
