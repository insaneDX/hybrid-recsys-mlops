from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import logging
import requests

# Configure logging
logger = logging.getLogger("recsys_pipeline")
logger.setLevel(logging.INFO)

# Default DAG args
default_args = {
    'owner': 'airflow',
    'retries': 2,
    'retry_delay': timedelta(minutes=2),
    'depends_on_past': False,
}

def feature_task(**context):
    import mlflow  # moved inside to avoid DAG import timeout
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("recsys_pipeline")

    with mlflow.start_run(run_name="feature_engineering"):
        logger.info("Calling batch feature API...")
        response = requests.post("http://batch-features:8000/run-feature-job", timeout=900)
        response.raise_for_status()
        mlflow.log_param("step", "feature_engineering")
        logger.info("Feature engineering completed.")

def faiss_task(**context):
    import mlflow  # moved inside to avoid DAG import timeout
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("recsys_pipeline")

    with mlflow.start_run(run_name="faiss_index"):
        logger.info("Calling FAISS index API...")
        response = requests.post("http://build-faiss:8000/run-faiss-job", timeout=900)
        response.raise_for_status()
        mlflow.log_param("step", "faiss_index")
        logger.info("FAISS indices completed.")

def ranker_task(**context):
    response = requests.post("http://ranker-train:8000/run-ranker-training", timeout=900)
    response.raise_for_status()

# Define DAG
with DAG(
    dag_id="recsys_pipeline",
    default_args=default_args,
    schedule_interval="@daily",
    start_date=datetime(2025, 9, 1),
    catchup=False,
    tags=["recsys", "ml", "faiss", "ranker"],
) as dag:

    feature_step = PythonOperator(
        task_id="feature_engineering",
        python_callable=feature_task,
    )

    faiss_step = PythonOperator(
        task_id="faiss_indexing",
        python_callable=faiss_task,
    )

    ranker_step = PythonOperator(
        task_id="ranker_training",
        python_callable=ranker_task,
    )

    feature_step >> faiss_step >> ranker_step