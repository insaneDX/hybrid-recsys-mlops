# 🚀 Hybrid Recommendation System (Full-Stack MLOps)

A production-ready, end-to-end hybrid recommender system orchestrated with **Apache Airflow**, tracked with **MLflow**, and deployed with **Docker Compose**. This system combines Content-Based Filtering, Collaborative Filtering, and a GBDT Re-ranking stage to deliver high-quality movie recommendations.

---

## 🏗 System Architecture

The system follows a modern MLOps architectural pattern:

1.  **Ingestion Stage**: Real-time user events (clicks/ratings) are simulated and streamed via **Redpanda (Kafka)**.
2.  **Storage Stage**: Events are archived to **MinIO (S3)** for batch processing.
3.  **Feature Engineering**: A Python-based batch processor transforms raw logs into user and item embeddings.
4.  **Vector Retrieval**: **FAISS** builds lightning-fast similarity indices for candidate generation.
5.  **Ranking Stage**: An **XGBoost** model is trained on historical data to re-rank candidates based on user preferences.
6.  **Serving Stage**: A **FastAPI** service integrates the retrieval and ranking layers to serve hybrid recommendations.

---

## 🛠 Tech Stack

| Category | Tools |
| :--- | :--- |
| **Orchestration** | Apache Airflow |
| **Experiment Tracking** | MLflow |
| **Data Streaming** | Redpanda (Kafka compatible) |
| **Storage** | MinIO (S3), Redis, PostgreSQL |
| **Vector Search** | FAISS |
| **ML Frameworks** | Scikit-Learn, XGBoost, Surprise |
| **Backend** | FastAPI, Uvicorn |
| **Infrastructure** | Docker, Docker Compose |

---

## 📂 Project Structure

```text
├── dags/                   # Airflow DAGs for pipeline orchestration
├── services/
│   ├── event_producer/     # Simulates real-time user behavior
│   ├── kafka_to_s3/        # Archives Kafka streams to S3
│   ├── batch_features/     # Feature engineering API & Worker
│   ├── build_faiss/        # Vector index generation service
│   ├── ranker_train/       # MLflow-integrated training service
│   └── serve/              # FastAPI recommendation engine
├── utils/                  # Shared libraries & AWS/Redis clients
├── Dockerfile.airflow      # Custom Airflow image with ML dependencies
└── docker-compose.yml      # Multi-container orchestration
```

---

## 🚀 Getting Started

### Prerequisites
- Docker & Docker Compose
- Python 3.10+ (for local development)

### Setup
1.  **Configure Environment**:
    Create a `.env` file in the root directory (refer to `.env.example` if available).
    ```env
    MINIO_ROOT_USER=minioadmin
    MINIO_ROOT_PASSWORD=minioadmin123
    AIRFLOW_USERNAME=admin
    AIRFLOW_PASSWORD=admin
    # ... and other variables
    ```

2.  **Spin up the Infrastructure**:
    ```bash
    docker-compose up --build -d
    ```

3.  **Initialize the System**:
    The system will automatically initialize the database and create the Airflow admin user.

---

## 📅 Pipeline Workflow (Airflow)

The `recsys_pipeline` DAG manages the entire ML lifecycle:

1.  **Event Generation**: Simulates a "cold start" period of user activity.
2.  **Feature Engineering**: Syncs raw logs and generates user/item vectors.
3.  **Index Building**: Compiles the FAISS index for retrieval.
4.  **Ranker Training**: Trains the XGBoost model and logs metrics/artifacts to MLflow.

Access the Airflow UI at: [http://localhost:8080](http://localhost:8080)

---

## 🔍 Monitoring

- **MLflow**: Track training runs, model parameters, and metrics.
  - URL: [http://localhost:5000](http://localhost:5000)
- **MinIO Browser**: Inspect raw events and processed artifacts in the `recsys` bucket.
  - URL: [http://localhost:9001](http://localhost:9001)
- **Redis**: Real-time job status tracking for batch workers.

---

## 📡 API Reference

### Get Recommendations
`GET /recommend/{user_id}`

**Query Parameters:**
- `num_recommendations` (default: 10)
- `include_content` (default: true)
- `include_collaborative` (default: true)

**Sample Response:**
```json
[
  {
    "movie_id": 1198,
    "title": "Raiders of the Lost Ark (1981)",
    "score": 0.982
  },
  ...
]
```

---