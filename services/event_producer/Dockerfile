FROM python:3.9-slim

WORKDIR /app
COPY ./services/event_producer/requirements.txt .
ENV PYTHONPATH=/app

COPY setup.py ./

# Copy the common utils folder
COPY ./utils ./utils

RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY ./services/event_producer/ .

# Run FastAPI app
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]