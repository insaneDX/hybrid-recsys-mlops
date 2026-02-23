FROM python:3.9-slim

# Install system dependencies required for building Python packages
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY ./services/serve/requirements.txt .
ENV PYTHONPATH=/app

COPY setup.py ./

# Copy the common utils folder
COPY ./utils ./utils

RUN pip install --no-cache-dir . && pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY ./services/serve/ .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]