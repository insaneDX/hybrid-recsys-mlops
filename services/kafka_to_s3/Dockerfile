FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY ./services/kafka_to_s3/requirements.txt .

COPY setup.py ./

# Copy the common utils folder
COPY ./utils ./utils

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY ./services/kafka_to_s3/ .

CMD ["python", "main.py"]