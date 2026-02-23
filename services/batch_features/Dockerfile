FROM python:3.9-slim

# Install system build dependencies and curl for healthcheck
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    redis-tools \
    && rm -rf /var/lib/apt/lists/*



# Set working directory
WORKDIR /app
ENV PYTHONPATH=/app

# Copy utils folder explicitly (required by main.py)
COPY ./utils /app/utils

COPY ./services/batch_features /app

# Copy requirements first to leverage Docker cache
COPY ./services/batch_features/requirements.txt ./requirements.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt



# Copy the rest of the project
COPY . .

# Expose port for FastAPI
EXPOSE 8000

# Start FastAPI server
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]