# kafka_to_s3.py
import os
import json
import time
import logging
from datetime import datetime
import boto3
import pandas as pd
from botocore.exceptions import ClientError
from kafka import KafkaConsumer

from utils.decorators import log_method_call, log_execution_time, retry_on_exception

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("kafka_s3_consumer")

"""
This module provides the KafkaToS3Consumer class, which consumes messages from a 
Kafka topic ('user-events') and uploads them in batches to an S3-compatible storage (MinIO). 
It uses Pandas for JSON serialization and includes 
decorators for logging and retry logic to ensure robust data ingestion.
"""

class KafkaToS3Consumer:
    def __init__(self):
        self.logger = logger
        self.consumer = KafkaConsumer(
            'user-events',
            bootstrap_servers=[os.getenv('KAFKA_BOOTSTRAP', 'redpanda:9092')],
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            group_id='s3-writer',
            auto_offset_reset='latest'
        )
        
        self.s3_client = boto3.client(
            's3',
            endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
            aws_access_key_id=os.getenv('MINIO_ACCESS_KEY', 'minioadmin'),
            aws_secret_access_key=os.getenv('MINIO_SECRET_KEY', 'minioadmin123'),
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        
        self.bucket_name = os.getenv('MINIO_BUCKET', 'recsys')
        self._ensure_bucket_exists()
        
        self.batch_size = 100
        self.batch_buffer = []

    def _ensure_bucket_exists(self):
        """Create bucket if it doesn't exist."""
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except ClientError:
            try:
                self.s3_client.create_bucket(Bucket=self.bucket_name)
                self.logger.info(f"Created bucket: {self.bucket_name}")
            except Exception as e:
                self.logger.error(f"Failed to create bucket: {e}")

    @log_method_call(logger=lambda self: self.logger)
    @retry_on_exception(retries=3, delay=5, exceptions=(Exception,), logger=lambda self: self.logger)
    def _upload_batch_to_s3(self):
        """Upload batch of events to S3."""
        if not self.batch_buffer:
            return

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        key = f"events/batch_{timestamp}_{len(self.batch_buffer)}.json"

        df = pd.DataFrame(self.batch_buffer)
        json_data = df.to_json(orient='records', lines=True)

        self.s3_client.put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=json_data.encode('utf-8'),
            ContentType='application/json'
        )

        self.logger.info(f"Uploaded {len(self.batch_buffer)} events to s3://{self.bucket_name}/{key}")
        self.batch_buffer.clear()

    @log_method_call(logger=lambda self: self.logger)
    def consume_events(self):
        """Consume events from Kafka and upload to S3."""
        self.logger.info("Starting Kafka to S3 consumer...")

        try:
            for message in self.consumer:
                event = message.value
                self.batch_buffer.append(event)

                if len(self.batch_buffer) >= self.batch_size:
                    self._upload_batch_to_s3()

        except KeyboardInterrupt:
            self.logger.info("Consumer stopped by user")
        finally:
            if self.batch_buffer:
                self._upload_batch_to_s3()
            self.consumer.close()
            self.logger.info("Kafka consumer closed")


if __name__ == "__main__":
    time.sleep(30)  # Wait for Kafka
    consumer = KafkaToS3Consumer()
    consumer.consume_events()