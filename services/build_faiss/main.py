# build_faiss.py
import os
import pickle
import logging
from io import BytesIO

import boto3
import faiss
import numpy as np

from utils.decorators import log_method_call, log_execution_time

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("faiss_builder")


class FAISSIndexBuilder:
    def __init__(self):
        self.s3_client = boto3.client(
            's3',
            endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
            aws_access_key_id=os.getenv('MINIO_ACCESS_KEY', 'minioadmin'),
            aws_secret_access_key=os.getenv('MINIO_SECRET_KEY', 'minioadmin123'),
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        self.bucket_name = os.getenv('MINIO_BUCKET', 'recsys')
        self.logger = logger

    @log_method_call(logger=lambda self: self.logger)
    def load_from_s3(self, key):
        """Load pickled object from S3."""
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            return pickle.loads(response['Body'].read())
        except Exception as e:
            self.logger.error(f"Failed to load {key}: {e}")
            return None

    @log_method_call(logger=lambda self: self.logger)
    def save_to_s3(self, data, key):
        """Save pickled object to S3."""
        buffer = BytesIO()
        pickle.dump(data, buffer)
        buffer.seek(0)
        try:
            self.s3_client.put_object(Bucket=self.bucket_name, Key=key, Body=buffer.getvalue())
            self.logger.info(f"Saved {key} to S3")
        except Exception as e:
            self.logger.error(f"Failed to save {key}: {e}")

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def build_content_index(self):
        """Build content-based FAISS index."""
        self.logger.info("Building content-based FAISS index...")
        
        content_data = self.load_from_s3('features/content_features.pkl')
        if content_data is None:
            self.logger.warning("No content features found, skipping")
            return

        features = content_data['content_features'].astype(np.float32).copy()
        movie_ids = content_data['movie_ids']
        dimension = features.shape[1]

        # Normalize for cosine similarity
        faiss.normalize_L2(features)

        # Create and populate index
        index = faiss.IndexFlatIP(dimension)
        index.add(features)

        index_data = {
            'index': index,
            'movie_ids': movie_ids,
            'dimension': dimension
        }
        
        self.save_to_s3(index_data, 'indices/content_index.pkl')
        self.logger.info(f"Built content index with {index.ntotal} items")

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def build_collaborative_index(self):
        """Build collaborative filtering FAISS index."""
        self.logger.info("Building collaborative FAISS index...")
        
        cf_data = self.load_from_s3('features/cf_model.pkl')
        if cf_data is None:
            self.logger.warning("No CF model found, skipping")
            return

        cf_model = cf_data['cf_model']
        trainset = cf_data['trainset']

        # Get item embeddings
        item_embeddings = cf_model.qi.astype(np.float32).copy()
        movie_inner_ids = list(range(trainset.n_items))
        movie_raw_ids = [trainset.to_raw_iid(inner_id) for inner_id in movie_inner_ids]
        dimension = item_embeddings.shape[1]

        # Normalize for cosine similarity
        faiss.normalize_L2(item_embeddings)

        # Create and populate index
        index = faiss.IndexFlatIP(dimension)
        index.add(item_embeddings)

        index_data = {
            'index': index,
            'movie_ids': np.array(movie_raw_ids),
            'dimension': dimension,
            'inner_to_raw_mapping': dict(zip(movie_inner_ids, movie_raw_ids))
        }
        
        self.save_to_s3(index_data, 'indices/cf_index.pkl')
        self.logger.info(f"Built CF index with {index.ntotal} items")

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def build_all_indices(self):
        """Build all FAISS indices."""
        self.logger.info("Starting FAISS index build...")
        self.build_content_index()
        self.build_collaborative_index()
        self.logger.info("All FAISS indices built successfully!")


def run_faiss_job():
    builder = FAISSIndexBuilder()
    builder.build_all_indices()


if __name__ == "__main__":
    run_faiss_job()