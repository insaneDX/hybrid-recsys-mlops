import os
import pandas as pd
import numpy as np
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from surprise import Dataset, Reader, SVD
import boto3
from botocore.exceptions import ClientError
import pickle
from io import BytesIO

# Utility imports
from utils.decorators import log_method_call, retry_on_exception, log_execution_time

# Classes & Functions

class BatchFeatureProcessor:
    def __init__(self, s3_client=None, bucket_name=None, logger=None):
        self.s3_client = s3_client
        self.bucket_name = bucket_name
        self.logger = logger or logging.getLogger(__name__)

    @log_method_call(logger=lambda self: self.logger)
    def load_movielens_data(self):
        self.logger.info("Loading MovieLens data...")
        try:
            movies = pd.read_csv('/app/data/ml-1m/movies.dat', sep='::', engine='python', encoding='latin-1',
                                 names=['movieId','title','genres'])
            ratings = pd.read_csv('/app/data/ml-1m/ratings.dat', sep='::', engine='python',
                                  names=['userId','movieId','rating','timestamp'])
            users = pd.read_csv('/app/data/ml-1m/users.dat', sep='::', engine='python',
                                names=['userId','gender','age','occupation','zip-code'])
        except FileNotFoundError:
            # Dummy dataset fallback
            genres_list = ['Action','Adventure','Animation','Children','Comedy','Crime','Documentary',
                           'Drama','Fantasy','Horror','Musical','Mystery','Romance','Sci-Fi','Thriller','War','Western']
            movies = pd.DataFrame({
                'movieId': range(1, 1001),
                'title': [f'Movie {i}' for i in range(1, 1001)],
                'genres': ['|'.join(np.random.choice(genres_list, size=np.random.randint(1, 4), replace=False))
                           for _ in range(1000)]
            })
            ratings = pd.DataFrame({
                'userId': np.random.randint(1, 501, 50000),
                'movieId': np.random.randint(1, 1001, 50000),
                'rating': np.random.choice([1,2,3,4,5], 50000),
                'timestamp': np.random.randint(946684800, 1640995200, 50000)
            })
            users = pd.DataFrame({
                'userId': range(1, 501),
                'gender': np.random.choice(['M','F'], 500),
                'age': np.random.choice([18,25,35,45,50,56], 500),
                'occupation': np.random.randint(0,21,500),
                'zip-code': [f'{np.random.randint(10000,99999)}' for _ in range(500)]
            })
        return movies, ratings, users

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def extract_content_features(self, movies):
        genre_features = movies['genres'].str.get_dummies('|')
        tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
        title_features = tfidf.fit_transform(movies['title']).toarray()
        content_features = np.concatenate([genre_features.values, title_features], axis=1)
        svd = TruncatedSVD(n_components=100)
        reduced = svd.fit_transform(content_features)
        scaler = StandardScaler()
        normalized = scaler.fit_transform(reduced)
        return {'content_features': normalized, 'movie_ids': movies['movieId'].values,
                'genre_features': genre_features, 'tfidf_vectorizer': tfidf, 'svd_model': svd, 'scaler': scaler}

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def train_collaborative_filtering(self, ratings):
        reader = Reader(rating_scale=(1,5))
        data = Dataset.load_from_df(ratings[['userId','movieId','rating']], reader)
        trainset = data.build_full_trainset()
        algo = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
        algo.fit(trainset)
        return {'cf_model': algo, 'trainset': trainset}

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def compute_user_features(self, ratings, users):
        user_stats = ratings.groupby('userId').agg({'rating':['count','mean','std'],'timestamp':['min','max']}).reset_index()
        user_stats.columns = ['userId','rating_count','rating_mean','rating_std','first_rating','last_rating']
        user_stats['rating_std'] = user_stats['rating_std'].fillna(0)
        user_stats['days_active'] = (user_stats['last_rating'] - user_stats['first_rating']) / 86400
        return pd.merge(user_stats, users, on='userId', how='left')

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def compute_item_features(self, ratings):
        item_stats = ratings.groupby('movieId').agg({
            'rating':['count','mean','std'],'userId':'nunique','timestamp':['min','max']}).reset_index()
        item_stats.columns = ['movieId','rating_count','rating_mean','rating_std','user_count','first_rating','last_rating']
        item_stats['rating_std'] = item_stats['rating_std'].fillna(0)
        return item_stats

    @log_method_call(logger=lambda self: self.logger)
    @retry_on_exception(exceptions=(ClientError,), logger=lambda self: self.logger)
    def save_to_s3(self, data, key):
        buffer = BytesIO()
        pickle.dump(data, buffer)
        buffer.seek(0)
        if self.s3_client and self.bucket_name:
            self.s3_client.put_object(Bucket=self.bucket_name, Key=key, Body=buffer.getvalue())
        self.logger.info(f"Saved {key} to S3")

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def process_all_features(self):
        self.logger.info("Starting batch feature processing...")
        movies, ratings, users = self.load_movielens_data()
        content_features = self.extract_content_features(movies)
        cf_features = self.train_collaborative_filtering(ratings)
        user_features = self.compute_user_features(ratings, users)
        item_features = self.compute_item_features(ratings)
        self.save_to_s3(content_features, 'features/content_features.pkl')
        self.save_to_s3(cf_features, 'features/cf_model.pkl')
        self.save_to_s3(user_features, 'features/user_features.pkl')
        self.save_to_s3(item_features, 'features/item_features.pkl')
        self.save_to_s3(movies, 'features/movies.pkl')
        self.save_to_s3(ratings, 'features/ratings.pkl')
        self.logger.info("Batch feature processing completed!")

# Runner Function

def run_batch_features(s3_client=None, bucket_name=None, logger=None):
    processor = BatchFeatureProcessor(s3_client=s3_client, bucket_name=bucket_name, logger=logger)
    processor.process_all_features()

# Direct Execution

if __name__ == "__main__":
    import sys

    logger = logging.getLogger("batch_main")
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

    s3_client = boto3.client(
        's3',
        endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
        aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minioadmin123")
    )

    run_batch_features(s3_client=s3_client, bucket_name=os.getenv("MINIO_BUCKET", "recsys"), logger=logger)