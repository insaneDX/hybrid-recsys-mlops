# ranker_train.py
import os
import pickle
import logging
from io import BytesIO

import boto3
import redis
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from utils.decorators import log_method_call, log_execution_time, retry_on_exception

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ranker_trainer")


class RankerTrainer:
    def __init__(self):
        self.logger = logger
        
        self.s3_client = boto3.client(
            's3',
            endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
            aws_access_key_id=os.getenv('MINIO_ACCESS_KEY', 'minioadmin'),
            aws_secret_access_key=os.getenv('MINIO_SECRET_KEY', 'minioadmin123'),
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        self.bucket_name = os.getenv('MINIO_BUCKET', 'recsys')

        self.redis_client = redis.Redis(
            host=os.getenv('REDIS_HOST', 'redis'),
            port=int(os.getenv('REDIS_PORT', '6379')),
            decode_responses=True
        )

    @log_method_call(logger=lambda self: self.logger)
    @retry_on_exception(retries=3, delay=5, exceptions=(Exception,), logger=lambda self: self.logger)
    def load_from_s3(self, key):
        """Load pickled object from S3."""
        response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
        return pickle.loads(response['Body'].read())

    @log_method_call(logger=lambda self: self.logger)
    @retry_on_exception(retries=3, delay=5, exceptions=(Exception,), logger=lambda self: self.logger)
    def save_to_s3(self, data, key):
        """Save pickled object to S3."""
        buffer = BytesIO()
        pickle.dump(data, buffer)
        buffer.seek(0)
        self.s3_client.put_object(Bucket=self.bucket_name, Key=key, Body=buffer.getvalue())
        self.logger.info(f"Saved {key} to S3")

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def create_training_features(self):
        """Create training features from stored data."""
        self.logger.info("Creating training features...")
        
        ratings = self.load_from_s3('features/ratings.pkl')
        user_features = self.load_from_s3('features/user_features.pkl')
        item_features = self.load_from_s3('features/item_features.pkl')
        content_features = self.load_from_s3('features/content_features.pkl')
        cf_model = self.load_from_s3('features/cf_model.pkl')

        if not all([ratings is not None, user_features is not None, 
                    item_features is not None, content_features is not None, cf_model is not None]):
            self.logger.error("Missing required data!")
            return None, None, None

        # Merge features
        training_data = ratings.merge(user_features, on='userId', how='left')
        training_data = training_data.merge(item_features, on='movieId', how='left')

        # Add CF predictions
        cf_algo = cf_model['cf_model']
        cf_predictions = []
        for _, row in training_data.iterrows():
            try:
                pred = cf_algo.predict(row['userId'], row['movieId'])
                cf_predictions.append(pred.est)
            except:
                cf_predictions.append(3.0)
        training_data['cf_prediction'] = cf_predictions

        # Create derived features
        training_data['user_item_rating_diff'] = training_data['rating_mean_x'] - training_data['rating_mean_y']
        training_data['user_popularity_ratio'] = training_data['rating_count_x'] / (training_data['rating_count_y'] + 1)
        training_data['recency_days'] = (training_data['timestamp'].max() - training_data['timestamp']) / 86400

        feature_columns = [
            'rating_mean_x', 'rating_std_x', 'rating_count_x',
            'rating_mean_y', 'rating_std_y', 'rating_count_y',
            'user_count', 'days_active', 'cf_prediction',
            'user_item_rating_diff', 'user_popularity_ratio', 'recency_days'
        ]

        # Fill NaN values
        for col in feature_columns:
            if col in training_data.columns:
                training_data[col] = training_data[col].fillna(training_data[col].median())

        X = training_data[feature_columns].fillna(0)
        y = training_data['rating']
        
        return X, y, feature_columns

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def train_ranker_models(self):
        """Train ranking models."""
        self.logger.info("Training ranker models...")
        
        X, y, feature_columns = self.create_training_features()
        if X is None:
            return

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        models = {}

        # Random Forest
        self.logger.info("Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
        rf_mae = mean_absolute_error(y_test, rf_pred)
        models['random_forest'] = {
            'model': rf_model,
            'rmse': rf_rmse,
            'mae': rf_mae,
            'feature_importance': dict(zip(feature_columns, rf_model.feature_importances_))
        }
        self.logger.info(f"Random Forest - RMSE: {rf_rmse:.4f}, MAE: {rf_mae:.4f}")

        # XGBoost
        self.logger.info("Training XGBoost...")
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
        xgb_mae = mean_absolute_error(y_test, xgb_pred)
        models['xgboost'] = {
            'model': xgb_model,
            'rmse': xgb_rmse,
            'mae': xgb_mae,
            'feature_importance': dict(zip(feature_columns, xgb_model.feature_importances_))
        }
        self.logger.info(f"XGBoost - RMSE: {xgb_rmse:.4f}, MAE: {xgb_mae:.4f}")

        # Select best model
        best_model_name = min(models.keys(), key=lambda k: models[k]['rmse'])
        self.logger.info(f"Best model: {best_model_name}")

        ranker_data = {
            'models': models,
            'best_model': best_model_name,
            'feature_columns': feature_columns,
            'train_rmse': models[best_model_name]['rmse'],
            'train_mae': models[best_model_name]['mae']
        }

        self.save_to_s3(ranker_data, 'models/ranker.pkl')
        
        # Cache metadata in Redis
        self.redis_client.hset('model_metadata', mapping={
            'ranker_best_model': best_model_name,
            'ranker_rmse': str(models[best_model_name]['rmse']),
            'ranker_mae': str(models[best_model_name]['mae'])
        })
        
        self.logger.info("Ranker training completed")

    @log_method_call(logger=lambda self: self.logger)
    def initialize_user_features_cache(self):
        """Cache user features in Redis."""
        self.logger.info("Initializing user features cache...")
        
        user_features = self.load_from_s3('features/user_features.pkl')
        if user_features is None:
            self.logger.warning("No user features found!")
            return

        for _, user in user_features.iterrows():
            user_key = f"user:{user['userId']}"
            user_data = {
                'rating_count': float(user.get('rating_count', 0) or 0),
                'rating_mean': float(user.get('rating_mean', 0) or 0),
                'rating_std': float(user.get('rating_std', 0) or 0),
                'days_active': float(user.get('days_active', 0) or 0),
            }
            self.redis_client.hset(user_key, mapping=user_data)

        self.logger.info(f"Cached {len(user_features)} user profiles in Redis")


def run_ranker_training():
    trainer = RankerTrainer()
    trainer.train_ranker_models()
    trainer.initialize_user_features_cache()


if __name__ == "__main__":
    run_ranker_training()