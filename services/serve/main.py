# serve.py
import os
import pickle
import logging
from typing import List, Dict
from io import BytesIO

import boto3
import redis
import faiss
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from utils.decorators import log_method_call, log_execution_time, cache_with_redis

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("serve")

# FastAPI app
app = FastAPI(title="Movie Recommendation System", version="1.0.0")
templates = Jinja2Templates(directory="templates")


class RecommendationRequest(BaseModel):
    user_id: int
    num_recommendations: int = 10
    include_content: bool = True
    include_collaborative: bool = True


class RecommendationService:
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
        
        self._load_models()

    def _load_from_s3(self, key):
        """Load data from S3."""
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
            return pickle.loads(response['Body'].read())
        except Exception as e:
            self.logger.error(f"Failed to load {key}: {e}")
            return None

    @log_method_call(logger=lambda self: self.logger)
    def _load_models(self):
        """Load all models and data."""
        self.logger.info("Loading models and indices...")
        
        self.content_data = self._load_from_s3('features/content_features.pkl')
        self.content_index_data = self._load_from_s3('indices/content_index.pkl')
        self.cf_data = self._load_from_s3('features/cf_model.pkl')
        self.cf_index_data = self._load_from_s3('indices/cf_index.pkl')
        self.ranker_data = self._load_from_s3('models/ranker.pkl')
        self.movies = self._load_from_s3('features/movies.pkl')
        self.user_features = self._load_from_s3('features/user_features.pkl')
        self.item_features = self._load_from_s3('features/item_features.pkl')
        
        if self.movies is not None:
            self.movie_lookup = dict(zip(self.movies['movieId'], self.movies['title']))
        else:
            self.movie_lookup = {}
        
        self.logger.info("Models loaded successfully!")

    @cache_with_redis(ttl=3600, key_prefix="user_features")
    def _get_user_features(self, user_id: int) -> Dict:
        """Get user features from Redis or fallback."""
        user_key = f"user:{user_id}"
        user_data = self.redis_client.hgetall(user_key)
        
        if not user_data:
            user_data = {
                'rating_count': '10',
                'rating_mean': '3.5',
                'rating_std': '1.0',
                'days_active': '30',
            }
        
        return {k: float(v) for k, v in user_data.items()}

    @log_method_call(logger=lambda self: self.logger)
    def _get_content_candidates(self, user_id: int, k: int = 50) -> List[Dict]:
        """Get content-based candidates using FAISS."""
        if not self.content_index_data or not self.content_data:
            return []
        
        user_profile_vector = np.mean(self.content_data['content_features'], axis=0)
        user_profile_vector = user_profile_vector.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(user_profile_vector)
        
        index = self.content_index_data['index']
        scores, indices = index.search(user_profile_vector, k)
        
        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            movie_id = self.content_index_data['movie_ids'][idx]
            candidates.append({
                'movie_id': int(movie_id),
                'score': float(score),
                'method': 'content'
            })
        
        return candidates

    @log_method_call(logger=lambda self: self.logger)
    def _get_collaborative_candidates(self, user_id: int, k: int = 50) -> List[Dict]:
        """Get collaborative filtering candidates."""
        if not self.cf_data:
            return []
        
        cf_model = self.cf_data['cf_model']
        trainset = self.cf_data['trainset']
        
        candidates = []
        all_movie_ids = list(trainset.all_items())[:k]
        
        for inner_movie_id in all_movie_ids:
            try:
                raw_movie_id = trainset.to_raw_iid(inner_movie_id)
                prediction = cf_model.predict(user_id, raw_movie_id)
                candidates.append({
                    'movie_id': int(raw_movie_id),
                    'score': float(prediction.est),
                    'method': 'collaborative'
                })
            except Exception:
                continue
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]

    @log_method_call(logger=lambda self: self.logger)
    def _rank_candidates(self, candidates: List[Dict], user_id: int) -> List[Dict]:
        """Rank candidates using trained ranker."""
        if not self.ranker_data or not candidates:
            return candidates
        
        user_features = self._get_user_features(user_id)
        
        best_model_name = self.ranker_data['best_model']
        ranker_model = self.ranker_data['models'][best_model_name]['model']
        feature_columns = self.ranker_data['feature_columns']
        
        ranking_features = []
        for candidate in candidates:
            movie_id = candidate['movie_id']
            
            # Get item features
            if self.item_features is not None:
                item_row = self.item_features[self.item_features['movieId'] == movie_id]
                if len(item_row) > 0:
                    item_feats = {
                        'rating_mean_y': item_row['rating_mean'].iloc[0],
                        'rating_std_y': item_row['rating_std'].iloc[0],
                        'rating_count_y': item_row['rating_count'].iloc[0],
                        'user_count': item_row['user_count'].iloc[0]
                    }
                else:
                    item_feats = {'rating_mean_y': 3.5, 'rating_std_y': 1.0, 'rating_count_y': 10, 'user_count': 5}
            else:
                item_feats = {'rating_mean_y': 3.5, 'rating_std_y': 1.0, 'rating_count_y': 10, 'user_count': 5}
            
            features = {
                'rating_mean_x': user_features.get('rating_mean', 3.5),
                'rating_std_x': user_features.get('rating_std', 1.0),
                'rating_count_x': user_features.get('rating_count', 10),
                'days_active': user_features.get('days_active', 30),
                'cf_prediction': candidate['score'],
                **item_feats,
                'user_item_rating_diff': user_features.get('rating_mean', 3.5) - item_feats['rating_mean_y'],
                'user_popularity_ratio': user_features.get('rating_count', 10) / (item_feats['rating_count_y'] + 1),
                'recency_days': 0.0
            }
            
            feature_vector = [features.get(col, 0.0) for col in feature_columns]
            ranking_features.append(feature_vector)
        
        if ranking_features:
            X = np.array(ranking_features)
            predicted_scores = ranker_model.predict(X)
            
            for i, candidate in enumerate(candidates):
                candidate['ranking_score'] = float(predicted_scores[i])
            
            candidates.sort(key=lambda x: x['ranking_score'], reverse=True)
        
        return candidates

    @log_method_call(logger=lambda self: self.logger)
    @log_execution_time(logger=lambda self: self.logger)
    def get_recommendations(self, user_id: int, num_recommendations: int = 10,
                            include_content: bool = True, include_collaborative: bool = True) -> Dict:
        """Generate hybrid recommendations."""
        candidates = []
        methods_used = []
        
        if include_content:
            content_candidates = self._get_content_candidates(user_id, k=50)
            candidates.extend(content_candidates)
            if content_candidates:
                methods_used.append('content')
        
        if include_collaborative:
            cf_candidates = self._get_collaborative_candidates(user_id, k=50)
            candidates.extend(cf_candidates)
            if cf_candidates:
                methods_used.append('collaborative')
        
        # Remove duplicates
        seen_movies = set()
        unique_candidates = []
        for candidate in candidates:
            movie_id = candidate['movie_id']
            if movie_id not in seen_movies:
                seen_movies.add(movie_id)
                unique_candidates.append(candidate)
        
        # Rank candidates
        ranked_candidates = self._rank_candidates(unique_candidates, user_id)
        
        # Format response
        recommendations = []
        for candidate in ranked_candidates[:num_recommendations]:
            movie_id = candidate['movie_id']
            movie_title = self.movie_lookup.get(movie_id, f"Movie {movie_id}")
            
            recommendations.append({
                'movie_id': movie_id,
                'title': movie_title,
                'predicted_rating': candidate.get('ranking_score', candidate['score']),
                'method': candidate['method'],
                'original_score': candidate['score']
            })
        
        return {
            'user_id': user_id,
            'recommendations': recommendations,
            'methods_used': methods_used,
            'total_candidates': len(unique_candidates)
        }


# Initialize service
rec_service = RecommendationService()


# Endpoints
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/recommend/{user_id}")
async def recommend(user_id: int, num_recommendations: int = 10,
                    include_content: bool = True, include_collaborative: bool = True):
    try:
        return rec_service.get_recommendations(
            user_id=user_id,
            num_recommendations=num_recommendations,
            include_content=include_content,
            include_collaborative=include_collaborative
        )
    except Exception as e:
        logger.error(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/user/{user_id}/features")
async def get_user_features(user_id: int):
    try:
        return {"user_id": user_id, "features": rec_service._get_user_features(user_id)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "service": "recommendation-api"}


@app.get("/api/stats")
async def get_stats():
    try:
        stats = {
            "total_movies": len(rec_service.movies) if rec_service.movies is not None else 0,
            "models_loaded": {
                "content": rec_service.content_data is not None,
                "collaborative": rec_service.cf_data is not None,
                "ranker": rec_service.ranker_data is not None
            }
        }
        
        try:
            rec_service.redis_client.ping()
            stats["redis_connected"] = True
        except:
            stats["redis_connected"] = False
        
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)