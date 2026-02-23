# event_producer.py
import os
import json
import time
import random
import logging

import numpy as np
import pandas as pd
from datetime import datetime
from faker import Faker
from kafka import KafkaProducer

from utils.decorators import log_method_call, log_execution_time, retry_on_exception

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("event_producer")


class UserEventSimulator:
    def __init__(self, kafka_bootstrap="redpanda:9092"):
        self.logger = logger
        self.producer = self._get_kafka_producer(kafka_bootstrap)
        self.fake = Faker()
        self.movies = self._load_movies()
        self.users = self._generate_user_profiles()

    @retry_on_exception(retries=10, delay=5, exceptions=(Exception,), logger=lambda self: self.logger)
    def _get_kafka_producer(self, kafka_bootstrap):
        """Initialize Kafka producer with retry."""
        self.logger.info("Connecting to Kafka broker...")
        producer = KafkaProducer(
            bootstrap_servers=[kafka_bootstrap],
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: str(k).encode('utf-8')
        )
        producer.bootstrap_connected()
        self.logger.info("Kafka broker connected!")
        return producer

    @log_method_call(logger=lambda self: self.logger)
    def _load_movies(self):
        """Load movies data."""
        data_path = os.getenv('DATA_PATH', '/app/data/ml-1m')
        
        try:
            movies = pd.read_csv(
                f'{data_path}/movies.dat',
                sep='::', engine='python', encoding='latin-1',
                names=['movieId', 'title', 'genres']
            )
            return movies.head(10000)
        except Exception as e:
            self.logger.warning(f"MovieLens data not found: {e}. Using dummy data...")
            return pd.DataFrame({
                'movieId': range(1, 1001),
                'title': [f'Movie {i}' for i in range(1, 1001)],
                'genres': ['Action|Adventure'] * 1000
            })

    @log_method_call(logger=lambda self: self.logger)
    def _generate_user_profiles(self, num_users=100000):
        """Generate synthetic user profiles."""
        genres = ['Action', 'Adventure', 'Animation', 'Comedy', 'Crime',
                  'Drama', 'Fantasy', 'Horror', 'Romance', 'Sci-Fi', 'Thriller']
        
        users = []
        for user_id in range(1, num_users + 1):
            users.append({
                'user_id': user_id,
                'preferred_genres': random.sample(genres, random.randint(2, 5)),
                'activity_level': random.choice(['low', 'medium', 'high']),
                'avg_rating': random.uniform(2.5, 4.5),
            })
        
        return users

    def _get_user_movie_affinity(self, user, movie):
        """Calculate user-movie affinity score."""
        movie_genres = set(movie['genres'].split('|'))
        user_genres = set(user['preferred_genres'])
        
        genre_overlap = len(movie_genres.intersection(user_genres))
        max_overlap = len(user_genres)
        
        if max_overlap == 0:
            return 0.3
        
        return min((genre_overlap / max_overlap) * 0.7 + 0.3, 1.0)

    def generate_event(self):
        """Generate a single user event."""
        user = random.choice(self.users)
        movie = self.movies.sample(1).iloc[0]
        
        affinity = self._get_user_movie_affinity(user, movie)
        
        if random.random() < affinity:
            event_type = random.choices(
                ['view', 'like', 'rate', 'add_to_watchlist'],
                weights=[0.4, 0.3, 0.2, 0.1]
            )[0]
        else:
            event_type = random.choices(['view', 'skip'], weights=[0.3, 0.7])[0]
        
        rating = None
        if event_type == 'rate':
            base_rating = user['avg_rating']
            affinity_influence = (affinity - 0.5) * 2
            rating = max(1.0, min(5.0, base_rating + affinity_influence + random.gauss(0, 0.5)))
        
        return {
            'user_id': user['user_id'],
            'movie_id': int(movie['movieId']),
            'event_type': event_type,
            'rating': rating,
            'timestamp': datetime.now().isoformat(),
            'movie_title': movie['title'],
            'genres': movie['genres'],
            'session_id': self.fake.uuid4()[:8]
        }

    @log_method_call(logger=lambda self: self.logger)
    def run_simulation(self, events_per_second=10, duration_hours=24):
        """Run the event simulation."""
        self.logger.info(f"Starting simulation: {events_per_second} events/sec for {duration_hours} hours")
        
        total_events = 0
        end_time = time.time() + (duration_hours * 3600)
        
        try:
            while time.time() < end_time:
                for _ in range(events_per_second):
                    event = self.generate_event()
                    self.producer.send(topic='user-events', key=event['user_id'], value=event)
                    total_events += 1
                    
                    if total_events % 1000 == 0:
                        self.logger.info(f"Generated {total_events} events")
                
                time.sleep(1.0)
                
        except KeyboardInterrupt:
            self.logger.info("Simulation stopped by user")
        finally:
            self.producer.flush()
            self.producer.close()
            self.logger.info(f"Simulation completed. Total events: {total_events}")


if __name__ == "__main__":
    kafka_bootstrap = os.getenv('KAFKA_BOOTSTRAP', 'redpanda:9092')
    
    os.makedirs('/app/data/ml-1m', exist_ok=True)
    
    simulator = UserEventSimulator(kafka_bootstrap=kafka_bootstrap)
    simulator.run_simulation(events_per_second=5, duration_hours=1)