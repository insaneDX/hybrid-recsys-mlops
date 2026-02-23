# utils/decorators.py
import os
import json
import time
import logging
import functools

# Lazy Redis client - only created when needed
_redis_client = None


def get_redis_client():
    """Get or create Redis client lazily."""
    global _redis_client
    if _redis_client is None:
        import redis
        _redis_client = redis.Redis(
            host=os.getenv('REDIS_HOST', 'redis'),
            port=int(os.getenv('REDIS_PORT', '6379')),
            decode_responses=True
        )
    return _redis_client


def log_method_call(_func=None, *, logger=None):
    """
    Can be used as:
      @log_method_call
      @log_method_call()
      @log_method_call(logger=...)
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            _logger = (
                logger(self)
                if callable(logger)
                else logger
                or logging.getLogger(func.__module__)
            )
            _logger.info(f"Starting method '{func.__name__}'...")
            result = func(self, *args, **kwargs)
            _logger.info(f"Method '{func.__name__}' completed.")
            return result
        return wrapper

    if _func is None:
        return decorator
    return decorator(_func)


def log_execution_time(logger=None):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs):
            _logger = logger(self) if callable(logger) else logger or logging.getLogger(func.__module__)
            start_time = time.time()
            result = func(self, *args, **kwargs)
            duration = time.time() - start_time
            _logger.info(f"Method '{func.__name__}' took {duration:.2f} seconds to execute.")
            return result
        return wrapper
    return decorator

def retry_on_exception(retries=3, delay=5, exceptions=(Exception,), logger=None):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _logger = logger(args[0]) if callable(logger) else logger or logging.getLogger(func.__module__)
            for i in range(retries):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    _logger.warning(f"Attempt {i+1}/{retries} failed for '{func.__name__}'. Exception: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
            _logger.error(f"Method '{func.__name__}' failed after {retries} retries. Giving up.")
            return None
        return wrapper
    return decorator

def cache_with_redis(func=None, ttl=3600, key_prefix="cache"):
    """Cache function result in Redis."""
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            # Get redis client from self or create new
            if args and hasattr(args[0], 'redis_client'):
                redis_conn = args[0].redis_client
            else:
                try:
                    redis_conn = get_redis_client()
                except Exception:
                    # If Redis is not available, just execute the function
                    return fn(*args, **kwargs)
            
            # Build cache key
            cache_key = f"{key_prefix}:{fn.__name__}:{args[1:]}:{kwargs}"
            
            # Try cache
            try:
                cached = redis_conn.get(cache_key)
                if cached:
                    return json.loads(cached)
            except Exception:
                pass
            
            # Execute and cache
            result = fn(*args, **kwargs)
            
            try:
                redis_conn.setex(cache_key, ttl, json.dumps(result))
            except Exception:
                pass
            
            return result
        return wrapper
    
    if func is not None:
        return decorator(func)
    return decorator
