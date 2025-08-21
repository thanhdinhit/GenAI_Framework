"""
Caching utilities for LLM responses.
"""
import json
import time
import hashlib
import threading
from typing import Any, Dict, Optional, Union, Callable
from abc import ABC, abstractmethod
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import diskcache
    DISKCACHE_AVAILABLE = True
except ImportError:
    DISKCACHE_AVAILABLE = False
    logger.warning("diskcache not available, using memory cache only")

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logger.warning("redis not available")


class BaseCache(ABC):
    """Abstract base class for caches."""
    
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        pass
    
    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL."""
        pass
    
    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete key."""
        pass
    
    @abstractmethod
    def clear(self) -> bool:
        """Clear all cached items."""
        pass
    
    @abstractmethod
    def size(self) -> int:
        """Get number of cached items."""
        pass
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        return self.get(key) is not None


class MemoryCache(BaseCache):
    """In-memory cache implementation."""
    
    def __init__(self, max_size: int = 1000, default_ttl: Optional[int] = 3600):
        """
        Initialize memory cache.
        
        Args:
            max_size: Maximum number of items to cache
            default_ttl: Default time-to-live in seconds
        """
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
    
    def _is_expired(self, item: Dict[str, Any]) -> bool:
        """Check if cache item is expired."""
        if item.get('expires_at') is None:
            return False
        return time.time() > item['expires_at']
    
    def _cleanup_expired(self):
        """Remove expired items."""
        current_time = time.time()
        expired_keys = [
            key for key, item in self._cache.items()
            if item.get('expires_at') and current_time > item['expires_at']
        ]
        for key in expired_keys:
            del self._cache[key]
    
    def _evict_if_needed(self):
        """Evict items if cache is full."""
        if len(self._cache) >= self.max_size:
            # Remove oldest item (simple FIFO)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
            logger.debug(f"Evicted cache item: {oldest_key}")
    
    def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        with self._lock:
            item = self._cache.get(key)
            if item is None:
                return None
            
            if self._is_expired(item):
                del self._cache[key]
                return None
            
            # Update access time for LRU (move to end)
            item['accessed_at'] = time.time()
            self._cache[key] = self._cache.pop(key)  # Move to end
            
            return item['value']
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL."""
        with self._lock:
            self._cleanup_expired()
            self._evict_if_needed()
            
            expires_at = None
            if ttl is not None:
                expires_at = time.time() + ttl
            elif self.default_ttl is not None:
                expires_at = time.time() + self.default_ttl
            
            self._cache[key] = {
                'value': value,
                'created_at': time.time(),
                'accessed_at': time.time(),
                'expires_at': expires_at
            }
            
            return True
    
    def delete(self, key: str) -> bool:
        """Delete key."""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def clear(self) -> bool:
        """Clear all cached items."""
        with self._lock:
            self._cache.clear()
            return True
    
    def size(self) -> int:
        """Get number of cached items."""
        with self._lock:
            self._cleanup_expired()
            return len(self._cache)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            self._cleanup_expired()
            return {
                'size': len(self._cache),
                'max_size': self.max_size,
                'utilization': len(self._cache) / self.max_size,
                'default_ttl': self.default_ttl
            }


class DiskCache(BaseCache):
    """Disk-based cache using diskcache."""
    
    def __init__(self, 
                 cache_dir: str = "./cache", 
                 max_size_gb: float = 1.0,
                 default_ttl: Optional[int] = 3600):
        """
        Initialize disk cache.
        
        Args:
            cache_dir: Directory to store cache files
            max_size_gb: Maximum cache size in GB
            default_ttl: Default time-to-live in seconds
        """
        if not DISKCACHE_AVAILABLE:
            raise ImportError("diskcache package required for DiskCache")
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl
        
        # Initialize diskcache
        self._cache = diskcache.Cache(
            str(self.cache_dir),
            size_limit=int(max_size_gb * 1024**3)  # Convert GB to bytes
        )
    
    def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        try:
            return self._cache.get(key)
        except Exception as e:
            logger.error(f"Error getting from disk cache: {e}")
            return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL."""
        try:
            expire_time = ttl or self.default_ttl
            return self._cache.set(key, value, expire=expire_time)
        except Exception as e:
            logger.error(f"Error setting to disk cache: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """Delete key."""
        try:
            return self._cache.delete(key)
        except Exception as e:
            logger.error(f"Error deleting from disk cache: {e}")
            return False
    
    def clear(self) -> bool:
        """Clear all cached items."""
        try:
            self._cache.clear()
            return True
        except Exception as e:
            logger.error(f"Error clearing disk cache: {e}")
            return False
    
    def size(self) -> int:
        """Get number of cached items."""
        try:
            return len(self._cache)
        except Exception as e:
            logger.error(f"Error getting disk cache size: {e}")
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        try:
            return {
                'size': len(self._cache),
                'volume': self._cache.volume(),
                'size_limit': self._cache.size_limit,
                'cache_dir': str(self.cache_dir),
                'default_ttl': self.default_ttl
            }
        except Exception as e:
            logger.error(f"Error getting disk cache stats: {e}")
            return {}


class RedisCache(BaseCache):
    """Redis-based cache."""
    
    def __init__(self, 
                 redis_url: str = "redis://localhost:6379/0",
                 default_ttl: Optional[int] = 3600,
                 key_prefix: str = "genai:"):
        """
        Initialize Redis cache.
        
        Args:
            redis_url: Redis connection URL
            default_ttl: Default time-to-live in seconds
            key_prefix: Prefix for all cache keys
        """
        if not REDIS_AVAILABLE:
            raise ImportError("redis package required for RedisCache")
        
        self.default_ttl = default_ttl
        self.key_prefix = key_prefix
        
        try:
            self._redis = redis.from_url(redis_url)
            # Test connection
            self._redis.ping()
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
    
    def _make_key(self, key: str) -> str:
        """Add prefix to key."""
        return f"{self.key_prefix}{key}"
    
    def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        try:
            data = self._redis.get(self._make_key(key))
            if data is None:
                return None
            return json.loads(data.decode('utf-8'))
        except Exception as e:
            logger.error(f"Error getting from Redis cache: {e}")
            return None
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL."""
        try:
            data = json.dumps(value, default=str)
            expire_time = ttl or self.default_ttl
            if expire_time:
                return self._redis.setex(self._make_key(key), expire_time, data)
            else:
                return self._redis.set(self._make_key(key), data)
        except Exception as e:
            logger.error(f"Error setting to Redis cache: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """Delete key."""
        try:
            return bool(self._redis.delete(self._make_key(key)))
        except Exception as e:
            logger.error(f"Error deleting from Redis cache: {e}")
            return False
    
    def clear(self) -> bool:
        """Clear all cached items with prefix."""
        try:
            keys = self._redis.keys(f"{self.key_prefix}*")
            if keys:
                self._redis.delete(*keys)
            return True
        except Exception as e:
            logger.error(f"Error clearing Redis cache: {e}")
            return False
    
    def size(self) -> int:
        """Get number of cached items."""
        try:
            return len(self._redis.keys(f"{self.key_prefix}*"))
        except Exception as e:
            logger.error(f"Error getting Redis cache size: {e}")
            return 0


class Cache:
    """Universal cache that can use different backends."""
    
    def __init__(self, 
                 cache_type: str = "memory",
                 **kwargs):
        """
        Initialize cache with specified backend.
        
        Args:
            cache_type: Type of cache ('memory', 'disk', 'redis')
            **kwargs: Arguments for specific cache implementation
        """
        self.cache_type = cache_type
        
        if cache_type == "memory":
            self._cache = MemoryCache(**kwargs)
        elif cache_type == "disk":
            self._cache = DiskCache(**kwargs)
        elif cache_type == "redis":
            self._cache = RedisCache(**kwargs)
        else:
            raise ValueError(f"Unknown cache type: {cache_type}")
        
        logger.info(f"Initialized {cache_type} cache")
    
    def create_key(self, *args, **kwargs) -> str:
        """
        Create a cache key from arguments.
        
        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            SHA256 hash as cache key
        """
        key_parts = []
        
        # Add positional arguments
        for arg in args:
            if isinstance(arg, (dict, list)):
                key_parts.append(json.dumps(arg, sort_keys=True, default=str))
            else:
                key_parts.append(str(arg))
        
        # Add keyword arguments (sorted for consistency)
        for key, value in sorted(kwargs.items()):
            if isinstance(value, (dict, list)):
                value_str = json.dumps(value, sort_keys=True, default=str)
            else:
                value_str = str(value)
            key_parts.append(f"{key}={value_str}")
        
        # Join and hash
        key_string = "|".join(key_parts)
        return hashlib.sha256(key_string.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        return self._cache.get(key)
    
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Set value with optional TTL."""
        return self._cache.set(key, value, ttl)
    
    def delete(self, key: str) -> bool:
        """Delete key."""
        return self._cache.delete(key)
    
    def clear(self) -> bool:
        """Clear all cached items."""
        return self._cache.clear()
    
    def size(self) -> int:
        """Get number of cached items."""
        return self._cache.size()
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        return self._cache.exists(key)
    
    def get_or_set(self, 
                   key: str, 
                   factory: Callable[[], Any], 
                   ttl: Optional[int] = None) -> Any:
        """
        Get value from cache or set it using factory function.
        
        Args:
            key: Cache key
            factory: Function to generate value if not in cache
            ttl: Time-to-live for new value
            
        Returns:
            Cached or newly generated value
        """
        value = self.get(key)
        if value is not None:
            return value
        
        # Generate new value
        value = factory()
        self.set(key, value, ttl)
        return value
    
    def cached(self, ttl: Optional[int] = None, key_func: Optional[Callable] = None):
        """
        Decorator to cache function results.
        
        Args:
            ttl: Time-to-live for cached values
            key_func: Function to generate cache key from arguments
            
        Returns:
            Decorator function
        """
        def decorator(func: Callable):
            def wrapper(*args, **kwargs):
                # Generate cache key
                if key_func:
                    cache_key = key_func(*args, **kwargs)
                else:
                    cache_key = self.create_key(func.__name__, *args, **kwargs)
                
                # Try to get from cache
                result = self.get(cache_key)
                if result is not None:
                    logger.debug(f"Cache hit for {func.__name__}")
                    return result
                
                # Execute function and cache result
                logger.debug(f"Cache miss for {func.__name__}")
                result = func(*args, **kwargs)
                self.set(cache_key, result, ttl)
                return result
            
            return wrapper
        return decorator
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        base_stats = {
            'cache_type': self.cache_type,
            'size': self.size()
        }
        
        if hasattr(self._cache, 'get_stats'):
            base_stats.update(self._cache.get_stats())
        
        return base_stats
