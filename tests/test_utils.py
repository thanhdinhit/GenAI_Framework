"""
Tests for utility modules.
"""
import pytest
import time
import asyncio
from unittest.mock import Mock, patch
from src.utils.rate_limiter import RateLimiter, AsyncRateLimiter
from src.utils.token_counter import TokenCounter
from src.utils.cache import MemoryCache, Cache
from src.utils.logger import setup_logger


class TestRateLimiter:
    """Test rate limiter functionality."""
    
    def test_rate_limiter_creation(self):
        """Test creating a rate limiter."""
        limiter = RateLimiter(
            requests_per_minute=60,
            tokens_per_minute=40000,
            concurrent_requests=5
        )
        
        assert limiter.requests_per_minute == 60
        assert limiter.tokens_per_minute == 40000
        assert limiter.concurrent_requests == 5
    
    def test_can_make_request_initially(self):
        """Test that requests can be made initially."""
        limiter = RateLimiter(requests_per_minute=10)
        
        assert limiter.can_make_request() is True
        assert limiter.can_make_request(1000) is True
    
    def test_acquire_and_release(self):
        """Test acquiring and releasing permissions."""
        limiter = RateLimiter(requests_per_minute=10, concurrent_requests=2)
        
        # Should be able to acquire
        assert limiter.acquire(timeout=1.0) is True
        assert limiter.active_requests == 1
        
        # Release
        limiter.release()
        assert limiter.active_requests == 0
    
    def test_concurrent_request_limit(self):
        """Test concurrent request limiting."""
        limiter = RateLimiter(concurrent_requests=1)
        
        # Acquire first request
        assert limiter.acquire(timeout=0.1) is True
        
        # Second request should timeout
        assert limiter.acquire(timeout=0.1) is False
        
        # Release and try again
        limiter.release()
        assert limiter.acquire(timeout=0.1) is True
    
    def test_token_limit(self):
        """Test token limiting."""
        limiter = RateLimiter(tokens_per_minute=1000)
        
        # Should allow request within limit
        assert limiter.can_make_request(500) is True
        
        # Should block request exceeding limit
        assert limiter.can_make_request(1500) is False
    
    def test_get_status(self):
        """Test getting rate limiter status."""
        limiter = RateLimiter(requests_per_minute=60, tokens_per_minute=40000)
        
        status = limiter.get_status()
        
        assert "active_requests" in status
        assert "requests_in_last_minute" in status
        assert "tokens_in_last_minute" in status
        assert status["max_requests_per_minute"] == 60
        assert status["max_tokens_per_minute"] == 40000


class TestAsyncRateLimiter:
    """Test async rate limiter functionality."""
    
    @pytest.mark.asyncio
    async def test_async_rate_limiter_creation(self):
        """Test creating an async rate limiter."""
        limiter = AsyncRateLimiter(
            requests_per_minute=60,
            tokens_per_minute=40000,
            concurrent_requests=5
        )
        
        assert limiter.requests_per_minute == 60
        assert limiter.tokens_per_minute == 40000
        assert limiter.concurrent_requests == 5
    
    @pytest.mark.asyncio
    async def test_async_acquire_and_release(self):
        """Test async acquire and release."""
        limiter = AsyncRateLimiter(requests_per_minute=10)
        
        # Should be able to acquire
        assert await limiter.acquire() is True
        assert limiter.active_requests == 1
        
        # Release
        await limiter.release()
        assert limiter.active_requests == 0
    
    @pytest.mark.asyncio
    async def test_async_get_status(self):
        """Test getting async rate limiter status."""
        limiter = AsyncRateLimiter(requests_per_minute=60)
        
        status = await limiter.get_status()
        
        assert "active_requests" in status
        assert "requests_in_last_minute" in status
        assert status["max_requests_per_minute"] == 60


class TestTokenCounter:
    """Test token counter functionality."""
    
    def test_gpt_token_counter(self):
        """Test GPT token counter."""
        with patch('src.utils.token_counter.tiktoken'):
            counter = TokenCounter("gpt-4")
            
            # Mock the encoding
            counter.counter.encoding = Mock()
            counter.counter.encoding.encode.return_value = [1, 2, 3, 4]
            
            count = counter.count_tokens("Hello world")
            assert count == 4
    
    def test_claude_token_counter(self):
        """Test Claude token counter."""
        counter = TokenCounter("claude-3-sonnet-20240229")
        
        count = counter.count_tokens("Hello world")
        # Should be approximately text length / 3.5
        expected = int(len("Hello world") / 3.5)
        assert count == expected
    
    def test_count_messages(self):
        """Test counting tokens from messages."""
        counter = TokenCounter("gpt-4")
        
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"}
        ]
        
        with patch.object(counter.counter, 'count_tokens_from_messages', return_value=20):
            count = counter.count_tokens_from_messages(messages)
            assert count == 20
    
    def test_estimate_cost(self):
        """Test cost estimation."""
        counter = TokenCounter("gpt-4")
        
        cost = counter.estimate_cost(input_tokens=1000, output_tokens=500)
        
        # Should calculate based on pricing
        assert cost > 0
        assert isinstance(cost, float)
    
    def test_count_and_estimate(self):
        """Test counting and estimating together."""
        counter = TokenCounter("gpt-4")
        
        with patch.object(counter, 'count_tokens', return_value=100):
            result = counter.count_and_estimate("Test text", estimated_output_tokens=50)
            
            assert result["input_tokens"] == 100
            assert result["estimated_output_tokens"] == 50
            assert result["total_tokens"] == 150
            assert "estimated_cost" in result
    
    def test_get_model_limits(self):
        """Test getting model limits."""
        counter = TokenCounter("gpt-4")
        limits = counter.get_model_limits()
        
        assert "context" in limits
        assert "max_output" in limits
        assert limits["context"] > 0
    
    def test_check_token_limit(self):
        """Test checking token limits."""
        counter = TokenCounter("gpt-4")
        
        with patch.object(counter, 'count_tokens', return_value=1000):
            result = counter.check_token_limit("Some text", include_output=500)
            
            assert "fits" in result
            assert "input_tokens" in result
            assert result["input_tokens"] == 1000


class TestMemoryCache:
    """Test memory cache functionality."""
    
    def test_cache_creation(self):
        """Test creating a memory cache."""
        cache = MemoryCache(max_size=100, default_ttl=3600)
        
        assert cache.max_size == 100
        assert cache.default_ttl == 3600
        assert cache.size() == 0
    
    def test_set_and_get(self):
        """Test setting and getting values."""
        cache = MemoryCache()
        
        assert cache.set("key1", "value1") is True
        assert cache.get("key1") == "value1"
        assert cache.get("nonexistent") is None
    
    def test_delete(self):
        """Test deleting values."""
        cache = MemoryCache()
        
        cache.set("key1", "value1")
        assert cache.delete("key1") is True
        assert cache.get("key1") is None
        assert cache.delete("nonexistent") is False
    
    def test_clear(self):
        """Test clearing cache."""
        cache = MemoryCache()
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        
        assert cache.size() == 2
        assert cache.clear() is True
        assert cache.size() == 0
    
    def test_ttl_expiration(self):
        """Test TTL expiration."""
        cache = MemoryCache()
        
        # Set with short TTL
        cache.set("key1", "value1", ttl=1)
        assert cache.get("key1") == "value1"
        
        # Wait for expiration
        time.sleep(1.1)
        assert cache.get("key1") is None
    
    def test_max_size_eviction(self):
        """Test eviction when max size is reached."""
        cache = MemoryCache(max_size=2)
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")  # Should evict key1
        
        assert cache.get("key1") is None
        assert cache.get("key2") == "value2"
        assert cache.get("key3") == "value3"
    
    def test_exists(self):
        """Test checking if key exists."""
        cache = MemoryCache()
        
        cache.set("key1", "value1")
        
        assert cache.exists("key1") is True
        assert cache.exists("nonexistent") is False
    
    def test_get_stats(self):
        """Test getting cache statistics."""
        cache = MemoryCache(max_size=100)
        
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        
        stats = cache.get_stats()
        
        assert stats["size"] == 2
        assert stats["max_size"] == 100
        assert stats["utilization"] == 0.02


class TestCache:
    """Test universal cache functionality."""
    
    def test_memory_cache_backend(self):
        """Test using memory cache backend."""
        cache = Cache(cache_type="memory", max_size=100)
        
        assert cache.cache_type == "memory"
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"
    
    def test_create_key(self):
        """Test creating cache keys."""
        cache = Cache(cache_type="memory")
        
        key1 = cache.create_key("arg1", "arg2", param1="value1")
        key2 = cache.create_key("arg1", "arg2", param1="value1")
        key3 = cache.create_key("arg1", "arg2", param1="value2")
        
        # Same arguments should produce same key
        assert key1 == key2
        # Different arguments should produce different key
        assert key1 != key3
    
    def test_get_or_set(self):
        """Test get_or_set functionality."""
        cache = Cache(cache_type="memory")
        
        def factory():
            return "generated_value"
        
        # Should call factory and cache result
        value1 = cache.get_or_set("key1", factory)
        assert value1 == "generated_value"
        
        # Should return cached value without calling factory
        value2 = cache.get_or_set("key1", lambda: "different_value")
        assert value2 == "generated_value"
    
    def test_cached_decorator(self):
        """Test cached decorator."""
        cache = Cache(cache_type="memory")
        
        call_count = 0
        
        @cache.cached()
        def expensive_function(x, y):
            nonlocal call_count
            call_count += 1
            return x + y
        
        # First call should execute function
        result1 = expensive_function(1, 2)
        assert result1 == 3
        assert call_count == 1
        
        # Second call with same args should use cache
        result2 = expensive_function(1, 2)
        assert result2 == 3
        assert call_count == 1  # No additional call
        
        # Different args should execute function
        result3 = expensive_function(2, 3)
        assert result3 == 5
        assert call_count == 2
    
    def test_invalid_cache_type(self):
        """Test invalid cache type raises error."""
        with pytest.raises(ValueError):
            Cache(cache_type="invalid")
    
    def test_get_stats(self):
        """Test getting cache statistics."""
        cache = Cache(cache_type="memory")
        
        cache.set("key1", "value1")
        stats = cache.get_stats()
        
        assert stats["cache_type"] == "memory"
        assert stats["size"] > 0


class TestLogger:
    """Test logging utilities."""
    
    def test_setup_logger_basic(self):
        """Test basic logger setup."""
        logger = setup_logger(log_level="DEBUG")
        
        assert logger.name == "genai"
        assert logger.level <= 10  # DEBUG level
    
    def test_setup_logger_with_file(self):
        """Test logger setup with file output."""
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            log_file = tmp.name
        
        try:
            logger = setup_logger(log_file=log_file, console_output=False)
            logger.info("Test message")
            
            # Check that file was created and contains log
            assert os.path.exists(log_file)
            with open(log_file, 'r') as f:
                content = f.read()
                assert "Test message" in content
        
        finally:
            if os.path.exists(log_file):
                os.unlink(log_file)


class TestUtilsIntegration:
    """Integration tests for utility modules."""
    
    def test_rate_limiter_with_cache(self):
        """Test rate limiter working with cache."""
        limiter = RateLimiter(requests_per_minute=10)
        cache = Cache(cache_type="memory")
        
        # Simulate rate-limited API call with caching
        def api_call(query):
            if cache.exists(query):
                return cache.get(query)
            
            if limiter.acquire(timeout=0.1):
                try:
                    result = f"Result for {query}"
                    cache.set(query, result)
                    return result
                finally:
                    limiter.release()
            else:
                raise Exception("Rate limited")
        
        # First call should work
        result1 = api_call("test query")
        assert result1 == "Result for test query"
        
        # Second call should use cache (no rate limiting)
        result2 = api_call("test query")
        assert result2 == "Result for test query"
    
    def test_token_counter_with_cache(self):
        """Test token counter with caching."""
        counter = TokenCounter("gpt-4")
        cache = Cache(cache_type="memory")
        
        @cache.cached()
        def count_tokens_cached(text):
            return counter.count_tokens(text)
        
        with patch.object(counter, 'count_tokens', return_value=100) as mock_count:
            # First call should execute function
            count1 = count_tokens_cached("test text")
            assert count1 == 100
            assert mock_count.call_count == 1
            
            # Second call should use cache
            count2 = count_tokens_cached("test text")
            assert count2 == 100
            assert mock_count.call_count == 1  # No additional call
