"""
Rate limiting implementation for API calls.
"""
import time
import asyncio
from typing import Dict, Optional
from collections import defaultdict, deque
import threading
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """Thread-safe rate limiter for API requests."""
    
    def __init__(self, 
                 requests_per_minute: int = 60,
                 tokens_per_minute: int = 40000,
                 concurrent_requests: int = 5):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Maximum requests per minute
            tokens_per_minute: Maximum tokens per minute
            concurrent_requests: Maximum concurrent requests
        """
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.concurrent_requests = concurrent_requests
        
        # Request tracking
        self.request_times = deque()
        self.token_usage = deque()
        self.active_requests = 0
        
        # Thread synchronization
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        
        logger.info(f"Initialized rate limiter: {requests_per_minute} req/min, "
                   f"{tokens_per_minute} tokens/min, {concurrent_requests} concurrent")
    
    def _cleanup_old_entries(self, current_time: float):
        """Remove entries older than 1 minute."""
        cutoff = current_time - 60  # 60 seconds ago
        
        # Clean request times
        while self.request_times and self.request_times[0] < cutoff:
            self.request_times.popleft()
        
        # Clean token usage
        while self.token_usage and self.token_usage[0][0] < cutoff:
            self.token_usage.popleft()
    
    def can_make_request(self, estimated_tokens: int = 0) -> bool:
        """
        Check if a request can be made without violating rate limits.
        
        Args:
            estimated_tokens: Estimated tokens for the request
            
        Returns:
            True if request can be made, False otherwise
        """
        with self._lock:
            current_time = time.time()
            self._cleanup_old_entries(current_time)
            
            # Check concurrent requests
            if self.active_requests >= self.concurrent_requests:
                return False
            
            # Check requests per minute
            if len(self.request_times) >= self.requests_per_minute:
                return False
            
            # Check tokens per minute
            current_token_usage = sum(tokens for _, tokens in self.token_usage)
            if current_token_usage + estimated_tokens > self.tokens_per_minute:
                return False
            
            return True
    
    def acquire(self, estimated_tokens: int = 0, timeout: Optional[float] = None) -> bool:
        """
        Acquire permission to make a request.
        
        Args:
            estimated_tokens: Estimated tokens for the request
            timeout: Maximum time to wait (None for no timeout)
            
        Returns:
            True if acquired, False if timeout
        """
        start_time = time.time()
        
        with self._condition:
            while not self.can_make_request(estimated_tokens):
                if timeout is not None:
                    elapsed = time.time() - start_time
                    remaining = timeout - elapsed
                    if remaining <= 0:
                        logger.warning("Rate limiter timeout")
                        return False
                    if not self._condition.wait(remaining):
                        logger.warning("Rate limiter timeout during wait")
                        return False
                else:
                    self._condition.wait(1.0)  # Wait 1 second and retry
            
            # Record the request
            current_time = time.time()
            self.request_times.append(current_time)
            self.token_usage.append((current_time, estimated_tokens))
            self.active_requests += 1
            
            logger.debug(f"Acquired rate limit permission (tokens: {estimated_tokens})")
            return True
    
    def release(self, actual_tokens: int = 0):
        """
        Release a request slot and update token usage.
        
        Args:
            actual_tokens: Actual tokens used (if different from estimate)
        """
        with self._condition:
            self.active_requests -= 1
            
            # Update token usage if actual differs from estimate
            if actual_tokens > 0 and self.token_usage:
                # Update the most recent entry
                last_time, estimated = self.token_usage[-1]
                self.token_usage[-1] = (last_time, actual_tokens)
            
            logger.debug(f"Released rate limit permission (actual tokens: {actual_tokens})")
            self._condition.notify_all()
    
    def get_status(self) -> Dict[str, int]:
        """
        Get current rate limiter status.
        
        Returns:
            Dictionary with current usage statistics
        """
        with self._lock:
            current_time = time.time()
            self._cleanup_old_entries(current_time)
            
            current_tokens = sum(tokens for _, tokens in self.token_usage)
            
            return {
                'active_requests': self.active_requests,
                'requests_in_last_minute': len(self.request_times),
                'tokens_in_last_minute': current_tokens,
                'max_requests_per_minute': self.requests_per_minute,
                'max_tokens_per_minute': self.tokens_per_minute,
                'max_concurrent_requests': self.concurrent_requests,
                'available_request_slots': self.requests_per_minute - len(self.request_times),
                'available_token_capacity': self.tokens_per_minute - current_tokens,
                'available_concurrent_slots': self.concurrent_requests - self.active_requests
            }


class AsyncRateLimiter:
    """Async rate limiter for API requests."""
    
    def __init__(self, 
                 requests_per_minute: int = 60,
                 tokens_per_minute: int = 40000,
                 concurrent_requests: int = 5):
        """
        Initialize async rate limiter.
        
        Args:
            requests_per_minute: Maximum requests per minute
            tokens_per_minute: Maximum tokens per minute
            concurrent_requests: Maximum concurrent requests
        """
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.concurrent_requests = concurrent_requests
        
        # Request tracking
        self.request_times = deque()
        self.token_usage = deque()
        self.active_requests = 0
        
        # Async synchronization
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(concurrent_requests)
        
        logger.info(f"Initialized async rate limiter: {requests_per_minute} req/min, "
                   f"{tokens_per_minute} tokens/min, {concurrent_requests} concurrent")
    
    def _cleanup_old_entries(self, current_time: float):
        """Remove entries older than 1 minute."""
        cutoff = current_time - 60
        
        while self.request_times and self.request_times[0] < cutoff:
            self.request_times.popleft()
        
        while self.token_usage and self.token_usage[0][0] < cutoff:
            self.token_usage.popleft()
    
    async def can_make_request(self, estimated_tokens: int = 0) -> bool:
        """
        Check if a request can be made without violating rate limits.
        
        Args:
            estimated_tokens: Estimated tokens for the request
            
        Returns:
            True if request can be made, False otherwise
        """
        async with self._lock:
            current_time = time.time()
            self._cleanup_old_entries(current_time)
            
            # Check requests per minute
            if len(self.request_times) >= self.requests_per_minute:
                return False
            
            # Check tokens per minute
            current_token_usage = sum(tokens for _, tokens in self.token_usage)
            if current_token_usage + estimated_tokens > self.tokens_per_minute:
                return False
            
            return True
    
    async def acquire(self, estimated_tokens: int = 0) -> bool:
        """
        Acquire permission to make a request.
        
        Args:
            estimated_tokens: Estimated tokens for the request
            
        Returns:
            True when acquired
        """
        # First acquire semaphore for concurrent requests
        await self._semaphore.acquire()
        
        try:
            # Then check rate limits
            while True:
                if await self.can_make_request(estimated_tokens):
                    async with self._lock:
                        current_time = time.time()
                        self.request_times.append(current_time)
                        self.token_usage.append((current_time, estimated_tokens))
                        self.active_requests += 1
                        logger.debug(f"Acquired async rate limit permission (tokens: {estimated_tokens})")
                        return True
                
                # Wait a bit and try again
                await asyncio.sleep(1.0)
        
        except Exception:
            # Release semaphore if something goes wrong
            self._semaphore.release()
            raise
    
    async def release(self, actual_tokens: int = 0):
        """
        Release a request slot and update token usage.
        
        Args:
            actual_tokens: Actual tokens used
        """
        async with self._lock:
            self.active_requests -= 1
            
            # Update token usage if actual differs from estimate
            if actual_tokens > 0 and self.token_usage:
                last_time, estimated = self.token_usage[-1]
                self.token_usage[-1] = (last_time, actual_tokens)
            
            logger.debug(f"Released async rate limit permission (actual tokens: {actual_tokens})")
        
        # Release semaphore
        self._semaphore.release()
    
    async def get_status(self) -> Dict[str, int]:
        """
        Get current rate limiter status.
        
        Returns:
            Dictionary with current usage statistics
        """
        async with self._lock:
            current_time = time.time()
            self._cleanup_old_entries(current_time)
            
            current_tokens = sum(tokens for _, tokens in self.token_usage)
            
            return {
                'active_requests': self.active_requests,
                'requests_in_last_minute': len(self.request_times),
                'tokens_in_last_minute': current_tokens,
                'max_requests_per_minute': self.requests_per_minute,
                'max_tokens_per_minute': self.tokens_per_minute,
                'max_concurrent_requests': self.concurrent_requests,
                'available_request_slots': self.requests_per_minute - len(self.request_times),
                'available_token_capacity': self.tokens_per_minute - current_tokens,
                'available_concurrent_slots': self._semaphore._value
            }


class RateLimiterContext:
    """Context manager for rate limiting."""
    
    def __init__(self, rate_limiter: RateLimiter, estimated_tokens: int = 0):
        self.rate_limiter = rate_limiter
        self.estimated_tokens = estimated_tokens
        self.actual_tokens = 0
    
    def __enter__(self):
        if not self.rate_limiter.acquire(self.estimated_tokens):
            raise TimeoutError("Rate limiter timeout")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.rate_limiter.release(self.actual_tokens)
    
    def set_actual_tokens(self, tokens: int):
        """Set the actual number of tokens used."""
        self.actual_tokens = tokens


class AsyncRateLimiterContext:
    """Async context manager for rate limiting."""
    
    def __init__(self, rate_limiter: AsyncRateLimiter, estimated_tokens: int = 0):
        self.rate_limiter = rate_limiter
        self.estimated_tokens = estimated_tokens
        self.actual_tokens = 0
    
    async def __aenter__(self):
        await self.rate_limiter.acquire(self.estimated_tokens)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.rate_limiter.release(self.actual_tokens)
    
    def set_actual_tokens(self, tokens: int):
        """Set the actual number of tokens used."""
        self.actual_tokens = tokens
