"""
Error handling utilities and custom exceptions.
"""
import time
import logging
from typing import Optional, Callable, Any, Dict, Type
from functools import wraps
import traceback

logger = logging.getLogger(__name__)


class GenAIError(Exception):
    """Base exception for all GenAI errors."""
    
    def __init__(self, message: str, error_code: Optional[str] = None, details: Optional[Dict[str, Any]] = None):
        """
        Initialize GenAI error.
        
        Args:
            message: Error message
            error_code: Optional error code
            details: Optional additional details
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.timestamp = time.time()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error to dictionary."""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'error_code': self.error_code,
            'details': self.details,
            'timestamp': self.timestamp
        }


class APIError(GenAIError):
    """Error related to API calls."""
    
    def __init__(self, message: str, provider: str, status_code: Optional[int] = None, **kwargs):
        """
        Initialize API error.
        
        Args:
            message: Error message
            provider: API provider name
            status_code: HTTP status code
            **kwargs: Additional details
        """
        super().__init__(message, **kwargs)
        self.provider = provider
        self.status_code = status_code


class RateLimitError(APIError):
    """Error when rate limits are exceeded."""
    
    def __init__(self, message: str, provider: str, retry_after: Optional[float] = None, **kwargs):
        """
        Initialize rate limit error.
        
        Args:
            message: Error message
            provider: API provider name
            retry_after: Seconds to wait before retrying
            **kwargs: Additional details
        """
        super().__init__(message, provider, status_code=429, **kwargs)
        self.retry_after = retry_after


class TokenLimitError(GenAIError):
    """Error when token limits are exceeded."""
    
    def __init__(self, message: str, token_count: int, limit: int, **kwargs):
        """
        Initialize token limit error.
        
        Args:
            message: Error message
            token_count: Actual token count
            limit: Token limit
            **kwargs: Additional details
        """
        super().__init__(message, **kwargs)
        self.token_count = token_count
        self.limit = limit


class ConfigurationError(GenAIError):
    """Error in configuration."""
    
    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs):
        """
        Initialize configuration error.
        
        Args:
            message: Error message
            config_key: Configuration key that caused the error
            **kwargs: Additional details
        """
        super().__init__(message, **kwargs)
        self.config_key = config_key


class CacheError(GenAIError):
    """Error related to caching operations."""
    
    def __init__(self, message: str, cache_type: Optional[str] = None, **kwargs):
        """
        Initialize cache error.
        
        Args:
            message: Error message
            cache_type: Type of cache that caused the error
            **kwargs: Additional details
        """
        super().__init__(message, **kwargs)
        self.cache_type = cache_type


class ErrorHandler:
    """Centralized error handling."""
    
    def __init__(self, logger_name: str = 'genai.errors'):
        """
        Initialize error handler.
        
        Args:
            logger_name: Name of the logger for errors
        """
        self.logger = logging.getLogger(logger_name)
        self.error_counts: Dict[str, int] = {}
    
    def handle_error(self, error: Exception, context: Optional[Dict[str, Any]] = None) -> GenAIError:
        """
        Handle and log an error.
        
        Args:
            error: Original exception
            context: Additional context information
            
        Returns:
            GenAIError or subclass
        """
        context = context or {}
        
        # Convert to GenAI error if needed
        if isinstance(error, GenAIError):
            genai_error = error
        else:
            genai_error = GenAIError(
                message=str(error),
                error_code=type(error).__name__,
                details={'original_type': type(error).__name__, 'context': context}
            )
        
        # Log the error
        self.logger.error(
            f"{genai_error.__class__.__name__}: {genai_error.message}",
            extra={
                'error_type': genai_error.__class__.__name__,
                'error_code': genai_error.error_code,
                'details': genai_error.details,
                'context': context,
                'traceback': traceback.format_exc()
            }
        )
        
        # Track error counts
        error_type = genai_error.__class__.__name__
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1
        
        return genai_error
    
    def handle_api_error(self, error: Exception, provider: str, context: Optional[Dict[str, Any]] = None) -> APIError:
        """
        Handle API-specific errors.
        
        Args:
            error: Original exception
            provider: API provider name
            context: Additional context
            
        Returns:
            APIError or subclass
        """
        context = context or {}
        context['provider'] = provider
        
        # Check for rate limiting
        if hasattr(error, 'status_code') and error.status_code == 429:
            retry_after = getattr(error, 'retry_after', None)
            api_error = RateLimitError(
                message=f"Rate limit exceeded for {provider}",
                provider=provider,
                retry_after=retry_after,
                details=context
            )
        elif hasattr(error, 'status_code'):
            api_error = APIError(
                message=str(error),
                provider=provider,
                status_code=error.status_code,
                details=context
            )
        else:
            api_error = APIError(
                message=str(error),
                provider=provider,
                details=context
            )
        
        return self.handle_error(api_error, context)
    
    def get_error_stats(self) -> Dict[str, Any]:
        """Get error statistics."""
        total_errors = sum(self.error_counts.values())
        return {
            'total_errors': total_errors,
            'error_counts': self.error_counts.copy(),
            'error_types': list(self.error_counts.keys())
        }
    
    def reset_stats(self):
        """Reset error statistics."""
        self.error_counts.clear()


def retry_with_backoff(max_retries: int = 3,
                      backoff_factor: float = 2.0,
                      initial_delay: float = 1.0,
                      max_delay: float = 60.0,
                      exceptions: tuple = (Exception,)):
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retries
        backoff_factor: Factor for exponential backoff
        initial_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exceptions: Tuple of exceptions to retry on
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            delay = initial_delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(f"Function {func.__name__} failed after {max_retries} retries")
                        raise e
                    
                    logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}, retrying in {delay}s: {str(e)}")
                    time.sleep(delay)
                    delay = min(delay * backoff_factor, max_delay)
            
            # This shouldn't be reached, but just in case
            raise last_exception
        
        return wrapper
    return decorator


def handle_api_errors(provider: str, error_handler: Optional[ErrorHandler] = None):
    """
    Decorator for handling API errors.
    
    Args:
        provider: API provider name
        error_handler: Optional error handler instance
        
    Returns:
        Decorator function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if error_handler:
                    raise error_handler.handle_api_error(e, provider)
                else:
                    # Create a simple API error
                    raise APIError(
                        message=str(e),
                        provider=provider,
                        details={'function': func.__name__}
                    )
        
        return wrapper
    return decorator


class CircuitBreaker:
    """Circuit breaker pattern for API calls."""
    
    def __init__(self, 
                 failure_threshold: int = 5,
                 timeout: float = 60.0,
                 expected_exception: Type[Exception] = Exception):
        """
        Initialize circuit breaker.
        
        Args:
            failure_threshold: Number of failures before opening circuit
            timeout: Timeout before trying to close circuit
            expected_exception: Exception type to count as failure
        """
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'closed'  # closed, open, half_open
    
    def call(self, func: Callable, *args, **kwargs):
        """
        Call function with circuit breaker protection.
        
        Args:
            func: Function to call
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Function result
            
        Raises:
            CircuitBreakerError: When circuit is open
        """
        if self.state == 'open':
            if time.time() - self.last_failure_time < self.timeout:
                raise GenAIError("Circuit breaker is open", error_code="CIRCUIT_OPEN")
            else:
                self.state = 'half_open'
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except self.expected_exception as e:
            self._on_failure()
            raise e
    
    def _on_success(self):
        """Handle successful call."""
        self.failure_count = 0
        self.state = 'closed'
    
    def _on_failure(self):
        """Handle failed call."""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = 'open'
            logger.warning(f"Circuit breaker opened after {self.failure_count} failures")


# Global error handler instance
default_error_handler = ErrorHandler()
