"""
Logging utilities for the generative AI project.
"""
import logging
import logging.config
import logging.handlers
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import sys


def setup_logger(config_file: Optional[str] = None, 
                log_level: str = "INFO",
                log_file: Optional[str] = None,
                console_output: bool = True) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        config_file: Path to YAML logging configuration file
        log_level: Default log level if no config file
        log_file: Log file path if no config file
        console_output: Whether to output to console
        
    Returns:
        Configured logger
    """
    if config_file and Path(config_file).exists():
        # Load from YAML config file
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
        
        # Ensure log directory exists
        for handler_name, handler_config in config.get('handlers', {}).items():
            if 'filename' in handler_config:
                log_path = Path(handler_config['filename'])
                log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logging.config.dictConfig(config)
        logger = logging.getLogger('genai')
    else:
        # Setup basic configuration
        logger = logging.getLogger('genai')
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        if console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)
        
        # File handler
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=10*1024*1024,  # 10MB
                backupCount=5
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        
        # Prevent propagation to root logger
        logger.propagate = False
    
    return logger


def get_logger(name: str = 'genai') -> logging.Logger:
    """
    Get a logger instance.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


def configure_third_party_logging():
    """Configure logging for third-party libraries."""
    # Reduce noise from HTTP libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('httpx').setLevel(logging.WARNING)
    
    # OpenAI library
    logging.getLogger('openai').setLevel(logging.WARNING)
    
    # Anthropic library
    logging.getLogger('anthropic').setLevel(logging.WARNING)


class LoggerMixin:
    """Mixin class to add logging capabilities to any class."""
    
    @property
    def logger(self) -> logging.Logger:
        """Get logger for this class."""
        return logging.getLogger(f"genai.{self.__class__.__module__}.{self.__class__.__name__}")


class ContextFilter(logging.Filter):
    """Filter to add context information to log records."""
    
    def __init__(self, context: Dict[str, Any]):
        """
        Initialize with context data.
        
        Args:
            context: Dictionary of context data to add to records
        """
        super().__init__()
        self.context = context
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add context to log record."""
        for key, value in self.context.items():
            setattr(record, key, value)
        return True


class RequestLogger:
    """Logger for API requests with structured logging."""
    
    def __init__(self, logger_name: str = 'genai.requests'):
        """
        Initialize request logger.
        
        Args:
            logger_name: Name of the logger
        """
        self.logger = logging.getLogger(logger_name)
    
    def log_request(self, 
                   provider: str,
                   model: str,
                   prompt_tokens: int,
                   completion_tokens: int = 0,
                   cost: float = 0.0,
                   duration: float = 0.0,
                   status: str = "success",
                   error: Optional[str] = None):
        """
        Log an API request.
        
        Args:
            provider: API provider (e.g., 'openai', 'anthropic')
            model: Model name
            prompt_tokens: Number of prompt tokens
            completion_tokens: Number of completion tokens
            cost: Estimated cost
            duration: Request duration in seconds
            status: Request status ('success', 'error', 'timeout')
            error: Error message if any
        """
        log_data = {
            'provider': provider,
            'model': model,
            'prompt_tokens': prompt_tokens,
            'completion_tokens': completion_tokens,
            'total_tokens': prompt_tokens + completion_tokens,
            'cost': cost,
            'duration': duration,
            'status': status
        }
        
        if error:
            log_data['error'] = error
        
        if status == "success":
            self.logger.info("API request completed", extra=log_data)
        else:
            self.logger.error(f"API request failed: {error}", extra=log_data)
    
    def log_cache_hit(self, cache_key: str, provider: str, model: str):
        """Log a cache hit."""
        self.logger.info("Cache hit", extra={
            'cache_key': cache_key,
            'provider': provider,
            'model': model,
            'status': 'cache_hit'
        })
    
    def log_rate_limit(self, provider: str, retry_after: float):
        """Log rate limiting."""
        self.logger.warning("Rate limited", extra={
            'provider': provider,
            'retry_after': retry_after,
            'status': 'rate_limited'
        })


class PerformanceLogger:
    """Logger for performance metrics."""
    
    def __init__(self, logger_name: str = 'genai.performance'):
        """
        Initialize performance logger.
        
        Args:
            logger_name: Name of the logger
        """
        self.logger = logging.getLogger(logger_name)
    
    def log_timing(self, 
                  operation: str,
                  duration: float,
                  details: Optional[Dict[str, Any]] = None):
        """
        Log timing information.
        
        Args:
            operation: Name of the operation
            duration: Duration in seconds
            details: Additional details
        """
        log_data = {
            'operation': operation,
            'duration': duration,
            'duration_ms': duration * 1000
        }
        
        if details:
            log_data.update(details)
        
        self.logger.info(f"Operation '{operation}' completed in {duration:.3f}s", extra=log_data)
    
    def log_memory_usage(self, operation: str, memory_mb: float):
        """Log memory usage."""
        self.logger.info(f"Memory usage for '{operation}': {memory_mb:.2f}MB", extra={
            'operation': operation,
            'memory_mb': memory_mb
        })


class SecurityLogger:
    """Logger for security-related events."""
    
    def __init__(self, logger_name: str = 'genai.security'):
        """
        Initialize security logger.
        
        Args:
            logger_name: Name of the logger
        """
        self.logger = logging.getLogger(logger_name)
    
    def log_api_key_validation(self, provider: str, valid: bool):
        """Log API key validation."""
        status = "valid" if valid else "invalid"
        self.logger.info(f"API key validation for {provider}: {status}", extra={
            'provider': provider,
            'api_key_valid': valid,
            'event_type': 'api_key_validation'
        })
    
    def log_input_sanitization(self, input_length: int, sanitized: bool):
        """Log input sanitization."""
        self.logger.info(f"Input sanitization: {input_length} chars, sanitized: {sanitized}", extra={
            'input_length': input_length,
            'sanitized': sanitized,
            'event_type': 'input_sanitization'
        })
    
    def log_suspicious_activity(self, activity: str, details: Dict[str, Any]):
        """Log suspicious activity."""
        self.logger.warning(f"Suspicious activity detected: {activity}", extra={
            'activity': activity,
            'details': details,
            'event_type': 'suspicious_activity'
        })


# Initialize logging on import
configure_third_party_logging()
