"""
Utilities for LLM clients.
"""
import time
import hashlib
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def calculate_cost(usage: Dict[str, int], model: str) -> float:
    """
    Calculate the estimated cost for API usage.
    
    Args:
        usage: Dictionary containing token usage information
        model: Model name
        
    Returns:
        Estimated cost in USD
    """
    # Pricing as of 2024 (prices may change)
    pricing = {
        'gpt-4': {
            'input': 0.03 / 1000,  # $0.03 per 1K input tokens
            'output': 0.06 / 1000  # $0.06 per 1K output tokens
        },
        'gpt-3.5-turbo': {
            'input': 0.0015 / 1000,  # $0.0015 per 1K input tokens
            'output': 0.002 / 1000   # $0.002 per 1K output tokens
        },
        'claude-3-sonnet-20240229': {
            'input': 0.003 / 1000,   # $0.003 per 1K input tokens
            'output': 0.015 / 1000   # $0.015 per 1K output tokens
        },
        'claude-3-haiku-20240307': {
            'input': 0.00025 / 1000, # $0.00025 per 1K input tokens
            'output': 0.00125 / 1000 # $0.00125 per 1K output tokens
        }
    }
    
    if model not in pricing:
        logger.warning(f"No pricing information available for model: {model}")
        return 0.0
    
    model_pricing = pricing[model]
    
    # Handle different usage key formats
    input_tokens = usage.get('prompt_tokens', usage.get('input_tokens', 0))
    output_tokens = usage.get('completion_tokens', usage.get('output_tokens', 0))
    
    input_cost = input_tokens * model_pricing['input']
    output_cost = output_tokens * model_pricing['output']
    
    return input_cost + output_cost


def create_cache_key(*args, **kwargs) -> str:
    """
    Create a cache key from arguments.
    
    Args:
        *args: Positional arguments
        **kwargs: Keyword arguments
        
    Returns:
        SHA256 hash as cache key
    """
    # Create a string representation of all arguments
    key_parts = []
    
    # Add positional arguments
    for arg in args:
        key_parts.append(str(arg))
    
    # Add keyword arguments (sorted for consistency)
    for key, value in sorted(kwargs.items()):
        key_parts.append(f"{key}={value}")
    
    # Join and hash
    key_string = "|".join(key_parts)
    return hashlib.sha256(key_string.encode()).hexdigest()


def format_messages(messages: list) -> str:
    """
    Format a list of messages for logging or display.
    
    Args:
        messages: List of message dictionaries
        
    Returns:
        Formatted string representation
    """
    formatted = []
    for msg in messages:
        role = msg.get('role', 'unknown')
        content = msg.get('content', '')
        # Truncate long content
        if len(content) > 100:
            content = content[:97] + "..."
        formatted.append(f"{role}: {content}")
    
    return "\n".join(formatted)


def validate_message_format(messages: list) -> bool:
    """
    Validate that messages follow the correct format.
    
    Args:
        messages: List of message dictionaries
        
    Returns:
        True if valid, False otherwise
    """
    required_keys = {'role', 'content'}
    valid_roles = {'system', 'user', 'assistant'}
    
    for msg in messages:
        # Check required keys
        if not isinstance(msg, dict) or not required_keys.issubset(msg.keys()):
            return False
        
        # Check role validity
        if msg['role'] not in valid_roles:
            return False
        
        # Check content is string
        if not isinstance(msg['content'], str):
            return False
    
    return True


class RequestTimer:
    """Context manager for timing requests."""
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        logger.info(f"{self.operation_name} completed in {duration:.2f} seconds")
    
    @property
    def duration(self) -> Optional[float]:
        """Get the duration of the timed operation."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None


def truncate_text(text: str, max_length: int = 1000) -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    
    return text[:max_length - 3] + "..."


def extract_model_name(full_model_name: str) -> str:
    """
    Extract base model name from full model identifier.
    
    Args:
        full_model_name: Full model name (e.g., "gpt-4-0613")
        
    Returns:
        Base model name (e.g., "gpt-4")
    """
    # Handle OpenAI models
    if full_model_name.startswith('gpt-4'):
        return 'gpt-4'
    elif full_model_name.startswith('gpt-3.5'):
        return 'gpt-3.5-turbo'
    
    # Handle Claude models
    elif 'claude-3-sonnet' in full_model_name:
        return 'claude-3-sonnet-20240229'
    elif 'claude-3-haiku' in full_model_name:
        return 'claude-3-haiku-20240307'
    
    # Return as-is for unknown models
    return full_model_name
