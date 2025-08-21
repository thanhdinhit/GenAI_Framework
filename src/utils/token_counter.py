"""
Token counting utilities for different LLM models.
"""
import logging
from typing import Dict, List, Optional, Union
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger.warning("tiktoken not available, using approximate token counting")


class BaseTokenCounter(ABC):
    """Base class for token counters."""
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        pass
    
    @abstractmethod
    def count_tokens_from_messages(self, messages: List[Dict[str, str]]) -> int:
        """Count tokens from a list of messages."""
        pass


class OpenAITokenCounter(BaseTokenCounter):
    """Token counter for OpenAI models using tiktoken."""
    
    def __init__(self, model: str = "gpt-4"):
        """
        Initialize with model name.
        
        Args:
            model: OpenAI model name
        """
        self.model = model
        
        if TIKTOKEN_AVAILABLE:
            try:
                self.encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                logger.warning(f"No encoding found for {model}, using cl100k_base")
                self.encoding = tiktoken.get_encoding("cl100k_base")
        else:
            self.encoding = None
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.encoding:
            return len(self.encoding.encode(text))
        else:
            # Fallback: approximate 1 token per 4 characters
            return len(text) // 4
    
    def count_tokens_from_messages(self, messages: List[Dict[str, str]]) -> int:
        """Count tokens from messages including chat formatting overhead."""
        if not self.encoding:
            # Fallback calculation
            total_chars = sum(len(msg.get('content', '')) for msg in messages)
            return total_chars // 4 + len(messages) * 3  # Add overhead per message
        
        num_tokens = 0
        
        # Add tokens for each message
        for message in messages:
            num_tokens += 4  # Every message follows <im_start>{role/name}\n{content}<im_end>\n
            for key, value in message.items():
                num_tokens += len(self.encoding.encode(value))
                if key == "name":  # If there's a name, the role is omitted
                    num_tokens += -1  # Role is always required and always 1 token
        
        num_tokens += 2  # Every reply is primed with <im_start>assistant
        return num_tokens


class ClaudeTokenCounter(BaseTokenCounter):
    """Token counter for Claude models."""
    
    def __init__(self, model: str = "claude-3-sonnet-20240229"):
        """
        Initialize with model name.
        
        Args:
            model: Claude model name
        """
        self.model = model
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text (approximate for Claude).
        Claude uses a different tokenizer, this is an approximation.
        """
        # Rough approximation: 1 token ≈ 3.5 characters for Claude
        return int(len(text) / 3.5)
    
    def count_tokens_from_messages(self, messages: List[Dict[str, str]]) -> int:
        """Count tokens from messages."""
        total_chars = 0
        for message in messages:
            content = message.get('content', '')
            role = message.get('role', '')
            # Add role overhead
            total_chars += len(content) + len(role) + 10  # Add some overhead
        
        return int(total_chars / 3.5)


class TokenCounter:
    """Universal token counter that works with different models."""
    
    def __init__(self, model: str):
        """
        Initialize token counter for specific model.
        
        Args:
            model: Model name (e.g., 'gpt-4', 'claude-3-sonnet-20240229')
        """
        self.model = model
        
        if model.startswith('gpt') or 'gpt' in model.lower():
            self.counter = OpenAITokenCounter(model)
        elif 'claude' in model.lower():
            self.counter = ClaudeTokenCounter(model)
        else:
            logger.warning(f"Unknown model {model}, using OpenAI counter as fallback")
            self.counter = OpenAITokenCounter(model)
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        return self.counter.count_tokens(text)
    
    def count_tokens_from_messages(self, messages: List[Dict[str, str]]) -> int:
        """
        Count tokens from a list of messages.
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Number of tokens
        """
        return self.counter.count_tokens_from_messages(messages)
    
    def estimate_cost(self, 
                     input_tokens: int, 
                     output_tokens: int = 0) -> float:
        """
        Estimate cost based on token usage.
        
        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            
        Returns:
            Estimated cost in USD
        """
        # Pricing as of 2024 (subject to change)
        pricing = {
            'gpt-4': {'input': 0.03 / 1000, 'output': 0.06 / 1000},
            'gpt-3.5-turbo': {'input': 0.0015 / 1000, 'output': 0.002 / 1000},
            'claude-3-sonnet-20240229': {'input': 0.003 / 1000, 'output': 0.015 / 1000},
            'claude-3-haiku-20240307': {'input': 0.00025 / 1000, 'output': 0.00125 / 1000},
        }
        
        # Find matching pricing
        model_pricing = None
        for model_key, prices in pricing.items():
            if model_key in self.model.lower():
                model_pricing = prices
                break
        
        if not model_pricing:
            logger.warning(f"No pricing info for {self.model}")
            return 0.0
        
        input_cost = input_tokens * model_pricing['input']
        output_cost = output_tokens * model_pricing['output']
        
        return input_cost + output_cost
    
    def count_and_estimate(self, 
                          text: str, 
                          estimated_output_tokens: int = 0) -> Dict[str, Union[int, float]]:
        """
        Count tokens and estimate cost.
        
        Args:
            text: Input text
            estimated_output_tokens: Estimated output tokens
            
        Returns:
            Dictionary with token count and cost estimate
        """
        input_tokens = self.count_tokens(text)
        cost = self.estimate_cost(input_tokens, estimated_output_tokens)
        
        return {
            'input_tokens': input_tokens,
            'estimated_output_tokens': estimated_output_tokens,
            'total_tokens': input_tokens + estimated_output_tokens,
            'estimated_cost': cost
        }
    
    def count_messages_and_estimate(self, 
                                   messages: List[Dict[str, str]], 
                                   estimated_output_tokens: int = 0) -> Dict[str, Union[int, float]]:
        """
        Count tokens from messages and estimate cost.
        
        Args:
            messages: List of message dictionaries
            estimated_output_tokens: Estimated output tokens
            
        Returns:
            Dictionary with token count and cost estimate
        """
        input_tokens = self.count_tokens_from_messages(messages)
        cost = self.estimate_cost(input_tokens, estimated_output_tokens)
        
        return {
            'input_tokens': input_tokens,
            'estimated_output_tokens': estimated_output_tokens,
            'total_tokens': input_tokens + estimated_output_tokens,
            'estimated_cost': cost
        }
    
    def get_model_limits(self) -> Dict[str, int]:
        """
        Get token limits for the current model.
        
        Returns:
            Dictionary with model limits
        """
        limits = {
            'gpt-4': {'context': 8192, 'max_output': 4096},
            'gpt-4-32k': {'context': 32768, 'max_output': 4096},
            'gpt-3.5-turbo': {'context': 4096, 'max_output': 4096},
            'gpt-3.5-turbo-16k': {'context': 16384, 'max_output': 4096},
            'claude-3-sonnet-20240229': {'context': 200000, 'max_output': 4096},
            'claude-3-haiku-20240307': {'context': 200000, 'max_output': 4096},
        }
        
        # Find matching limits
        for model_key, model_limits in limits.items():
            if model_key in self.model.lower():
                return model_limits
        
        # Default limits
        return {'context': 4096, 'max_output': 1024}
    
    def check_token_limit(self, text: str, include_output: int = 1000) -> Dict[str, Union[bool, int]]:
        """
        Check if text fits within model token limits.
        
        Args:
            text: Text to check
            include_output: Expected output tokens to reserve
            
        Returns:
            Dictionary with limit check results
        """
        input_tokens = self.count_tokens(text)
        limits = self.get_model_limits()
        
        available_tokens = limits['context'] - include_output
        fits = input_tokens <= available_tokens
        
        return {
            'fits': fits,
            'input_tokens': input_tokens,
            'available_tokens': available_tokens,
            'context_limit': limits['context'],
            'max_output': limits['max_output'],
            'reserved_output': include_output,
            'overflow': max(0, input_tokens - available_tokens)
        }
