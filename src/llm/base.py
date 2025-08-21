"""
Base class for LLM clients.
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, AsyncGenerator
from pydantic import BaseModel
import logging

logger = logging.getLogger(__name__)


class LLMMessage(BaseModel):
    """Represents a message in a conversation."""
    role: str  # 'user', 'assistant', 'system'
    content: str
    metadata: Optional[Dict[str, Any]] = None


class LLMResponse(BaseModel):
    """Represents a response from an LLM."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None


class BaseLLMClient(ABC):
    """Abstract base class for all LLM clients."""
    
    def __init__(self, api_key: str, model: str, **kwargs):
        """
        Initialize the LLM client.
        
        Args:
            api_key: API key for the service
            model: Model name to use
            **kwargs: Additional configuration options
        """
        self.api_key = api_key
        self.model = model
        self.config = kwargs
        self._setup_client()
    
    @abstractmethod
    def _setup_client(self):
        """Setup the underlying client instance."""
        pass
    
    @abstractmethod
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion for the given prompt.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters for the completion
            
        Returns:
            LLMResponse object containing the completion
        """
        pass
    
    @abstractmethod
    async def acomplete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Asynchronously generate a completion for the given prompt.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters for the completion
            
        Returns:
            LLMResponse object containing the completion
        """
        pass
    
    @abstractmethod
    def chat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Generate a chat completion for the given messages.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the completion
            
        Returns:
            LLMResponse object containing the completion
        """
        pass
    
    @abstractmethod
    async def achat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Asynchronously generate a chat completion for the given messages.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the completion
            
        Returns:
            LLMResponse object containing the completion
        """
        pass
    
    @abstractmethod
    def stream_complete(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a completion for the given prompt.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters for the completion
            
        Yields:
            Chunks of the completion as they become available
        """
        pass
    
    @abstractmethod
    def stream_chat(self, messages: List[LLMMessage], **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion for the given messages.
        
        Args:
            messages: List of messages in the conversation
            **kwargs: Additional parameters for the completion
            
        Yields:
            Chunks of the completion as they become available
        """
        pass
    
    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in the given text.
        
        Args:
            text: The text to count tokens for
            
        Returns:
            Number of tokens
        """
        # Default implementation - should be overridden by specific clients
        return len(text.split())
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        Validate the client configuration.
        
        Args:
            config: Configuration dictionary to validate
            
        Returns:
            True if valid, False otherwise
        """
        required_fields = ['api_key', 'model']
        return all(field in config for field in required_fields)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model': self.model,
            'client_type': self.__class__.__name__,
            'config': self.config
        }
