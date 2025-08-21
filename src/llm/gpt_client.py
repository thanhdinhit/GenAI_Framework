"""
OpenAI GPT client implementation.
"""
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
import logging
from tenacity import retry, stop_after_attempt, wait_exponential
import tiktoken

try:
    import openai
    from openai import OpenAI, AsyncOpenAI
except ImportError:
    openai = None
    OpenAI = None
    AsyncOpenAI = None

from .base import BaseLLMClient, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)


class GPTClient(BaseLLMClient):
    """OpenAI GPT client implementation."""
    
    def __init__(self, api_key: str, model: str = "gpt-4", **kwargs):
        """
        Initialize the GPT client.
        
        Args:
            api_key: OpenAI API key
            model: Model name (e.g., 'gpt-4', 'gpt-3.5-turbo')
            **kwargs: Additional configuration options
        """
        if openai is None:
            raise ImportError("openai package is required. Install with: pip install openai")
        
        super().__init__(api_key, model, **kwargs)
        
        # Set default parameters
        self.temperature = kwargs.get('temperature', 0.7)
        self.max_tokens = kwargs.get('max_tokens', 4096)
        self.top_p = kwargs.get('top_p', 1.0)
        self.frequency_penalty = kwargs.get('frequency_penalty', 0.0)
        self.presence_penalty = kwargs.get('presence_penalty', 0.0)
        
        # Setup token encoder
        try:
            self.encoding = tiktoken.encoding_for_model(self.model)
        except KeyError:
            logger.warning(f"No encoding found for model {self.model}, using cl100k_base")
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def _setup_client(self):
        """Setup the OpenAI client instances."""
        self.client = OpenAI(api_key=self.api_key)
        self.async_client = AsyncOpenAI(api_key=self.api_key)
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Generate a completion for the given prompt.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters (temperature, max_tokens, etc.)
            
        Returns:
            LLMResponse object containing the completion
        """
        try:
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'top_p': kwargs.get('top_p', self.top_p),
                'frequency_penalty': kwargs.get('frequency_penalty', self.frequency_penalty),
                'presence_penalty': kwargs.get('presence_penalty', self.presence_penalty),
            }
            
            # Make API call
            response = self.client.chat.completions.create(**params)
            
            # Extract response data
            content = response.choices[0].message.content
            usage = {
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.choices[0].finish_reason,
                metadata={'id': response.id}
            )
            
        except Exception as e:
            logger.error(f"Error in GPT completion: {str(e)}")
            raise
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def acomplete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Asynchronously generate a completion for the given prompt.
        """
        try:
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'top_p': kwargs.get('top_p', self.top_p),
                'frequency_penalty': kwargs.get('frequency_penalty', self.frequency_penalty),
                'presence_penalty': kwargs.get('presence_penalty', self.presence_penalty),
            }
            
            # Make async API call
            response = await self.async_client.chat.completions.create(**params)
            
            # Extract response data
            content = response.choices[0].message.content
            usage = {
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.choices[0].finish_reason,
                metadata={'id': response.id}
            )
            
        except Exception as e:
            logger.error(f"Error in async GPT completion: {str(e)}")
            raise
    
    def chat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Generate a chat completion for the given messages.
        """
        try:
            # Convert messages to OpenAI format
            openai_messages = [
                {'role': msg.role, 'content': msg.content}
                for msg in messages
            ]
            
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': openai_messages,
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'top_p': kwargs.get('top_p', self.top_p),
                'frequency_penalty': kwargs.get('frequency_penalty', self.frequency_penalty),
                'presence_penalty': kwargs.get('presence_penalty', self.presence_penalty),
            }
            
            # Make API call
            response = self.client.chat.completions.create(**params)
            
            # Extract response data
            content = response.choices[0].message.content
            usage = {
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.choices[0].finish_reason,
                metadata={'id': response.id}
            )
            
        except Exception as e:
            logger.error(f"Error in GPT chat: {str(e)}")
            raise
    
    async def achat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Asynchronously generate a chat completion for the given messages.
        """
        try:
            # Convert messages to OpenAI format
            openai_messages = [
                {'role': msg.role, 'content': msg.content}
                for msg in messages
            ]
            
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': openai_messages,
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'top_p': kwargs.get('top_p', self.top_p),
                'frequency_penalty': kwargs.get('frequency_penalty', self.frequency_penalty),
                'presence_penalty': kwargs.get('presence_penalty', self.presence_penalty),
            }
            
            # Make async API call
            response = await self.async_client.chat.completions.create(**params)
            
            # Extract response data
            content = response.choices[0].message.content
            usage = {
                'prompt_tokens': response.usage.prompt_tokens,
                'completion_tokens': response.usage.completion_tokens,
                'total_tokens': response.usage.total_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.choices[0].finish_reason,
                metadata={'id': response.id}
            )
            
        except Exception as e:
            logger.error(f"Error in async GPT chat: {str(e)}")
            raise
    
    async def stream_complete(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a completion for the given prompt.
        """
        try:
            params = {
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'stream': True
            }
            
            stream = await self.async_client.chat.completions.create(**params)
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Error in GPT stream completion: {str(e)}")
            raise
    
    async def stream_chat(self, messages: List[LLMMessage], **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion for the given messages.
        """
        try:
            # Convert messages to OpenAI format
            openai_messages = [
                {'role': msg.role, 'content': msg.content}
                for msg in messages
            ]
            
            params = {
                'model': self.model,
                'messages': openai_messages,
                'temperature': kwargs.get('temperature', self.temperature),
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'stream': True
            }
            
            stream = await self.async_client.chat.completions.create(**params)
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            logger.error(f"Error in GPT stream chat: {str(e)}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in the given text using tiktoken.
        
        Args:
            text: The text to count tokens for
            
        Returns:
            Number of tokens
        """
        try:
            return len(self.encoding.encode(text))
        except Exception as e:
            logger.warning(f"Error counting tokens: {str(e)}, falling back to word count")
            return len(text.split())
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current GPT model."""
        base_info = super().get_model_info()
        base_info.update({
            'provider': 'OpenAI',
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'supports_streaming': True,
            'supports_chat': True
        })
        return base_info
