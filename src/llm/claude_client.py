"""
Anthropic Claude client implementation.
"""
import asyncio
from typing import Dict, List, Optional, Any, AsyncGenerator
import logging
from tenacity import retry, stop_after_attempt, wait_exponential

try:
    import anthropic
    from anthropic import Anthropic, AsyncAnthropic
except ImportError:
    anthropic = None
    Anthropic = None
    AsyncAnthropic = None

from .base import BaseLLMClient, LLMMessage, LLMResponse

logger = logging.getLogger(__name__)


class ClaudeClient(BaseLLMClient):
    """Anthropic Claude client implementation."""
    
    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229", **kwargs):
        """
        Initialize the Claude client.
        
        Args:
            api_key: Anthropic API key
            model: Model name (e.g., 'claude-3-sonnet-20240229', 'claude-3-haiku-20240307')
            **kwargs: Additional configuration options
        """
        if anthropic is None:
            raise ImportError("anthropic package is required. Install with: pip install anthropic")
        
        super().__init__(api_key, model, **kwargs)
        
        # Set default parameters
        self.temperature = kwargs.get('temperature', 0.7)
        self.max_tokens = kwargs.get('max_tokens', 4096)
        self.top_p = kwargs.get('top_p', 1.0)
    
    def _setup_client(self):
        """Setup the Anthropic client instances."""
        self.client = Anthropic(api_key=self.api_key)
        self.async_client = AsyncAnthropic(api_key=self.api_key)
    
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
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
            }
            
            # Add top_p if specified
            top_p = kwargs.get('top_p', self.top_p)
            if top_p != 1.0:
                params['top_p'] = top_p
            
            # Make API call
            response = self.client.messages.create(**params)
            
            # Extract response data
            content = response.content[0].text if response.content else ""
            usage = {
                'input_tokens': response.usage.input_tokens,
                'output_tokens': response.usage.output_tokens,
                'total_tokens': response.usage.input_tokens + response.usage.output_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={'id': response.id, 'role': response.role}
            )
            
        except Exception as e:
            logger.error(f"Error in Claude completion: {str(e)}")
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
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
            }
            
            # Add top_p if specified
            top_p = kwargs.get('top_p', self.top_p)
            if top_p != 1.0:
                params['top_p'] = top_p
            
            # Make async API call
            response = await self.async_client.messages.create(**params)
            
            # Extract response data
            content = response.content[0].text if response.content else ""
            usage = {
                'input_tokens': response.usage.input_tokens,
                'output_tokens': response.usage.output_tokens,
                'total_tokens': response.usage.input_tokens + response.usage.output_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={'id': response.id, 'role': response.role}
            )
            
        except Exception as e:
            logger.error(f"Error in async Claude completion: {str(e)}")
            raise
    
    def chat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Generate a chat completion for the given messages.
        """
        try:
            # Convert messages to Anthropic format
            # Note: Claude requires alternating user/assistant messages
            anthropic_messages = []
            system_message = None
            
            for msg in messages:
                if msg.role == 'system':
                    system_message = msg.content
                else:
                    anthropic_messages.append({
                        'role': msg.role,
                        'content': msg.content
                    })
            
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': anthropic_messages,
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
            }
            
            # Add system message if present
            if system_message:
                params['system'] = system_message
            
            # Add top_p if specified
            top_p = kwargs.get('top_p', self.top_p)
            if top_p != 1.0:
                params['top_p'] = top_p
            
            # Make API call
            response = self.client.messages.create(**params)
            
            # Extract response data
            content = response.content[0].text if response.content else ""
            usage = {
                'input_tokens': response.usage.input_tokens,
                'output_tokens': response.usage.output_tokens,
                'total_tokens': response.usage.input_tokens + response.usage.output_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={'id': response.id, 'role': response.role}
            )
            
        except Exception as e:
            logger.error(f"Error in Claude chat: {str(e)}")
            raise
    
    async def achat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        """
        Asynchronously generate a chat completion for the given messages.
        """
        try:
            # Convert messages to Anthropic format
            anthropic_messages = []
            system_message = None
            
            for msg in messages:
                if msg.role == 'system':
                    system_message = msg.content
                else:
                    anthropic_messages.append({
                        'role': msg.role,
                        'content': msg.content
                    })
            
            # Prepare parameters
            params = {
                'model': self.model,
                'messages': anthropic_messages,
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
            }
            
            # Add system message if present
            if system_message:
                params['system'] = system_message
            
            # Add top_p if specified
            top_p = kwargs.get('top_p', self.top_p)
            if top_p != 1.0:
                params['top_p'] = top_p
            
            # Make async API call
            response = await self.async_client.messages.create(**params)
            
            # Extract response data
            content = response.content[0].text if response.content else ""
            usage = {
                'input_tokens': response.usage.input_tokens,
                'output_tokens': response.usage.output_tokens,
                'total_tokens': response.usage.input_tokens + response.usage.output_tokens
            } if response.usage else None
            
            return LLMResponse(
                content=content,
                model=response.model,
                usage=usage,
                finish_reason=response.stop_reason,
                metadata={'id': response.id, 'role': response.role}
            )
            
        except Exception as e:
            logger.error(f"Error in async Claude chat: {str(e)}")
            raise
    
    async def stream_complete(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a completion for the given prompt.
        """
        try:
            params = {
                'model': self.model,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
                'stream': True
            }
            
            async with self.async_client.messages.stream(**params) as stream:
                async for text in stream.text_stream:
                    yield text
                    
        except Exception as e:
            logger.error(f"Error in Claude stream completion: {str(e)}")
            raise
    
    async def stream_chat(self, messages: List[LLMMessage], **kwargs) -> AsyncGenerator[str, None]:
        """
        Stream a chat completion for the given messages.
        """
        try:
            # Convert messages to Anthropic format
            anthropic_messages = []
            system_message = None
            
            for msg in messages:
                if msg.role == 'system':
                    system_message = msg.content
                else:
                    anthropic_messages.append({
                        'role': msg.role,
                        'content': msg.content
                    })
            
            params = {
                'model': self.model,
                'messages': anthropic_messages,
                'max_tokens': kwargs.get('max_tokens', self.max_tokens),
                'temperature': kwargs.get('temperature', self.temperature),
                'stream': True
            }
            
            # Add system message if present
            if system_message:
                params['system'] = system_message
            
            async with self.async_client.messages.stream(**params) as stream:
                async for text in stream.text_stream:
                    yield text
                    
        except Exception as e:
            logger.error(f"Error in Claude stream chat: {str(e)}")
            raise
    
    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in the given text.
        Note: Anthropic doesn't provide a direct token counting method,
        so this is an approximation.
        
        Args:
            text: The text to count tokens for
            
        Returns:
            Approximate number of tokens
        """
        # Rough approximation: 1 token ≈ 4 characters for Claude
        return len(text) // 4
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current Claude model."""
        base_info = super().get_model_info()
        base_info.update({
            'provider': 'Anthropic',
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'supports_streaming': True,
            'supports_chat': True,
            'supports_system_messages': True
        })
        return base_info
