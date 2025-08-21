"""
Tests for LLM clients.
"""
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from src.llm.gpt_client import GPTClient
from src.llm.claude_client import ClaudeClient


class TestBaseLLMClient:
    """Test base LLM client functionality."""
    
    def test_llm_message_creation(self):
        """Test LLM message creation."""
        message = LLMMessage(role="user", content="Hello")
        assert message.role == "user"
        assert message.content == "Hello"
        assert message.metadata is None
    
    def test_llm_response_creation(self):
        """Test LLM response creation."""
        response = LLMResponse(
            content="Hello world",
            model="gpt-4",
            usage={"total_tokens": 10}
        )
        assert response.content == "Hello world"
        assert response.model == "gpt-4"
        assert response.usage["total_tokens"] == 10


class TestGPTClient:
    """Test GPT client."""
    
    @pytest.fixture
    def mock_openai(self):
        """Mock OpenAI client."""
        with patch('src.llm.gpt_client.OpenAI') as mock_openai:
            mock_client = Mock()
            mock_openai.return_value = mock_client
            yield mock_client
    
    @pytest.fixture
    def gpt_client(self, mock_openai):
        """Create GPT client for testing."""
        with patch('src.llm.gpt_client.tiktoken'):
            return GPTClient(api_key="test-key", model="gpt-4")
    
    def test_client_initialization(self, gpt_client):
        """Test client initialization."""
        assert gpt_client.api_key == "test-key"
        assert gpt_client.model == "gpt-4"
        assert gpt_client.temperature == 0.7
    
    def test_complete(self, gpt_client, mock_openai):
        """Test completion."""
        # Mock response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4"
        mock_response.usage.prompt_tokens = 10
        mock_response.usage.completion_tokens = 5
        mock_response.usage.total_tokens = 15
        mock_response.id = "test-id"
        
        mock_openai.chat.completions.create.return_value = mock_response
        
        result = gpt_client.complete("Hello")
        
        assert isinstance(result, LLMResponse)
        assert result.content == "Test response"
        assert result.model == "gpt-4"
        assert result.usage["total_tokens"] == 15
    
    @pytest.mark.asyncio
    async def test_acomplete(self, gpt_client):
        """Test async completion."""
        with patch('src.llm.gpt_client.AsyncOpenAI') as mock_async_openai:
            mock_client = AsyncMock()
            mock_async_openai.return_value = mock_client
            
            # Mock response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "Async response"
            mock_response.choices[0].finish_reason = "stop"
            mock_response.model = "gpt-4"
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 5
            mock_response.usage.total_tokens = 15
            mock_response.id = "test-id"
            
            mock_client.chat.completions.create.return_value = mock_response
            gpt_client.async_client = mock_client
            
            result = await gpt_client.acomplete("Hello")
            
            assert isinstance(result, LLMResponse)
            assert result.content == "Async response"
    
    def test_chat(self, gpt_client, mock_openai):
        """Test chat completion."""
        messages = [
            LLMMessage(role="user", content="Hello"),
            LLMMessage(role="assistant", content="Hi there!"),
            LLMMessage(role="user", content="How are you?")
        ]
        
        # Mock response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "I'm doing well!"
        mock_response.choices[0].finish_reason = "stop"
        mock_response.model = "gpt-4"
        mock_response.usage.prompt_tokens = 20
        mock_response.usage.completion_tokens = 8
        mock_response.usage.total_tokens = 28
        mock_response.id = "test-id"
        
        mock_openai.chat.completions.create.return_value = mock_response
        
        result = gpt_client.chat(messages)
        
        assert isinstance(result, LLMResponse)
        assert result.content == "I'm doing well!"
    
    def test_count_tokens(self, gpt_client):
        """Test token counting."""
        with patch.object(gpt_client, 'encoding') as mock_encoding:
            mock_encoding.encode.return_value = [1, 2, 3, 4, 5]
            
            count = gpt_client.count_tokens("Hello world")
            assert count == 5
    
    def test_get_model_info(self, gpt_client):
        """Test getting model info."""
        info = gpt_client.get_model_info()
        
        assert info['model'] == "gpt-4"
        assert info['provider'] == "OpenAI"
        assert info['supports_streaming'] is True


class TestClaudeClient:
    """Test Claude client."""
    
    @pytest.fixture
    def mock_anthropic(self):
        """Mock Anthropic client."""
        with patch('src.llm.claude_client.Anthropic') as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client
            yield mock_client
    
    @pytest.fixture
    def claude_client(self, mock_anthropic):
        """Create Claude client for testing."""
        return ClaudeClient(api_key="test-key", model="claude-3-sonnet-20240229")
    
    def test_client_initialization(self, claude_client):
        """Test client initialization."""
        assert claude_client.api_key == "test-key"
        assert claude_client.model == "claude-3-sonnet-20240229"
        assert claude_client.temperature == 0.7
    
    def test_complete(self, claude_client, mock_anthropic):
        """Test completion."""
        # Mock response
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Claude response"
        mock_response.stop_reason = "end_turn"
        mock_response.model = "claude-3-sonnet-20240229"
        mock_response.usage.input_tokens = 15
        mock_response.usage.output_tokens = 8
        mock_response.id = "test-id"
        mock_response.role = "assistant"
        
        mock_anthropic.messages.create.return_value = mock_response
        
        result = claude_client.complete("Hello")
        
        assert isinstance(result, LLMResponse)
        assert result.content == "Claude response"
        assert result.model == "claude-3-sonnet-20240229"
        assert result.usage["total_tokens"] == 23
    
    def test_chat_with_system_message(self, claude_client, mock_anthropic):
        """Test chat with system message."""
        messages = [
            LLMMessage(role="system", content="You are helpful"),
            LLMMessage(role="user", content="Hello")
        ]
        
        # Mock response
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "Hello! How can I help?"
        mock_response.stop_reason = "end_turn"
        mock_response.model = "claude-3-sonnet-20240229"
        mock_response.usage.input_tokens = 20
        mock_response.usage.output_tokens = 12
        mock_response.id = "test-id"
        mock_response.role = "assistant"
        
        mock_anthropic.messages.create.return_value = mock_response
        
        result = claude_client.chat(messages)
        
        assert isinstance(result, LLMResponse)
        assert result.content == "Hello! How can I help?"
        
        # Check that system message was passed correctly
        call_args = mock_anthropic.messages.create.call_args
        assert "system" in call_args.kwargs
        assert call_args.kwargs["system"] == "You are helpful"
    
    def test_count_tokens(self, claude_client):
        """Test token counting (approximation)."""
        count = claude_client.count_tokens("Hello world")
        # Claude uses ~3.5 chars per token
        expected = len("Hello world") // 4
        assert count == expected
    
    def test_get_model_info(self, claude_client):
        """Test getting model info."""
        info = claude_client.get_model_info()
        
        assert info['model'] == "claude-3-sonnet-20240229"
        assert info['provider'] == "Anthropic"
        assert info['supports_streaming'] is True
        assert info['supports_system_messages'] is True


class TestLLMIntegration:
    """Integration tests for LLM clients."""
    
    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires API keys")
    def test_gpt_real_api(self):
        """Test with real GPT API (requires API key)."""
        import os
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            pytest.skip("No OpenAI API key found")
        
        client = GPTClient(api_key=api_key, model="gpt-3.5-turbo")
        response = client.complete("Say hello")
        
        assert isinstance(response, LLMResponse)
        assert len(response.content) > 0
        assert response.usage["total_tokens"] > 0
    
    @pytest.mark.integration
    @pytest.mark.skip(reason="Requires API keys")
    def test_claude_real_api(self):
        """Test with real Claude API (requires API key)."""
        import os
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            pytest.skip("No Anthropic API key found")
        
        client = ClaudeClient(api_key=api_key, model="claude-3-haiku-20240307")
        response = client.complete("Say hello")
        
        assert isinstance(response, LLMResponse)
        assert len(response.content) > 0
        assert response.usage["total_tokens"] > 0
