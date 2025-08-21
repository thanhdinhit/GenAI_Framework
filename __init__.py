"""
Generative AI Project
====================

A comprehensive Python framework for working with Large Language Models (LLMs)
including OpenAI GPT, Anthropic Claude, and other generative AI models.

Features:
- Multiple LLM client support (OpenAI GPT, Anthropic Claude)
- Advanced prompt engineering and templating
- Rate limiting and token management
- Caching for improved performance
- Error handling and logging
- Comprehensive testing suite
- Documentation and examples
"""

__version__ = "1.0.0"
__author__ = "AI Team"
__email__ = "ai-team@example.com"

from .src.llm import GPTClient, ClaudeClient
from .src.prompt_engineering import PromptTemplate, ChainedPrompt
from .src.utils import RateLimiter, TokenCounter, Cache

__all__ = [
    "GPTClient",
    "ClaudeClient", 
    "PromptTemplate",
    "ChainedPrompt",
    "RateLimiter",
    "TokenCounter",
    "Cache"
]
