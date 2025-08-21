# GenAI Framework Documentation

Welcome to the GenAI Framework - a comprehensive Python library for working with Large Language Models (LLMs) and generative AI applications.

## Overview

The GenAI Framework provides a unified interface for working with multiple LLM providers, advanced prompt engineering capabilities, and production-ready utilities for building scalable AI applications.

## Features

- **Multi-Provider LLM Support**: Works with OpenAI GPT, Anthropic Claude, and other models
- **Advanced Prompt Engineering**: Templates, few-shot learning, and prompt chaining
- **Production Ready**: Rate limiting, caching, error handling, and logging
- **Async Support**: Full async/await support for high-performance applications
- **Comprehensive Testing**: Extensive test suite with integration tests
- **Type Safety**: Full type hints and Pydantic models for data validation

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Usage

```python
from src.llm import GPTClient
from src.prompt_engineering import PromptTemplate

# Initialize client
client = GPTClient(api_key="your-api-key", model="gpt-4")

# Create a prompt template
template = PromptTemplate(
    name="summarize",
    system="You are a helpful assistant that summarizes text.",
    user="Please summarize: {text}"
)

# Format and execute
formatted = template.format(text="Long text to summarize...")
response = client.complete(formatted["user"])
print(response.content)
```

### Using with Rate Limiting and Caching

```python
from src.llm import GPTClient
from src.utils import RateLimiter, Cache

# Setup rate limiter and cache
limiter = RateLimiter(requests_per_minute=60, tokens_per_minute=40000)
cache = Cache(cache_type="memory", max_size=1000)

client = GPTClient(api_key="your-api-key")

# Use with context managers
with limiter.acquire(estimated_tokens=100):
    cache_key = cache.create_key("completion", prompt="Hello")
    
    if cache.exists(cache_key):
        result = cache.get(cache_key)
    else:
        response = client.complete("Hello")
        cache.set(cache_key, response.content)
        result = response.content
```

## Architecture

The framework is organized into several key modules:

- **`src.llm`**: LLM client implementations
- **`src.prompt_engineering`**: Prompt templates and engineering tools
- **`src.utils`**: Utilities for rate limiting, caching, and token counting
- **`src.handlers`**: Error handling and logging
- **`config/`**: Configuration files and templates
- **`tests/`**: Comprehensive test suite

## Configuration

The framework uses YAML configuration files:

- **`config/model_config.yaml`**: Model settings and API configuration
- **`config/prompt_templates.yaml`**: Reusable prompt templates
- **`config/logging_config.yaml`**: Logging configuration

## Documentation Sections

- [Architecture Overview](architecture.md)
- [API Reference](api_reference.md)
- [Usage Guide](usage.md)
- [Examples](../examples/)
- [Configuration](../config/)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions and support, please:

1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed information

## Changelog

See [CHANGELOG.md](../CHANGELOG.md) for version history and updates.
