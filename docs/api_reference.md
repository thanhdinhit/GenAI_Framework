# API Reference

Complete API reference for the GenAI Framework.

## LLM Clients

### BaseLLMClient

Abstract base class for all LLM clients.

```python
class BaseLLMClient(ABC):
    def __init__(self, api_key: str, model: str, **kwargs)
    def complete(self, prompt: str, **kwargs) -> LLMResponse
    async def acomplete(self, prompt: str, **kwargs) -> LLMResponse
    def chat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse
    async def achat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse
    def stream_complete(self, prompt: str, **kwargs) -> AsyncGenerator[str, None]
    def stream_chat(self, messages: List[LLMMessage], **kwargs) -> AsyncGenerator[str, None]
    def count_tokens(self, text: str) -> int
    def get_model_info(self) -> Dict[str, Any]
```

### GPTClient

OpenAI GPT client implementation.

```python
class GPTClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str = "gpt-4", **kwargs)
```

**Parameters:**
- `api_key`: OpenAI API key
- `model`: Model name (e.g., "gpt-4", "gpt-3.5-turbo")
- `temperature`: Sampling temperature (0.0-2.0)
- `max_tokens`: Maximum tokens in response
- `top_p`: Nucleus sampling parameter
- `frequency_penalty`: Frequency penalty (-2.0 to 2.0)
- `presence_penalty`: Presence penalty (-2.0 to 2.0)

### ClaudeClient

Anthropic Claude client implementation.

```python
class ClaudeClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str = "claude-3-sonnet-20240229", **kwargs)
```

**Parameters:**
- `api_key`: Anthropic API key
- `model`: Model name (e.g., "claude-3-sonnet-20240229")
- `temperature`: Sampling temperature (0.0-1.0)
- `max_tokens`: Maximum tokens in response
- `top_p`: Top-p sampling parameter

## Data Models

### LLMMessage

```python
class LLMMessage(BaseModel):
    role: str  # 'user', 'assistant', 'system'
    content: str
    metadata: Optional[Dict[str, Any]] = None
```

### LLMResponse

```python
class LLMResponse(BaseModel):
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    metadata: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
```

## Prompt Engineering

### PromptTemplate

Template for generating prompts with variable substitution.

```python
class PromptTemplate:
    def __init__(self, name: str, system: str = "", user: str = "", metadata: Optional[Dict[str, Any]] = None)
    def format(self, **kwargs) -> Dict[str, str]
    def get_variables(self) -> List[str]
    def validate_variables(self, **kwargs) -> bool
    def to_dict(self) -> Dict[str, Any]
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptTemplate'
```

### PromptManager

Manager for organizing and loading prompt templates.

```python
class PromptManager:
    def __init__(self, template_file: Optional[str] = None)
    def load_templates(self, template_file: str)
    def add_template(self, template: PromptTemplate)
    def get_template(self, name: str) -> Optional[PromptTemplate]
    def remove_template(self, name: str) -> bool
    def list_templates(self) -> List[str]
    def search_templates(self, keyword: str) -> List[str]
    def export_templates(self, output_file: str)
    def get_template_info(self, name: str) -> Optional[Dict[str, Any]]
```

### FewShotLearning

Few-shot learning implementation for prompt engineering.

```python
class FewShotLearning:
    def __init__(self, examples: Optional[List[Example]] = None)
    def add_example(self, input_text: str, output_text: str, metadata: Optional[Dict[str, Any]] = None)
    def remove_example(self, index: int) -> bool
    def get_examples_text(self, max_examples: Optional[int] = None, input_label: str = "Input", output_label: str = "Output", separator: str = "\n\n") -> str
    def create_few_shot_prompt(self, task_description: str, new_input: str, max_examples: Optional[int] = None, input_label: str = "Input", output_label: str = "Output") -> str
    def select_best_examples(self, new_input: str, max_examples: int = 3, similarity_function: Optional[callable] = None) -> List[Example]
    def create_adaptive_prompt(self, task_description: str, new_input: str, max_examples: int = 3, similarity_function: Optional[callable] = None) -> str
    def evaluate_examples(self, test_cases: List[Dict[str, str]]) -> Dict[str, float]
    def export_examples(self) -> List[Dict[str, Any]]
    def import_examples(self, examples_data: List[Dict[str, Any]])
    def get_statistics(self) -> Dict[str, Any]
```

### PromptChain

Chain of prompts for multi-step tasks.

```python
class PromptChain:
    def __init__(self, name: str = "", description: str = "")
    def add_step(self, name: str, prompt_template: str, description: Optional[str] = None, required_inputs: Optional[List[str]] = None, output_key: Optional[str] = None, condition: Optional[Callable[[Dict[str, Any]], bool]] = None, metadata: Optional[Dict[str, Any]] = None) -> 'PromptChain'
    def set_context(self, **kwargs) -> 'PromptChain'
    def execute(self, llm_client, initial_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]
    async def aexecute(self, llm_client, initial_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]
    def get_execution_summary(self) -> Dict[str, Any]
    def reset(self)
    def to_dict(self) -> Dict[str, Any]
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptChain'
```

## Utilities

### RateLimiter

Rate limiter for API requests.

```python
class RateLimiter:
    def __init__(self, requests_per_minute: int = 60, tokens_per_minute: int = 40000, concurrent_requests: int = 5)
    def can_make_request(self, estimated_tokens: int = 0) -> bool
    def acquire(self, estimated_tokens: int = 0, timeout: Optional[float] = None) -> bool
    def release(self, actual_tokens: int = 0)
    def get_status(self) -> Dict[str, int]
```

### AsyncRateLimiter

Async rate limiter for API requests.

```python
class AsyncRateLimiter:
    def __init__(self, requests_per_minute: int = 60, tokens_per_minute: int = 40000, concurrent_requests: int = 5)
    async def can_make_request(self, estimated_tokens: int = 0) -> bool
    async def acquire(self, estimated_tokens: int = 0) -> bool
    async def release(self, actual_tokens: int = 0)
    async def get_status(self) -> Dict[str, int]
```

### Cache

Universal cache with multiple backends.

```python
class Cache:
    def __init__(self, cache_type: str = "memory", **kwargs)
    def get(self, key: str) -> Optional[Any]
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool
    def delete(self, key: str) -> bool
    def clear(self) -> bool
    def size(self) -> int
    def exists(self, key: str) -> bool
    def create_key(self, *args, **kwargs) -> str
    def get_or_set(self, key: str, factory: Callable[[], Any], ttl: Optional[int] = None) -> Any
    def cached(self, ttl: Optional[int] = None, key_func: Optional[Callable] = None)
    def get_stats(self) -> Dict[str, Any]
```

### TokenCounter

Token counting and cost estimation.

```python
class TokenCounter:
    def __init__(self, model: str)
    def count_tokens(self, text: str) -> int
    def count_tokens_from_messages(self, messages: List[Dict[str, str]]) -> int
    def estimate_cost(self, input_tokens: int, output_tokens: int = 0) -> float
    def count_and_estimate(self, text: str, estimated_output_tokens: int = 0) -> Dict[str, Union[int, float]]
    def count_messages_and_estimate(self, messages: List[Dict[str, str]], estimated_output_tokens: int = 0) -> Dict[str, Union[int, float]]
    def get_model_limits(self) -> Dict[str, int]
    def check_token_limit(self, text: str, include_output: int = 1000) -> Dict[str, Union[bool, int]]
```

## Error Handling

### Custom Exceptions

```python
class GenAIError(Exception):
    def __init__(self, message: str, error_code: Optional[str] = None, details: Optional[Dict[str, Any]] = None)
    def to_dict(self) -> Dict[str, Any]

class APIError(GenAIError):
    def __init__(self, message: str, provider: str, status_code: Optional[int] = None, **kwargs)

class RateLimitError(APIError):
    def __init__(self, message: str, provider: str, retry_after: Optional[float] = None, **kwargs)

class TokenLimitError(GenAIError):
    def __init__(self, message: str, token_count: int, limit: int, **kwargs)

class ConfigurationError(GenAIError):
    def __init__(self, message: str, config_key: Optional[str] = None, **kwargs)

class CacheError(GenAIError):
    def __init__(self, message: str, cache_type: Optional[str] = None, **kwargs)
```

### ErrorHandler

Centralized error handling.

```python
class ErrorHandler:
    def __init__(self, logger_name: str = 'genai.errors')
    def handle_error(self, error: Exception, context: Optional[Dict[str, Any]] = None) -> GenAIError
    def handle_api_error(self, error: Exception, provider: str, context: Optional[Dict[str, Any]] = None) -> APIError
    def get_error_stats(self) -> Dict[str, Any]
    def reset_stats(self)
```

### Decorators

```python
def retry_with_backoff(max_retries: int = 3, backoff_factor: float = 2.0, initial_delay: float = 1.0, max_delay: float = 60.0, exceptions: tuple = (Exception,))

def handle_api_errors(provider: str, error_handler: Optional[ErrorHandler] = None)
```

## Logging

### Logger Setup

```python
def setup_logger(config_file: Optional[str] = None, log_level: str = "INFO", log_file: Optional[str] = None, console_output: bool = True) -> logging.Logger

def get_logger(name: str = 'genai') -> logging.Logger
```

### Specialized Loggers

```python
class RequestLogger:
    def __init__(self, logger_name: str = 'genai.requests')
    def log_request(self, provider: str, model: str, prompt_tokens: int, completion_tokens: int = 0, cost: float = 0.0, duration: float = 0.0, status: str = "success", error: Optional[str] = None)
    def log_cache_hit(self, cache_key: str, provider: str, model: str)
    def log_rate_limit(self, provider: str, retry_after: float)

class PerformanceLogger:
    def __init__(self, logger_name: str = 'genai.performance')
    def log_timing(self, operation: str, duration: float, details: Optional[Dict[str, Any]] = None)
    def log_memory_usage(self, operation: str, memory_mb: float)

class SecurityLogger:
    def __init__(self, logger_name: str = 'genai.security')
    def log_api_key_validation(self, provider: str, valid: bool)
    def log_input_sanitization(self, input_length: int, sanitized: bool)
    def log_suspicious_activity(self, activity: str, details: Dict[str, Any])
```

## Configuration

### Model Configuration

```yaml
models:
  gpt:
    default_model: "gpt-4"
    max_tokens: 4096
    temperature: 0.7
    timeout: 60
    max_retries: 3
  
  claude:
    default_model: "claude-3-sonnet-20240229"
    max_tokens: 4096
    temperature: 0.7

rate_limits:
  gpt:
    requests_per_minute: 60
    tokens_per_minute: 40000
  
cache:
  enabled: true
  type: "disk"
  ttl: 3600
  max_size: 1000
```

### Environment Variables

- `OPENAI_API_KEY`: OpenAI API key
- `ANTHROPIC_API_KEY`: Anthropic API key
- `REDIS_URL`: Redis connection URL (if using Redis cache)

## Examples

### Basic Usage

```python
from src.llm import GPTClient
from src.prompt_engineering import PromptTemplate

client = GPTClient(api_key="your-key")
template = PromptTemplate(name="summarize", user="Summarize: {text}")

formatted = template.format(text="Long text...")
response = client.complete(formatted["user"])
```

### With Rate Limiting

```python
from src.utils import RateLimiter

limiter = RateLimiter(requests_per_minute=60)

with limiter.acquire():
    response = client.complete("Hello")
```

### With Caching

```python
from src.utils import Cache

cache = Cache(cache_type="memory")

@cache.cached(ttl=3600)
def get_completion(prompt):
    return client.complete(prompt)
```

### Async Usage

```python
import asyncio

async def main():
    response = await client.acomplete("Hello")
    print(response.content)

asyncio.run(main())
```
