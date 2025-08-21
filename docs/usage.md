# Usage Guide

This guide demonstrates how to use the GenAI Framework for various tasks.

## Table of Contents

1. [Quick Start](#quick-start)
2. [LLM Client Usage](#llm-client-usage)
3. [Prompt Engineering](#prompt-engineering)
4. [Rate Limiting](#rate-limiting)
5. [Caching](#caching)
6. [Error Handling](#error-handling)
7. [Advanced Patterns](#advanced-patterns)

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Basic Setup

```python
import os
from src.llm import GPTClient, ClaudeClient
from src.prompt_engineering import PromptTemplate, PromptManager

# Set up your API keys
os.environ['OPENAI_API_KEY'] = 'your-openai-key'
os.environ['ANTHROPIC_API_KEY'] = 'your-anthropic-key'

# Initialize clients
gpt_client = GPTClient(api_key=os.getenv('OPENAI_API_KEY'))
claude_client = ClaudeClient(api_key=os.getenv('ANTHROPIC_API_KEY'))
```

## LLM Client Usage

### Simple Completion

```python
from src.llm import GPTClient

client = GPTClient(api_key="your-key", model="gpt-4")

# Simple completion
response = client.complete("What is machine learning?")
print(response.content)
print(f"Tokens used: {response.usage}")
```

### Chat Interface

```python
from src.llm import LLMMessage

messages = [
    LLMMessage(role="system", content="You are a helpful assistant."),
    LLMMessage(role="user", content="Explain quantum computing."),
]

response = client.chat(messages)
print(response.content)
```

### Streaming Responses

```python
async def stream_example():
    async for chunk in client.stream_complete("Write a story about AI"):
        print(chunk, end="", flush=True)

# Run the async function
import asyncio
asyncio.run(stream_example())
```

### Model Comparison

```python
from src.llm import GPTClient, ClaudeClient

gpt = GPTClient(api_key="gpt-key")
claude = ClaudeClient(api_key="claude-key")

prompt = "Explain the benefits of renewable energy."

# Compare responses
gpt_response = gpt.complete(prompt)
claude_response = claude.complete(prompt)

print("GPT Response:", gpt_response.content[:100] + "...")
print("Claude Response:", claude_response.content[:100] + "...")
```

## Prompt Engineering

### Using Templates

```python
from src.prompt_engineering import PromptTemplate, PromptManager

# Create a template
template = PromptTemplate(
    name="product_review",
    system="You are a product review analyzer.",
    user="Analyze this product review and rate sentiment from 1-10:\n\nReview: {review}\nProduct: {product}"
)

# Use the template
formatted = template.format(
    review="This product is amazing! Great quality and fast shipping.",
    product="Wireless Headphones"
)

response = client.complete(formatted["user"])
```

### Template Manager

```python
# Load templates from YAML file
manager = PromptManager("config/prompt_templates.yaml")

# Get a template
email_template = manager.get_template("email_summarizer")
if email_template:
    formatted = email_template.format(
        email_content="Long email content here...",
        recipient="John Doe"
    )
    
    response = client.complete(formatted["user"])
```

### Few-Shot Learning

```python
from src.prompt_engineering import FewShotLearning

# Create few-shot learner
few_shot = FewShotLearning()

# Add examples
few_shot.add_example(
    input_text="The weather is sunny today",
    output_text="Positive"
)
few_shot.add_example(
    input_text="I'm feeling sad and tired",
    output_text="Negative"
)
few_shot.add_example(
    input_text="The meeting was productive",
    output_text="Positive"
)

# Create adaptive prompt
prompt = few_shot.create_adaptive_prompt(
    task_description="Classify the sentiment of the following text",
    new_input="I love this new feature!",
    max_examples=2
)

response = client.complete(prompt)
```

### Prompt Chaining

```python
from src.prompt_engineering import PromptChain

# Create a chain for content creation
chain = PromptChain(
    name="blog_post_creation",
    description="Generate a complete blog post from a topic"
)

# Add steps
chain.add_step(
    name="outline",
    prompt_template="Create an outline for a blog post about: {topic}",
    output_key="outline"
).add_step(
    name="introduction",
    prompt_template="Write an engaging introduction for this blog post outline:\n{outline}",
    output_key="intro"
).add_step(
    name="main_content",
    prompt_template="Write the main content for this blog post:\nOutline: {outline}\nIntroduction: {intro}",
    output_key="content"
)

# Execute the chain
result = chain.execute(
    client,
    initial_context={"topic": "The Future of Artificial Intelligence"}
)

print("Final blog post:")
print(result["intro"])
print(result["content"])
```

## Rate Limiting

### Basic Rate Limiting

```python
from src.utils import RateLimiter

# Create rate limiter
limiter = RateLimiter(
    requests_per_minute=60,
    tokens_per_minute=40000,
    concurrent_requests=5
)

# Use with requests
for prompt in prompts:
    if limiter.acquire(estimated_tokens=100):
        try:
            response = client.complete(prompt)
            limiter.release(actual_tokens=response.usage.get('total_tokens', 0))
        except Exception as e:
            limiter.release()
            print(f"Error: {e}")
    else:
        print("Rate limit exceeded, waiting...")
        time.sleep(1)
```

### Async Rate Limiting

```python
from src.utils import AsyncRateLimiter
import asyncio

async def process_with_rate_limit():
    limiter = AsyncRateLimiter(requests_per_minute=60)
    
    async def process_prompt(prompt):
        if await limiter.acquire(estimated_tokens=100):
            try:
                response = await client.acomplete(prompt)
                await limiter.release(actual_tokens=response.usage.get('total_tokens', 0))
                return response
            except Exception as e:
                await limiter.release()
                raise e
        else:
            await asyncio.sleep(1)
            return await process_prompt(prompt)  # Retry
    
    tasks = [process_prompt(prompt) for prompt in prompts]
    results = await asyncio.gather(*tasks)
    return results
```

## Caching

### Memory Cache

```python
from src.utils import Cache

# Create memory cache
cache = Cache(cache_type="memory", max_size=1000, ttl=3600)

# Manual caching
def get_completion(prompt):
    cache_key = cache.create_key("completion", prompt)
    
    if cache.exists(cache_key):
        return cache.get(cache_key)
    
    response = client.complete(prompt)
    cache.set(cache_key, response, ttl=3600)
    return response

# Using decorator
@cache.cached(ttl=3600)
def cached_completion(prompt):
    return client.complete(prompt)
```

### Disk Cache

```python
# Create disk cache
cache = Cache(
    cache_type="disk",
    cache_dir="./cache",
    max_size=5000,
    ttl=7200
)

# Use with context manager
with cache.cached(ttl=3600) as cached_func:
    response = cached_func(lambda: client.complete("Expensive computation"))
```

### Redis Cache

```python
# Create Redis cache
cache = Cache(
    cache_type="redis",
    redis_url="redis://localhost:6379",
    ttl=3600
)

# Async caching
async def async_cached_completion(prompt):
    cache_key = cache.create_key("async_completion", prompt)
    
    cached = cache.get(cache_key)
    if cached:
        return cached
    
    response = await client.acomplete(prompt)
    cache.set(cache_key, response)
    return response
```

## Error Handling

### Basic Error Handling

```python
from src.handlers import ErrorHandler, GenAIError, APIError, RateLimitError

error_handler = ErrorHandler()

try:
    response = client.complete("Test prompt")
except Exception as e:
    handled_error = error_handler.handle_error(e)
    
    if isinstance(handled_error, RateLimitError):
        print(f"Rate limited. Retry after: {handled_error.retry_after}")
    elif isinstance(handled_error, APIError):
        print(f"API error from {handled_error.provider}: {handled_error.message}")
    else:
        print(f"General error: {handled_error.message}")
```

### Using Decorators

```python
from src.handlers import retry_with_backoff, handle_api_errors

@retry_with_backoff(max_retries=3, backoff_factor=2.0)
@handle_api_errors(provider="openai")
def robust_completion(prompt):
    return client.complete(prompt)

# This will automatically retry on failure and handle API errors
try:
    response = robust_completion("Test prompt")
    print(response.content)
except GenAIError as e:
    print(f"Final error after retries: {e.message}")
```

### Custom Error Handling

```python
from src.handlers import GenAIError

class CustomAnalysisError(GenAIError):
    def __init__(self, analysis_type: str, **kwargs):
        super().__init__(
            message=f"Analysis failed for type: {analysis_type}",
            error_code="ANALYSIS_FAILED",
            **kwargs
        )
        self.analysis_type = analysis_type

def analyze_text(text, analysis_type="sentiment"):
    try:
        template = manager.get_template(f"{analysis_type}_analysis")
        if not template:
            raise CustomAnalysisError(analysis_type)
        
        formatted = template.format(text=text)
        return client.complete(formatted["user"])
        
    except Exception as e:
        raise CustomAnalysisError(analysis_type, details={"original_error": str(e)})
```

## Advanced Patterns

### Circuit Breaker Pattern

```python
from src.handlers import CircuitBreaker

breaker = CircuitBreaker(
    failure_threshold=5,
    timeout=60,
    expected_exception=APIError
)

@breaker
def api_call(prompt):
    return client.complete(prompt)

# Use the protected function
try:
    response = api_call("Test prompt")
except CircuitBreakerOpen:
    print("Circuit breaker is open, service unavailable")
```

### Batch Processing

```python
import asyncio
from src.utils import AsyncRateLimiter

async def batch_process(prompts, batch_size=10):
    limiter = AsyncRateLimiter(requests_per_minute=60)
    results = []
    
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        
        async def process_single(prompt):
            await limiter.acquire()
            try:
                return await client.acomplete(prompt)
            finally:
                await limiter.release()
        
        batch_results = await asyncio.gather(
            *[process_single(prompt) for prompt in batch],
            return_exceptions=True
        )
        
        results.extend(batch_results)
        
        # Small delay between batches
        await asyncio.sleep(1)
    
    return results

# Usage
prompts = ["Prompt 1", "Prompt 2", "Prompt 3", ...]
results = asyncio.run(batch_process(prompts))
```

### Content Pipeline

```python
class ContentPipeline:
    def __init__(self, client, cache=None, rate_limiter=None):
        self.client = client
        self.cache = cache or Cache()
        self.rate_limiter = rate_limiter or RateLimiter()
        self.chain = PromptChain("content_pipeline")
        
        # Set up the pipeline
        self.chain.add_step(
            name="research",
            prompt_template="Research the topic: {topic}. Provide key facts and insights.",
            output_key="research"
        ).add_step(
            name="outline",
            prompt_template="Create an outline based on this research:\n{research}",
            output_key="outline"
        ).add_step(
            name="write",
            prompt_template="Write content based on:\nResearch: {research}\nOutline: {outline}",
            output_key="content"
        ).add_step(
            name="review",
            prompt_template="Review and improve this content:\n{content}",
            output_key="final_content"
        )
    
    def generate_content(self, topic):
        cache_key = self.cache.create_key("content_pipeline", topic)
        
        if self.cache.exists(cache_key):
            return self.cache.get(cache_key)
        
        if self.rate_limiter.acquire():
            try:
                result = self.chain.execute(
                    self.client,
                    initial_context={"topic": topic}
                )
                
                self.cache.set(cache_key, result["final_content"])
                return result["final_content"]
                
            finally:
                self.rate_limiter.release()
        else:
            raise RateLimitError("Rate limit exceeded")

# Usage
pipeline = ContentPipeline(client)
content = pipeline.generate_content("Machine Learning Applications")
```

### Token Management

```python
from src.utils import TokenCounter

def smart_completion(text, max_tokens=4000):
    counter = TokenCounter(model="gpt-4")
    
    # Check if input is too long
    token_check = counter.check_token_limit(text, include_output=1000)
    
    if not token_check["within_limit"]:
        # Truncate or split the text
        words = text.split()
        truncated_words = words[:token_check["max_input_words"]]
        text = " ".join(truncated_words)
        print(f"Input truncated to {len(truncated_words)} words")
    
    # Estimate cost
    estimate = counter.count_and_estimate(text, estimated_output_tokens=500)
    print(f"Estimated cost: ${estimate['estimated_cost']:.4f}")
    
    # Make the request
    response = client.complete(text, max_tokens=max_tokens)
    
    # Calculate actual cost
    if response.usage:
        actual_cost = counter.estimate_cost(
            response.usage.get('prompt_tokens', 0),
            response.usage.get('completion_tokens', 0)
        )
        print(f"Actual cost: ${actual_cost:.4f}")
    
    return response
```

## Best Practices

### 1. Always Use Error Handling

```python
@retry_with_backoff(max_retries=3)
@handle_api_errors(provider="openai")
def safe_completion(prompt):
    return client.complete(prompt)
```

### 2. Implement Caching for Repeated Requests

```python
@cache.cached(ttl=3600)
def cached_analysis(text):
    return client.complete(f"Analyze: {text}")
```

### 3. Use Rate Limiting for Production

```python
limiter = RateLimiter(requests_per_minute=50)  # Conservative limit

with limiter.acquire():
    response = client.complete(prompt)
```

### 4. Monitor Token Usage

```python
counter = TokenCounter(model="gpt-4")
estimate = counter.count_and_estimate(prompt)
print(f"Estimated tokens: {estimate['token_count']}")
```

### 5. Use Structured Prompts

```python
template = PromptTemplate(
    name="structured_analysis",
    system="You are an expert analyst. Provide structured responses.",
    user="""
    Analyze the following data:
    
    Data: {data}
    Analysis Type: {analysis_type}
    
    Please provide:
    1. Summary
    2. Key insights
    3. Recommendations
    """
)
```

This guide covers the main usage patterns for the GenAI Framework. For more detailed information, see the [API Reference](api_reference.md).
