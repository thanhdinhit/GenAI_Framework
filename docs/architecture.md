# Architecture Overview

The GenAI Framework is designed with modularity, scalability, and maintainability in mind. This document provides an overview of the system architecture and design principles.

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    GenAI Framework                      │
├─────────────────────────────────────────────────────────┤
│  Applications & Examples                                │
├─────────────────────────────────────────────────────────┤
│  Prompt Engineering    │  LLM Clients   │  Utilities    │
│  - Templates          │  - GPT Client   │  - Rate Limiter│
│  - Few-shot Learning  │  - Claude Client│  - Cache       │
│  - Prompt Chaining    │  - Base Client  │  - Token Counter│
├─────────────────────────────────────────────────────────┤
│  Handlers & Infrastructure                              │
│  - Error Handling     │  - Logging      │  - Config     │
├─────────────────────────────────────────────────────────┤
│  External Services                                      │
│  - OpenAI API        │  - Anthropic API│  - Redis       │
└─────────────────────────────────────────────────────────┘
```

## Core Components

### 1. LLM Clients (`src.llm`)

The LLM module provides a unified interface for different language model providers:

- **BaseLLMClient**: Abstract base class defining the common interface
- **GPTClient**: OpenAI GPT implementation with tiktoken integration
- **ClaudeClient**: Anthropic Claude implementation
- **Utils**: Common utilities for cost calculation and request formatting

**Design Principles:**
- Provider-agnostic interface
- Consistent response format
- Built-in retry logic with exponential backoff
- Async/await support
- Token counting integration

### 2. Prompt Engineering (`src.prompt_engineering`)

Advanced prompt engineering capabilities:

- **Templates**: Variable substitution and validation
- **Few-shot Learning**: Example-based learning with similarity matching
- **Chaining**: Multi-step prompt execution with context passing

**Design Principles:**
- Composable and reusable components
- Type-safe variable handling
- Flexible similarity functions
- Context preservation across chain steps

### 3. Utilities (`src.utils`)

Production-ready utilities for scalable applications:

- **Rate Limiter**: Token and request rate limiting with concurrent control
- **Cache**: Multi-backend caching (memory, disk, Redis)
- **Token Counter**: Model-specific token counting and cost estimation
- **Logger**: Structured logging with performance metrics

**Design Principles:**
- Thread-safe implementations
- Pluggable backends
- Performance monitoring
- Resource management

### 4. Error Handling (`src.handlers`)

Comprehensive error handling and recovery:

- **Custom Exceptions**: Structured error hierarchy
- **Error Handler**: Centralized error processing and logging
- **Circuit Breaker**: Failure protection for external services
- **Retry Mechanisms**: Configurable retry policies

**Design Principles:**
- Graceful degradation
- Detailed error context
- Recovery mechanisms
- Monitoring integration

## Data Flow

### Request Processing Flow

```
1. User Request
   ↓
2. Prompt Engineering (Template + Few-shot + Chain)
   ↓
3. Rate Limiting Check
   ↓
4. Cache Check
   ↓
5. LLM Client (if cache miss)
   ↓ 
6. Response Processing
   ↓
7. Cache Storage
   ↓
8. Return to User
```

### Error Handling Flow

```
1. Exception Occurs
   ↓
2. Error Handler Processing
   ↓
3. Error Classification
   ↓
4. Logging & Metrics
   ↓
5. Recovery Action (Retry/Fallback/Circuit Break)
   ↓
6. User Notification
```

## Configuration Management

The framework uses a layered configuration approach:

1. **Default Configuration**: Built-in defaults for all components
2. **YAML Files**: Environment-specific overrides
3. **Environment Variables**: Sensitive data (API keys)
4. **Runtime Parameters**: Dynamic configuration

### Configuration Files

- `model_config.yaml`: Model settings, rate limits, API configurations
- `prompt_templates.yaml`: Reusable prompt templates and examples
- `logging_config.yaml`: Logging levels, handlers, and formatters

## Extensibility

### Adding New LLM Providers

1. Inherit from `BaseLLMClient`
2. Implement required abstract methods
3. Add provider-specific configuration
4. Create corresponding tests

```python
class NewProviderClient(BaseLLMClient):
    def _setup_client(self):
        # Initialize provider SDK
        pass
    
    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        # Implementation
        pass
```

### Custom Cache Backends

1. Inherit from `BaseCache`
2. Implement required methods
3. Register with Cache factory

```python
class CustomCache(BaseCache):
    def get(self, key: str) -> Optional[Any]:
        # Implementation
        pass
```

### Custom Similarity Functions

Few-shot learning supports custom similarity functions:

```python
def custom_similarity(text1: str, text2: str) -> float:
    # Custom similarity logic
    return similarity_score

fsl.select_best_examples(
    new_input="query",
    similarity_function=custom_similarity
)
```

## Performance Considerations

### Scalability

- **Async Support**: All I/O operations support async/await
- **Connection Pooling**: Reuse HTTP connections for efficiency
- **Rate Limiting**: Prevent API quota exhaustion
- **Caching**: Reduce redundant API calls

### Memory Management

- **Streaming**: Support for streaming responses
- **Cache Eviction**: LRU and TTL-based cache cleanup
- **Resource Limits**: Configurable memory and disk limits

### Monitoring

- **Request Metrics**: Track latency, throughput, and errors
- **Cost Tracking**: Monitor token usage and API costs
- **Performance Logging**: Detailed timing and resource usage

## Security

### API Key Management

- Environment variable configuration
- No hardcoded credentials
- Secure configuration loading

### Input Validation

- Pydantic models for type safety
- Input sanitization
- Parameter validation

### Error Information

- Sanitized error messages
- No sensitive data in logs
- Structured error reporting

## Testing Strategy

### Test Categories

1. **Unit Tests**: Individual component testing
2. **Integration Tests**: Multi-component workflows
3. **API Tests**: External service integration (with mocking)
4. **Performance Tests**: Load and stress testing

### Test Infrastructure

- Pytest framework with async support
- Comprehensive mocking for external services
- Coverage reporting
- Continuous integration ready

## Deployment Considerations

### Environment Configuration

- Development, staging, and production configs
- Environment-specific rate limits
- Logging level adjustments

### Dependencies

- Minimal required dependencies
- Optional dependencies for specific features
- Version pinning for stability

### Monitoring and Observability

- Structured logging for log aggregation
- Metrics collection integration
- Health check endpoints
- Error tracking integration
