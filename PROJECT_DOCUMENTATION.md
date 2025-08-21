# GenAI Framework - Complete Project Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Core Modules](#core-modules)
5. [Configuration](#configuration)
6. [Examples & Testing](#examples--testing)
7. [Documentation](#documentation)
8. [🌐 API Server & Swagger Documentation](#-api-server--swagger-documentation)
9. [📊 Vector Database Usage Examples](#-vector-database-usage-examples)
10. [🔍 RAG (Retrieval-Augmented Generation) Usage](#-rag-retrieval-augmented-generation-usage)
11. [Installation & Usage](#installation--usage)
12. [Development Guide](#development-guide)

---

## Project Overview

**GenAI Framework** là một framework Python toàn diện được thiết kế để làm việc với các Large Language Models (LLMs) và prompt engineering. Framework cung cấp các công cụ production-ready để tích hợp nhiều provider LLM, quản lý prompts, xử lý errors, và tối ưu hóa performance.

### Key Features
- 🤖 **Multi-Provider LLM Support**: OpenAI GPT và Anthropic Claude
- 🎯 **Advanced Prompt Engineering**: Templates, few-shot learning, chaining
- 🔍 **RAG Implementation**: Retrieval-Augmented Generation với vector databases
- 📊 **Vector Search**: FAISS, ChromaDB, in-memory vector stores
- 🧠 **Embeddings**: OpenAI, SentenceTransformers với caching
- ⚡ **Production Utilities**: Rate limiting, caching, error handling
- 🌐 **REST API**: FastAPI với Swagger documentation
- 🧪 **Comprehensive Testing**: Unit tests và integration tests
- 📚 **Complete Documentation**: API reference và usage guides
- 🔧 **Developer Tools**: Interactive examples và Jupyter notebooks

---

## Architecture

### High-Level Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
├─────────────────────────────────────────────────────────────┤
│  Examples  │  Notebooks  │  Tests  │  Documentation        │
├─────────────────────────────────────────────────────────────┤
│                    Framework Core                           │
├─────────────────────────────────────────────────────────────┤
│ Prompt Engineering │  LLM Clients  │  Utilities  │ Handlers │
├─────────────────────────────────────────────────────────────┤
│                   External Services                         │
├─────────────────────────────────────────────────────────────┤
│   OpenAI API    │  Anthropic API  │  Redis  │  File System │
└─────────────────────────────────────────────────────────────┘
```

### Design Patterns
- **Abstract Factory**: BaseLLMClient cho multiple providers
- **Template Method**: PromptTemplate system
- **Observer**: Error handling và logging
- **Circuit Breaker**: API failure protection
- **Decorator**: Retry logic và error handling

### System Architecture Workflow

#### 1. Request Processing Flow
```
User Request → Rate Limiter → Cache Check → LLM Client → API Provider
     ↓              ↓            ↓            ↓           ↓
Error Handler ← Token Counter ← Response ← Processing ← Response
     ↓              ↓            ↓            ↓           ↓
Logging ← Metrics Collection ← Cache Store ← Format ← Return to User
```

#### 2. Component Interaction Model
```mermaid
graph TD
    A[Application Layer] --> B[Framework Core]
    B --> C[LLM Clients]
    B --> D[Prompt Engineering]
    B --> E[Utilities]
    B --> F[Error Handlers]
    
    C --> G[OpenAI API]
    C --> H[Anthropic API]
    
    E --> I[Rate Limiter]
    E --> J[Cache System]
    E --> K[Token Counter]
    E --> L[Logger]
    
    F --> M[Circuit Breaker]
    F --> N[Retry Logic]
    F --> O[Error Recovery]
```

#### 3. Data Flow Architecture
**Inbound Request Flow**:
1. **Authentication**: API key validation
2. **Rate Limiting**: Check request quotas
3. **Input Processing**: Sanitize và validate input
4. **Cache Lookup**: Check for cached responses
5. **Prompt Engineering**: Apply templates/chains/few-shot
6. **Token Estimation**: Calculate token costs
7. **LLM Selection**: Choose appropriate model
8. **API Call**: Execute với retry logic
9. **Response Processing**: Parse và format response
10. **Cache Storage**: Store successful responses
11. **Logging**: Record metrics và events
12. **Return**: Formatted response to user

**Error Handling Flow**:
1. **Error Detection**: Catch exceptions at each layer
2. **Classification**: Determine error type và severity
3. **Circuit Breaker**: Check if service should be disabled
4. **Retry Logic**: Attempt recovery with backoff
5. **Fallback**: Use alternative providers if available
6. **Logging**: Record error details và context
7. **User Notification**: Return appropriate error message

#### 4. Concurrency Model
```
┌─────────────────────────────────────────────────────────┐
│                    Thread Pool                          │
├─────────────────────────────────────────────────────────┤
│  Request 1  │  Request 2  │  Request 3  │  Request N   │
├─────────────────────────────────────────────────────────┤
│                  Async Event Loop                       │
├─────────────────────────────────────────────────────────┤
│  Rate Limiter │  Cache Ops  │  API Calls │  Logging    │
├─────────────────────────────────────────────────────────┤
│                  Connection Pool                        │
└─────────────────────────────────────────────────────────┘
```

#### 5. State Management
- **Stateless Design**: Each request is independent
- **Session State**: Optional conversation history
- **Cache State**: Distributed caching for responses
- **Rate Limit State**: Per-client quota tracking
- **Circuit Breaker State**: Service health monitoring

---

## Project Structure

```
GenAI/
├── 📁 src/                          # Core framework source code
│   ├── 📁 llm/                     # LLM client implementations
│   ├── 📁 prompt_engineering/      # Prompt engineering tools
│   ├── 📁 utils/                   # Utility modules
│   ├── 📁 handlers/                # Error and event handlers
│   └── 📁 rag/                     # RAG implementation
├── 📁 config/                      # Configuration files
├── 📁 tests/                       # Test suites
├── 📁 examples/                    # Example scripts
├── 📁 notebooks/                   # Jupyter notebooks
├── 📁 docs/                        # Documentation
├── 📁 scripts/                     # Management scripts
├── main.py                         # Main entry point
├── api_server.py                   # FastAPI server với Swagger
├── requirements.txt                # Dependencies
├── setup.py                        # Package setup
├── README.md                       # Project overview
└── [other config files]            # Various configuration files
```

---

## System Operation & Architecture Deep Dive

### 🔄 Core System Operations

#### Request Lifecycle Management
**1. Initialization Phase**:
```python
# System startup sequence
1. Load configuration (YAML files)
2. Initialize logging system
3. Setup cache backend (Memory/Disk/Redis)
4. Initialize rate limiters
5. Validate API keys
6. Setup error handlers
7. Load prompt templates
8. Initialize LLM clients
```

**2. Request Processing Phase**:
```python
# Per-request processing flow
def process_request(user_input, **kwargs):
    try:
        # Step 1: Input validation & sanitization
        validated_input = sanitize_input(user_input)
        
        # Step 2: Rate limiting check
        if not rate_limiter.can_make_request():
            raise RateLimitError("Too many requests")
        
        # Step 3: Cache lookup
        cache_key = generate_cache_key(validated_input, **kwargs)
        cached_response = cache.get(cache_key)
        if cached_response:
            return cached_response
        
        # Step 4: Token estimation & cost calculation
        estimated_tokens = token_counter.count_tokens(validated_input)
        estimated_cost = calculate_cost(estimated_tokens)
        
        # Step 5: Prompt engineering
        if template_name:
            prompt = template_manager.format_prompt(template_name, **kwargs)
        elif few_shot_examples:
            prompt = few_shot_learner.create_prompt(validated_input)
        elif chain_steps:
            prompt = prompt_chain.execute(validated_input)
        else:
            prompt = validated_input
        
        # Step 6: LLM client selection & execution
        client = select_best_client(model_preference, availability)
        response = client.complete(prompt, **kwargs)
        
        # Step 7: Response processing
        processed_response = process_response(response)
        
        # Step 8: Cache storage
        cache.set(cache_key, processed_response, ttl=3600)
        
        # Step 9: Metrics & logging
        log_request_metrics(estimated_tokens, response.usage, duration)
        
        return processed_response
        
    except Exception as e:
        return error_handler.handle_error(e, context={'input': user_input})
```

#### Multi-Provider Load Balancing
```python
class ProviderManager:
    """Manages multiple LLM providers with load balancing"""
    
    def __init__(self):
        self.providers = {
            'openai': GPTClient(),
            'anthropic': ClaudeClient()
        }
        self.health_status = {}
        self.circuit_breakers = {}
    
    def select_provider(self, preferences=None):
        """Smart provider selection based on:
        - Health status
        - Rate limits
        - Cost optimization
        - Response time
        - Model capabilities
        """
        available_providers = self.get_healthy_providers()
        
        if preferences:
            # User specified preferences
            preferred = [p for p in preferences if p in available_providers]
            if preferred:
                return self.load_balance(preferred)
        
        # Automatic selection based on metrics
        return self.optimize_selection(available_providers)
    
    def get_healthy_providers(self):
        """Check circuit breaker status"""
        healthy = []
        for name, provider in self.providers.items():
            if self.circuit_breakers[name].state != 'open':
                healthy.append(name)
        return healthy
```

### 🧠 Intelligent Caching Strategy

#### Multi-Level Caching Architecture
```python
class IntelligentCache:
    """Hierarchical caching with different strategies"""
    
    def __init__(self):
        self.l1_cache = MemoryCache(max_size=1000)  # Fast access
        self.l2_cache = DiskCache(max_size=10000)   # Persistent
        self.l3_cache = RedisCache()                # Distributed
        
    def get(self, key):
        """Cache lookup with hierarchical fallback"""
        # L1: Memory cache (fastest)
        result = self.l1_cache.get(key)
        if result:
            self.record_hit('l1')
            return result
        
        # L2: Disk cache (medium speed)
        result = self.l2_cache.get(key)
        if result:
            self.l1_cache.set(key, result)  # Promote to L1
            self.record_hit('l2')
            return result
        
        # L3: Redis cache (shared)
        result = self.l3_cache.get(key)
        if result:
            self.l1_cache.set(key, result)  # Promote to L1
            self.l2_cache.set(key, result)  # Store in L2
            self.record_hit('l3')
            return result
        
        return None
    
    def set(self, key, value, ttl=3600):
        """Store in all cache levels with appropriate TTL"""
        self.l1_cache.set(key, value, ttl=min(ttl, 300))  # Short TTL
        self.l2_cache.set(key, value, ttl=ttl)            # Full TTL
        self.l3_cache.set(key, value, ttl=ttl*2)          # Extended TTL
```

#### Cache Key Generation Strategy
```python
def generate_intelligent_cache_key(prompt, model, **kwargs):
    """Generate semantic cache keys for better hit rates"""
    
    # Normalize prompt for semantic similarity
    normalized_prompt = normalize_prompt(prompt)
    
    # Extract semantic features
    semantic_hash = get_semantic_hash(normalized_prompt)
    
    # Model-specific parameters
    model_params = {
        'model': model,
        'temperature': kwargs.get('temperature', 0.7),
        'max_tokens': kwargs.get('max_tokens', 1024)
    }
    
    # Create hierarchical key
    cache_key = f"{semantic_hash}:{hash(frozenset(model_params.items()))}"
    
    return cache_key

def normalize_prompt(prompt):
    """Normalize prompts for better cache hits"""
    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', prompt.strip())
    
    # Handle common variations
    normalized = normalized.replace('please ', '')
    normalized = normalized.replace('could you ', '')
    
    return normalized.lower()
```

### ⚡ Advanced Rate Limiting & Throttling

#### Adaptive Rate Limiting
```python
class AdaptiveRateLimiter:
    """Rate limiter that adapts based on system load and API responses"""
    
    def __init__(self):
        self.base_limits = {'requests_per_minute': 60, 'tokens_per_minute': 40000}
        self.current_limits = self.base_limits.copy()
        self.success_rate = 1.0
        self.avg_response_time = 0.0
        self.adaptation_window = 300  # 5 minutes
        
    def adapt_limits(self):
        """Dynamically adjust limits based on performance metrics"""
        
        # Increase limits if performance is good
        if self.success_rate > 0.95 and self.avg_response_time < 2.0:
            self.current_limits['requests_per_minute'] *= 1.1
            self.current_limits['tokens_per_minute'] *= 1.1
            
        # Decrease limits if experiencing issues
        elif self.success_rate < 0.80 or self.avg_response_time > 5.0:
            self.current_limits['requests_per_minute'] *= 0.8
            self.current_limits['tokens_per_minute'] *= 0.8
            
        # Ensure limits don't exceed safe boundaries
        self.current_limits['requests_per_minute'] = min(
            self.current_limits['requests_per_minute'], 
            self.base_limits['requests_per_minute'] * 2
        )
    
    def should_throttle_request(self, estimated_tokens):
        """Intelligent throttling based on multiple factors"""
        
        # Check basic rate limits
        if not self.within_rate_limits(estimated_tokens):
            return True, "Rate limit exceeded"
        
        # Check system load
        if self.get_system_load() > 0.8:
            return True, "High system load"
        
        # Check API provider status
        if self.get_provider_health() < 0.9:
            return True, "Provider degraded performance"
        
        return False, None
```

### 🔧 Error Recovery & Resilience

#### Comprehensive Error Recovery System
```python
class ErrorRecoveryManager:
    """Manages error recovery strategies across the system"""
    
    def __init__(self):
        self.recovery_strategies = {
            'rate_limit': self.handle_rate_limit_error,
            'api_error': self.handle_api_error,
            'network_error': self.handle_network_error,
            'timeout': self.handle_timeout_error
        }
        self.fallback_providers = ['openai', 'anthropic']
        
    async def execute_with_recovery(self, operation, max_retries=3):
        """Execute operation with comprehensive error recovery"""
        
        last_error = None
        
        for attempt in range(max_retries + 1):
            try:
                # Try primary operation
                return await operation()
                
            except Exception as e:
                last_error = e
                error_type = self.classify_error(e)
                
                # Apply appropriate recovery strategy
                recovery_action = self.recovery_strategies.get(error_type)
                if recovery_action:
                    recovery_result = await recovery_action(e, attempt)
                    
                    if recovery_result.should_retry:
                        await asyncio.sleep(recovery_result.delay)
                        continue
                    elif recovery_result.use_fallback:
                        return await self.execute_fallback(operation)
                
                # If no recovery possible, re-raise
                if attempt == max_retries:
                    raise last_error
    
    async def handle_rate_limit_error(self, error, attempt):
        """Handle rate limit errors with exponential backoff"""
        retry_after = getattr(error, 'retry_after', None) or (2 ** attempt)
        
        return RecoveryAction(
            should_retry=True,
            delay=min(retry_after, 60),  # Cap at 60 seconds
            use_fallback=attempt > 2
        )
    
    async def execute_fallback(self, original_operation):
        """Execute operation with fallback provider"""
        # Switch to alternative provider
        original_provider = self.get_current_provider()
        
        for fallback_provider in self.fallback_providers:
            if fallback_provider != original_provider:
                try:
                    self.switch_provider(fallback_provider)
                    result = await original_operation()
                    return result
                except Exception as e:
                    self.log_fallback_failure(fallback_provider, e)
                    continue
        
        raise Exception("All fallback providers failed")
```

### 📊 Real-time Monitoring & Analytics

#### Performance Metrics Collection
```python
class PerformanceMonitor:
    """Real-time performance monitoring and analytics"""
    
    def __init__(self):
        self.metrics = {
            'requests_per_second': TimeSeries(),
            'response_time': Histogram(),
            'error_rate': Counter(),
            'cache_hit_rate': Gauge(),
            'token_usage': Counter(),
            'cost_tracking': Counter()
        }
        
    def record_request(self, request_data):
        """Record comprehensive request metrics"""
        
        start_time = time.time()
        
        try:
            # Process request
            response = self.process_request(request_data)
            
            # Record success metrics
            duration = time.time() - start_time
            self.metrics['requests_per_second'].increment()
            self.metrics['response_time'].observe(duration)
            self.metrics['token_usage'].increment(response.token_count)
            self.metrics['cost_tracking'].increment(response.cost)
            
            return response
            
        except Exception as e:
            # Record error metrics
            self.metrics['error_rate'].increment()
            self.record_error_details(e, request_data)
            raise
    
    def get_real_time_dashboard(self):
        """Generate real-time dashboard data"""
        return {
            'current_rps': self.metrics['requests_per_second'].current(),
            'avg_response_time': self.metrics['response_time'].avg(),
            'error_rate': self.metrics['error_rate'].rate(),
            'cache_efficiency': self.metrics['cache_hit_rate'].value(),
            'tokens_per_hour': self.metrics['token_usage'].rate() * 3600,
            'hourly_cost': self.metrics['cost_tracking'].rate() * 3600,
            'system_health': self.calculate_health_score()
        }
```

### 🔄 Auto-scaling & Load Management

#### Dynamic Resource Management
```python
class AutoScaler:
    """Automatically scale resources based on demand"""
    
    def __init__(self):
        self.min_workers = 2
        self.max_workers = 20
        self.current_workers = self.min_workers
        self.scaling_metrics = {}
        
    def monitor_and_scale(self):
        """Continuous monitoring and scaling decisions"""
        
        while True:
            metrics = self.collect_metrics()
            scaling_decision = self.evaluate_scaling_need(metrics)
            
            if scaling_decision.should_scale_up:
                self.scale_up(scaling_decision.target_workers)
            elif scaling_decision.should_scale_down:
                self.scale_down(scaling_decision.target_workers)
            
            time.sleep(30)  # Check every 30 seconds
    
    def evaluate_scaling_need(self, metrics):
        """Intelligent scaling decisions based on multiple factors"""
        
        # CPU utilization
        cpu_pressure = metrics['cpu_usage'] > 70
        
        # Queue length
        queue_pressure = metrics['queue_length'] > self.current_workers * 2
        
        # Response time
        latency_pressure = metrics['avg_response_time'] > 5.0
        
        # Request rate
        high_demand = metrics['requests_per_second'] > self.current_workers * 10
        
        # Scale up decision
        if any([cpu_pressure, queue_pressure, latency_pressure, high_demand]):
            target_workers = min(self.current_workers * 2, self.max_workers)
            return ScalingDecision(should_scale_up=True, target_workers=target_workers)
        
        # Scale down decision (more conservative)
        if (metrics['cpu_usage'] < 30 and 
            metrics['queue_length'] == 0 and 
            metrics['requests_per_second'] < self.current_workers * 2):
            target_workers = max(self.current_workers // 2, self.min_workers)
            return ScalingDecision(should_scale_down=True, target_workers=target_workers)
        
        return ScalingDecision()
```

---

## Core Modules

### 🤖 LLM Module (`src/llm/`)

#### `base.py` - Abstract Base Client
**Chức năng**: Định nghĩa interface chung cho tất cả LLM clients

**Classes & Functions**:
- `LLMMessage(BaseModel)`: Data model cho messages
  - `role: str` - Role của message (user/assistant/system)
  - `content: str` - Nội dung message
  - `metadata: Optional[Dict]` - Metadata bổ sung

- `LLMResponse(BaseModel)`: Data model cho responses
  - `content: str` - Nội dung response
  - `model: str` - Model được sử dụng
  - `usage: Optional[Dict]` - Thông tin token usage
  - `metadata: Optional[Dict]` - Metadata bổ sung

- `BaseLLMClient(ABC)`: Abstract base class
  - `__init__(api_key, model, **kwargs)` - Khởi tạo client
  - `complete(prompt, **kwargs)` - Text completion
  - `acomplete(prompt, **kwargs)` - Async text completion
  - `chat(messages, **kwargs)` - Chat completion
  - `achat(messages, **kwargs)` - Async chat completion
  - `stream_complete(prompt, **kwargs)` - Streaming completion
  - `stream_chat(messages, **kwargs)` - Streaming chat
  - `count_tokens(text)` - Đếm tokens
  - `get_model_info()` - Thông tin model

#### `gpt_client.py` - OpenAI GPT Client
**Chức năng**: Implementation cho OpenAI GPT models

**Classes & Functions**:
- `GPTClient(BaseLLMClient)`: OpenAI GPT implementation
  - `__init__()` - Khởi tạo với OpenAI API key
  - `complete()` - GPT text completion với retry logic
  - `acomplete()` - Async GPT completion
  - `chat()` - GPT chat với message history
  - `achat()` - Async GPT chat
  - `stream_complete()` - Streaming GPT completion
  - `stream_chat()` - Streaming GPT chat
  - `count_tokens()` - Token counting với tiktoken
  - `get_model_info()` - GPT model information
  - `_prepare_messages()` - Format messages cho OpenAI API
  - `_handle_response()` - Xử lý OpenAI response

#### `claude_client.py` - Anthropic Claude Client
**Chức năng**: Implementation cho Anthropic Claude models

**Classes & Functions**:
- `ClaudeClient(BaseLLMClient)`: Anthropic Claude implementation
  - `__init__()` - Khởi tạo với Anthropic API key
  - `complete()` - Claude text completion
  - `acomplete()` - Async Claude completion
  - `chat()` - Claude chat với system messages
  - `achat()` - Async Claude chat
  - `stream_complete()` - Streaming Claude completion
  - `stream_chat()` - Streaming Claude chat
  - `count_tokens()` - Estimate token count
  - `get_model_info()` - Claude model information
  - `_prepare_messages()` - Format messages cho Claude API
  - `_handle_response()` - Xử lý Claude response

#### `utils.py` - LLM Utilities
**Chức năng**: Utility functions cho LLM operations

**Functions**:
- `estimate_tokens(text, model)` - Estimate token count
- `calculate_cost(tokens, model, operation)` - Tính cost
- `validate_api_key(provider, key)` - Validate API keys
- `get_model_limits(model)` - Model limits và capabilities
- `format_system_message(content)` - Format system messages

---

### 🎯 Prompt Engineering Module (`src/prompt_engineering/`)

#### `templates.py` - Prompt Template System
**Chức năng**: Quản lý và sử dụng prompt templates

**Classes & Functions**:
- `PromptTemplate`: Template cho prompts với variable substitution
  - `__init__(name, system, user, metadata)` - Khởi tạo template
  - `format(**kwargs)` - Format template với variables
  - `get_variables()` - Lấy danh sách variables
  - `validate_variables(**kwargs)` - Validate required variables
  - `to_dict()` - Convert to dictionary
  - `from_dict(data)` - Create từ dictionary

- `PromptManager`: Quản lý collection của templates
  - `__init__(template_file)` - Khởi tạo với file templates
  - `load_templates(file)` - Load templates từ YAML
  - `add_template(template)` - Thêm template mới
  - `get_template(name)` - Lấy template theo tên
  - `remove_template(name)` - Xóa template
  - `list_templates()` - List tất cả templates
  - `search_templates(keyword)` - Tìm kiếm templates
  - `export_templates(file)` - Export templates ra file
  - `get_template_info(name)` - Thông tin chi tiết template

#### `few_shot.py` - Few-Shot Learning
**Chức năng**: Implementation few-shot learning cho prompts

**Classes & Functions**:
- `Example`: Data model cho examples
  - `input_text: str` - Input example
  - `output_text: str` - Expected output
  - `metadata: Optional[Dict]` - Additional metadata

- `FewShotLearning`: Few-shot learning implementation
  - `__init__(examples)` - Khởi tạo với examples
  - `add_example(input, output, metadata)` - Thêm example
  - `remove_example(index)` - Xóa example
  - `get_examples_text()` - Format examples thành text
  - `create_few_shot_prompt()` - Tạo prompt với examples
  - `select_best_examples()` - Chọn examples phù hợp nhất
  - `create_adaptive_prompt()` - Adaptive prompt với similarity
  - `evaluate_examples()` - Đánh giá quality của examples
  - `export_examples()` - Export examples
  - `import_examples()` - Import examples
  - `get_statistics()` - Statistics về examples

#### `chainer.py` - Prompt Chaining
**Chức năng**: Multi-step prompt chaining workflows

**Classes & Functions**:
- `ChainStep`: Data model cho chain step
  - `name: str` - Tên step
  - `prompt_template: str` - Template cho step
  - `required_inputs: List[str]` - Required inputs
  - `output_key: str` - Key cho output
  - `condition: Optional[Callable]` - Condition để execute

- `PromptChain`: Multi-step prompt chain
  - `__init__(name, description)` - Khởi tạo chain
  - `add_step()` - Thêm step vào chain
  - `set_context(**kwargs)` - Set context variables
  - `execute(client, context)` - Execute chain
  - `aexecute(client, context)` - Async execute chain
  - `get_execution_summary()` - Summary của execution
  - `reset()` - Reset chain state
  - `to_dict()` - Convert to dictionary
  - `from_dict(data)` - Create từ dictionary

---

### ⚡ Utils Module (`src/utils/`)

#### `cache.py` - Caching System
**Chức năng**: Multi-backend caching cho LLM responses

**Classes & Functions**:
- `BaseCache(ABC)`: Abstract cache interface
  - `get(key)` - Lấy value từ cache
  - `set(key, value, ttl)` - Set value vào cache
  - `delete(key)` - Xóa key
  - `clear()` - Clear toàn bộ cache
  - `exists(key)` - Check key existence

- `MemoryCache(BaseCache)`: In-memory cache
  - `__init__(max_size, ttl)` - Khởi tạo với size limit
  - `_cleanup_expired()` - Cleanup expired entries
  - `get_stats()` - Cache statistics

- `DiskCache(BaseCache)`: Disk-based cache
  - `__init__(cache_dir, max_size)` - Khởi tạo với directory
  - `_ensure_cache_dir()` - Ensure cache directory exists
  - `_get_cache_file(key)` - Get cache file path

- `RedisCache(BaseCache)`: Redis-based cache
  - `__init__(redis_url, **kwargs)` - Khởi tạo Redis connection
  - `_connect()` - Connect to Redis
  - `_serialize(value)` - Serialize value
  - `_deserialize(data)` - Deserialize data

- `Cache`: Factory class cho cache backends
  - `__init__(cache_type, **kwargs)` - Create cache instance
  - `create_key(*args, **kwargs)` - Create cache key
  - `get_or_set(key, factory, ttl)` - Get hoặc set with factory
  - `cached(ttl, key_func)` - Decorator cho caching

#### `embeddings.py` - Embedding & Text Processing
**Chức năng**: Text embedding generation và similarity search

**Classes & Functions**:
- `BaseEmbedding(ABC)`: Abstract embedding interface
  - `embed_text(text)` - Generate single embedding
  - `embed_texts(texts)` - Generate multiple embeddings
  - `get_embedding_dimension()` - Get embedding dimension

- `OpenAIEmbedding(BaseEmbedding)`: OpenAI embeddings
  - `__init__(api_key, model)` - Initialize với OpenAI model
  - `embed_text()` - OpenAI text embedding
  - `embed_texts()` - Batch OpenAI embeddings

- `SentenceTransformerEmbedding(BaseEmbedding)`: Local embeddings
  - `__init__(model_name, device)` - Initialize transformer model
  - `embed_text()` - Local embedding generation
  - `embed_texts()` - Batch local embeddings

- `CachedEmbedding`: Caching wrapper
  - `__init__(embedding_model, cache_dir)` - Cached embedding wrapper
  - `embed_text()` - Embedding với caching
  - `_load_from_cache()` - Load từ cache
  - `_save_to_cache()` - Save vào cache
  - `clear_cache()` - Clear embedding cache

- `EmbeddingManager`: Manager cho embedding providers
  - `__init__(provider, **kwargs)` - Initialize provider
  - `embed_documents()` - Batch document embedding
  - `compute_similarity()` - Cosine similarity calculation
  - `find_most_similar()` - Find top-k similar embeddings

- `TextSplitter`: Document chunking
  - `__init__(chunk_size, chunk_overlap)` - Initialize splitter
  - `split_text()` - Split text into chunks
  - `split_documents()` - Split multiple documents

#### `vector_store.py` - Vector Database Management
**Chức năng**: Vector storage và similarity search

**Classes & Functions**:
- `VectorDocument`: Document với embedding
  - `id: str` - Document ID
  - `content: str` - Document content
  - `embedding: List[float]` - Vector embedding
  - `metadata: Dict` - Document metadata

- `BaseVectorStore(ABC)`: Abstract vector store
  - `add_documents(documents)` - Add documents
  - `search(query_embedding, k, filters)` - Similarity search
  - `delete_documents(ids)` - Delete documents
  - `get_document(id)` - Get single document
  - `update_document(document)` - Update document
  - `count()` - Total document count

- `InMemoryVectorStore(BaseVectorStore)`: In-memory store
  - `__init__(embedding_dim)` - Initialize với dimension
  - `search()` - Cosine similarity search
  - `save_to_disk()` - Persist to disk
  - `load_from_disk()` - Load from disk

- `FAISSVectorStore(BaseVectorStore)`: FAISS-based store
  - `__init__(embedding_dim, index_type)` - FAISS index setup
  - `search()` - High-performance search
  - `save_index()` - Save FAISS index
  - `load_index()` - Load FAISS index

- `ChromaVectorStore(BaseVectorStore)`: ChromaDB store
  - `__init__(collection_name, persist_directory)` - ChromaDB setup
  - `search()` - ChromaDB query
  - Native metadata filtering

- `VectorStoreManager`: Vector store factory
  - `__init__(store_type, **kwargs)` - Create store instance
  - `add_texts()` - Add texts với embeddings
  - `similarity_search()` - Search interface
  - `get_stats()` - Store statistics

#### `rate_limiter.py` - Rate Limiting
**Chức năng**: API rate limiting để tránh vượt quota

**Classes & Functions**:
- `RateLimiter`: Sync rate limiter
  - `__init__(requests_per_minute, tokens_per_minute, concurrent_requests)` - Khởi tạo limits
  - `can_make_request(estimated_tokens)` - Check if request allowed
  - `acquire(estimated_tokens, timeout)` - Acquire permission
  - `release(actual_tokens)` - Release permission
  - `get_status()` - Current status
  - `_cleanup_old_requests()` - Cleanup old request records
  - `_wait_for_availability()` - Wait for available slot

- `AsyncRateLimiter`: Async rate limiter
  - `__init__()` - Similar to RateLimiter but async
  - `can_make_request()` - Async check
  - `acquire()` - Async acquire
  - `release()` - Async release
  - `get_status()` - Async status

#### `token_counter.py` - Token Counting & Cost Estimation
**Chức năng**: Token counting và cost calculation

**Classes & Functions**:
- `TokenCounter`: Universal token counter
  - `__init__(model)` - Khởi tạo với model
  - `count_tokens(text)` - Count tokens in text
  - `count_tokens_from_messages(messages)` - Count tokens in messages
  - `estimate_cost(input_tokens, output_tokens)` - Estimate cost
  - `count_and_estimate(text, estimated_output)` - Count và estimate
  - `count_messages_and_estimate(messages, estimated_output)` - Messages count và estimate
  - `get_model_limits()` - Model limits
  - `check_token_limit(text, include_output)` - Check if within limits

- `OpenAITokenCounter`: OpenAI-specific counter
  - `__init__(model)` - Khởi tạo với OpenAI model
  - `_get_encoding()` - Get tiktoken encoding
  - `_count_message_tokens()` - Count tokens in messages

- `ClaudeTokenCounter`: Claude-specific counter
  - `__init__(model)` - Khởi tạo với Claude model
  - `_estimate_tokens()` - Estimate tokens (approximation)

#### `logger.py` - Logging Utilities
**Chức năng**: Structured logging cho framework

**Functions**:
- `setup_logger(config_file, log_level, log_file, console_output)` - Setup logger
- `get_logger(name)` - Get configured logger
- `configure_logging(config)` - Configure từ dictionary

**Classes**:
- `RequestLogger`: Log API requests
  - `log_request()` - Log request details
  - `log_cache_hit()` - Log cache hits
  - `log_rate_limit()` - Log rate limit events

- `PerformanceLogger`: Log performance metrics
  - `log_timing()` - Log operation timing
  - `log_memory_usage()` - Log memory usage

- `SecurityLogger`: Log security events
  - `log_api_key_validation()` - Log key validation
  - `log_input_sanitization()` - Log input sanitization
  - `log_suspicious_activity()` - Log suspicious activities

---

### 🔍 RAG Module (`src/rag/`)

#### `__init__.py` - Retrieval-Augmented Generation
**Chức năng**: Complete RAG implementation với vector search

**Classes & Functions**:
- `RAGConfig`: Configuration cho RAG system
  - `embedding_provider: str` - Embedding provider
  - `vector_store_type: str` - Vector store type
  - `chunk_size: int` - Text chunk size
  - `top_k_retrieval: int` - Top-K documents
  - `similarity_threshold: float` - Similarity cutoff

- `RAGContext`: Retrieved context data
  - `documents: List[VectorDocument]` - Retrieved documents
  - `scores: List[float]` - Similarity scores
  - `query: str` - Original query
  - `total_found: int` - Total matches

- `RAGSystem`: Main RAG implementation
  - `__init__(config)` - Initialize RAG với config
  - `add_documents(documents, metadatas)` - Add documents to knowledge base
  - `retrieve_context(query, filters)` - Retrieve relevant context
  - `format_context(rag_context)` - Format context for LLM
  - `generate_response(query, llm_client)` - Generate RAG response
  - `chat_with_rag(messages, llm_client)` - RAG-enhanced chat
  - `update_document(doc_id, content)` - Update existing document
  - `delete_documents(doc_ids)` - Delete documents
  - `get_stats()` - RAG system statistics

- `MultiModalRAG(RAGSystem)`: Extended RAG cho multi-modal
  - `add_typed_documents(documents)` - Add documents với type info
  - `search_by_type(query, doc_types)` - Search specific document types

**Factory Functions**:
- `create_rag_system(provider, store_type)` - Create configured RAG system

---

### 🛡️ Handlers Module (`src/handlers/`)

#### `error_handler.py` - Error Handling
**Chức năng**: Comprehensive error handling và recovery

**Exception Classes**:
- `GenAIError(Exception)`: Base exception
  - `__init__(message, error_code, details)` - Khởi tạo error
  - `to_dict()` - Convert to dictionary
  - `timestamp` - Error timestamp

- `APIError(GenAIError)`: API-related errors
  - `provider: str` - API provider name
  - `status_code: Optional[int]` - HTTP status code

- `RateLimitError(APIError)`: Rate limit exceeded
  - `retry_after: Optional[float]` - Seconds to wait

- `TokenLimitError(GenAIError)`: Token limit exceeded
  - `token_count: int` - Actual token count
  - `limit: int` - Token limit

- `ConfigurationError(GenAIError)`: Configuration errors
  - `config_key: Optional[str]` - Config key causing error

- `CacheError(GenAIError)`: Cache-related errors
  - `cache_type: Optional[str]` - Type of cache

**Error Handler Classes**:
- `ErrorHandler`: Centralized error handling
  - `__init__(logger_name)` - Khởi tạo với logger
  - `handle_error(error, context)` - Handle general errors
  - `handle_api_error(error, provider, context)` - Handle API errors
  - `get_error_stats()` - Error statistics
  - `reset_stats()` - Reset error counts

**Decorators**:
- `retry_with_backoff()`: Retry với exponential backoff
  - `max_retries` - Maximum retry attempts
  - `backoff_factor` - Backoff multiplier
  - `initial_delay` - Initial delay
  - `max_delay` - Maximum delay

- `handle_api_errors()`: Handle API errors
  - `provider` - API provider name
  - `error_handler` - Error handler instance

**Circuit Breaker**:
- `CircuitBreaker`: Circuit breaker pattern
  - `__init__(failure_threshold, timeout, expected_exception)` - Khởi tạo
  - `call(func, *args, **kwargs)` - Call function with protection
  - `_on_success()` - Handle success
  - `_on_failure()` - Handle failure

---

## Configuration

### 📁 config/

#### `model_config.yaml` - Model Configuration
**Chức năng**: Cấu hình cho các LLM models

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

#### `logging_config.yaml` - Logging Configuration
**Chức năng**: Cấu hình logging system

```yaml
version: 1
disable_existing_loggers: false

formatters:
  standard:
    format: '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
  detailed:
    format: '%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s'

handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    formatter: standard
    
  file:
    class: logging.FileHandler
    level: DEBUG
    formatter: detailed
    filename: logs/genai.log

loggers:
  genai:
    level: DEBUG
    handlers: [console, file]
    propagate: false
```

#### `prompt_templates.yaml` - Prompt Templates
**Chức năng**: Predefined prompt templates

```yaml
templates:
  summarizer:
    name: "Text Summarizer"
    system: "You are a helpful assistant that summarizes text."
    user: "Summarize the following text:\n\n{text}\n\nSummary:"
    
  code_explainer:
    name: "Code Explainer"
    system: "You are a programming tutor."
    user: "Explain this {language} code:\n\n```{language}\n{code}\n```"
    
  sentiment_analyzer:
    name: "Sentiment Analyzer"
    system: "You analyze sentiment in text."
    user: "Analyze sentiment: {text}\nSentiment (positive/negative/neutral):"
```

---

## Examples & Testing

### 📁 examples/

#### `basic_completion.py` - Basic Usage Examples
**Chức năng**: Demonstrate basic LLM usage

**Functions**:
- `setup_clients()` - Initialize LLM clients
- `basic_completion_example()` - Basic text completion
- `chat_example()` - Chat interface example
- `token_counting_example()` - Token counting demo
- `streaming_example()` - Streaming responses
- `compare_models()` - Model comparison
- `main()` - Run all examples

#### `chat_session.py` - Interactive Chat
**Chức năng**: Interactive chat session với history

**Classes & Functions**:
- `ChatSession`: Interactive chat session
  - `__init__(client, system_message, max_history)` - Khởi tạo session
  - `add_user_message()` - Add user message
  - `add_assistant_message()` - Add assistant response
  - `get_response()` - Get LLM response
  - `get_response_async()` - Async response
  - `get_conversation_summary()` - Conversation stats
  - `export_conversation()` - Export to file

- `setup_client()` - Setup LLM client
- `interactive_chat()` - Interactive chat loop
- `async_chat_demo()` - Async chat demo
- `cached_chat_demo()` - Chat với caching
- `main()` - Main entry point

#### `chain_prompts.py` - Prompt Chaining Examples
**Chức năng**: Multi-step prompt workflows

**Functions**:
- `setup_client()` - Setup LLM client
- `blog_post_chain_example()` - Blog post generation chain
- `content_analysis_chain_example()` - Content analysis chain
- `conditional_chain_example()` - Conditional execution
- `async_chain_example()` - Async chain execution
- `main()` - Run chain examples

### 📁 tests/

#### `test_llm.py` - LLM Client Tests
**Chức năng**: Test LLM client implementations

**Test Classes**:
- `TestLLMMessage`: Test message data model
- `TestLLMResponse`: Test response data model  
- `TestBaseLLMClient`: Test abstract base client
- `TestGPTClient`: Test GPT client implementation
- `TestClaudeClient`: Test Claude client implementation

#### `test_prompt_engineering.py` - Prompt Engineering Tests
**Chức năng**: Test prompt engineering tools

**Test Classes**:
- `TestPromptTemplate`: Test template system
- `TestPromptManager`: Test template manager
- `TestFewShotLearning`: Test few-shot learning
- `TestPromptChain`: Test prompt chaining

#### `test_utils.py` - Utilities Tests
**Chức năng**: Test utility modules

**Test Classes**:
- `TestCache`: Test caching system
- `TestRateLimiter`: Test rate limiting
- `TestTokenCounter`: Test token counting
- `TestLogger`: Test logging utilities

### 📁 notebooks/

#### `prompt_testing.ipynb` - Interactive Prompt Testing
**Chức năng**: Interactive notebook cho prompt testing và optimization

**Sections**:
1. **Setup**: Environment setup và imports
2. **Basic Prompt Testing**: Test prompts across models
3. **Template Testing**: Test prompt templates
4. **Few-Shot Learning**: Test few-shot examples
5. **Prompt Chaining**: Test multi-step chains
6. **Performance Comparison**: Analyze model performance
7. **Token Usage Analysis**: Analyze token consumption
8. **Optimization Recommendations**: Generate recommendations

---

## Documentation

### 📁 docs/

#### `index.md` - Project Overview
**Chức năng**: Tổng quan về project và getting started guide

**Sections**:
- Project introduction
- Key features
- Quick start guide
- Installation instructions
- Basic usage examples

#### `architecture.md` - System Architecture
**Chức năng**: Detailed architecture documentation

**Sections**:
- High-level architecture
- Component design
- Data flow diagrams
- Design patterns used
- Extensibility points

#### `api_reference.md` - Complete API Documentation
**Chức năng**: Chi tiết API reference cho tất cả classes và functions

**Sections**:
- LLM Clients API
- Prompt Engineering API
- Utilities API
- Error Handling API
- Configuration reference

#### `usage.md` - Usage Guide
**Chức năng**: Comprehensive usage guide với examples

**Sections**:
- Quick start
- LLM client usage
- Prompt engineering
- Rate limiting
- Caching
- Error handling
- Advanced patterns
- Best practices

---

## 🌐 API Server & Swagger Documentation

### `api_server.py` - FastAPI Application
**Chức năng**: RESTful API với Swagger documentation

#### Key Features:
- **Swagger UI**: Interactive API documentation tại `/docs`
- **ReDoc**: Alternative documentation tại `/redoc`
- **CORS Support**: Cross-origin requests enabled
- **WebSocket Support**: Real-time streaming responses
- **Mock Data**: Demo functionality với sample data
- **Authentication Ready**: Structure cho API key authentication

#### API Endpoints:

**System Endpoints**:
- `GET /health` - Health check và system status
- `GET /analytics/overview` - System analytics overview
- `GET /analytics/usage` - Detailed usage statistics

**LLM Endpoints**:
- `POST /llm/complete` - Text completion
- `POST /llm/chat` - Chat completion với message history

**Prompt Engineering Endpoints**:
- `GET /templates` - List available templates
- `POST /templates/format` - Format template với variables
- `POST /few-shot/generate` - Generate few-shot prompts

**Embedding Endpoints**:
- `POST /embeddings/create` - Generate embeddings
- `POST /embeddings/similarity` - Compute similarity scores

**Vector Store Endpoints**:
- `POST /vector-store/add` - Add documents to vector store
- `POST /vector-store/search` - Search documents
- `GET /vector-store/stats` - Vector store statistics

**Configuration Endpoints**:
- `GET /config/models` - Available models configuration

#### Swagger Features:
```python
# Interactive API testing với Swagger UI
# - Real-time request/response testing
# - Parameter validation
# - Response schema visualization
# - Authentication testing
# - Mock data examples
```

#### Running the API Server:
```bash
# Start development server
python api_server.py

# Or using uvicorn directly
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

# Access Swagger UI
# http://localhost:8000/docs

# Access ReDoc
# http://localhost:8000/redoc
```

#### Mock Data Examples:
- **Templates**: Summarizer, Code Explainer, Sentiment Analyzer
- **Documents**: AI/ML knowledge base samples
- **Analytics**: Real-time metrics và performance data
- **Models**: OpenAI và Anthropic model configurations

---

## 📊 Vector Database Usage Examples

### Setting Up Vector Stores

#### In-Memory Vector Store:
```python
from src.utils.vector_store import VectorStoreManager
from src.utils.embeddings import EmbeddingManager

# Initialize components
embedding_manager = EmbeddingManager(provider="sentence-transformers")
vector_store = VectorStoreManager(
    store_type="memory", 
    embedding_dim=384
)

# Add documents
documents = ["AI is transforming technology", "Machine learning enables automation"]
embeddings = embedding_manager.embed_texts(documents)
doc_ids = vector_store.add_texts(documents, embeddings)

# Search
query_embedding = embedding_manager.embed_text("artificial intelligence applications")
results = vector_store.similarity_search(query_embedding, k=5)
```

#### FAISS Vector Store:
```python
from src.utils.vector_store import FAISSVectorStore

# High-performance vector store
faiss_store = FAISSVectorStore(
    embedding_dim=768,
    index_type="HNSW"  # or "IVFFlat"
)

# Add documents with metadata
documents = [
    VectorDocument(
        id="doc1",
        content="Transformer architecture in NLP",
        embedding=embedding,
        metadata={"category": "NLP", "year": 2023}
    )
]

faiss_store.add_documents(documents)
faiss_store.save_index("my_faiss_index.bin")
```

#### ChromaDB Vector Store:
```python
from src.utils.vector_store import ChromaVectorStore

# Persistent vector database
chroma_store = ChromaVectorStore(
    collection_name="ai_documents",
    persist_directory="./chroma_db"
)

# Advanced filtering
results = chroma_store.search(
    query_embedding=query_embedding,
    k=10,
    filters={"category": "machine_learning", "year": {"$gte": 2020}}
)
```

### Embedding Strategies

#### Cached Embeddings:
```python
from src.utils.embeddings import CachedEmbedding, OpenAIEmbedding

# Cache embeddings for performance
base_embedding = OpenAIEmbedding(model="text-embedding-3-small")
cached_embedding = CachedEmbedding(
    embedding_model=base_embedding,
    cache_dir="./embedding_cache"
)

# Embeddings are automatically cached
embeddings = cached_embedding.embed_texts(large_document_list)
```

#### Multi-Provider Embeddings:
```python
# Compare embedding providers
providers = ["openai", "sentence-transformers"]
results = {}

for provider in providers:
    manager = EmbeddingManager(provider=provider)
    embedding = manager.embed_text("Compare embedding quality")
    results[provider] = embedding

# Compute cross-provider similarity
similarity = manager.compute_similarity(
    results["openai"], 
    results["sentence-transformers"]
)
```

---

## 🔍 RAG (Retrieval-Augmented Generation) Usage

### Basic RAG Setup:
```python
from src.rag import RAGSystem, RAGConfig
from src.llm.gpt_client import GPTClient

# Configure RAG system
config = RAGConfig(
    embedding_provider="sentence-transformers",
    vector_store_type="faiss",
    chunk_size=1000,
    top_k_retrieval=5,
    similarity_threshold=0.7
)

rag_system = RAGSystem(config)
llm_client = GPTClient(api_key="your-openai-key")

# Add knowledge base
documents = [
    "Python is a programming language used for AI development.",
    "Machine learning algorithms can classify and predict data.",
    "Natural language processing enables computers to understand text."
]

await rag_system.add_documents(documents)

# Generate RAG response
response = await rag_system.generate_response(
    query="How is Python used in AI?",
    llm_client=llm_client
)

print(f"Answer: {response['response']}")
print(f"Sources: {len(response['context']['sources'])} documents")
```

### Advanced RAG Features:

#### Multi-Modal RAG:
```python
from src.rag import MultiModalRAG

# Handle different document types
multimodal_rag = MultiModalRAG(config)

typed_documents = [
    {
        "content": "def train_model(data): return model.fit(data)",
        "type": "code",
        "metadata": {"language": "python", "topic": "ML"}
    },
    {
        "content": "| Model | Accuracy | F1-Score |\n| GPT-4 | 95% | 0.94 |",
        "type": "table",
        "metadata": {"experiment": "model_comparison"}
    }
]

await multimodal_rag.add_typed_documents(typed_documents)

# Search specific document types
code_results = await multimodal_rag.search_by_type(
    query="how to train ML models",
    document_types=["code"]
)
```

#### RAG with Custom Templates:
```python
from src.prompt_engineering.templates import PromptTemplate

# Custom RAG template
custom_template = PromptTemplate(
    name="technical_rag",
    system="You are a technical expert. Provide detailed, accurate answers based on the context.",
    user="""Technical Context:
{context}

Question: {question}

Provide a comprehensive technical answer with code examples if relevant:"""
)

response = await rag_system.generate_response(
    query="Implement a transformer model",
    llm_client=llm_client,
    custom_template=custom_template
)
```

#### RAG Chat Sessions:
```python
# Conversational RAG
from src.llm.base import LLMMessage

conversation = [
    LLMMessage(role="user", content="What is machine learning?"),
    LLMMessage(role="assistant", content="Machine learning is..."),
    LLMMessage(role="user", content="How do I implement it in Python?")
]

rag_response = await rag_system.chat_with_rag(
    messages=conversation,
    llm_client=llm_client
)
```

### RAG Performance Optimization:

#### Document Management:
```python
# Update knowledge base
await rag_system.update_document(
    document_id="doc_123",
    new_content="Updated ML algorithm explanation",
    metadata={"version": 2, "last_updated": "2025-01-01"}
)

# Remove outdated documents
await rag_system.delete_documents(["old_doc_1", "old_doc_2"])

# Get system statistics
stats = rag_system.get_stats()
print(f"Total documents: {stats['documents']['total_documents']}")
print(f"Vector dimension: {stats['embeddings']['dimension']}")
```

#### Advanced Search Filters:
```python
# Search with metadata filters
filtered_response = await rag_system.generate_response(
    query="Python AI libraries",
    llm_client=llm_client,
    filters={
        "category": "programming",
        "language": "python",
        "difficulty": {"$in": ["beginner", "intermediate"]}
    }
)
```

---

## Installation & Usage

### System Requirements
- **Python**: 3.9+
- **Operating System**: Windows, macOS, Linux
- **Memory**: 512MB+ RAM
- **Storage**: 100MB+ free space

### Dependencies
```txt
# Core dependencies
openai>=1.3.0
anthropic>=0.8.0
pydantic>=2.0.0
pyyaml>=6.0.0
tiktoken>=0.5.0

# Caching (optional)
redis>=4.5.0
diskcache>=5.6.0

# Development
pytest>=7.0.0
black>=23.0.0
mypy>=1.0.0
```

### Installation Steps

1. **Clone hoặc download project**
```bash
git clone <repository-url>
cd GenAI
```

2. **Setup environment**
```bash
python main.py setup
```

3. **Configure API keys**
```bash
cp env.example .env
# Edit .env với API keys của bạn
```

4. **Run tests**
```bash
python main.py test
```

5. **Run examples**
```bash
python main.py examples
```

### Basic Usage

```python
from src.llm import GPTClient
from src.prompt_engineering import PromptTemplate

# Initialize client
client = GPTClient(api_key="your-openai-key")

# Basic completion
response = client.complete("Explain machine learning")
print(response.content)

# Using templates
template = PromptTemplate(
    name="summarizer",
    user="Summarize: {text}"
)

formatted = template.format(text="Long text...")
response = client.complete(formatted["user"])
```

---

## Development Guide

### Project Management Commands

```bash
# Setup development environment
python main.py setup

# Run all tests
python main.py test

# Run specific tests
python main.py test --type llm

# Format code
python main.py format

# Start interactive session
python main.py interactive

# Check project status
python main.py status
```

### Code Style Guidelines

- **Formatting**: Black formatter
- **Import sorting**: isort
- **Type hints**: Required cho public APIs
- **Docstrings**: Google style docstrings
- **Testing**: Minimum 80% code coverage

### Adding New Features

1. **Create feature branch**
2. **Implement với tests**
3. **Update documentation**
4. **Run quality checks**
5. **Submit pull request**

### Architecture Principles

- **Modularity**: Loosely coupled modules
- **Extensibility**: Easy to add new providers
- **Testability**: Comprehensive test coverage
- **Performance**: Optimized cho production use
- **Security**: Input validation và error handling

### Extension Points

1. **New LLM Providers**: Implement `BaseLLMClient`
2. **Custom Cache Backends**: Implement `BaseCache`
3. **Custom Error Handlers**: Extend `ErrorHandler`
4. **New Prompt Strategies**: Add to prompt_engineering module

---

## Technical Specifications

### Performance Characteristics
- **Latency**: < 100ms overhead per request
- **Throughput**: 1000+ requests/minute với proper rate limiting
- **Memory**: < 50MB base memory footprint
- **Scalability**: Horizontal scaling với Redis cache

### Advanced Performance Optimizations

#### 1. Connection Pooling & Keep-Alive
```python
class OptimizedHTTPClient:
    """HTTP client optimized for LLM API calls"""
    
    def __init__(self):
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=100,                    # Total connection pool size
                limit_per_host=30,           # Connections per host
                ttl_dns_cache=300,           # DNS cache TTL
                use_dns_cache=True,          # Enable DNS caching
                keepalive_timeout=60,        # Keep connections alive
                enable_cleanup_closed=True   # Cleanup closed connections
            ),
            timeout=aiohttp.ClientTimeout(
                total=300,                   # Total request timeout
                connect=10,                  # Connection timeout
                sock_read=60                 # Socket read timeout
            ),
            headers={
                'Connection': 'keep-alive',
                'Keep-Alive': 'timeout=60, max=1000'
            }
        )
```

#### 2. Intelligent Batching
```python
class RequestBatcher:
    """Batch multiple requests for efficiency"""
    
    def __init__(self, batch_size=10, max_wait_time=0.1):
        self.batch_size = batch_size
        self.max_wait_time = max_wait_time
        self.pending_requests = []
        self.batch_futures = []
        
    async def add_request(self, request):
        """Add request to batch queue"""
        future = asyncio.Future()
        self.pending_requests.append((request, future))
        
        # Auto-flush if batch is full
        if len(self.pending_requests) >= self.batch_size:
            await self.flush_batch()
            
        return await future
    
    async def flush_batch(self):
        """Process current batch"""
        if not self.pending_requests:
            return
            
        batch = self.pending_requests.copy()
        self.pending_requests.clear()
        
        # Process batch concurrently
        tasks = []
        for request, future in batch:
            task = asyncio.create_task(self.process_single_request(request))
            tasks.append((task, future))
        
        # Wait for all tasks to complete
        for task, future in tasks:
            try:
                result = await task
                future.set_result(result)
            except Exception as e:
                future.set_exception(e)
```

#### 3. Memory-Efficient Processing
```python
class MemoryOptimizedProcessor:
    """Process large datasets with minimal memory footprint"""
    
    def __init__(self, chunk_size=1000):
        self.chunk_size = chunk_size
        self.memory_monitor = MemoryMonitor()
        
    async def process_large_dataset(self, data_stream):
        """Process data in chunks to manage memory"""
        results = []
        
        async for chunk in self.chunk_generator(data_stream):
            # Monitor memory usage
            if self.memory_monitor.usage > 0.8:  # 80% memory usage
                await self.trigger_garbage_collection()
                await asyncio.sleep(0.1)  # Brief pause for GC
            
            # Process chunk
            chunk_results = await self.process_chunk(chunk)
            results.extend(chunk_results)
            
            # Optional: Stream results instead of accumulating
            yield chunk_results
    
    async def chunk_generator(self, data_stream):
        """Generate data chunks for processing"""
        chunk = []
        async for item in data_stream:
            chunk.append(item)
            if len(chunk) >= self.chunk_size:
                yield chunk
                chunk = []
        
        if chunk:  # Yield remaining items
            yield chunk
```

### Security Features
- **API Key Management**: Secure storage và validation
- **Input Sanitization**: Protection against injection attacks
- **Rate Limiting**: Prevent abuse và quota exhaustion
- **Error Handling**: Secure error messages

### Advanced Security Implementation

#### 1. Multi-Layer Input Validation
```python
class SecurityValidator:
    """Comprehensive input validation and sanitization"""
    
    def __init__(self):
        self.malicious_patterns = [
            r'<script.*?>.*?</script>',           # XSS attempts
            r'(union|select|insert|update|delete)', # SQL injection
            r'(exec|eval|system|import)',         # Code injection
            r'\.\.\/|\.\.\\',                     # Path traversal
        ]
        self.max_input_length = 50000
        self.blocked_content_types = ['application/x-executable']
        
    def validate_input(self, user_input, context=None):
        """Comprehensive input validation"""
        
        # Length validation
        if len(user_input) > self.max_input_length:
            raise SecurityError("Input exceeds maximum length")
        
        # Content validation
        for pattern in self.malicious_patterns:
            if re.search(pattern, user_input, re.IGNORECASE):
                self.log_security_event("Malicious pattern detected", pattern, user_input[:100])
                raise SecurityError("Invalid input detected")
        
        # Encoding validation
        try:
            user_input.encode('utf-8')
        except UnicodeError:
            raise SecurityError("Invalid character encoding")
        
        # Context-specific validation
        if context:
            return self.validate_context_specific(user_input, context)
        
        return self.sanitize_input(user_input)
    
    def sanitize_input(self, user_input):
        """Clean and sanitize user input"""
        # Remove potentially dangerous characters
        sanitized = html.escape(user_input)
        
        # Normalize whitespace
        sanitized = re.sub(r'\s+', ' ', sanitized.strip())
        
        return sanitized
```

#### 2. API Key Security Management
```python
class SecureAPIKeyManager:
    """Secure management of API keys"""
    
    def __init__(self):
        self.key_storage = EncryptedStorage()
        self.key_rotation_schedule = {}
        self.usage_monitoring = {}
        
    def store_api_key(self, provider, api_key, metadata=None):
        """Securely store API key with encryption"""
        
        # Validate key format
        if not self.validate_key_format(provider, api_key):
            raise SecurityError("Invalid API key format")
        
        # Encrypt before storage
        encrypted_key = self.key_storage.encrypt(api_key)
        
        # Store with metadata
        key_record = {
            'encrypted_key': encrypted_key,
            'provider': provider,
            'created_at': time.time(),
            'last_used': None,
            'usage_count': 0,
            'metadata': metadata or {}
        }
        
        self.key_storage.store(f"api_key_{provider}", key_record)
        
        # Schedule rotation if needed
        if provider in ['openai', 'anthropic']:
            self.schedule_key_rotation(provider, days=90)
    
    def get_api_key(self, provider):
        """Retrieve and decrypt API key"""
        key_record = self.key_storage.retrieve(f"api_key_{provider}")
        
        if not key_record:
            raise SecurityError(f"No API key found for provider: {provider}")
        
        # Decrypt key
        api_key = self.key_storage.decrypt(key_record['encrypted_key'])
        
        # Update usage tracking
        key_record['last_used'] = time.time()
        key_record['usage_count'] += 1
        self.key_storage.store(f"api_key_{provider}", key_record)
        
        # Check for suspicious usage
        self.monitor_key_usage(provider, key_record)
        
        return api_key
```

#### 3. Request Rate Limiting with Security Focus
```python
class SecurityAwareRateLimiter:
    """Rate limiter with security monitoring"""
    
    def __init__(self):
        self.rate_limiter = RateLimiter()
        self.security_monitor = SecurityMonitor()
        self.suspicious_patterns = {}
        
    def check_request_permission(self, client_id, request_data):
        """Check if request should be allowed"""
        
        # Basic rate limiting
        if not self.rate_limiter.can_make_request(client_id):
            return False, "Rate limit exceeded"
        
        # Security pattern analysis
        threat_score = self.analyze_threat_level(client_id, request_data)
        
        if threat_score > 0.8:  # High threat
            self.security_monitor.alert_high_threat(client_id, threat_score)
            return False, "Request blocked due to security concerns"
        
        elif threat_score > 0.5:  # Medium threat - additional throttling
            if not self.rate_limiter.can_make_request(client_id, multiplier=0.5):
                return False, "Enhanced rate limiting applied"
        
        return True, "Request allowed"
    
    def analyze_threat_level(self, client_id, request_data):
        """Analyze request for potential security threats"""
        threat_score = 0.0
        
        # Check request patterns
        if self.is_rapid_fire_pattern(client_id):
            threat_score += 0.3
        
        if self.is_credential_stuffing_pattern(client_id):
            threat_score += 0.5
        
        if self.contains_suspicious_content(request_data):
            threat_score += 0.4
        
        # Check geographical anomalies
        if self.is_geographical_anomaly(client_id):
            threat_score += 0.2
        
        return min(threat_score, 1.0)
```

### Monitoring & Observability
- **Structured Logging**: JSON-formatted logs
- **Metrics Collection**: Request/response metrics
- **Error Tracking**: Comprehensive error reporting
- **Performance Monitoring**: Latency và throughput tracking

### Comprehensive Observability System

#### 1. Distributed Tracing
```python
class DistributedTracer:
    """Distributed tracing for complex request flows"""
    
    def __init__(self):
        self.active_traces = {}
        self.trace_storage = TraceStorage()
        
    def start_trace(self, operation_name, parent_trace_id=None):
        """Start a new trace or span"""
        trace_id = self.generate_trace_id()
        
        trace_context = {
            'trace_id': trace_id,
            'parent_id': parent_trace_id,
            'operation_name': operation_name,
            'start_time': time.time(),
            'spans': [],
            'metadata': {}
        }
        
        self.active_traces[trace_id] = trace_context
        return trace_id
    
    def add_span(self, trace_id, span_name, metadata=None):
        """Add a span to existing trace"""
        if trace_id not in self.active_traces:
            return None
            
        span = {
            'span_id': self.generate_span_id(),
            'name': span_name,
            'start_time': time.time(),
            'metadata': metadata or {},
            'events': []
        }
        
        self.active_traces[trace_id]['spans'].append(span)
        return span['span_id']
    
    def finish_trace(self, trace_id, status='success', metadata=None):
        """Complete and store trace"""
        if trace_id not in self.active_traces:
            return
            
        trace = self.active_traces.pop(trace_id)
        trace['end_time'] = time.time()
        trace['duration'] = trace['end_time'] - trace['start_time']
        trace['status'] = status
        
        if metadata:
            trace['metadata'].update(metadata)
        
        # Store for analysis
        self.trace_storage.store_trace(trace)
        
        # Real-time analysis
        self.analyze_trace_performance(trace)
```

#### 2. Custom Metrics Dashboard
```python
class MetricsDashboard:
    """Real-time metrics dashboard"""
    
    def __init__(self):
        self.metrics_collector = MetricsCollector()
        self.alert_manager = AlertManager()
        
    def generate_dashboard_data(self):
        """Generate comprehensive dashboard data"""
        
        current_time = time.time()
        
        return {
            'system_overview': {
                'uptime': current_time - self.start_time,
                'total_requests': self.metrics_collector.get_counter('total_requests'),
                'success_rate': self.calculate_success_rate(),
                'avg_response_time': self.metrics_collector.get_histogram('response_time').avg(),
                'active_connections': self.get_active_connections(),
                'memory_usage': self.get_memory_usage(),
                'cpu_usage': self.get_cpu_usage()
            },
            
            'llm_metrics': {
                'requests_by_provider': self.get_provider_breakdown(),
                'token_usage': {
                    'total_tokens': self.metrics_collector.get_counter('total_tokens'),
                    'tokens_per_hour': self.calculate_tokens_per_hour(),
                    'cost_per_hour': self.calculate_cost_per_hour()
                },
                'model_performance': self.get_model_performance_stats()
            },
            
            'cache_metrics': {
                'hit_rate': self.metrics_collector.get_gauge('cache_hit_rate').value(),
                'miss_rate': self.metrics_collector.get_gauge('cache_miss_rate').value(),
                'cache_size': self.get_cache_size(),
                'eviction_rate': self.calculate_eviction_rate()
            },
            
            'error_analysis': {
                'error_rate': self.calculate_error_rate(),
                'errors_by_type': self.get_error_breakdown(),
                'top_errors': self.get_top_errors(),
                'error_trends': self.get_error_trends()
            },
            
            'performance_trends': {
                'response_time_trend': self.get_response_time_trend(),
                'throughput_trend': self.get_throughput_trend(),
                'resource_usage_trend': self.get_resource_trend()
            }
        }
```

---

## Contributing

### Development Workflow
1. Fork repository
2. Create feature branch
3. Make changes với tests
4. Run quality checks
5. Submit pull request

### Code Review Process
- Automated testing required
- Code coverage maintained
- Documentation updated
- Performance impact assessed

### Release Process
- Semantic versioning
- Automated testing
- Documentation updates
- Migration guides

---

## License & Support

**License**: MIT License

**Support Channels**:
- GitHub Issues: Bug reports và feature requests
- Documentation: Comprehensive guides và API reference
- Examples: Working code examples và notebooks

**Maintenance**:
- Regular updates cho new LLM features
- Security patches
- Performance improvements
- Community contributions welcome

---

*Generated on: August 21, 2025*  
*Version: 1.0.0*  
*Framework: GenAI Python Framework*
