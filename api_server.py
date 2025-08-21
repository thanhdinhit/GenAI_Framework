"""
FastAPI application with Swagger documentation for GenAI Framework.
"""
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
import asyncio
import json
import logging
from datetime import datetime
import uvicorn

# Import GenAI components
from src.llm.gpt_client import GPTClient
from src.llm.claude_client import ClaudeClient
from src.prompt_engineering.templates import PromptTemplate, PromptManager
from src.prompt_engineering.few_shot import FewShotLearning, Example
from src.prompt_engineering.chainer import PromptChain
from src.utils.embeddings import EmbeddingManager, create_embeddings_from_texts
from src.utils.vector_store import VectorStoreManager
from src.utils.cache import Cache
from src.utils.rate_limiter import AsyncRateLimiter
from src.handlers.error_handler import GenAIError, handle_api_errors

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="GenAI Framework API",
    description="Comprehensive API for Large Language Models and Prompt Engineering",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
llm_clients = {}
prompt_manager = None
embedding_manager = None
vector_store = None
cache = None
rate_limiter = None

# Pydantic models for API
class LLMRequest(BaseModel):
    """Request model for LLM completion."""
    prompt: str = Field(..., description="Input prompt text")
    model: str = Field("gpt-4", description="Model to use")
    provider: str = Field("openai", description="LLM provider")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(1024, ge=1, le=8192, description="Maximum tokens to generate")
    stream: bool = Field(False, description="Enable streaming response")

class LLMResponse(BaseModel):
    """Response model for LLM completion."""
    content: str = Field(..., description="Generated content")
    model: str = Field(..., description="Model used")
    provider: str = Field(..., description="Provider used")
    usage: Dict[str, Any] = Field(..., description="Token usage information")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

class ChatMessage(BaseModel):
    """Chat message model."""
    role: str = Field(..., description="Message role (user, assistant, system)")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    """Request model for chat completion."""
    messages: List[ChatMessage] = Field(..., description="List of chat messages")
    model: str = Field("gpt-4", description="Model to use")
    provider: str = Field("openai", description="LLM provider")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(1024, ge=1, le=8192, description="Maximum tokens to generate")
    stream: bool = Field(False, description="Enable streaming response")

class TemplateRequest(BaseModel):
    """Request model for prompt templates."""
    template_name: str = Field(..., description="Name of the template")
    variables: Dict[str, Any] = Field(..., description="Template variables")

class FewShotRequest(BaseModel):
    """Request model for few-shot learning."""
    examples: List[Dict[str, str]] = Field(..., description="List of input-output examples")
    query: str = Field(..., description="Query to process with few-shot learning")
    max_examples: int = Field(5, description="Maximum number of examples to use")

class EmbeddingRequest(BaseModel):
    """Request model for embeddings."""
    texts: List[str] = Field(..., description="List of texts to embed")
    provider: str = Field("sentence-transformers", description="Embedding provider")
    model: str = Field("all-MiniLM-L6-v2", description="Embedding model")

class VectorSearchRequest(BaseModel):
    """Request model for vector search."""
    query: str = Field(..., description="Search query")
    k: int = Field(10, ge=1, le=100, description="Number of results to return")
    filters: Optional[Dict[str, Any]] = Field(None, description="Search filters")

class DocumentRequest(BaseModel):
    """Request model for adding documents."""
    documents: List[str] = Field(..., description="List of documents to add")
    metadatas: Optional[List[Dict[str, Any]]] = Field(None, description="Document metadata")
    chunk_size: int = Field(1000, description="Text chunk size")
    chunk_overlap: int = Field(200, description="Chunk overlap")

# Mock data for demonstration
MOCK_TEMPLATES = {
    "summarizer": {
        "name": "Text Summarizer",
        "system": "You are a helpful assistant that summarizes text concisely.",
        "user": "Please summarize the following text:\n\n{text}\n\nSummary:"
    },
    "code_explainer": {
        "name": "Code Explainer",
        "system": "You are a programming tutor that explains code clearly.",
        "user": "Explain this {language} code:\n\n```{language}\n{code}\n```"
    },
    "sentiment_analyzer": {
        "name": "Sentiment Analyzer",
        "system": "You analyze sentiment in text and provide clear classifications.",
        "user": "Analyze the sentiment of this text: {text}\nSentiment (positive/negative/neutral):"
    }
}

MOCK_DOCUMENTS = [
    {
        "id": "doc1",
        "content": "Artificial Intelligence (AI) is intelligence demonstrated by machines, as opposed to natural intelligence displayed by animals including humans.",
        "metadata": {"category": "technology", "topic": "AI"}
    },
    {
        "id": "doc2", 
        "content": "Machine Learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed.",
        "metadata": {"category": "technology", "topic": "ML"}
    },
    {
        "id": "doc3",
        "content": "Natural Language Processing (NLP) is a field of AI that gives machines the ability to read, understand and derive meaning from human language.",
        "metadata": {"category": "technology", "topic": "NLP"}
    }
]

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize application components."""
    global llm_clients, prompt_manager, embedding_manager, vector_store, cache, rate_limiter
    
    logger.info("Starting GenAI Framework API...")
    
    # Initialize components (with mock data for demo)
    try:
        # Initialize LLM clients (would need real API keys in production)
        # llm_clients["openai"] = GPTClient(api_key="your-openai-key")
        # llm_clients["anthropic"] = ClaudeClient(api_key="your-anthropic-key")
        
        # Initialize prompt manager with mock templates
        prompt_manager = PromptManager()
        for name, template_data in MOCK_TEMPLATES.items():
            template = PromptTemplate(
                name=template_data["name"],
                system=template_data["system"],
                user=template_data["user"]
            )
            prompt_manager.add_template(template)
        
        # Initialize embedding manager (would work with actual models)
        # embedding_manager = EmbeddingManager(provider="sentence-transformers")
        
        # Initialize vector store
        vector_store = VectorStoreManager(store_type="memory", embedding_dim=384)
        
        # Initialize cache and rate limiter
        cache = Cache(cache_type="memory", max_size=1000)
        rate_limiter = AsyncRateLimiter(requests_per_minute=100, tokens_per_minute=10000)
        
        logger.info("GenAI Framework API started successfully!")
        
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")

# Health check endpoint
@app.get("/health", tags=["System"])
async def health_check():
    """Check API health status."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0",
        "components": {
            "llm_clients": len(llm_clients),
            "prompt_manager": prompt_manager is not None,
            "embedding_manager": embedding_manager is not None,
            "vector_store": vector_store is not None,
            "cache": cache is not None,
            "rate_limiter": rate_limiter is not None
        }
    }

# LLM Endpoints
@app.post("/llm/complete", response_model=LLMResponse, tags=["LLM"])
async def complete_text(request: LLMRequest):
    """
    Generate text completion using LLM.
    
    This endpoint provides text completion capabilities using various LLM providers.
    """
    try:
        # Mock response for demonstration
        mock_response = {
            "content": f"This is a mock completion for: '{request.prompt[:50]}...' using {request.model}",
            "model": request.model,
            "provider": request.provider,
            "usage": {
                "prompt_tokens": len(request.prompt.split()),
                "completion_tokens": 20,
                "total_tokens": len(request.prompt.split()) + 20
            },
            "metadata": {
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "mock": True
            }
        }
        
        return LLMResponse(**mock_response)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/llm/chat", response_model=LLMResponse, tags=["LLM"])
async def chat_completion(request: ChatRequest):
    """
    Generate chat completion using LLM.
    
    This endpoint provides conversational AI capabilities with message history.
    """
    try:
        # Mock response
        last_message = request.messages[-1].content if request.messages else "Hello"
        mock_response = {
            "content": f"Mock chat response to: '{last_message[:50]}...' using {request.model}",
            "model": request.model,
            "provider": request.provider,
            "usage": {
                "prompt_tokens": sum(len(msg.content.split()) for msg in request.messages),
                "completion_tokens": 15,
                "total_tokens": sum(len(msg.content.split()) for msg in request.messages) + 15
            },
            "metadata": {
                "message_count": len(request.messages),
                "temperature": request.temperature,
                "mock": True
            }
        }
        
        return LLMResponse(**mock_response)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Prompt Engineering Endpoints
@app.get("/templates", tags=["Prompt Engineering"])
async def list_templates():
    """List all available prompt templates."""
    if not prompt_manager:
        raise HTTPException(status_code=503, detail="Prompt manager not initialized")
    
    templates = []
    for name, template_data in MOCK_TEMPLATES.items():
        templates.append({
            "name": name,
            "display_name": template_data["name"],
            "system": template_data["system"],
            "user": template_data["user"]
        })
    
    return {"templates": templates}

@app.post("/templates/format", tags=["Prompt Engineering"])
async def format_template(request: TemplateRequest):
    """Format a prompt template with variables."""
    if request.template_name not in MOCK_TEMPLATES:
        raise HTTPException(status_code=404, detail="Template not found")
    
    template_data = MOCK_TEMPLATES[request.template_name]
    
    try:
        # Simple string formatting for demo
        formatted_system = template_data["system"]
        formatted_user = template_data["user"].format(**request.variables)
        
        return {
            "template_name": request.template_name,
            "formatted": {
                "system": formatted_system,
                "user": formatted_user
            },
            "variables_used": list(request.variables.keys())
        }
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing variable: {e}")

@app.post("/few-shot/generate", tags=["Prompt Engineering"])
async def generate_few_shot(request: FewShotRequest):
    """Generate few-shot learning prompt."""
    try:
        # Mock few-shot response
        examples_text = "\n".join([
            f"Input: {ex['input']}\nOutput: {ex['output']}\n"
            for ex in request.examples[:request.max_examples]
        ])
        
        formatted_prompt = f"{examples_text}\nInput: {request.query}\nOutput:"
        
        return {
            "formatted_prompt": formatted_prompt,
            "examples_used": len(request.examples[:request.max_examples]),
            "query": request.query
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Embedding Endpoints
@app.post("/embeddings/create", tags=["Embeddings"])
async def create_embeddings(request: EmbeddingRequest):
    """Generate embeddings for texts."""
    try:
        # Mock embeddings (random vectors for demo)
        import random
        
        embeddings = []
        for text in request.texts:
            # Generate mock embedding (384 dimensions)
            embedding = [random.uniform(-1, 1) for _ in range(384)]
            embeddings.append(embedding)
        
        return {
            "embeddings": embeddings,
            "model": request.model,
            "provider": request.provider,
            "dimension": 384,
            "text_count": len(request.texts)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embeddings/similarity", tags=["Embeddings"])
async def compute_similarity(embedding1: List[float], embedding2: List[float]):
    """Compute similarity between two embeddings."""
    try:
        import numpy as np
        
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        return {
            "similarity": float(similarity),
            "distance": float(1.0 - similarity),
            "dimension": len(embedding1)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Vector Store Endpoints
@app.post("/vector-store/add", tags=["Vector Store"])
async def add_documents(request: DocumentRequest):
    """Add documents to vector store."""
    try:
        # Mock document addition
        import random
        
        added_ids = []
        for i, doc in enumerate(request.documents):
            doc_id = f"doc_{i}_{random.randint(1000, 9999)}"
            added_ids.append(doc_id)
        
        return {
            "added_documents": len(request.documents),
            "document_ids": added_ids,
            "chunk_size": request.chunk_size,
            "chunk_overlap": request.chunk_overlap
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/vector-store/search", tags=["Vector Store"])
async def search_documents(request: VectorSearchRequest):
    """Search documents in vector store."""
    try:
        # Mock search results using predefined documents
        import random
        
        results = []
        for i, doc in enumerate(MOCK_DOCUMENTS[:request.k]):
            score = random.uniform(0.7, 0.95)  # Mock similarity score
            results.append({
                "id": doc["id"],
                "content": doc["content"],
                "metadata": doc["metadata"],
                "score": score,
                "distance": 1.0 - score
            })
        
        # Sort by score (descending)
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return {
            "query": request.query,
            "results": results,
            "total_results": len(results)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/vector-store/stats", tags=["Vector Store"])
async def get_vector_store_stats():
    """Get vector store statistics."""
    return {
        "total_documents": len(MOCK_DOCUMENTS),
        "embedding_dimension": 384,
        "store_type": "memory",
        "index_type": "flat"
    }

# Analytics and Monitoring
@app.get("/analytics/overview", tags=["Analytics"])
async def get_analytics_overview():
    """Get system analytics overview."""
    return {
        "requests": {
            "total": 1250,
            "successful": 1190,
            "failed": 60,
            "success_rate": 0.952
        },
        "models": {
            "gpt-4": {"requests": 650, "tokens": 450000},
            "gpt-3.5-turbo": {"requests": 400, "tokens": 280000},
            "claude-3": {"requests": 200, "tokens": 150000}
        },
        "embeddings": {
            "total_vectors": 10000,
            "searches_today": 245,
            "cache_hit_rate": 0.78
        },
        "performance": {
            "avg_response_time": 1.2,
            "p95_response_time": 3.5,
            "uptime": 0.999
        }
    }

@app.get("/analytics/usage", tags=["Analytics"])
async def get_usage_stats():
    """Get detailed usage statistics."""
    return {
        "time_period": "last_24_hours",
        "requests_by_hour": [12, 15, 18, 22, 28, 35, 42, 38, 45, 52, 48, 55, 
                           60, 58, 62, 68, 65, 70, 72, 68, 55, 45, 35, 25],
        "top_templates": [
            {"name": "summarizer", "usage": 450},
            {"name": "code_explainer", "usage": 320},
            {"name": "sentiment_analyzer", "usage": 180}
        ],
        "error_breakdown": {
            "rate_limit": 25,
            "timeout": 20,
            "invalid_request": 15
        }
    }

# Configuration Endpoints
@app.get("/config/models", tags=["Configuration"])
async def get_model_config():
    """Get available models configuration."""
    return {
        "providers": {
            "openai": {
                "models": ["gpt-4", "gpt-3.5-turbo", "text-embedding-ada-002"],
                "default_model": "gpt-4",
                "rate_limits": {"requests_per_minute": 60, "tokens_per_minute": 40000}
            },
            "anthropic": {
                "models": ["claude-3-sonnet", "claude-3-haiku"],
                "default_model": "claude-3-sonnet",
                "rate_limits": {"requests_per_minute": 50, "tokens_per_minute": 30000}
            }
        },
        "embedding_models": {
            "sentence-transformers": ["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
            "openai": ["text-embedding-ada-002", "text-embedding-3-small"]
        }
    }

# WebSocket endpoint for streaming
from fastapi import WebSocket, WebSocketDisconnect

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    """WebSocket endpoint for streaming responses."""
    await websocket.accept()
    
    try:
        while True:
            data = await websocket.receive_json()
            
            # Mock streaming response
            prompt = data.get("prompt", "")
            
            for i in range(10):
                chunk = f"Chunk {i+1} of streaming response for: {prompt[:30]}... "
                await websocket.send_json({"chunk": chunk, "index": i})
                await asyncio.sleep(0.5)  # Simulate processing time
            
            await websocket.send_json({"chunk": "[DONE]", "index": 10})
            
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed")

if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
