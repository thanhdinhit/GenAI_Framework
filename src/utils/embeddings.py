"""
Embedding utilities for text processing and vector generation.
"""
import os
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("SentenceTransformers not available. Install with: pip install sentence-transformers")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not available. Install with: pip install openai")


class BaseEmbedding(ABC):
    """Abstract base class for embedding models."""
    
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        pass
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        pass
    
    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        pass


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI embeddings using text-embedding-ada-002."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-ada-002"):
        """
        Initialize OpenAI embedding model.
        
        Args:
            api_key: OpenAI API key
            model: Embedding model name
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI is required for OpenAIEmbedding")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key is required")
        
        self.model = model
        self.client = openai.OpenAI(api_key=self.api_key)
        
        # Model dimensions
        self.model_dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072
        }
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Failed to generate OpenAI embedding: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"Failed to generate OpenAI embeddings: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.model_dimensions.get(self.model, 1536)


class SentenceTransformerEmbedding(BaseEmbedding):
    """Sentence Transformers embedding model."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        """
        Initialize Sentence Transformer model.
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run on (cpu, cuda)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers is required for SentenceTransformerEmbedding")
        
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        
        # Get embedding dimension
        self._embedding_dim = None
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Failed to generate SentenceTransformer embedding: {e}")
            raise
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        try:
            embeddings = self.model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Failed to generate SentenceTransformer embeddings: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        if self._embedding_dim is None:
            # Generate a test embedding to get dimension
            test_embedding = self.embed_text("test")
            self._embedding_dim = len(test_embedding)
        return self._embedding_dim


class CachedEmbedding:
    """Embedding wrapper with caching capabilities."""
    
    def __init__(self, embedding_model: BaseEmbedding, cache_dir: Optional[str] = None):
        """
        Initialize cached embedding.
        
        Args:
            embedding_model: Base embedding model
            cache_dir: Directory to store cache files
        """
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir or "./embedding_cache"
        
        # Create cache directory
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # In-memory cache
        self.memory_cache: Dict[str, List[float]] = {}
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> str:
        """Get cache file path."""
        return os.path.join(self.cache_dir, f"{cache_key}.npy")
    
    def _load_from_cache(self, text: str) -> Optional[List[float]]:
        """Load embedding from cache."""
        cache_key = self._get_cache_key(text)
        
        # Check memory cache first
        if cache_key in self.memory_cache:
            return self.memory_cache[cache_key]
        
        # Check disk cache
        cache_path = self._get_cache_path(cache_key)
        if os.path.exists(cache_path):
            try:
                embedding = np.load(cache_path).tolist()
                self.memory_cache[cache_key] = embedding
                return embedding
            except Exception as e:
                logger.warning(f"Failed to load cached embedding: {e}")
        
        return None
    
    def _save_to_cache(self, text: str, embedding: List[float]):
        """Save embedding to cache."""
        cache_key = self._get_cache_key(text)
        
        # Save to memory cache
        self.memory_cache[cache_key] = embedding
        
        # Save to disk cache
        cache_path = self._get_cache_path(cache_key)
        try:
            np.save(cache_path, np.array(embedding))
        except Exception as e:
            logger.warning(f"Failed to save embedding to cache: {e}")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding with caching."""
        # Try to load from cache
        cached_embedding = self._load_from_cache(text)
        if cached_embedding is not None:
            return cached_embedding
        
        # Generate new embedding
        embedding = self.embedding_model.embed_text(text)
        
        # Save to cache
        self._save_to_cache(text, embedding)
        
        return embedding
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings with caching."""
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        # Check cache for each text
        for i, text in enumerate(texts):
            cached_embedding = self._load_from_cache(text)
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
            else:
                embeddings.append(None)  # Placeholder
                texts_to_embed.append(text)
                indices_to_embed.append(i)
        
        # Generate embeddings for uncached texts
        if texts_to_embed:
            new_embeddings = self.embedding_model.embed_texts(texts_to_embed)
            
            # Save to cache and update results
            for i, (text, embedding) in enumerate(zip(texts_to_embed, new_embeddings)):
                self._save_to_cache(text, embedding)
                embeddings[indices_to_embed[i]] = embedding
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.embedding_model.get_embedding_dimension()
    
    def clear_cache(self):
        """Clear all caches."""
        self.memory_cache.clear()
        
        # Clear disk cache
        if os.path.exists(self.cache_dir):
            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.npy'):
                    os.remove(os.path.join(self.cache_dir, filename))


class EmbeddingManager:
    """Manager for different embedding models."""
    
    def __init__(self, provider: str = "sentence-transformers", **kwargs):
        """
        Initialize embedding manager.
        
        Args:
            provider: Embedding provider (openai, sentence-transformers)
            **kwargs: Additional arguments for specific providers
        """
        self.provider = provider
        
        if provider == "openai":
            self.embedding_model = OpenAIEmbedding(**kwargs)
        elif provider == "sentence-transformers":
            self.embedding_model = SentenceTransformerEmbedding(**kwargs)
        else:
            raise ValueError(f"Unsupported embedding provider: {provider}")
        
        # Add caching if requested
        if kwargs.get("use_cache", True):
            cache_dir = kwargs.get("cache_dir")
            self.embedding_model = CachedEmbedding(self.embedding_model, cache_dir)
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        return self.embedding_model.embed_text(text)
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        return self.embedding_model.embed_texts(texts)
    
    def embed_documents(self, documents: List[str], chunk_size: int = 100) -> List[List[float]]:
        """Generate embeddings for documents in chunks."""
        all_embeddings = []
        
        for i in range(0, len(documents), chunk_size):
            chunk = documents[i:i + chunk_size]
            chunk_embeddings = self.embed_texts(chunk)
            all_embeddings.extend(chunk_embeddings)
            
            logger.info(f"Processed {min(i + chunk_size, len(documents))}/{len(documents)} documents")
        
        return all_embeddings
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.embedding_model.get_embedding_dimension()
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Cosine similarity
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        return float(similarity)
    
    def find_most_similar(self, query_embedding: List[float], 
                         candidate_embeddings: List[List[float]], 
                         top_k: int = 5) -> List[Tuple[int, float]]:
        """Find most similar embeddings."""
        similarities = []
        
        for i, candidate in enumerate(candidate_embeddings):
            similarity = self.compute_similarity(query_embedding, candidate)
            similarities.append((i, similarity))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]


class TextSplitter:
    """Text splitter for chunking documents."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text splitter.
        
        Args:
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks."""
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to find a good breaking point (sentence end)
            if end < len(text):
                # Look for sentence endings
                for i in range(end, max(start + self.chunk_size // 2, end - 100), -1):
                    if text[i] in '.!?':
                        end = i + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def split_documents(self, documents: List[str]) -> List[Dict[str, Any]]:
        """Split multiple documents into chunks with metadata."""
        all_chunks = []
        
        for doc_idx, document in enumerate(documents):
            chunks = self.split_text(document)
            
            for chunk_idx, chunk in enumerate(chunks):
                chunk_data = {
                    'text': chunk,
                    'document_id': doc_idx,
                    'chunk_id': chunk_idx,
                    'total_chunks': len(chunks),
                    'start_index': chunk_idx * (self.chunk_size - self.chunk_overlap),
                    'metadata': {
                        'source_document': doc_idx,
                        'chunk_index': chunk_idx,
                        'chunk_length': len(chunk)
                    }
                }
                all_chunks.append(chunk_data)
        
        return all_chunks


def create_embeddings_from_texts(texts: List[str], 
                                provider: str = "sentence-transformers",
                                chunk_size: int = 1000,
                                chunk_overlap: int = 200,
                                **kwargs) -> Dict[str, Any]:
    """
    Create embeddings from texts with automatic chunking.
    
    Args:
        texts: List of texts to embed
        provider: Embedding provider
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        **kwargs: Additional arguments for embedding model
    
    Returns:
        Dictionary containing embeddings and metadata
    """
    # Split texts into chunks
    splitter = TextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks_data = splitter.split_documents(texts)
    
    # Extract chunk texts
    chunk_texts = [chunk['text'] for chunk in chunks_data]
    
    # Generate embeddings
    embedding_manager = EmbeddingManager(provider=provider, **kwargs)
    embeddings = embedding_manager.embed_documents(chunk_texts)
    
    # Combine results
    results = {
        'embeddings': embeddings,
        'chunks': chunks_data,
        'metadata': {
            'total_documents': len(texts),
            'total_chunks': len(chunk_texts),
            'embedding_dimension': embedding_manager.get_dimension(),
            'provider': provider,
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap
        }
    }
    
    return results
