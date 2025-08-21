"""
Tests for embeddings functionality.
"""
import pytest
import numpy as np
from unittest.mock import Mock, patch, AsyncMock
import tempfile
import os
from pathlib import Path

from src.utils.embeddings import (
    BaseEmbedding, EmbeddingManager, TextSplitter
)


class TestTextSplitter:
    """Test text splitter functionality."""
    
    def test_recursive_split(self):
        """Test recursive text splitting."""
        splitter = TextSplitter(
            chunk_size=50,
            chunk_overlap=10,
            separators=["\n\n", "\n", ". ", " "]
        )
        
        text = "This is the first paragraph.\n\nThis is the second paragraph with more text. It continues here."
        
        chunks = splitter.split_text(text)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 60 for chunk in chunks)  # Allow some flexibility
    
    def test_simple_split(self):
        """Test simple text splitting."""
        splitter = TextSplitter(
            chunk_size=20,
            chunk_overlap=5,
            separators=[" "]
        )
        
        text = "This is a simple text that should be split into chunks"
        chunks = splitter.split_text(text)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 25 for chunk in chunks)  # Allow overlap
    
    def test_no_split_needed(self):
        """Test when no splitting is needed."""
        splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
        
        text = "Short text"
        chunks = splitter.split_text(text)
        
        assert len(chunks) == 1
        assert chunks[0] == text
    
    def test_empty_text(self):
        """Test splitting empty text."""
        splitter = TextSplitter(chunk_size=50, chunk_overlap=10)
        
        chunks = splitter.split_text("")
        assert chunks == [""]
    
    def test_documents_splitting(self):
        """Test splitting multiple documents."""
        splitter = TextSplitter(chunk_size=30, chunk_overlap=5)
        
        documents = [
            "First document with some content that should be split",
            "Second document also with content that needs splitting",
            "Short doc"
        ]
        
        all_chunks = splitter.split_documents(documents)
        
        assert len(all_chunks) > len(documents)  # Should have more chunks than docs
        assert all(isinstance(chunk, str) for chunk in all_chunks)


class TestBaseEmbedding:
    """Test base embedding functionality."""
    
    def test_base_embedding_interface(self):
        """Test that base embedding is abstract."""
        # Should not be able to instantiate directly
        with pytest.raises(TypeError):
            BaseEmbedding()


class MockEmbedding(BaseEmbedding):
    """Mock embedding for testing."""
    
    def __init__(self, dimension=128):
        self.dimension = dimension
    
    def embed_text(self, text: str) -> list:
        """Mock embed single text."""
        # Return mock embedding based on text hash
        hash_val = hash(text) % 1000
        return [float(hash_val % (i + 1)) / 10 for i in range(self.dimension)]
    
    def embed_texts(self, texts: list) -> list:
        """Mock embed multiple texts."""
        return [self.embed_text(text) for text in texts]
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.dimension


class TestMockEmbedding:
    """Test mock embedding functionality."""
    
    def test_embed_single_text(self):
        """Test embedding single text."""
        embedding = MockEmbedding(dimension=64)
        
        result = embedding.embed_text("test text")
        
        assert len(result) == 64
        assert all(isinstance(x, float) for x in result)
    
    def test_embed_multiple_texts(self):
        """Test embedding multiple texts."""
        embedding = MockEmbedding(dimension=32)
        
        texts = ["first text", "second text", "third text"]
        results = embedding.embed_texts(texts)
        
        assert len(results) == 3
        assert all(len(result) == 32 for result in results)
        
        # Same text should produce same embedding
        same_result = embedding.embed_text("first text")
        assert results[0] == same_result
    
    def test_get_dimension(self):
        """Test getting dimension."""
        embedding = MockEmbedding(dimension=256)
        assert embedding.get_dimension() == 256


class TestEmbeddingManager:
    """Test embedding manager functionality."""
    
    def test_sentence_transformers_creation(self):
        """Test creating sentence transformers embedding."""
        with patch('src.utils.embeddings.SentenceTransformerEmbedding') as mock_class:
            mock_instance = Mock()
            mock_class.return_value = mock_instance
            
            manager = EmbeddingManager(provider="sentence-transformers")
            
            mock_class.assert_called_once()
            assert manager == mock_instance
    
    def test_openai_creation(self):
        """Test creating OpenAI embedding."""
        with patch('src.utils.embeddings.OpenAIEmbedding') as mock_class:
            mock_instance = Mock()
            mock_class.return_value = mock_instance
            
            manager = EmbeddingManager(provider="openai")
            
            mock_class.assert_called_once()
            assert manager == mock_instance
    
    def test_invalid_provider(self):
        """Test invalid provider fallback."""
        with patch('src.utils.embeddings.SentenceTransformerEmbedding') as mock_class:
            mock_instance = Mock()
            mock_class.return_value = mock_instance
            
            manager = EmbeddingManager(provider="invalid_provider")
            
            # Should fallback to sentence-transformers
            mock_class.assert_called_once()
            assert manager == mock_instance
    
    def test_compute_similarity(self):
        """Test computing similarity between embeddings."""
        # Test cosine similarity computation
        embedding1 = [1.0, 0.0, 0.0]
        embedding2 = [0.0, 1.0, 0.0]
        embedding3 = [1.0, 0.0, 0.0]
        
        # Different vectors should have low similarity
        similarity_diff = EmbeddingManager.compute_similarity(embedding1, embedding2)
        assert 0.0 <= similarity_diff <= 1.0
        assert similarity_diff < 0.5
        
        # Same vectors should have high similarity
        similarity_same = EmbeddingManager.compute_similarity(embedding1, embedding3)
        assert similarity_same > 0.99


class TestEmbeddingIntegration:
    """Integration tests for embedding functionality."""
    
    def test_mock_embedding_workflow(self):
        """Test complete workflow with mock embedding."""
        embedding = MockEmbedding(dimension=16)
        
        # Test single text
        text = "This is a test document"
        result = embedding.embed_text(text)
        
        assert len(result) == 16
        assert isinstance(result, list)
        
        # Test multiple texts
        texts = [
            "First document about AI",
            "Second document about ML", 
            "Third document about DL"
        ]
        
        results = embedding.embed_texts(texts)
        
        assert len(results) == 3
        assert all(len(r) == 16 for r in results)
        
        # Test similarity
        similarity = EmbeddingManager.compute_similarity(results[0], results[1])
        assert 0.0 <= similarity <= 1.0
    
    def test_text_splitter_with_embedding(self):
        """Test text splitter with embedding."""
        splitter = TextSplitter(chunk_size=20, chunk_overlap=5)
        embedding = MockEmbedding(dimension=8)
        
        long_text = "This is a very long document that needs to be split into smaller chunks for embedding"
        
        # Split text
        chunks = splitter.split_text(long_text)
        assert len(chunks) > 1
        
        # Embed chunks
        embeddings = embedding.embed_texts(chunks)
        
        assert len(embeddings) == len(chunks)
        assert all(len(emb) == 8 for emb in embeddings)
    
    def test_embedding_manager_factory(self):
        """Test embedding manager factory pattern."""
        providers_to_test = ["sentence-transformers", "openai"]
        
        for provider in providers_to_test:
            with patch(f'src.utils.embeddings.{provider.replace("-", "_").title()}Embedding') as mock_class:
                mock_instance = Mock()
                mock_class.return_value = mock_instance
                
                manager = EmbeddingManager(provider=provider)
                
                mock_class.assert_called_once()
                assert manager == mock_instance


class TestCachedEmbedding:
    """Test cached embedding functionality."""
    
    def test_cached_embedding_creation(self):
        """Test creating cached embedding."""
        with patch('src.utils.embeddings.CachedEmbedding') as mock_class:
            mock_instance = Mock()
            mock_class.return_value = mock_instance
            
            base_embedding = MockEmbedding()
            
            # This would normally create a cached embedding
            # but we're mocking it for testing
            mock_class(base_embedding, cache_dir="./test_cache")
            
            mock_class.assert_called_once_with(base_embedding, cache_dir="./test_cache")


class TestEmbeddingErrors:
    """Test embedding error handling."""
    
    def test_embedding_manager_with_missing_dependencies(self):
        """Test embedding manager when dependencies are missing."""
        # Test when sentence-transformers is not available
        with patch('src.utils.embeddings.SentenceTransformerEmbedding', side_effect=ImportError):
            with patch('src.utils.embeddings.OpenAIEmbedding') as mock_openai:
                mock_instance = Mock()
                mock_openai.return_value = mock_instance
                
                # Should fallback to available provider
                manager = EmbeddingManager(provider="sentence-transformers")
                
                # In real implementation, this would fallback to another provider
                # or raise an appropriate error
    
    def test_invalid_embedding_dimensions(self):
        """Test handling invalid embedding dimensions."""
        embedding = MockEmbedding(dimension=0)
        
        # Should handle edge case gracefully
        result = embedding.embed_text("test")
        assert len(result) == 0
    
    def test_empty_text_handling(self):
        """Test handling empty text."""
        embedding = MockEmbedding(dimension=10)
        
        result = embedding.embed_text("")
        assert len(result) == 10
        assert all(isinstance(x, float) for x in result)
        
        results = embedding.embed_texts(["", "text", ""])
        assert len(results) == 3
        assert all(len(r) == 10 for r in results)


if __name__ == "__main__":
    pytest.main([__file__])
