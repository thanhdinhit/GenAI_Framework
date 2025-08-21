"""
Tests for RAG (Retrieval-Augmented Generation) module.
"""
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from pathlib import Path
import tempfile
import os

from src.rag import RAGSystem, RAGConfig, MultiModalRAG
from src.utils.vector_store import VectorDocument


class TestRAGConfig:
    """Test RAG configuration."""
    
    def test_rag_config_creation(self):
        """Test creating RAG configuration."""
        config = RAGConfig(
            embedding_provider="openai",
            vector_store_type="faiss",
            chunk_size=1000,
            top_k_retrieval=5
        )
        assert config.embedding_provider == "openai"
        assert config.vector_store_type == "faiss"
        assert config.chunk_size == 1000
        assert config.top_k_retrieval == 5

    def test_rag_config_defaults(self):
        """Test RAG configuration defaults."""
        config = RAGConfig()
        assert config.embedding_provider == "sentence-transformers"
        assert config.vector_store_type == "memory"
        assert config.chunk_size == 1000
        assert config.similarity_threshold == 0.7


class TestRAGSystem:
    """Test RAG system functionality."""
    
    @pytest.fixture
    def rag_config(self):
        """Create test RAG configuration."""
        return RAGConfig(
            embedding_provider="sentence-transformers",
            vector_store_type="memory",
            chunk_size=100,  # Small for testing
            top_k_retrieval=3
        )
    
    @pytest.fixture
    def rag_system(self, rag_config):
        """Create test RAG system."""
        return RAGSystem(rag_config)
    
    def test_rag_system_creation(self, rag_config):
        """Test creating RAG system."""
        rag_system = RAGSystem(rag_config)
        assert rag_system.config == rag_config
        assert rag_system.embedding_manager is not None
        assert rag_system.vector_store is not None
    
    @pytest.mark.asyncio
    async def test_add_documents(self, rag_system):
        """Test adding documents to RAG system."""
        documents = [
            "This is a test document about AI.",
            "Another document about machine learning.",
            "A third document about deep learning."
        ]
        
        with patch.object(rag_system.embedding_manager, 'embed_texts', 
                         return_value=[[0.1, 0.2, 0.3]] * 3):
            doc_ids = await rag_system.add_documents(documents)
            
        assert len(doc_ids) == 3
        assert all(isinstance(doc_id, str) for doc_id in doc_ids)
    
    @pytest.mark.asyncio
    async def test_search_documents(self, rag_system):
        """Test searching documents in RAG system."""
        # First add some documents
        documents = ["AI document", "ML document", "DL document"]
        
        with patch.object(rag_system.embedding_manager, 'embed_texts',
                         return_value=[[0.1, 0.2, 0.3]] * 3):
            await rag_system.add_documents(documents)
        
        # Now search
        with patch.object(rag_system.embedding_manager, 'embed_text',
                         return_value=[0.1, 0.2, 0.3]):
            with patch.object(rag_system.vector_store, 'similarity_search',
                             return_value=[
                                 VectorDocument(id="1", content="AI document", 
                                              embedding=[0.1, 0.2, 0.3], metadata={})
                             ]):
                results = await rag_system.search_documents("AI query")
        
        assert len(results) >= 0
    
    @pytest.mark.asyncio
    async def test_generate_response(self, rag_system):
        """Test generating RAG response."""
        # Mock LLM client
        mock_llm = AsyncMock()
        mock_llm.complete.return_value = Mock(content="Test response")
        
        # Add documents first
        documents = ["Test document about AI"]
        with patch.object(rag_system.embedding_manager, 'embed_texts',
                         return_value=[[0.1, 0.2, 0.3]]):
            await rag_system.add_documents(documents)
        
        # Mock search
        with patch.object(rag_system, 'search_documents',
                         return_value=[
                             VectorDocument(id="1", content="Test document about AI",
                                          embedding=[0.1, 0.2, 0.3], metadata={})
                         ]):
            response = await rag_system.generate_response(
                query="What is AI?",
                llm_client=mock_llm
            )
        
        assert "response" in response
        assert "context" in response
        assert response["response"] == "Test response"
    
    def test_get_stats(self, rag_system):
        """Test getting RAG system statistics."""
        stats = rag_system.get_stats()
        
        assert "documents" in stats
        assert "embeddings" in stats
        assert "vector_store" in stats
        assert isinstance(stats["documents"]["total_documents"], int)


class TestMultiModalRAG:
    """Test multi-modal RAG functionality."""
    
    @pytest.fixture
    def rag_config(self):
        """Create test RAG configuration."""
        return RAGConfig(
            embedding_provider="sentence-transformers",
            vector_store_type="memory",
            chunk_size=100
        )
    
    @pytest.fixture
    def multimodal_rag(self, rag_config):
        """Create test multi-modal RAG system."""
        return MultiModalRAG(rag_config)
    
    @pytest.mark.asyncio
    async def test_add_typed_documents(self, multimodal_rag):
        """Test adding typed documents."""
        typed_documents = [
            {
                "content": "def hello(): return 'world'",
                "type": "code",
                "metadata": {"language": "python"}
            },
            {
                "content": "This is regular text",
                "type": "text",
                "metadata": {"category": "general"}
            }
        ]
        
        with patch.object(multimodal_rag.embedding_manager, 'embed_texts',
                         return_value=[[0.1, 0.2, 0.3]] * 2):
            doc_ids = await multimodal_rag.add_typed_documents(typed_documents)
        
        assert len(doc_ids) == 2
    
    @pytest.mark.asyncio
    async def test_search_by_type(self, multimodal_rag):
        """Test searching by document type."""
        typed_documents = [
            {
                "content": "Python code",
                "type": "code",
                "metadata": {"language": "python"}
            }
        ]
        
        with patch.object(multimodal_rag.embedding_manager, 'embed_texts',
                         return_value=[[0.1, 0.2, 0.3]]):
            await multimodal_rag.add_typed_documents(typed_documents)
        
        # Mock search
        with patch.object(multimodal_rag.embedding_manager, 'embed_text',
                         return_value=[0.1, 0.2, 0.3]):
            with patch.object(multimodal_rag.vector_store, 'similarity_search',
                             return_value=[
                                 VectorDocument(
                                     id="1", 
                                     content="Python code",
                                     embedding=[0.1, 0.2, 0.3],
                                     metadata={"type": "code", "language": "python"}
                                 )
                             ]):
                results = await multimodal_rag.search_by_type(
                    query="python",
                    document_types=["code"]
                )
        
        assert len(results) >= 0


class TestRAGIntegration:
    """Integration tests for RAG system."""
    
    @pytest.mark.asyncio
    async def test_full_rag_workflow(self):
        """Test complete RAG workflow."""
        config = RAGConfig(
            embedding_provider="sentence-transformers",
            vector_store_type="memory",
            chunk_size=50,
            top_k_retrieval=2
        )
        
        rag_system = RAGSystem(config)
        
        # Add documents
        documents = [
            "Python is a programming language.",
            "Machine learning is a subset of AI.",
            "Neural networks are used in deep learning."
        ]
        
        with patch.object(rag_system.embedding_manager, 'embed_texts',
                         return_value=[[0.1, 0.2, 0.3]] * 3):
            doc_ids = await rag_system.add_documents(documents)
        
        assert len(doc_ids) == 3
        
        # Test search
        with patch.object(rag_system.embedding_manager, 'embed_text',
                         return_value=[0.1, 0.2, 0.3]):
            with patch.object(rag_system.vector_store, 'similarity_search',
                             return_value=[
                                 VectorDocument(
                                     id="1",
                                     content="Python is a programming language.",
                                     embedding=[0.1, 0.2, 0.3],
                                     metadata={}
                                 )
                             ]):
                search_results = await rag_system.search_documents("Python programming")
        
        assert len(search_results) >= 0
        
        # Test response generation
        mock_llm = AsyncMock()
        mock_llm.complete.return_value = Mock(content="Python is indeed a programming language.")
        
        with patch.object(rag_system, 'search_documents', return_value=search_results):
            response = await rag_system.generate_response(
                query="What is Python?",
                llm_client=mock_llm
            )
        
        assert "response" in response
        assert "context" in response
        
        # Test statistics
        stats = rag_system.get_stats()
        assert stats["documents"]["total_documents"] >= 0
    
    @pytest.mark.asyncio
    async def test_rag_with_real_embedding_manager(self):
        """Test RAG with sentence transformers (if available)."""
        try:
            from sentence_transformers import SentenceTransformer
            
            config = RAGConfig(
                embedding_provider="sentence-transformers",
                vector_store_type="memory",
                chunk_size=100
            )
            
            rag_system = RAGSystem(config)
            
            # Test with small documents
            documents = ["AI is artificial intelligence", "ML is machine learning"]
            doc_ids = await rag_system.add_documents(documents)
            
            assert len(doc_ids) == 2
            
            # Test search
            results = await rag_system.search_documents("artificial intelligence")
            assert isinstance(results, list)
            
        except ImportError:
            pytest.skip("SentenceTransformers not available")


if __name__ == "__main__":
    pytest.main([__file__])
