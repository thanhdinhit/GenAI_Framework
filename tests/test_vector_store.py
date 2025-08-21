"""
Tests for vector store functionality.
"""
import pytest
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os
from pathlib import Path

from src.utils.vector_store import (
    VectorDocument, BaseVectorStore, InMemoryVectorStore, 
    VectorStoreManager
)


class TestVectorDocument:
    """Test VectorDocument model."""
    
    def test_vector_document_creation(self):
        """Test creating a vector document."""
        doc = VectorDocument(
            id="test_id",
            content="Test content",
            embedding=[0.1, 0.2, 0.3],
            metadata={"type": "test"}
        )
        assert doc.id == "test_id"
        assert doc.content == "Test content"
        assert doc.embedding == [0.1, 0.2, 0.3]
        assert doc.metadata == {"type": "test"}
    
    def test_vector_document_to_dict(self):
        """Test converting vector document to dictionary."""
        doc = VectorDocument(
            id="test_id",
            content="Test content",
            embedding=[0.1, 0.2, 0.3],
            metadata={"type": "test"}
        )
        doc_dict = doc.to_dict()
        
        assert doc_dict["id"] == "test_id"
        assert doc_dict["content"] == "Test content"
        assert doc_dict["embedding"] == [0.1, 0.2, 0.3]
        assert doc_dict["metadata"] == {"type": "test"}


class TestInMemoryVectorStore:
    """Test in-memory vector store functionality."""
    
    @pytest.fixture
    def vector_store(self):
        """Create test vector store."""
        return InMemoryVectorStore(embedding_dim=3)
    
    def test_vector_store_creation(self):
        """Test creating vector store."""
        store = InMemoryVectorStore(embedding_dim=128)
        assert store.embedding_dim == 128
        assert len(store.documents) == 0
        assert len(store.embeddings) == 0
    
    def test_add_document(self, vector_store):
        """Test adding a document."""
        doc = VectorDocument(
            id="test_1",
            content="Test document",
            embedding=[0.1, 0.2, 0.3],
            metadata={"category": "test"}
        )
        
        vector_store.add_document(doc)
        
        assert len(vector_store.documents) == 1
        assert len(vector_store.embeddings) == 1
        assert vector_store.documents[0] == doc
        np.testing.assert_array_equal(
            vector_store.embeddings[0], 
            np.array([0.1, 0.2, 0.3])
        )
    
    def test_add_documents_batch(self, vector_store):
        """Test adding multiple documents."""
        docs = [
            VectorDocument(
                id=f"test_{i}",
                content=f"Test document {i}",
                embedding=[0.1 * i, 0.2 * i, 0.3 * i],
                metadata={"index": i}
            )
            for i in range(1, 4)
        ]
        
        vector_store.add_documents(docs)
        
        assert len(vector_store.documents) == 3
        assert len(vector_store.embeddings) == 3
    
    def test_similarity_search(self, vector_store):
        """Test similarity search."""
        # Add test documents
        docs = [
            VectorDocument(
                id="doc1",
                content="First document",
                embedding=[1.0, 0.0, 0.0],
                metadata={}
            ),
            VectorDocument(
                id="doc2", 
                content="Second document",
                embedding=[0.0, 1.0, 0.0],
                metadata={}
            ),
            VectorDocument(
                id="doc3",
                content="Third document", 
                embedding=[0.0, 0.0, 1.0],
                metadata={}
            )
        ]
        vector_store.add_documents(docs)
        
        # Search with query similar to first document
        query_embedding = np.array([0.9, 0.1, 0.0])
        results = vector_store.similarity_search(query_embedding, k=2)
        
        assert len(results) == 2
        assert results[0].id == "doc1"  # Most similar should be first
    
    def test_similarity_search_with_threshold(self, vector_store):
        """Test similarity search with threshold."""
        docs = [
            VectorDocument(
                id="doc1",
                content="Similar document",
                embedding=[1.0, 0.0, 0.0],
                metadata={}
            ),
            VectorDocument(
                id="doc2",
                content="Different document",
                embedding=[0.0, 0.0, 1.0], 
                metadata={}
            )
        ]
        vector_store.add_documents(docs)
        
        query_embedding = np.array([0.9, 0.0, 0.1])
        results = vector_store.similarity_search(
            query_embedding, 
            k=10, 
            similarity_threshold=0.8
        )
        
        # Only the similar document should pass threshold
        assert len(results) == 1
        assert results[0].id == "doc1"
    
    def test_get_document(self, vector_store):
        """Test getting document by ID."""
        doc = VectorDocument(
            id="test_doc",
            content="Test content",
            embedding=[0.1, 0.2, 0.3],
            metadata={}
        )
        vector_store.add_document(doc)
        
        retrieved = vector_store.get_document("test_doc")
        assert retrieved is not None
        assert retrieved.id == "test_doc"
        assert retrieved.content == "Test content"
        
        # Test non-existent document
        assert vector_store.get_document("non_existent") is None
    
    def test_delete_document(self, vector_store):
        """Test deleting document."""
        doc = VectorDocument(
            id="to_delete",
            content="Will be deleted",
            embedding=[0.1, 0.2, 0.3],
            metadata={}
        )
        vector_store.add_document(doc)
        
        assert len(vector_store.documents) == 1
        
        success = vector_store.delete_document("to_delete")
        assert success is True
        assert len(vector_store.documents) == 0
        assert len(vector_store.embeddings) == 0
        
        # Test deleting non-existent document
        success = vector_store.delete_document("non_existent")
        assert success is False
    
    def test_update_document(self, vector_store):
        """Test updating document."""
        original_doc = VectorDocument(
            id="update_me",
            content="Original content",
            embedding=[0.1, 0.2, 0.3],
            metadata={"version": 1}
        )
        vector_store.add_document(original_doc)
        
        updated_doc = VectorDocument(
            id="update_me",
            content="Updated content",
            embedding=[0.4, 0.5, 0.6],
            metadata={"version": 2}
        )
        
        success = vector_store.update_document(updated_doc)
        assert success is True
        
        retrieved = vector_store.get_document("update_me")
        assert retrieved.content == "Updated content"
        assert retrieved.metadata["version"] == 2
        np.testing.assert_array_equal(
            vector_store.embeddings[0],
            np.array([0.4, 0.5, 0.6])
        )
    
    def test_get_stats(self, vector_store):
        """Test getting statistics."""
        stats = vector_store.get_stats()
        
        assert "total_documents" in stats
        assert "embedding_dimension" in stats
        assert "store_type" in stats
        assert stats["total_documents"] == 0
        assert stats["embedding_dimension"] == 3
        assert stats["store_type"] == "memory"
        
        # Add some documents and check again
        docs = [
            VectorDocument(
                id=f"doc_{i}",
                content=f"Document {i}",
                embedding=[float(i), float(i), float(i)],
                metadata={}
            )
            for i in range(3)
        ]
        vector_store.add_documents(docs)
        
        stats = vector_store.get_stats()
        assert stats["total_documents"] == 3
    
    def test_clear(self, vector_store):
        """Test clearing vector store."""
        docs = [
            VectorDocument(
                id=f"doc_{i}",
                content=f"Document {i}",
                embedding=[float(i), float(i), float(i)],
                metadata={}
            )
            for i in range(5)
        ]
        vector_store.add_documents(docs)
        
        assert len(vector_store.documents) == 5
        
        vector_store.clear()
        
        assert len(vector_store.documents) == 0
        assert len(vector_store.embeddings) == 0


class TestVectorStoreManager:
    """Test vector store manager functionality."""
    
    def test_create_memory_store(self):
        """Test creating memory vector store."""
        manager = VectorStoreManager(store_type="memory", embedding_dim=128)
        
        assert isinstance(manager, InMemoryVectorStore)
        assert manager.embedding_dim == 128
    
    def test_create_faiss_store_fallback(self):
        """Test creating FAISS store with fallback."""
        # This should fallback to memory store if FAISS not available
        with patch('src.utils.vector_store.FAISSVectorStore', side_effect=ImportError):
            manager = VectorStoreManager(store_type="faiss", embedding_dim=128)
            assert isinstance(manager, InMemoryVectorStore)
    
    def test_create_chromadb_store_fallback(self):
        """Test creating ChromaDB store with fallback."""
        # This should fallback to memory store if ChromaDB not available
        with patch('src.utils.vector_store.ChromaVectorStore', side_effect=ImportError):
            manager = VectorStoreManager(store_type="chromadb", embedding_dim=128)
            assert isinstance(manager, InMemoryVectorStore)
    
    def test_invalid_store_type(self):
        """Test creating store with invalid type."""
        manager = VectorStoreManager(store_type="invalid", embedding_dim=128)
        # Should fallback to memory store
        assert isinstance(manager, InMemoryVectorStore)


class TestVectorStoreIntegration:
    """Integration tests for vector store."""
    
    def test_full_workflow(self):
        """Test complete vector store workflow."""
        store = InMemoryVectorStore(embedding_dim=4)
        
        # Add documents
        docs = [
            VectorDocument(
                id="ai_doc",
                content="Artificial Intelligence is transforming technology",
                embedding=[0.8, 0.2, 0.1, 0.0],
                metadata={"category": "AI", "year": 2023}
            ),
            VectorDocument(
                id="ml_doc", 
                content="Machine Learning enables computers to learn",
                embedding=[0.7, 0.3, 0.0, 0.1],
                metadata={"category": "ML", "year": 2023}
            ),
            VectorDocument(
                id="dl_doc",
                content="Deep Learning uses neural networks",
                embedding=[0.6, 0.4, 0.1, 0.2],
                metadata={"category": "DL", "year": 2023}
            )
        ]
        
        store.add_documents(docs)
        assert store.get_stats()["total_documents"] == 3
        
        # Search for AI-related content
        ai_query = np.array([0.9, 0.1, 0.0, 0.0])
        results = store.similarity_search(ai_query, k=2)
        
        assert len(results) == 2
        assert results[0].id == "ai_doc"  # Most similar
        
        # Update a document
        updated_doc = VectorDocument(
            id="ai_doc",
            content="Updated: AI is revolutionizing everything",
            embedding=[0.9, 0.1, 0.05, 0.0],
            metadata={"category": "AI", "year": 2024, "updated": True}
        )
        
        success = store.update_document(updated_doc)
        assert success is True
        
        retrieved = store.get_document("ai_doc")
        assert "Updated:" in retrieved.content
        assert retrieved.metadata["year"] == 2024
        
        # Delete a document
        success = store.delete_document("dl_doc")
        assert success is True
        assert store.get_stats()["total_documents"] == 2
        
        # Clear all documents
        store.clear()
        assert store.get_stats()["total_documents"] == 0


if __name__ == "__main__":
    pytest.main([__file__])
