"""
Tests for API server functionality.
"""
import pytest
from unittest.mock import Mock, patch, AsyncMock
import json
from pathlib import Path

# Mock FastAPI dependencies for testing
with patch('fastapi.FastAPI'), \
     patch('uvicorn.run'), \
     patch('src.llm.gpt_client.GPTClient'), \
     patch('src.llm.claude_client.ClaudeClient'):
    
    from api_server import app


class TestAPIServer:
    """Test API server functionality."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from fastapi.testclient import TestClient
        return TestClient(app)
    
    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        with patch('api_server.datetime') as mock_datetime:
            mock_datetime.now.return_value.isoformat.return_value = "2025-01-01T00:00:00"
            
            response = client.get("/health")
            
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert "timestamp" in data
            assert "version" in data
    
    def test_analytics_overview_endpoint(self, client):
        """Test analytics overview endpoint."""
        response = client.get("/analytics/overview")
        
        assert response.status_code == 200
        data = response.json()
        assert "total_requests" in data
        assert "avg_response_time" in data
        assert "success_rate" in data
        assert "popular_models" in data
    
    def test_llm_complete_endpoint(self, client):
        """Test LLM completion endpoint."""
        with patch('api_server.gpt_client') as mock_gpt:
            mock_response = Mock()
            mock_response.content = "Test response"
            mock_response.model = "gpt-4"
            mock_response.usage = {"prompt_tokens": 10, "completion_tokens": 20}
            mock_gpt.complete.return_value = mock_response
            
            payload = {
                "prompt": "Test prompt",
                "model": "gpt-4",
                "max_tokens": 100
            }
            
            response = client.post("/llm/complete", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert data["response"] == "Test response"
            assert data["model"] == "gpt-4"
            assert "usage" in data
    
    def test_llm_chat_endpoint(self, client):
        """Test LLM chat endpoint."""
        with patch('api_server.gpt_client') as mock_gpt:
            mock_response = Mock()
            mock_response.content = "Chat response"
            mock_response.model = "gpt-4"
            mock_response.usage = {"prompt_tokens": 15, "completion_tokens": 25}
            mock_gpt.chat.return_value = mock_response
            
            payload = {
                "messages": [
                    {"role": "user", "content": "Hello"}
                ],
                "model": "gpt-4"
            }
            
            response = client.post("/llm/chat", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert data["response"] == "Chat response"
            assert data["model"] == "gpt-4"
    
    def test_templates_list_endpoint(self, client):
        """Test listing templates endpoint."""
        response = client.get("/templates")
        
        assert response.status_code == 200
        data = response.json()
        assert "templates" in data
        assert isinstance(data["templates"], list)
        assert len(data["templates"]) > 0
    
    def test_templates_format_endpoint(self, client):
        """Test template formatting endpoint."""
        payload = {
            "template_name": "summarizer",
            "variables": {
                "text": "This is a test text to summarize"
            }
        }
        
        response = client.post("/templates/format", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert "formatted_prompt" in data
        assert "template_name" in data
    
    def test_embeddings_create_endpoint(self, client):
        """Test creating embeddings endpoint."""
        with patch('api_server.embedding_manager') as mock_embedding:
            mock_embedding.embed_texts.return_value = [[0.1, 0.2, 0.3]]
            mock_embedding.get_dimension.return_value = 3
            
            payload = {
                "texts": ["Test text for embedding"],
                "model": "sentence-transformers"
            }
            
            response = client.post("/embeddings/create", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert "embeddings" in data
            assert "model" in data
            assert "dimension" in data
            assert len(data["embeddings"]) == 1
    
    def test_embeddings_similarity_endpoint(self, client):
        """Test computing similarity endpoint."""
        payload = {
            "embedding1": [1.0, 0.0, 0.0],
            "embedding2": [0.0, 1.0, 0.0]
        }
        
        response = client.post("/embeddings/similarity", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert "similarity" in data
        assert isinstance(data["similarity"], float)
        assert 0.0 <= data["similarity"] <= 1.0
    
    def test_vector_store_add_endpoint(self, client):
        """Test adding documents to vector store endpoint."""
        with patch('api_server.vector_store') as mock_store, \
             patch('api_server.embedding_manager') as mock_embedding:
            
            mock_embedding.embed_texts.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
            mock_store.add_documents.return_value = ["doc1", "doc2"]
            
            payload = {
                "texts": ["First document", "Second document"],
                "metadata": [{"type": "text"}, {"type": "text"}]
            }
            
            response = client.post("/vector-store/add", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert "document_ids" in data
            assert "count" in data
            assert data["count"] == 2
    
    def test_vector_store_search_endpoint(self, client):
        """Test searching vector store endpoint."""
        with patch('api_server.vector_store') as mock_store, \
             patch('api_server.embedding_manager') as mock_embedding:
            
            mock_embedding.embed_text.return_value = [0.1, 0.2, 0.3]
            
            # Mock search results
            from src.utils.vector_store import VectorDocument
            mock_results = [
                VectorDocument(
                    id="doc1",
                    content="Test document",
                    embedding=[0.1, 0.2, 0.3],
                    metadata={"type": "test"}
                )
            ]
            mock_store.similarity_search.return_value = mock_results
            
            payload = {
                "query": "test query",
                "k": 5,
                "similarity_threshold": 0.7
            }
            
            response = client.post("/vector-store/search", json=payload)
            
            assert response.status_code == 200
            data = response.json()
            assert "results" in data
            assert "query" in data
            assert "count" in data
    
    def test_vector_store_stats_endpoint(self, client):
        """Test vector store statistics endpoint."""
        with patch('api_server.vector_store') as mock_store:
            mock_store.get_stats.return_value = {
                "total_documents": 100,
                "embedding_dimension": 384,
                "store_type": "faiss"
            }
            
            response = client.get("/vector-store/stats")
            
            assert response.status_code == 200
            data = response.json()
            assert "total_documents" in data
            assert "embedding_dimension" in data
            assert "store_type" in data
    
    def test_config_models_endpoint(self, client):
        """Test models configuration endpoint."""
        response = client.get("/config/models")
        
        assert response.status_code == 200
        data = response.json()
        assert "openai_models" in data
        assert "anthropic_models" in data
        assert "embedding_models" in data


class TestAPIServerErrorHandling:
    """Test API server error handling."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from fastapi.testclient import TestClient
        return TestClient(app)
    
    def test_llm_complete_error(self, client):
        """Test LLM completion error handling."""
        with patch('api_server.gpt_client') as mock_gpt:
            mock_gpt.complete.side_effect = Exception("API Error")
            
            payload = {
                "prompt": "Test prompt",
                "model": "gpt-4"
            }
            
            response = client.post("/llm/complete", json=payload)
            
            assert response.status_code == 500
            data = response.json()
            assert "error" in data
            assert "message" in data
    
    def test_invalid_template_name(self, client):
        """Test invalid template name error."""
        payload = {
            "template_name": "non_existent_template",
            "variables": {}
        }
        
        response = client.post("/templates/format", json=payload)
        
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
    
    def test_invalid_embedding_input(self, client):
        """Test invalid embedding input."""
        payload = {
            "texts": [],  # Empty list
            "model": "test"
        }
        
        response = client.post("/embeddings/create", json=payload)
        
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
    
    def test_invalid_similarity_input(self, client):
        """Test invalid similarity computation input."""
        payload = {
            "embedding1": [1.0, 0.0],  # Different dimensions
            "embedding2": [0.0, 1.0, 0.0]
        }
        
        response = client.post("/embeddings/similarity", json=payload)
        
        assert response.status_code == 400
        data = response.json()
        assert "error" in data


class TestAPIServerValidation:
    """Test API server input validation."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from fastapi.testclient import TestClient
        return TestClient(app)
    
    def test_llm_complete_validation(self, client):
        """Test LLM completion input validation."""
        # Missing required field
        payload = {
            "model": "gpt-4"
            # Missing "prompt"
        }
        
        response = client.post("/llm/complete", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_embeddings_create_validation(self, client):
        """Test embeddings creation validation."""
        # Missing required field
        payload = {
            "model": "test"
            # Missing "texts"
        }
        
        response = client.post("/embeddings/create", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_vector_store_search_validation(self, client):
        """Test vector store search validation."""
        # Missing required field
        payload = {
            "k": 5
            # Missing "query"
        }
        
        response = client.post("/vector-store/search", json=payload)
        assert response.status_code == 422  # Validation error


class TestAPIServerIntegration:
    """Integration tests for API server."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        from fastapi.testclient import TestClient
        return TestClient(app)
    
    def test_full_workflow(self, client):
        """Test complete API workflow."""
        # 1. Check health
        response = client.get("/health")
        assert response.status_code == 200
        
        # 2. Get templates
        response = client.get("/templates")
        assert response.status_code == 200
        templates = response.json()["templates"]
        
        # 3. Create embeddings
        with patch('api_server.embedding_manager') as mock_embedding:
            mock_embedding.embed_texts.return_value = [[0.1, 0.2, 0.3]]
            mock_embedding.get_dimension.return_value = 3
            
            payload = {
                "texts": ["Test document"],
                "model": "sentence-transformers"
            }
            
            response = client.post("/embeddings/create", json=payload)
            assert response.status_code == 200
        
        # 4. Add to vector store
        with patch('api_server.vector_store') as mock_store, \
             patch('api_server.embedding_manager') as mock_embedding:
            
            mock_embedding.embed_texts.return_value = [[0.1, 0.2, 0.3]]
            mock_store.add_documents.return_value = ["doc1"]
            
            payload = {
                "texts": ["Test document"],
                "metadata": [{"type": "test"}]
            }
            
            response = client.post("/vector-store/add", json=payload)
            assert response.status_code == 200
        
        # 5. Search vector store
        with patch('api_server.vector_store') as mock_store, \
             patch('api_server.embedding_manager') as mock_embedding:
            
            mock_embedding.embed_text.return_value = [0.1, 0.2, 0.3]
            mock_store.similarity_search.return_value = []
            
            payload = {
                "query": "test",
                "k": 5
            }
            
            response = client.post("/vector-store/search", json=payload)
            assert response.status_code == 200
        
        # 6. Get analytics
        response = client.get("/analytics/overview")
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__])
