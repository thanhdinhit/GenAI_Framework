"""
Vector database utilities for embeddings and semantic search.
"""
import os
import json
import pickle
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import uuid
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("FAISS not available. Install with: pip install faiss-cpu")

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    logger.warning("ChromaDB not available. Install with: pip install chromadb")

try:
    import weaviate
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False
    logger.warning("Weaviate not available. Install with: pip install weaviate-client")


@dataclass
class VectorDocument:
    """Document with vector embedding."""
    id: str
    content: str
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.id is None:
            self.id = str(uuid.uuid4())


@dataclass
class SearchResult:
    """Search result with similarity score."""
    document: VectorDocument
    score: float
    distance: float


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""
    
    @abstractmethod
    def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """Add documents to the vector store."""
        pass
    
    @abstractmethod
    def search(self, query_embedding: List[float], k: int = 10, 
               filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search for similar documents."""
        pass
    
    @abstractmethod
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents by IDs."""
        pass
    
    @abstractmethod
    def get_document(self, document_id: str) -> Optional[VectorDocument]:
        """Get document by ID."""
        pass
    
    @abstractmethod
    def update_document(self, document: VectorDocument) -> bool:
        """Update existing document."""
        pass
    
    @abstractmethod
    def count(self) -> int:
        """Get total number of documents."""
        pass


class InMemoryVectorStore(BaseVectorStore):
    """Simple in-memory vector store using numpy."""
    
    def __init__(self, embedding_dim: int = 768):
        """
        Initialize in-memory vector store.
        
        Args:
            embedding_dim: Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self.documents: Dict[str, VectorDocument] = {}
        self.embeddings: List[List[float]] = []
        self.document_ids: List[str] = []
        
    def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """Add documents to the store."""
        added_ids = []
        
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
            
            if len(doc.embedding) != self.embedding_dim:
                raise ValueError(f"Embedding dimension mismatch. Expected {self.embedding_dim}, got {len(doc.embedding)}")
            
            self.documents[doc.id] = doc
            self.embeddings.append(doc.embedding)
            self.document_ids.append(doc.id)
            added_ids.append(doc.id)
            
        logger.info(f"Added {len(added_ids)} documents to in-memory vector store")
        return added_ids
    
    def search(self, query_embedding: List[float], k: int = 10, 
               filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search for similar documents using cosine similarity."""
        if not self.embeddings:
            return []
        
        query_array = np.array(query_embedding)
        embeddings_array = np.array(self.embeddings)
        
        # Calculate cosine similarity
        similarities = np.dot(embeddings_array, query_array) / (
            np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_array)
        )
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            doc_id = self.document_ids[idx]
            document = self.documents[doc_id]
            
            # Apply filters if provided
            if filters and not self._match_filters(document, filters):
                continue
                
            score = float(similarities[idx])
            distance = 1.0 - score  # Convert similarity to distance
            
            results.append(SearchResult(
                document=document,
                score=score,
                distance=distance
            ))
        
        return results
    
    def _match_filters(self, document: VectorDocument, filters: Dict[str, Any]) -> bool:
        """Check if document matches filters."""
        if not document.metadata:
            return False
            
        for key, value in filters.items():
            if key not in document.metadata:
                return False
            if document.metadata[key] != value:
                return False
        return True
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents by IDs."""
        deleted_count = 0
        
        for doc_id in document_ids:
            if doc_id in self.documents:
                # Find index and remove from all lists
                idx = self.document_ids.index(doc_id)
                
                del self.documents[doc_id]
                del self.embeddings[idx]
                del self.document_ids[idx]
                deleted_count += 1
        
        logger.info(f"Deleted {deleted_count} documents from vector store")
        return deleted_count > 0
    
    def get_document(self, document_id: str) -> Optional[VectorDocument]:
        """Get document by ID."""
        return self.documents.get(document_id)
    
    def update_document(self, document: VectorDocument) -> bool:
        """Update existing document."""
        if document.id not in self.documents:
            return False
        
        # Find index and update
        idx = self.document_ids.index(document.id)
        self.documents[document.id] = document
        
        if document.embedding:
            self.embeddings[idx] = document.embedding
        
        return True
    
    def count(self) -> int:
        """Get total number of documents."""
        return len(self.documents)
    
    def save_to_disk(self, filepath: str):
        """Save vector store to disk."""
        data = {
            'documents': {doc_id: {
                'id': doc.id,
                'content': doc.content,
                'embedding': doc.embedding,
                'metadata': doc.metadata,
                'created_at': doc.created_at.isoformat() if doc.created_at else None
            } for doc_id, doc in self.documents.items()},
            'embedding_dim': self.embedding_dim
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved vector store to {filepath}")
    
    def load_from_disk(self, filepath: str):
        """Load vector store from disk."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.embedding_dim = data['embedding_dim']
        self.documents = {}
        self.embeddings = []
        self.document_ids = []
        
        for doc_id, doc_data in data['documents'].items():
            doc = VectorDocument(
                id=doc_data['id'],
                content=doc_data['content'],
                embedding=doc_data['embedding'],
                metadata=doc_data['metadata'],
                created_at=datetime.fromisoformat(doc_data['created_at']) if doc_data['created_at'] else None
            )
            
            self.documents[doc_id] = doc
            self.embeddings.append(doc.embedding)
            self.document_ids.append(doc_id)
        
        logger.info(f"Loaded vector store from {filepath}")


class FAISSVectorStore(BaseVectorStore):
    """FAISS-based vector store for high-performance similarity search."""
    
    def __init__(self, embedding_dim: int = 768, index_type: str = "IVFFlat"):
        """
        Initialize FAISS vector store.
        
        Args:
            embedding_dim: Dimension of embeddings
            index_type: Type of FAISS index (IVFFlat, HNSW, etc.)
        """
        if not FAISS_AVAILABLE:
            raise ImportError("FAISS is required for FAISSVectorStore")
        
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.documents: Dict[str, VectorDocument] = {}
        self.id_to_idx: Dict[str, int] = {}
        self.idx_to_id: Dict[int, str] = {}
        self._current_idx = 0
        
        # Initialize FAISS index
        if index_type == "IVFFlat":
            quantizer = faiss.IndexFlatL2(embedding_dim)
            self.index = faiss.IndexIVFFlat(quantizer, embedding_dim, 100)
        elif index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(embedding_dim, 32)
        else:
            self.index = faiss.IndexFlatL2(embedding_dim)
        
        self.is_trained = False
    
    def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """Add documents to FAISS index."""
        embeddings = []
        added_ids = []
        
        for doc in documents:
            if doc.embedding is None:
                raise ValueError(f"Document {doc.id} has no embedding")
            
            embeddings.append(doc.embedding)
            self.documents[doc.id] = doc
            self.id_to_idx[doc.id] = self._current_idx
            self.idx_to_id[self._current_idx] = doc.id
            self._current_idx += 1
            added_ids.append(doc.id)
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Train index if needed
        if not self.is_trained and self.index_type == "IVFFlat":
            if len(embeddings) >= 100:  # Need minimum samples for training
                self.index.train(embeddings_array)
                self.is_trained = True
        
        # Add to index
        if self.is_trained or self.index_type != "IVFFlat":
            self.index.add(embeddings_array)
        
        logger.info(f"Added {len(added_ids)} documents to FAISS vector store")
        return added_ids
    
    def search(self, query_embedding: List[float], k: int = 10, 
               filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search using FAISS index."""
        if self.index.ntotal == 0:
            return []
        
        query_array = np.array([query_embedding], dtype=np.float32)
        
        # Perform search
        distances, indices = self.index.search(query_array, k)
        
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:  # Invalid index
                continue
                
            doc_id = self.idx_to_id.get(idx)
            if not doc_id:
                continue
                
            document = self.documents.get(doc_id)
            if not document:
                continue
            
            # Apply filters if provided
            if filters and not self._match_filters(document, filters):
                continue
            
            score = 1.0 / (1.0 + distance)  # Convert distance to similarity score
            
            results.append(SearchResult(
                document=document,
                score=score,
                distance=float(distance)
            ))
        
        return results
    
    def _match_filters(self, document: VectorDocument, filters: Dict[str, Any]) -> bool:
        """Check if document matches filters."""
        if not document.metadata:
            return False
            
        for key, value in filters.items():
            if key not in document.metadata:
                return False
            if document.metadata[key] != value:
                return False
        return True
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents (FAISS doesn't support deletion, need rebuild)."""
        logger.warning("FAISS doesn't support document deletion. Consider rebuilding index.")
        for doc_id in document_ids:
            if doc_id in self.documents:
                del self.documents[doc_id]
        return True
    
    def get_document(self, document_id: str) -> Optional[VectorDocument]:
        """Get document by ID."""
        return self.documents.get(document_id)
    
    def update_document(self, document: VectorDocument) -> bool:
        """Update document (requires index rebuild for FAISS)."""
        if document.id in self.documents:
            self.documents[document.id] = document
            logger.warning("Document updated in metadata only. Embedding update requires index rebuild.")
            return True
        return False
    
    def count(self) -> int:
        """Get total number of documents."""
        return self.index.ntotal
    
    def save_index(self, filepath: str):
        """Save FAISS index to disk."""
        faiss.write_index(self.index, filepath)
        
        # Save metadata separately
        metadata_path = filepath + ".metadata"
        metadata = {
            'documents': {doc_id: {
                'id': doc.id,
                'content': doc.content,
                'metadata': doc.metadata,
                'created_at': doc.created_at.isoformat() if doc.created_at else None
            } for doc_id, doc in self.documents.items()},
            'id_to_idx': self.id_to_idx,
            'idx_to_id': {str(k): v for k, v in self.idx_to_id.items()},
            'current_idx': self._current_idx,
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved FAISS index to {filepath}")
    
    def load_index(self, filepath: str):
        """Load FAISS index from disk."""
        self.index = faiss.read_index(filepath)
        
        # Load metadata
        metadata_path = filepath + ".metadata"
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        self.embedding_dim = metadata['embedding_dim']
        self.index_type = metadata['index_type']
        self._current_idx = metadata['current_idx']
        self.id_to_idx = metadata['id_to_idx']
        self.idx_to_id = {int(k): v for k, v in metadata['idx_to_id'].items()}
        
        # Reconstruct documents
        self.documents = {}
        for doc_id, doc_data in metadata['documents'].items():
            doc = VectorDocument(
                id=doc_data['id'],
                content=doc_data['content'],
                metadata=doc_data['metadata'],
                created_at=datetime.fromisoformat(doc_data['created_at']) if doc_data['created_at'] else None
            )
            self.documents[doc_id] = doc
        
        self.is_trained = True
        logger.info(f"Loaded FAISS index from {filepath}")


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-based vector store."""
    
    def __init__(self, collection_name: str = "genai_collection", persist_directory: Optional[str] = None):
        """
        Initialize ChromaDB vector store.
        
        Args:
            collection_name: Name of the collection
            persist_directory: Directory to persist data
        """
        if not CHROMA_AVAILABLE:
            raise ImportError("ChromaDB is required for ChromaVectorStore")
        
        self.collection_name = collection_name
        
        if persist_directory:
            self.client = chromadb.PersistentClient(path=persist_directory)
        else:
            self.client = chromadb.Client()
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """Add documents to ChromaDB."""
        ids = [doc.id for doc in documents]
        embeddings = [doc.embedding for doc in documents]
        documents_text = [doc.content for doc in documents]
        metadatas = [doc.metadata or {} for doc in documents]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents_text,
            metadatas=metadatas
        )
        
        logger.info(f"Added {len(ids)} documents to ChromaDB")
        return ids
    
    def search(self, query_embedding: List[float], k: int = 10, 
               filters: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """Search using ChromaDB."""
        where_clause = filters if filters else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_clause
        )
        
        search_results = []
        for i, doc_id in enumerate(results['ids'][0]):
            document = VectorDocument(
                id=doc_id,
                content=results['documents'][0][i],
                metadata=results['metadatas'][0][i]
            )
            
            distance = results['distances'][0][i]
            score = 1.0 - distance  # Convert distance to similarity
            
            search_results.append(SearchResult(
                document=document,
                score=score,
                distance=distance
            ))
        
        return search_results
    
    def delete_documents(self, document_ids: List[str]) -> bool:
        """Delete documents from ChromaDB."""
        self.collection.delete(ids=document_ids)
        logger.info(f"Deleted {len(document_ids)} documents from ChromaDB")
        return True
    
    def get_document(self, document_id: str) -> Optional[VectorDocument]:
        """Get document by ID."""
        results = self.collection.get(ids=[document_id])
        
        if not results['ids']:
            return None
        
        return VectorDocument(
            id=results['ids'][0],
            content=results['documents'][0] if results['documents'] else "",
            metadata=results['metadatas'][0] if results['metadatas'] else {}
        )
    
    def update_document(self, document: VectorDocument) -> bool:
        """Update document in ChromaDB."""
        try:
            self.collection.update(
                ids=[document.id],
                embeddings=[document.embedding] if document.embedding else None,
                documents=[document.content],
                metadatas=[document.metadata or {}]
            )
            return True
        except Exception as e:
            logger.error(f"Failed to update document {document.id}: {e}")
            return False
    
    def count(self) -> int:
        """Get total number of documents."""
        return self.collection.count()


class VectorStoreManager:
    """Manager for different vector store implementations."""
    
    def __init__(self, store_type: str = "memory", **kwargs):
        """
        Initialize vector store manager.
        
        Args:
            store_type: Type of vector store (memory, faiss, chroma)
            **kwargs: Additional arguments for specific stores
        """
        self.store_type = store_type
        
        if store_type == "memory":
            self.store = InMemoryVectorStore(**kwargs)
        elif store_type == "faiss":
            self.store = FAISSVectorStore(**kwargs)
        elif store_type == "chroma":
            self.store = ChromaVectorStore(**kwargs)
        else:
            raise ValueError(f"Unsupported store type: {store_type}")
    
    def add_texts(self, texts: List[str], embeddings: List[List[float]], 
                  metadatas: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """Add texts with embeddings to the store."""
        documents = []
        
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            metadata = metadatas[i] if metadatas else {}
            doc = VectorDocument(
                id=str(uuid.uuid4()),
                content=text,
                embedding=embedding,
                metadata=metadata
            )
            documents.append(doc)
        
        return self.store.add_documents(documents)
    
    def similarity_search(self, query_embedding: List[float], k: int = 10, 
                         filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        results = self.store.search(query_embedding, k, filters)
        
        return [{
            'id': result.document.id,
            'content': result.document.content,
            'metadata': result.document.metadata,
            'score': result.score,
            'distance': result.distance
        } for result in results]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        return {
            'store_type': self.store_type,
            'total_documents': self.store.count(),
            'embedding_dimension': getattr(self.store, 'embedding_dim', None)
        }
