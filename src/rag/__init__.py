"""
RAG (Retrieval-Augmented Generation) implementation for GenAI Framework.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import asyncio

from src.llm.base import BaseLLMClient, LLMMessage
from src.utils.embeddings import EmbeddingManager
from src.utils.vector_store import VectorStoreManager, VectorDocument
from src.prompt_engineering.templates import PromptTemplate

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Configuration for RAG system."""
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_store_type: str = "memory"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_retrieval: int = 5
    similarity_threshold: float = 0.7
    max_context_length: int = 4000


@dataclass
class RAGContext:
    """Retrieved context for RAG."""
    documents: List[VectorDocument]
    scores: List[float]
    query: str
    total_found: int


class RAGSystem:
    """Retrieval-Augmented Generation system."""
    
    def __init__(self, config: RAGConfig):
        """
        Initialize RAG system.
        
        Args:
            config: RAG configuration
        """
        self.config = config
        
        # Initialize components
        self.embedding_manager = EmbeddingManager(
            provider=config.embedding_provider,
            model_name=config.embedding_model,
            use_cache=True
        )
        
        self.vector_store = VectorStoreManager(
            store_type=config.vector_store_type,
            embedding_dim=self.embedding_manager.get_dimension()
        )
        
        # Default RAG prompt template
        self.rag_template = PromptTemplate(
            name="rag_template",
            system="You are a helpful assistant that answers questions based on the provided context. Use only the information from the context to answer the question. If the context doesn't contain enough information, say so.",
            user="""Context:
{context}

Question: {question}

Answer based on the context above:"""
        )
        
        self.document_count = 0
        
    async def add_documents(self, documents: List[str], 
                          metadatas: Optional[List[Dict[str, Any]]] = None) -> List[str]:
        """
        Add documents to the RAG system.
        
        Args:
            documents: List of document texts
            metadatas: Optional metadata for each document
            
        Returns:
            List of document IDs
        """
        try:
            # Split documents into chunks
            from src.utils.embeddings import TextSplitter
            
            splitter = TextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            
            chunks_data = splitter.split_documents(documents)
            chunk_texts = [chunk['text'] for chunk in chunks_data]
            
            # Generate embeddings
            embeddings = await asyncio.get_event_loop().run_in_executor(
                None, self.embedding_manager.embed_texts, chunk_texts
            )
            
            # Create vector documents
            vector_docs = []
            for i, (chunk_data, embedding) in enumerate(zip(chunks_data, embeddings)):
                metadata = metadatas[chunk_data['document_id']] if metadatas else {}
                metadata.update(chunk_data['metadata'])
                
                doc = VectorDocument(
                    id=f"doc_{self.document_count}_{i}",
                    content=chunk_data['text'],
                    embedding=embedding,
                    metadata=metadata
                )
                vector_docs.append(doc)
            
            # Add to vector store
            doc_ids = self.vector_store.store.add_documents(vector_docs)
            self.document_count += len(documents)
            
            logger.info(f"Added {len(documents)} documents ({len(chunk_texts)} chunks) to RAG system")
            return doc_ids
            
        except Exception as e:
            logger.error(f"Failed to add documents to RAG system: {e}")
            raise
    
    async def retrieve_context(self, query: str, 
                             filters: Optional[Dict[str, Any]] = None) -> RAGContext:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: Search query
            filters: Optional filters for search
            
        Returns:
            RAG context with retrieved documents
        """
        try:
            # Generate query embedding
            query_embedding = await asyncio.get_event_loop().run_in_executor(
                None, self.embedding_manager.embed_text, query
            )
            
            # Search vector store
            search_results = self.vector_store.store.search(
                query_embedding=query_embedding,
                k=self.config.top_k_retrieval,
                filters=filters
            )
            
            # Filter by similarity threshold
            filtered_results = [
                result for result in search_results
                if result.score >= self.config.similarity_threshold
            ]
            
            documents = [result.document for result in filtered_results]
            scores = [result.score for result in filtered_results]
            
            return RAGContext(
                documents=documents,
                scores=scores,
                query=query,
                total_found=len(filtered_results)
            )
            
        except Exception as e:
            logger.error(f"Failed to retrieve context: {e}")
            raise
    
    def format_context(self, rag_context: RAGContext) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            rag_context: Retrieved context
            
        Returns:
            Formatted context string
        """
        if not rag_context.documents:
            return "No relevant context found."
        
        context_parts = []
        current_length = 0
        
        for i, (doc, score) in enumerate(zip(rag_context.documents, rag_context.scores)):
            # Add document with metadata
            doc_text = f"Document {i+1} (relevance: {score:.2f}):\n{doc.content}\n"
            
            # Check if adding this document would exceed max length
            if current_length + len(doc_text) > self.config.max_context_length:
                logger.warning(f"Context truncated at {current_length} characters")
                break
            
            context_parts.append(doc_text)
            current_length += len(doc_text)
        
        return "\n".join(context_parts)
    
    async def generate_response(self, query: str, llm_client: BaseLLMClient,
                              filters: Optional[Dict[str, Any]] = None,
                              custom_template: Optional[PromptTemplate] = None) -> Dict[str, Any]:
        """
        Generate RAG response for a query.
        
        Args:
            query: User query
            llm_client: LLM client for generation
            filters: Optional search filters
            custom_template: Optional custom prompt template
            
        Returns:
            Dictionary with response and metadata
        """
        try:
            # Retrieve context
            rag_context = await self.retrieve_context(query, filters)
            
            # Format context
            formatted_context = self.format_context(rag_context)
            
            # Use custom template or default
            template = custom_template or self.rag_template
            
            # Format prompt
            formatted_prompt = template.format(
                context=formatted_context,
                question=query
            )
            
            # Generate response
            messages = [
                LLMMessage(role="system", content=formatted_prompt["system"]),
                LLMMessage(role="user", content=formatted_prompt["user"])
            ]
            
            response = await llm_client.achat(messages)
            
            # Return comprehensive result
            return {
                "query": query,
                "response": response.content,
                "context": {
                    "documents_found": rag_context.total_found,
                    "documents_used": len(rag_context.documents),
                    "avg_relevance": sum(rag_context.scores) / len(rag_context.scores) if rag_context.scores else 0,
                    "sources": [
                        {
                            "id": doc.id,
                            "content": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content,
                            "metadata": doc.metadata,
                            "relevance": score
                        }
                        for doc, score in zip(rag_context.documents, rag_context.scores)
                    ]
                },
                "metadata": {
                    "model": response.model,
                    "usage": response.usage,
                    "context_length": len(formatted_context),
                    "retrieval_config": {
                        "top_k": self.config.top_k_retrieval,
                        "similarity_threshold": self.config.similarity_threshold
                    }
                }
            }
            
        except Exception as e:
            logger.error(f"Failed to generate RAG response: {e}")
            raise
    
    async def chat_with_rag(self, messages: List[LLMMessage], llm_client: BaseLLMClient,
                          filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        RAG-enhanced chat conversation.
        
        Args:
            messages: Conversation history
            llm_client: LLM client
            filters: Optional search filters
            
        Returns:
            RAG response with context
        """
        # Get the last user message as query
        last_user_message = None
        for msg in reversed(messages):
            if msg.role == "user":
                last_user_message = msg.content
                break
        
        if not last_user_message:
            raise ValueError("No user message found in conversation")
        
        # Generate RAG response
        return await self.generate_response(
            query=last_user_message,
            llm_client=llm_client,
            filters=filters
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get RAG system statistics."""
        vector_stats = self.vector_store.get_stats()
        
        return {
            "documents": {
                "total_documents": self.document_count,
                "total_chunks": vector_stats.get("total_documents", 0),
            },
            "embeddings": {
                "provider": self.config.embedding_provider,
                "model": self.config.embedding_model,
                "dimension": self.embedding_manager.get_dimension()
            },
            "vector_store": vector_stats,
            "config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "top_k_retrieval": self.config.top_k_retrieval,
                "similarity_threshold": self.config.similarity_threshold
            }
        }
    
    async def update_document(self, document_id: str, new_content: str, 
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Update an existing document.
        
        Args:
            document_id: ID of document to update
            new_content: New document content
            metadata: Optional new metadata
            
        Returns:
            Success status
        """
        try:
            # Generate new embedding
            new_embedding = await asyncio.get_event_loop().run_in_executor(
                None, self.embedding_manager.embed_text, new_content
            )
            
            # Update document
            updated_doc = VectorDocument(
                id=document_id,
                content=new_content,
                embedding=new_embedding,
                metadata=metadata
            )
            
            success = self.vector_store.store.update_document(updated_doc)
            
            if success:
                logger.info(f"Updated document {document_id}")
            else:
                logger.warning(f"Failed to update document {document_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to update document {document_id}: {e}")
            return False
    
    async def delete_documents(self, document_ids: List[str]) -> bool:
        """
        Delete documents from RAG system.
        
        Args:
            document_ids: List of document IDs to delete
            
        Returns:
            Success status
        """
        try:
            success = self.vector_store.store.delete_documents(document_ids)
            
            if success:
                logger.info(f"Deleted {len(document_ids)} documents")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return False


class MultiModalRAG(RAGSystem):
    """Extended RAG system with multi-modal capabilities."""
    
    def __init__(self, config: RAGConfig):
        """Initialize multi-modal RAG system."""
        super().__init__(config)
        self.document_types = {"text", "code", "table", "image_caption"}
    
    async def add_typed_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Add documents with type information.
        
        Args:
            documents: List of documents with type and content
            
        Returns:
            List of document IDs
        """
        texts = []
        metadatas = []
        
        for doc in documents:
            content = doc.get("content", "")
            doc_type = doc.get("type", "text")
            metadata = doc.get("metadata", {})
            
            # Add type-specific formatting
            if doc_type == "code":
                language = metadata.get("language", "")
                content = f"Code ({language}):\n{content}"
            elif doc_type == "table":
                content = f"Table:\n{content}"
            elif doc_type == "image_caption":
                content = f"Image description: {content}"
            
            metadata["document_type"] = doc_type
            
            texts.append(content)
            metadatas.append(metadata)
        
        return await self.add_documents(texts, metadatas)
    
    async def search_by_type(self, query: str, document_types: List[str],
                           filters: Optional[Dict[str, Any]] = None) -> RAGContext:
        """
        Search for documents of specific types.
        
        Args:
            query: Search query
            document_types: List of document types to search
            filters: Additional filters
            
        Returns:
            RAG context
        """
        # Add document type filter
        type_filters = {"document_type": document_types}
        if filters:
            type_filters.update(filters)
        
        return await self.retrieve_context(query, type_filters)


# Factory function for easy RAG creation
def create_rag_system(embedding_provider: str = "sentence-transformers",
                     vector_store_type: str = "memory",
                     **kwargs) -> RAGSystem:
    """
    Create a RAG system with specified configuration.
    
    Args:
        embedding_provider: Embedding provider
        vector_store_type: Vector store type
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured RAG system
    """
    config = RAGConfig(
        embedding_provider=embedding_provider,
        vector_store_type=vector_store_type,
        **kwargs
    )
    
    return RAGSystem(config)
