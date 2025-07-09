import logging
import json
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime

from memory.store import ChromaVectorStore
from memory.embeddings import EmbeddingService
from config import Config
from .models import KnowledgeChunk, KnowledgeSearchResult, ProcessingStats
from .document_loader import DocumentLoader

logger = logging.getLogger(__name__)


class VedicKnowledgeBase:
    """
    Knowledge base for Vedic astrology textbook using ChromaDB.
    Handles storage, retrieval, and management of textbook content.
    """
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None
    ):
        # Use a separate collection for knowledge base
        self.vector_store = ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=Config.CHROMA_KNOWLEDGE_COLLECTION
        )
        
        self.embedding_service = embedding_service or EmbeddingService()
        self.document_loader = DocumentLoader(self.embedding_service)
        
        logger.info("VedicKnowledgeBase initialized")
    
    def is_initialized(self) -> bool:
        """Check if the knowledge base has been populated"""
        try:
            # Check if collection has any documents
            return self.vector_store.collection.count() > 0
        except Exception as e:
            logger.error(f"Error checking knowledge base status: {e}")
            return False
    
    def initialize_from_pdf(
        self, 
        pdf_path: Optional[str] = None,
        force_reindex: bool = False
    ) -> ProcessingStats:
        """
        Initialize knowledge base from the Vedic astrology PDF.
        
        Args:
            pdf_path: Path to the PDF file
            force_reindex: Whether to reindex even if already initialized
            
        Returns:
            ProcessingStats from the initialization
        """
        try:
            # Check if already initialized
            if self.is_initialized() and not force_reindex:
                logger.info("Knowledge base already initialized. Use force_reindex=True to rebuild.")
                return ProcessingStats(
                    total_pages=0,
                    total_chunks=0,
                    avg_chunk_size=0,
                    processing_time_seconds=0,
                    embedded_chunks=0
                )
            
            logger.info("Initializing knowledge base from PDF...")
            
            # Process the textbook
            knowledge_chunks, stats = self.document_loader.process_textbook(
                pdf_path=pdf_path,
                generate_embeddings=True
            )
            
            # Store chunks in ChromaDB
            stored_count = 0
            for chunk in knowledge_chunks:
                if self.store_chunk(chunk):
                    stored_count += 1
            
            logger.info(f"Successfully stored {stored_count}/{len(knowledge_chunks)} chunks in knowledge base")
            
            return stats
            
        except Exception as e:
            logger.error(f"Error initializing knowledge base: {e}")
            raise
    
    def store_chunk(self, chunk: KnowledgeChunk) -> bool:
        """Store a single knowledge chunk in the vector database"""
        try:
            # Prepare metadata for ChromaDB
            chroma_metadata = self._prepare_chroma_metadata(chunk)
            
            # Store in ChromaDB
            self.vector_store.collection.add(
                ids=[chunk.id],
                embeddings=[chunk.embedding],
                documents=[chunk.content],
                metadatas=[chroma_metadata]
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Error storing chunk {chunk.id}: {e}")
            return False
    
    def search_knowledge(
        self,
        query: str,
        limit: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        topic_filter: Optional[List[str]] = None
    ) -> List[KnowledgeSearchResult]:
        """
        Search the knowledge base for relevant chunks.
        
        Args:
            query: Search query
            limit: Maximum number of results
            similarity_threshold: Minimum similarity score
            topic_filter: Filter by specific topics
            
        Returns:
            List of KnowledgeSearchResult objects
        """
        try:
            limit = limit or Config.MAX_KNOWLEDGE_RETRIEVAL
            threshold = similarity_threshold or Config.KNOWLEDGE_SIMILARITY_THRESHOLD
            
            # Generate embedding for query
            query_embedding = self.embedding_service.generate_embedding(query)
            
            # Prepare where filter
            where_filter = {}
            if topic_filter:
                # Note: This is a simplified filter - ChromaDB filtering can be more complex
                where_filter = {"topics": {"$in": topic_filter}}
            
            # Query ChromaDB
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit * 2,  # Get more to filter by threshold
                where=where_filter if where_filter else None
            )
            
            # Convert results to KnowledgeSearchResult objects
            search_results = []
            
            if results["ids"] and results["ids"][0]:
                for i, chunk_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i]
                    similarity = 1.0 - distance  # Convert distance to similarity
                    
                    if similarity >= threshold:
                        # Reconstruct knowledge chunk
                        chunk = self._reconstruct_knowledge_chunk(
                            chunk_id=chunk_id,
                            document=results["documents"][0][i],
                            metadata=results["metadatas"][0][i]
                        )
                        
                        search_result = KnowledgeSearchResult(
                            chunk=chunk,
                            similarity_score=similarity,
                            relevance_reason=f"Semantic match: {similarity:.3f}"
                        )
                        search_results.append(search_result)
                        
                        if len(search_results) >= limit:
                            break
            
            logger.info(f"Found {len(search_results)} relevant knowledge chunks for query")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {e}")
            return []
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[KnowledgeChunk]:
        """Retrieve a specific chunk by ID"""
        try:
            results = self.vector_store.collection.get(ids=[chunk_id])
            
            if results["ids"]:
                return self._reconstruct_knowledge_chunk(
                    chunk_id=chunk_id,
                    document=results["documents"][0],
                    metadata=results["metadatas"][0]
                )
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving chunk {chunk_id}: {e}")
            return None
    
    def get_knowledge_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        try:
            total_chunks = self.vector_store.collection.count()
            
            if total_chunks == 0:
                return {
                    "total_chunks": 0,
                    "status": "empty",
                    "topics": [],
                    "avg_chunk_size": 0
                }
            
            # Get sample of chunks to analyze
            sample_results = self.vector_store.collection.get(limit=min(100, total_chunks))
            
            # Analyze topics
            all_topics = []
            total_chars = 0
            
            for metadata in sample_results.get("metadatas", []):
                topics_str = metadata.get("topics", "[]")
                try:
                    topics = json.loads(topics_str)
                    all_topics.extend(topics)
                except:
                    pass
                
                total_chars += metadata.get("char_count", 0)
            
            # Count topic frequencies
            topic_counts = {}
            for topic in all_topics:
                topic_counts[topic] = topic_counts.get(topic, 0) + 1
            
            top_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            avg_chunk_size = total_chars / len(sample_results.get("metadatas", [])) if sample_results.get("metadatas") else 0
            
            return {
                "total_chunks": total_chunks,
                "status": "initialized",
                "top_topics": top_topics,
                "avg_chunk_size": avg_chunk_size,
                "sample_size": len(sample_results.get("metadatas", []))
            }
            
        except Exception as e:
            logger.error(f"Error getting knowledge stats: {e}")
            return {"total_chunks": 0, "status": "error", "error": str(e)}
    
    def _prepare_chroma_metadata(self, chunk: KnowledgeChunk) -> Dict[str, Any]:
        """Prepare metadata for ChromaDB storage"""
        metadata = {
            "source_file": chunk.metadata.source_file,
            "page_number": chunk.metadata.page_number or 0,
            "chapter": chunk.metadata.chapter or "",
            "topics": json.dumps(chunk.metadata.topics),
            "concepts": json.dumps(chunk.metadata.concepts),
            "sanskrit_terms": json.dumps(chunk.metadata.sanskrit_terms),
            "chunk_index": chunk.chunk_index,
            "char_count": chunk.char_count,
            "processed_at": chunk.processed_at.isoformat(),
            "embedding_model": chunk.embedding_model
        }
        
        return metadata
    
    def _reconstruct_knowledge_chunk(
        self,
        chunk_id: str,
        document: str,
        metadata: Dict[str, Any]
    ) -> KnowledgeChunk:
        """Reconstruct a KnowledgeChunk from ChromaDB data"""
        from .models import KnowledgeMetadata
        
        # Parse JSON fields
        topics = json.loads(metadata.get("topics", "[]"))
        concepts = json.loads(metadata.get("concepts", "[]"))
        sanskrit_terms = json.loads(metadata.get("sanskrit_terms", "[]"))
        
        # Create metadata object
        chunk_metadata = KnowledgeMetadata(
            source_file=metadata["source_file"],
            page_number=metadata.get("page_number") or None,
            chapter=metadata.get("chapter") or None,
            topics=topics,
            concepts=concepts,
            sanskrit_terms=sanskrit_terms
        )
        
        # Create and return knowledge chunk
        return KnowledgeChunk(
            id=chunk_id,
            content=document,
            metadata=chunk_metadata,
            chunk_index=metadata.get("chunk_index", 0),
            char_count=metadata.get("char_count", len(document)),
            processed_at=datetime.fromisoformat(metadata.get("processed_at", 
                                                           datetime.utcnow().isoformat())),
            embedding_model=metadata.get("embedding_model", Config.EMBEDDING_MODEL)
        ) 