import logging
import json
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
import chromadb
from chromadb.config import Settings
from config import Config
from .models import MemoryNote, MemorySearchResult, MemoryConnection

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """ChromaDB-based vector store for persistent memory storage"""
    
    def __init__(self, persist_directory: Optional[str] = None, collection_name: Optional[str] = None):
        self.persist_directory = persist_directory or Config.CHROMA_PERSIST_DIRECTORY
        self.collection_name = collection_name or Config.CHROMA_MEMORY_COLLECTION
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self._get_or_create_collection()
        
    def _get_or_create_collection(self):
        """Get existing collection or create new one"""
        try:
            collection = self.client.get_collection(name=self.collection_name)
            logger.info(f"Retrieved existing collection: {self.collection_name}")
        except Exception:
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Astrological agent memory storage"}
            )
            logger.info(f"Created new collection: {self.collection_name}")
        
        return collection
    
    def store_memory(self, memory_note: MemoryNote) -> bool:
        """Store a memory note in the vector database"""
        try:
            # Prepare metadata for ChromaDB (must be strings, numbers, or booleans)
            chroma_metadata = self._prepare_chroma_metadata(memory_note)
            
            # Store in ChromaDB
            self.collection.add(
                ids=[memory_note.id],
                embeddings=[memory_note.embedding],
                documents=[memory_note.content],
                metadatas=[chroma_metadata]
            )
            
            logger.info(f"Stored memory {memory_note.id} for user {memory_note.user_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error storing memory {memory_note.id}: {e}")
            return False
    
    def retrieve_memories(
        self, 
        query_embedding: List[float], 
        user_id: str,
        limit: int = None,
        similarity_threshold: float = None
    ) -> List[MemorySearchResult]:
        """Retrieve similar memories for a specific user"""
        try:
            limit = limit or Config.MAX_MEMORY_RETRIEVAL
            threshold = similarity_threshold or Config.SIMILARITY_THRESHOLD
            
            # Query ChromaDB with user filter
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit * 2,  # Get more results to filter by user and threshold
                where={"user_id": user_id}
            )
            
            # Convert results to MemorySearchResult objects
            search_results = []
            
            if results["ids"] and results["ids"][0]:
                for i, memory_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i]
                    similarity = 1.0 - distance  # Convert distance to similarity
                    
                    if similarity >= threshold:
                        # Reconstruct memory note from stored data
                        memory_note = self._reconstruct_memory_note(
                            memory_id=memory_id,
                            document=results["documents"][0][i],
                            metadata=results["metadatas"][0][i]
                        )
                        
                        search_result = MemorySearchResult(
                            memory=memory_note,
                            similarity_score=similarity,
                            retrieval_reason=f"Semantic similarity: {similarity:.3f}"
                        )
                        search_results.append(search_result)
                        
                        if len(search_results) >= limit:
                            break
            
            logger.info(f"Retrieved {len(search_results)} memories for user {user_id}")
            return search_results
            
        except Exception as e:
            logger.error(f"Error retrieving memories for user {user_id}: {e}")
            return []
    
    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryNote]:
        """Retrieve a specific memory by ID"""
        try:
            results = self.collection.get(ids=[memory_id])
            
            if results["ids"]:
                return self._reconstruct_memory_note(
                    memory_id=memory_id,
                    document=results["documents"][0],
                    metadata=results["metadatas"][0]
                )
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving memory {memory_id}: {e}")
            return None
    
    def update_memory(self, memory_note: MemoryNote) -> bool:
        """Update an existing memory note"""
        try:
            chroma_metadata = self._prepare_chroma_metadata(memory_note)
            
            self.collection.update(
                ids=[memory_note.id],
                embeddings=[memory_note.embedding],
                documents=[memory_note.content],
                metadatas=[chroma_metadata]
            )
            
            logger.info(f"Updated memory {memory_note.id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating memory {memory_note.id}: {e}")
            return False
    
    def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID"""
        try:
            self.collection.delete(ids=[memory_id])
            logger.info(f"Deleted memory {memory_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting memory {memory_id}: {e}")
            return False
    
    def get_user_memory_count(self, user_id: str) -> int:
        """Get total number of memories for a user"""
        try:
            results = self.collection.get(where={"user_id": user_id})
            return len(results["ids"]) if results["ids"] else 0
        except Exception as e:
            logger.error(f"Error getting memory count for user {user_id}: {e}")
            return 0
    
    def _prepare_chroma_metadata(self, memory_note: MemoryNote) -> Dict[str, Any]:
        """Prepare metadata for ChromaDB storage (strings, numbers, booleans only)"""
        # Convert complex objects to JSON strings for storage
        metadata = {
            "user_id": memory_note.user_id,
            "timestamp": memory_note.timestamp.isoformat(),
            "tags": json.dumps(memory_note.metadata.tags),
            "keywords": json.dumps(memory_note.metadata.keywords),
            "contextual_summary": memory_note.metadata.contextual_summary,
            "astrological_focus": memory_note.metadata.astrological_focus or "",
            "user_intent": memory_note.metadata.user_intent or "",
            "emotional_tone": memory_note.metadata.emotional_tone or "",
            "connection_count": memory_note.connection_count,
            "connected_memory_ids": json.dumps(memory_note.connected_memory_ids),
            "last_accessed": memory_note.last_accessed.isoformat(),
            "access_count": memory_note.access_count,
            "importance_score": memory_note.importance_score
        }
        
        return metadata
    
    def _reconstruct_memory_note(
        self, 
        memory_id: str, 
        document: str, 
        metadata: Dict[str, Any]
    ) -> MemoryNote:
        """Reconstruct a MemoryNote object from ChromaDB data"""
        from .models import MemoryMetadata
        
        # Parse JSON fields back to Python objects
        tags = json.loads(metadata.get("tags", "[]"))
        keywords = json.loads(metadata.get("keywords", "[]"))
        connected_memory_ids = json.loads(metadata.get("connected_memory_ids", "[]"))
        
        # Create metadata object
        memory_metadata = MemoryMetadata(
            tags=tags,
            keywords=keywords,
            contextual_summary=metadata.get("contextual_summary", ""),
            astrological_focus=metadata.get("astrological_focus") or None,
            user_intent=metadata.get("user_intent") or None,
            emotional_tone=metadata.get("emotional_tone") or None
        )
        
        # Create and return memory note
        return MemoryNote(
            id=memory_id,
            user_id=metadata["user_id"],
            content=document,
            timestamp=datetime.fromisoformat(metadata["timestamp"]),
            metadata=memory_metadata,
            connection_count=metadata.get("connection_count", 0),
            connected_memory_ids=connected_memory_ids,
            last_accessed=datetime.fromisoformat(metadata.get("last_accessed", 
                                                              datetime.utcnow().isoformat())),
            access_count=metadata.get("access_count", 0),
            importance_score=metadata.get("importance_score", 1.0)
        ) 