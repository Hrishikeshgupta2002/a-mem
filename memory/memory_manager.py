import logging
from typing import List, Optional, Tuple
from datetime import datetime

from .models import MemoryNote, MemoryMetadata, MemorySearchResult, MemoryEvolutionUpdate
from .store import ChromaVectorStore
from .embeddings import EmbeddingService
from .gemini_service import GeminiService
from config import Config

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Main memory management system for the astrological agent.
    Orchestrates storage, retrieval, and evolution of user memories.
    """
    
    def __init__(
        self, 
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        chroma_persist_dir: Optional[str] = None
    ):
        # Initialize services
        self.vector_store = ChromaVectorStore(persist_directory=chroma_persist_dir)
        self.embedding_service = EmbeddingService(api_key=openai_api_key)
        self.gemini_service = GeminiService(api_key=google_api_key)
        
        logger.info("MemoryManager initialized successfully")
    
    def process_user_input(
        self, 
        user_input: str, 
        user_id: str
    ) -> Tuple[str, List[MemorySearchResult]]:
        """
        Process new user input: store as memory and generate contextual response.
        
        Returns:
            Tuple of (response, retrieved_memories)
        """
        try:
            # Step 1: Generate metadata using Gemini
            logger.info(f"Processing input for user {user_id}")
            metadata = self.gemini_service.generate_memory_metadata(user_input)
            
            # Step 2: Create memory note
            new_memory = MemoryNote(
                user_id=user_id,
                content=user_input,
                metadata=metadata
            )
            
            # Step 3: Generate embedding
            embedding = self.embedding_service.create_memory_embedding(new_memory)
            new_memory.embedding = embedding
            
            # Step 4: Retrieve similar memories before storing
            retrieved_memories = self.vector_store.retrieve_memories(
                query_embedding=embedding,
                user_id=user_id,
                limit=Config.MAX_MEMORY_RETRIEVAL
            )
            
            # Step 5: Analyze memory connections and update existing memories
            if retrieved_memories:
                existing_notes = [result.memory for result in retrieved_memories]
                evolution_updates = self.gemini_service.analyze_memory_connections(
                    new_memory, existing_notes
                )
                self._apply_memory_evolution(evolution_updates)
                
                # Update connection counts
                for memory_result in retrieved_memories:
                    if memory_result.similarity_score > Config.SIMILARITY_THRESHOLD:
                        self._create_bidirectional_connection(new_memory, memory_result.memory)
            
            # Step 6: Store new memory
            success = self.vector_store.store_memory(new_memory)
            if not success:
                logger.error(f"Failed to store memory for user {user_id}")
            
            # Step 7: Generate contextual response
            response = self.gemini_service.generate_contextual_response(
                user_query=user_input,
                retrieved_memories=[result.memory for result in retrieved_memories],
                user_id=user_id
            )
            
            logger.info(f"Successfully processed input for user {user_id}")
            return response, retrieved_memories
            
        except Exception as e:
            logger.error(f"Error processing user input: {e}")
            return "I apologize, but I encountered an error processing your request. Please try again.", []
    
    def retrieve_memories(
        self, 
        query: str, 
        user_id: str,
        limit: Optional[int] = None
    ) -> List[MemorySearchResult]:
        """Retrieve memories relevant to a query"""
        try:
            # Generate embedding for query
            query_embedding = self.embedding_service.generate_embedding(query)
            
            # Retrieve from vector store
            results = self.vector_store.retrieve_memories(
                query_embedding=query_embedding,
                user_id=user_id,
                limit=limit or Config.MAX_MEMORY_RETRIEVAL
            )
            
            # Update access statistics
            for result in results:
                self._update_access_stats(result.memory)
            
            logger.info(f"Retrieved {len(results)} memories for query from user {user_id}")
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving memories: {e}")
            return []
    
    def get_user_memory_summary(self, user_id: str) -> dict:
        """Get summary statistics about user's memories"""
        try:
            total_memories = self.vector_store.get_user_memory_count(user_id)
            
            # Get recent memories to analyze patterns
            recent_query = "recent conversations and experiences"
            recent_memories = self.retrieve_memories(recent_query, user_id, limit=10)
            
            # Analyze themes
            themes = {}
            for memory_result in recent_memories:
                for tag in memory_result.memory.metadata.tags:
                    themes[tag] = themes.get(tag, 0) + 1
            
            top_themes = sorted(themes.items(), key=lambda x: x[1], reverse=True)[:5]
            
            return {
                "total_memories": total_memories,
                "recent_memory_count": len(recent_memories),
                "top_themes": top_themes,
                "average_importance": sum(
                    mr.memory.importance_score for mr in recent_memories
                ) / len(recent_memories) if recent_memories else 0.0
            }
            
        except Exception as e:
            logger.error(f"Error getting user memory summary: {e}")
            return {"total_memories": 0, "recent_memory_count": 0, "top_themes": [], "average_importance": 0.0}
    
    def _apply_memory_evolution(self, updates: List[MemoryEvolutionUpdate]):
        """Apply evolution updates to existing memories"""
        for update in updates:
            try:
                # Get existing memory
                existing_memory = self.vector_store.get_memory_by_id(update.memory_id)
                if not existing_memory:
                    continue
                
                # Apply updates
                if update.updated_summary:
                    existing_memory.metadata.contextual_summary = update.updated_summary
                
                if update.new_tags:
                    # Add new tags without duplicating
                    current_tags = set(existing_memory.metadata.tags)
                    current_tags.update(update.new_tags)
                    existing_memory.metadata.tags = list(current_tags)
                
                if update.new_connections:
                    # Add new connections
                    current_connections = set(existing_memory.connected_memory_ids)
                    current_connections.update(update.new_connections)
                    existing_memory.connected_memory_ids = list(current_connections)
                    existing_memory.connection_count = len(current_connections)
                
                if update.importance_adjustment:
                    existing_memory.importance_score = max(
                        0.1,
                        min(2.0, existing_memory.importance_score + update.importance_adjustment)
                    )
                
                # Regenerate embedding with updated metadata
                existing_memory.embedding = self.embedding_service.create_memory_embedding(existing_memory)
                
                # Update in store
                self.vector_store.update_memory(existing_memory)
                
                logger.info(f"Applied evolution update to memory {update.memory_id}")
                
            except Exception as e:
                logger.error(f"Error applying memory evolution update: {e}")
    
    def _create_bidirectional_connection(self, memory1: MemoryNote, memory2: MemoryNote):
        """Create bidirectional connections between memories"""
        try:
            # Add connection from memory1 to memory2
            if memory2.id not in memory1.connected_memory_ids:
                memory1.connected_memory_ids.append(memory2.id)
                memory1.connection_count += 1
            
            # Add connection from memory2 to memory1
            if memory1.id not in memory2.connected_memory_ids:
                memory2.connected_memory_ids.append(memory1.id)
                memory2.connection_count += 1
                
                # Update memory2 in store (memory1 will be stored as new)
                self.vector_store.update_memory(memory2)
            
        except Exception as e:
            logger.error(f"Error creating bidirectional connection: {e}")
    
    def _update_access_stats(self, memory: MemoryNote):
        """Update memory access statistics"""
        try:
            memory.access_count += 1
            memory.last_accessed = datetime.utcnow()
            
            # Boost importance slightly for frequently accessed memories
            if memory.access_count % 5 == 0:  # Every 5 accesses
                memory.importance_score = min(2.0, memory.importance_score + 0.05)
            
            self.vector_store.update_memory(memory)
            
        except Exception as e:
            logger.error(f"Error updating access stats: {e}")
    
    def delete_user_memories(self, user_id: str) -> bool:
        """Delete all memories for a specific user"""
        try:
            # This would need to be implemented in ChromaVectorStore
            # For now, we'll log the request
            logger.info(f"Request to delete memories for user {user_id}")
            # Implementation would require getting all user memories and deleting them
            return True
        except Exception as e:
            logger.error(f"Error deleting user memories: {e}")
            return False 