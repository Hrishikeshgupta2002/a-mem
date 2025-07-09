import logging
from typing import List, Optional, Dict, Any
from datetime import datetime

from schemas.memory_note import MemoryNote
from memory.store import ChromaVectorStore
from memory.embeddings import EmbeddingService
from config import Config

logger = logging.getLogger(__name__)


class NoteRetriever:
    """
    Retrieves memory notes from ChromaDB using semantic search.
    Supports various retrieval strategies for the Zettelkasten system.
    """
    
    def __init__(self, persist_directory: Optional[str] = None):
        # Initialize ChromaDB for note storage
        self.vector_store = ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name="zettelkasten_notes"  # Dedicated collection for notes
        )
        
        # Initialize embedding service for query embeddings
        self.embedding_service = EmbeddingService()
        
        logger.info("NoteRetriever initialized with ChromaDB")
    
    def store_note(self, note: MemoryNote) -> bool:
        """Store a note in ChromaDB"""
        try:
            # Prepare metadata for ChromaDB storage
            chroma_metadata = self._prepare_chroma_metadata(note)
            
            # Store in ChromaDB
            self.vector_store.collection.add(
                ids=[note.note_id],
                embeddings=[note.embedding],
                documents=[note.content],
                metadatas=[chroma_metadata]
            )
            
            logger.info(f"Stored note {note.note_id} in ChromaDB")
            return True
            
        except Exception as e:
            logger.error(f"Error storing note {note.note_id}: {e}")
            return False
    
    def retrieve_notes_by_similarity(
        self,
        query: str,
        user_id: str,
        limit: int = 10,
        similarity_threshold: float = 0.6,
        note_types: Optional[List[str]] = None
    ) -> List[MemoryNote]:
        """Retrieve notes by semantic similarity to a query"""
        try:
            # Generate query embedding
            query_embedding = self.embedding_service.generate_embedding(query)
            
            # Prepare filters
            where_filter = {"user_id": user_id}
            if note_types:
                where_filter["note_type"] = {"$in": note_types}
            
            # Query ChromaDB
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit * 2,  # Get extra for filtering
                where=where_filter
            )
            
            # Convert results to MemoryNote objects
            notes = []
            if results["ids"] and results["ids"][0]:
                for i, note_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i]
                    similarity = 1.0 - distance
                    
                    if similarity >= similarity_threshold:
                        note = self._reconstruct_note(
                            note_id=note_id,
                            document=results["documents"][0][i],
                            metadata=results["metadatas"][0][i]
                        )
                        
                        # Update access statistics
                        note.access_count += 1
                        note.last_accessed = datetime.utcnow()
                        
                        notes.append(note)
                        
                        if len(notes) >= limit:
                            break
            
            logger.info(f"Retrieved {len(notes)} notes for query: {query[:50]}...")
            return notes
            
        except Exception as e:
            logger.error(f"Error retrieving notes by similarity: {e}")
            return []
    
    def retrieve_user_notes(
        self,
        user_id: str,
        note_types: Optional[List[str]] = None,
        limit: Optional[int] = None,
        order_by: str = "timestamp"  # "timestamp", "importance", "access_count"
    ) -> List[MemoryNote]:
        """Retrieve all notes for a user with optional filtering and ordering"""
        try:
            # Prepare filters
            where_filter = {"user_id": user_id}
            if note_types:
                where_filter["note_type"] = {"$in": note_types}
            
            # Get all matching notes
            results = self.vector_store.collection.get(
                where=where_filter,
                limit=limit
            )
            
            # Convert to MemoryNote objects
            notes = []
            if results["ids"]:
                for i, note_id in enumerate(results["ids"]):
                    note = self._reconstruct_note(
                        note_id=note_id,
                        document=results["documents"][i],
                        metadata=results["metadatas"][i]
                    )
                    notes.append(note)
            
            # Sort based on order_by parameter
            if order_by == "timestamp":
                notes.sort(key=lambda x: x.timestamp, reverse=True)
            elif order_by == "importance":
                notes.sort(key=lambda x: x.importance_score, reverse=True)
            elif order_by == "access_count":
                notes.sort(key=lambda x: x.access_count, reverse=True)
            
            logger.info(f"Retrieved {len(notes)} notes for user {user_id}")
            return notes
            
        except Exception as e:
            logger.error(f"Error retrieving user notes: {e}")
            return []
    
    def retrieve_connected_notes(
        self,
        start_note_id: str,
        user_id: str,
        max_depth: int = 2
    ) -> List[MemoryNote]:
        """Retrieve notes connected to a starting note"""
        try:
            # Get the starting note
            start_note = self.get_note_by_id(start_note_id)
            if not start_note:
                return []
            
            # Get all user notes to traverse connections
            all_user_notes = self.retrieve_user_notes(user_id)
            
            # Build note lookup dictionary
            note_lookup = {note.note_id: note for note in all_user_notes}
            
            # Traverse connections
            visited = set()
            connected_notes = []
            
            def _traverse(note: MemoryNote, depth: int):
                if depth > max_depth or note.note_id in visited:
                    return
                
                visited.add(note.note_id)
                connected_notes.append(note)
                
                # Follow links
                for linked_id in note.links.linked_note_ids:
                    if linked_id in note_lookup:
                        _traverse(note_lookup[linked_id], depth + 1)
            
            _traverse(start_note, 0)
            
            logger.info(f"Retrieved {len(connected_notes)} connected notes from {start_note_id}")
            return connected_notes
            
        except Exception as e:
            logger.error(f"Error retrieving connected notes: {e}")
            return []
    
    def get_note_by_id(self, note_id: str) -> Optional[MemoryNote]:
        """Retrieve a specific note by ID"""
        try:
            results = self.vector_store.collection.get(ids=[note_id])
            
            if results["ids"]:
                return self._reconstruct_note(
                    note_id=note_id,
                    document=results["documents"][0],
                    metadata=results["metadatas"][0]
                )
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving note {note_id}: {e}")
            return None
    
    def update_note(self, note: MemoryNote) -> bool:
        """Update an existing note in ChromaDB"""
        try:
            chroma_metadata = self._prepare_chroma_metadata(note)
            
            self.vector_store.collection.update(
                ids=[note.note_id],
                embeddings=[note.embedding],
                documents=[note.content],
                metadatas=[chroma_metadata]
            )
            
            logger.info(f"Updated note {note.note_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating note {note.note_id}: {e}")
            return False
    
    def delete_note(self, note_id: str) -> bool:
        """Delete a note from ChromaDB"""
        try:
            self.vector_store.collection.delete(ids=[note_id])
            logger.info(f"Deleted note {note_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting note {note_id}: {e}")
            return False
    
    def get_user_note_statistics(self, user_id: str) -> Dict[str, Any]:
        """Get statistics about a user's notes"""
        try:
            user_notes = self.retrieve_user_notes(user_id)
            
            if not user_notes:
                return {
                    "total_notes": 0,
                    "note_types": {},
                    "total_links": 0,
                    "avg_importance": 0.0,
                    "most_accessed": None
                }
            
            # Calculate statistics
            note_types = {}
            total_links = 0
            total_importance = 0.0
            most_accessed = None
            max_access_count = 0
            
            for note in user_notes:
                # Count note types
                note_types[note.note_type] = note_types.get(note.note_type, 0) + 1
                
                # Count links
                total_links += len(note.links.linked_note_ids)
                
                # Sum importance
                total_importance += note.importance_score
                
                # Track most accessed
                if note.access_count > max_access_count:
                    max_access_count = note.access_count
                    most_accessed = {
                        "note_id": note.note_id,
                        "content": note.content[:100] + "...",
                        "access_count": note.access_count
                    }
            
            return {
                "total_notes": len(user_notes),
                "note_types": note_types,
                "total_links": total_links,
                "avg_importance": total_importance / len(user_notes),
                "most_accessed": most_accessed
            }
            
        except Exception as e:
            logger.error(f"Error getting user statistics: {e}")
            return {"error": str(e)}
    
    def _prepare_chroma_metadata(self, note: MemoryNote) -> Dict[str, Any]:
        """Prepare metadata for ChromaDB storage"""
        import json
        
        metadata = {
            "user_id": note.user_id,
            "note_type": note.note_type,
            "timestamp": note.timestamp.isoformat(),
            "tags": json.dumps(note.metadata.tags),
            "keywords": json.dumps(note.metadata.keywords),
            "context": note.metadata.context,
            "astrological_topics": json.dumps(note.metadata.astrological_topics),
            "sanskrit_terms": json.dumps(note.metadata.sanskrit_terms),
            "birth_chart_elements": json.dumps(note.metadata.birth_chart_elements),
            "question_type": note.metadata.question_type or "",
            "user_intent": note.metadata.user_intent or "",
            "emotional_tone": note.metadata.emotional_tone or "",
            "insight_level": note.metadata.insight_level,
            "has_remedies": note.metadata.has_remedies,
            "references_past": note.metadata.references_past,
            "embedding_model": note.embedding_model,
            "linked_note_ids": json.dumps(note.links.linked_note_ids),
            "similarity_scores": json.dumps(note.links.similarity_scores),
            "link_reasons": json.dumps(note.links.link_reasons),
            "version": note.version,
            "parent_note_id": note.parent_note_id or "",
            "access_count": note.access_count,
            "last_accessed": note.last_accessed.isoformat(),
            "importance_score": note.importance_score,
            "user_marked_important": note.user_marked_important
        }
        
        return metadata
    
    def _reconstruct_note(
        self,
        note_id: str,
        document: str,
        metadata: Dict[str, Any]
    ) -> MemoryNote:
        """Reconstruct a MemoryNote from ChromaDB data"""
        import json
        from schemas.memory_note import NoteMetadata, NoteLinks
        
        # Parse JSON fields
        tags = json.loads(metadata.get("tags", "[]"))
        keywords = json.loads(metadata.get("keywords", "[]"))
        astrological_topics = json.loads(metadata.get("astrological_topics", "[]"))
        sanskrit_terms = json.loads(metadata.get("sanskrit_terms", "[]"))
        birth_chart_elements = json.loads(metadata.get("birth_chart_elements", "[]"))
        linked_note_ids = json.loads(metadata.get("linked_note_ids", "[]"))
        similarity_scores = json.loads(metadata.get("similarity_scores", "{}"))
        link_reasons = json.loads(metadata.get("link_reasons", "{}"))
        
        # Reconstruct metadata
        note_metadata = NoteMetadata(
            tags=tags,
            keywords=keywords,
            context=metadata.get("context", ""),
            astrological_topics=astrological_topics,
            sanskrit_terms=sanskrit_terms,
            birth_chart_elements=birth_chart_elements,
            question_type=metadata.get("question_type") or None,
            user_intent=metadata.get("user_intent") or None,
            emotional_tone=metadata.get("emotional_tone") or None,
            insight_level=metadata.get("insight_level", "basic"),
            has_remedies=metadata.get("has_remedies", False),
            references_past=metadata.get("references_past", False)
        )
        
        # Reconstruct links
        links = NoteLinks(
            linked_note_ids=linked_note_ids,
            similarity_scores=similarity_scores,
            link_reasons=link_reasons
        )
        
        # Create and return the note
        return MemoryNote(
            note_id=note_id,
            user_id=metadata["user_id"],
            content=document,
            note_type=metadata["note_type"],
            timestamp=datetime.fromisoformat(metadata["timestamp"]),
            metadata=note_metadata,
            embedding_model=metadata.get("embedding_model", "text-embedding-004"),
            links=links,
            version=metadata.get("version", 1),
            parent_note_id=metadata.get("parent_note_id") or None,
            access_count=metadata.get("access_count", 0),
            last_accessed=datetime.fromisoformat(metadata.get("last_accessed",
                                                             datetime.utcnow().isoformat())),
            importance_score=metadata.get("importance_score", 1.0),
            user_marked_important=metadata.get("user_marked_important", False)
        ) 