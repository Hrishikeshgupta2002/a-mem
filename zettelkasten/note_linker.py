import logging
import numpy as np
from typing import List, Optional, Dict, Tuple
from datetime import datetime

from schemas.memory_note import MemoryNote, NoteLinks
from memory.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class NoteLinker:
    """
    Implements Zettelkasten-style linking using cosine similarity.
    Links notes based on semantic similarity and contextual relevance.
    """
    
    def __init__(self, similarity_threshold: float = 0.7):
        self.similarity_threshold = similarity_threshold
        self.embedding_service = EmbeddingService()
        
        logger.info(f"NoteLinker initialized with threshold {similarity_threshold}")
    
    def find_similar_notes(
        self, 
        new_note: MemoryNote, 
        existing_notes: List[MemoryNote],
        max_links: int = 5
    ) -> List[Tuple[MemoryNote, float, str]]:
        """
        Find notes similar to the new note using cosine similarity.
        
        Returns:
            List of (note, similarity_score, link_reason) tuples
        """
        if not new_note.embedding or not existing_notes:
            return []
        
        similar_notes = []
        
        for existing_note in existing_notes:
            if (existing_note.note_id == new_note.note_id or 
                not existing_note.embedding):
                continue
            
            # Calculate cosine similarity
            similarity = self._calculate_cosine_similarity(
                new_note.embedding, 
                existing_note.embedding
            )
            
            if similarity >= self.similarity_threshold:
                # Determine link reason based on note analysis
                link_reason = self._determine_link_reason(new_note, existing_note, similarity)
                
                similar_notes.append((existing_note, similarity, link_reason))
        
        # Sort by similarity score and limit results
        similar_notes.sort(key=lambda x: x[1], reverse=True)
        return similar_notes[:max_links]
    
    def create_bidirectional_links(
        self, 
        note1: MemoryNote, 
        note2: MemoryNote, 
        similarity_score: float,
        link_reason: str
    ):
        """Create bidirectional links between two notes"""
        # Add link from note1 to note2
        note1.links.add_link(note2.note_id, similarity_score, link_reason)
        
        # Add link from note2 to note1  
        note2.links.add_link(note1.note_id, similarity_score, link_reason)
        
        logger.info(f"Created bidirectional link: {note1.note_id} <-> {note2.note_id} ({similarity_score:.3f})")
    
    def update_note_connections(
        self, 
        new_note: MemoryNote, 
        all_user_notes: List[MemoryNote]
    ) -> List[MemoryNote]:
        """
        Update connections for a new note and return modified notes.
        
        Returns:
            List of notes that were modified (need to be updated in storage)
        """
        modified_notes = []
        
        # Find similar notes
        similar_notes = self.find_similar_notes(new_note, all_user_notes)
        
        for similar_note, similarity, reason in similar_notes:
            # Create bidirectional links
            self.create_bidirectional_links(new_note, similar_note, similarity, reason)
            modified_notes.append(similar_note)
        
        logger.info(f"Updated connections for note {new_note.note_id}: {len(similar_notes)} links created")
        
        return modified_notes
    
    def evolve_note_if_needed(
        self, 
        new_note: MemoryNote, 
        similar_notes: List[Tuple[MemoryNote, float, str]]
    ) -> Optional[MemoryNote]:
        """
        Check if new note should evolve an existing note due to high overlap.
        
        Returns:
            Evolved note if evolution occurred, None otherwise
        """
        # Look for very high similarity that suggests evolution
        for existing_note, similarity, reason in similar_notes:
            if (similarity > 0.9 and 
                self._should_evolve_note(new_note, existing_note)):
                
                # Create evolved note
                evolved_content = self._merge_note_contents(new_note, existing_note)
                evolved_context = self._merge_contexts(new_note, existing_note)
                
                evolved_note = existing_note.create_evolution(evolved_content, evolved_context)
                
                # Re-generate embedding for evolved note
                evolved_note.embedding = self.embedding_service.create_memory_embedding(evolved_note)
                
                logger.info(f"Evolved note {existing_note.note_id} -> {evolved_note.note_id}")
                return evolved_note
        
        return None
    
    def get_connected_subgraph(
        self, 
        start_note: MemoryNote, 
        all_notes: List[MemoryNote],
        max_depth: int = 2
    ) -> List[MemoryNote]:
        """
        Get a subgraph of connected notes starting from a given note.
        Useful for understanding context and related concepts.
        """
        visited = set()
        result = []
        
        def _traverse(note: MemoryNote, depth: int):
            if depth > max_depth or note.note_id in visited:
                return
            
            visited.add(note.note_id)
            result.append(note)
            
            # Find connected notes
            for connected_id in note.links.linked_note_ids:
                connected_note = next(
                    (n for n in all_notes if n.note_id == connected_id), 
                    None
                )
                if connected_note:
                    _traverse(connected_note, depth + 1)
        
        _traverse(start_note, 0)
        return result
    
    def _calculate_cosine_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return max(0.0, min(1.0, similarity))  # Clamp to [0, 1]
            
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {e}")
            return 0.0
    
    def _determine_link_reason(
        self, 
        note1: MemoryNote, 
        note2: MemoryNote, 
        similarity: float
    ) -> str:
        """Determine why two notes should be linked"""
        
        # Check for overlapping tags
        common_tags = set(note1.metadata.tags) & set(note2.metadata.tags)
        if common_tags:
            return f"shared_tags: {', '.join(list(common_tags)[:2])}"
        
        
        # Check for overlapping astrological topics (Safe access)
        if hasattr(note1.metadata, 'astrological_topics') and hasattr(note2.metadata, 'astrological_topics'):
             common_topics = set(note1.metadata.astrological_topics) & set(note2.metadata.astrological_topics)
             if common_topics:
                 return f"astrological_topics: {', '.join(list(common_topics)[:2])}"
        
        # Check for overlapping Sanskrit terms (Safe access)
        if hasattr(note1.metadata, 'sanskrit_terms') and hasattr(note2.metadata, 'sanskrit_terms'):
            common_sanskrit = set(note1.metadata.sanskrit_terms) & set(note2.metadata.sanskrit_terms)
            if common_sanskrit:
                return f"sanskrit_terms: {', '.join(list(common_sanskrit)[:2])}"
        
        # Check for overlapping chart elements (Safe access)
        if hasattr(note1.metadata, 'birth_chart_elements') and hasattr(note2.metadata, 'birth_chart_elements'):
            common_elements = set(note1.metadata.birth_chart_elements) & set(note2.metadata.birth_chart_elements)
            if common_elements:
                return f"chart_elements: {', '.join(list(common_elements)[:2])}"
        
        # Check note type relationships
        if note1.note_type == "question" and note2.note_type == "response":
            return "question_response_pair"
        elif note1.note_type == "response" and note2.note_type == "question":
            return "response_question_pair"
        
        # Check temporal proximity
        time_diff = abs((note1.timestamp - note2.timestamp).total_seconds())
        if time_diff < 3600:  # Within 1 hour
            return "temporal_proximity"
        
        # Default to semantic similarity
        return f"semantic_similarity: {similarity:.3f}"
    
    def _should_evolve_note(self, new_note: MemoryNote, existing_note: MemoryNote) -> bool:
        """Determine if a note should evolve based on new information"""
        
        # Don't evolve profile notes
        if existing_note.note_type == "profile":
            return False
        
        # Don't evolve if notes are too different in type
        if new_note.note_type != existing_note.note_type:
            return False
        
        # Check if new note adds significant information
        new_keywords = set(new_note.metadata.keywords)
        existing_keywords = set(existing_note.metadata.keywords)
        
        # If new note has significantly different keywords, evolve
        unique_new_keywords = new_keywords - existing_keywords
        if len(unique_new_keywords) >= 3:
            return True
        
        # Check for deeper insight level
        insight_levels = {"basic": 1, "intermediate": 2, "advanced": 3}
        new_level = insight_levels.get(new_note.metadata.insight_level, 1)
        existing_level = insight_levels.get(existing_note.metadata.insight_level, 1)
        
        if new_level > existing_level:
            return True
        
        return False
    
    def _merge_note_contents(self, new_note: MemoryNote, existing_note: MemoryNote) -> str:
        """Merge contents of two notes for evolution"""
        return f"{existing_note.content}\n\nEVOLVED WITH NEW INSIGHT:\n{new_note.content}"
    
    def _merge_contexts(self, new_note: MemoryNote, existing_note: MemoryNote) -> str:
        """Merge contexts of two notes for evolution"""
        return f"{existing_note.metadata.context} Enhanced with: {new_note.metadata.context}" 