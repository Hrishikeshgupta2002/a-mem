from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid


class NoteLinks(BaseModel):
    """Links between memory notes using Zettelkasten approach"""
    linked_note_ids: List[str] = Field(default_factory=list, description="IDs of connected notes")
    similarity_scores: Dict[str, float] = Field(default_factory=dict, description="Cosine similarity scores")
    link_reasons: Dict[str, str] = Field(default_factory=dict, description="Why notes are linked")
    
    def add_link(self, note_id: str, similarity: float, reason: str):
        """Add a bidirectional link to another note"""
        if note_id not in self.linked_note_ids:
            self.linked_note_ids.append(note_id)
        self.similarity_scores[note_id] = similarity
        self.link_reasons[note_id] = reason
    
    def get_strongest_links(self, threshold: float = 0.7) -> List[str]:
        """Get note IDs with similarity above threshold"""
        return [
            note_id for note_id, score in self.similarity_scores.items() 
            if score >= threshold
        ]


class NoteMetadata(BaseModel):
    """Rich metadata for memory notes following Zettelkasten principles"""
    # Core Zettelkasten fields
    tags: List[str] = Field(default_factory=list, description="Categorical tags")
    keywords: List[str] = Field(default_factory=list, description="Key terms and concepts")
    context: str = Field(description="Contextual summary of the note")
    
    # Astrological metadata
    astrological_topics: List[str] = Field(default_factory=list, description="Vedic astrology concepts")
    sanskrit_terms: List[str] = Field(default_factory=list, description="Sanskrit terminology")
    birth_chart_elements: List[str] = Field(default_factory=list, description="Chart elements discussed")
    
    # Conversation context
    question_type: Optional[str] = Field(default=None, description="Type of question answered")
    user_intent: Optional[str] = Field(default=None, description="Detected user intention")
    emotional_tone: Optional[str] = Field(default=None, description="Emotional context")
    
    # Evolution tracking
    insight_level: str = Field(default="basic", description="Depth of insight (basic/intermediate/advanced)")
    has_remedies: bool = Field(default=False, description="Contains recommended remedies")
    references_past: bool = Field(default=False, description="References previous consultations")


class MemoryNote(BaseModel):
    """Atomic memory note following Zettelkasten methodology"""
    # Core identification
    note_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(description="ID of the user this note belongs to")
    
    # Content
    content: str = Field(description="The main content of the note")
    note_type: str = Field(description="Type: 'profile', 'question', 'response', 'insight'")
    
    # Temporal data
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Zettelkasten metadata
    metadata: NoteMetadata = Field(description="Rich metadata following Zettelkasten principles")
    
    # Vector embedding
    embedding: Optional[List[float]] = Field(default=None, description="Vector embedding for semantic search")
    embedding_model: str = Field(default="text-embedding-004", description="Model used for embedding")
    
    # Linking system
    links: NoteLinks = Field(default_factory=NoteLinks, description="Links to other notes")
    
    # Evolution tracking
    version: int = Field(default=1, description="Version number for note evolution")
    parent_note_id: Optional[str] = Field(default=None, description="ID of parent note if evolved")
    access_count: int = Field(default=0, description="How many times this note was retrieved")
    last_accessed: datetime = Field(default_factory=datetime.utcnow)
    
    # Importance scoring
    importance_score: float = Field(default=1.0, description="Calculated importance (0.0-2.0)")
    user_marked_important: bool = Field(default=False)
    
    def to_json_dict(self) -> Dict[str, Any]:
        """Convert to JSON-like format for storage"""
        return {
            "note_id": self.note_id,
            "user_id": self.user_id,
            "content": self.content,
            "note_type": self.note_type,
            "timestamp": self.timestamp.isoformat(),
            "tags": self.metadata.tags,
            "keywords": self.metadata.keywords,
            "context": self.metadata.context,
            "astrological_topics": self.metadata.astrological_topics,
            "sanskrit_terms": self.metadata.sanskrit_terms,
            "birth_chart_elements": self.metadata.birth_chart_elements,
            "question_type": self.metadata.question_type,
            "user_intent": self.metadata.user_intent,
            "emotional_tone": self.metadata.emotional_tone,
            "insight_level": self.metadata.insight_level,
            "has_remedies": self.metadata.has_remedies,
            "references_past": self.metadata.references_past,
            "embedding": self.embedding,
            "embedding_model": self.embedding_model,
            "linked_note_ids": self.links.linked_note_ids,
            "similarity_scores": self.links.similarity_scores,
            "link_reasons": self.links.link_reasons,
            "version": self.version,
            "parent_note_id": self.parent_note_id,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed.isoformat(),
            "importance_score": self.importance_score,
            "user_marked_important": self.user_marked_important
        }
    
    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> 'MemoryNote':
        """Create MemoryNote from JSON-like dict"""
        # Reconstruct metadata
        metadata = NoteMetadata(
            tags=data.get("tags", []),
            keywords=data.get("keywords", []),
            context=data.get("context", ""),
            astrological_topics=data.get("astrological_topics", []),
            sanskrit_terms=data.get("sanskrit_terms", []),
            birth_chart_elements=data.get("birth_chart_elements", []),
            question_type=data.get("question_type"),
            user_intent=data.get("user_intent"),
            emotional_tone=data.get("emotional_tone"),
            insight_level=data.get("insight_level", "basic"),
            has_remedies=data.get("has_remedies", False),
            references_past=data.get("references_past", False)
        )
        
        # Reconstruct links
        links = NoteLinks(
            linked_note_ids=data.get("linked_note_ids", []),
            similarity_scores=data.get("similarity_scores", {}),
            link_reasons=data.get("link_reasons", {})
        )
        
        return cls(
            note_id=data["note_id"],
            user_id=data["user_id"],
            content=data["content"],
            note_type=data["note_type"],
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=metadata,
            embedding=data.get("embedding"),
            embedding_model=data.get("embedding_model", "text-embedding-004"),
            links=links,
            version=data.get("version", 1),
            parent_note_id=data.get("parent_note_id"),
            access_count=data.get("access_count", 0),
            last_accessed=datetime.fromisoformat(data.get("last_accessed", datetime.utcnow().isoformat())),
            importance_score=data.get("importance_score", 1.0),
            user_marked_important=data.get("user_marked_important", False)
        )
    
    def create_evolution(self, new_content: str, new_context: str) -> 'MemoryNote':
        """Create an evolved version of this note with new insights"""
        evolved_note = self.copy()
        evolved_note.note_id = str(uuid.uuid4())
        evolved_note.content = new_content
        evolved_note.metadata.context = new_context
        evolved_note.version = self.version + 1
        evolved_note.parent_note_id = self.note_id
        evolved_note.timestamp = datetime.utcnow()
        evolved_note.access_count = 0
        evolved_note.last_accessed = datetime.utcnow()
        
        return evolved_note 