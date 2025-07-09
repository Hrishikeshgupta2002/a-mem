from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid


class MemoryMetadata(BaseModel):
    """Metadata extracted from user interactions by LLM"""
    tags: List[str] = Field(description="Astrological context tags")
    keywords: List[str] = Field(description="Extracted topics and keywords")
    contextual_summary: str = Field(description="LLM-generated contextual summary")
    astrological_focus: Optional[str] = Field(description="Main astrological theme")
    user_intent: Optional[str] = Field(description="Detected user intent")
    emotional_tone: Optional[str] = Field(description="Emotional context")


class MemoryNote(BaseModel):
    """Individual memory note stored in the vector database"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = Field(description="Unique identifier for the user")
    content: str = Field(description="Original user input or query")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: MemoryMetadata = Field(description="Extracted metadata")
    embedding: Optional[List[float]] = Field(description="Vector embedding", default=None)
    
    # Memory evolution fields
    connection_count: int = Field(default=0, description="Number of connections to other memories")
    connected_memory_ids: List[str] = Field(default_factory=list, description="IDs of related memories")
    last_accessed: datetime = Field(default_factory=datetime.utcnow)
    access_count: int = Field(default=0, description="How many times this memory was retrieved")
    importance_score: float = Field(default=1.0, description="Calculated importance score")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class MemoryConnection(BaseModel):
    """Represents a bidirectional link between two memories"""
    memory_id_1: str
    memory_id_2: str
    connection_type: str = Field(description="Type of connection (thematic, temporal, etc.)")
    strength: float = Field(ge=0.0, le=1.0, description="Connection strength")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class MemorySearchResult(BaseModel):
    """Result from memory retrieval"""
    memory: MemoryNote
    similarity_score: float = Field(ge=0.0, le=1.0)
    retrieval_reason: str = Field(description="Why this memory was retrieved")


class MemoryEvolutionUpdate(BaseModel):
    """Update to apply to existing memory based on new information"""
    memory_id: str
    updated_summary: Optional[str] = None
    new_tags: Optional[List[str]] = None
    new_connections: Optional[List[str]] = None
    importance_adjustment: Optional[float] = None 