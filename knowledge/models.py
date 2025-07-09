from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import uuid


class KnowledgeMetadata(BaseModel):
    """Metadata for a knowledge chunk from the textbook"""
    source_file: str = Field(description="Source PDF file path")
    page_number: Optional[int] = Field(description="Page number in the PDF", default=None)
    chapter: Optional[str] = Field(description="Chapter or section title", default=None)
    topics: List[str] = Field(description="Identified astrological topics", default_factory=list)
    concepts: List[str] = Field(description="Key concepts in this chunk", default_factory=list)
    sanskrit_terms: List[str] = Field(description="Sanskrit astrological terms", default_factory=list)


class KnowledgeChunk(BaseModel):
    """Individual knowledge chunk from the textbook"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str = Field(description="Text content of the chunk")
    metadata: KnowledgeMetadata = Field(description="Chunk metadata")
    embedding: Optional[List[float]] = Field(description="Vector embedding", default=None)
    chunk_index: int = Field(description="Index in the original document")
    char_count: int = Field(description="Character count of the chunk")
    
    # Processing metadata
    processed_at: datetime = Field(default_factory=datetime.utcnow)
    embedding_model: str = Field(description="Model used for embedding")


class KnowledgeSearchResult(BaseModel):
    """Result from knowledge base retrieval"""
    chunk: KnowledgeChunk
    similarity_score: float = Field(ge=0.0, le=1.0)
    relevance_reason: str = Field(description="Why this chunk was retrieved")


class DocumentSection(BaseModel):
    """Represents a section or chapter in the textbook"""
    title: str
    page_start: int
    page_end: Optional[int] = None
    content: str
    subsections: List[str] = Field(default_factory=list)


class ProcessingStats(BaseModel):
    """Statistics from document processing"""
    total_pages: int
    total_chunks: int
    avg_chunk_size: float
    processing_time_seconds: float
    embedded_chunks: int
    failed_chunks: int = 0 