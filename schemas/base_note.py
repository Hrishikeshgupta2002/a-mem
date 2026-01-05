from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field

class BaseNoteMetadata(BaseModel):
    """Shared metadata interface"""
    tags: List[str] = Field(default_factory=list)
    context: str = Field(default="")
    source_id: Optional[str] = Field(default=None, description="ID of source note if derived")

class BaseMemoryNote(BaseModel, ABC):
    """
    Abstract Base Class for all memory notes in the hybrid system.
    Enforces a minimal shared contract for interoperability.
    """
    note_id: str
    user_id: str
    content: str
    timestamp: datetime
    metadata: BaseNoteMetadata
    embedding: Optional[List[float]] = None
    
    @abstractmethod
    def to_json_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary"""
        pass
