from __future__ import annotations

from typing import List, Optional, Tuple

from .memory_manager import MemoryManager
from .models import MemoryNote, MemorySearchResult, NoteMetadata


class MemoryCreator:
    """Helper for building and persisting notes for a user."""

    def __init__(self, manager: Optional[MemoryManager] = None):
        self.manager = manager or MemoryManager()

    def create_and_store(
        self, content: str, user_id: str, metadata: Optional[NoteMetadata] = None
    ) -> Tuple[MemoryNote, List[MemorySearchResult]]:
        note = self.manager.create_memory_note(content=content, user_id=user_id, metadata=metadata)
        retrieved = self.manager.ingest_note(note)
        return note, retrieved
