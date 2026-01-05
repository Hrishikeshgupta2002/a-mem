"""
Schemas for the Generic Memory Agent

This module defines the input schemas and data structures for the memory agent.
"""

from .user_input import UserProfile, UserQuestion
from .memory_note import MemoryNote, NoteMetadata, NoteLinks

__all__ = [
    "UserProfile",
    "UserQuestion",
    "MemoryNote",
    "NoteMetadata",
    "NoteLinks"
] 