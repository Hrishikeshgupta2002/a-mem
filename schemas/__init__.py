"""
Schemas for the Agentic Astrology App

This module defines the input schemas and data structures for the astrology agent.
"""

from .user_input import UserProfile, BirthDetails, UserQuestion
from .memory_note import MemoryNote, NoteMetadata, NoteLinks

__all__ = [
    "UserProfile",
    "BirthDetails", 
    "UserQuestion",
    "MemoryNote",
    "NoteMetadata",
    "NoteLinks"
] 