"""
Zettelkasten Memory System for Agentic Astrology App

This module implements the core Zettelkasten methodology:
- Atomic notes with rich metadata
- Semantic linking via cosine similarity  
- Note evolution and knowledge building
- ChromaDB integration for vector storage
"""

from .memory_creator import MemoryCreator
from .note_linker import NoteLinker
from .note_retriever import NoteRetriever

__all__ = [
    "MemoryCreator",
    "NoteLinker", 
    "NoteRetriever"
] 