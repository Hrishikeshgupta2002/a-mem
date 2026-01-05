from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from .config import CONFIG
from .embeddings import EmbeddingService
from .llm_service import LlmMemoryService
from .models import MemoryEvolutionUpdate, MemoryNote, MemorySearchResult, NoteMetadata, DEFAULT_DOMAIN
from schemas.base_note import BaseMemoryNote
from .store import ChromaVectorStore

logger = logging.getLogger(__name__)


class MemoryManager:
    """Main orchestrator for the A-MEM memory graph."""

    def __init__(
        self,
        google_api_key: Optional[str] = None,
        chroma_persist_dir: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[ChromaVectorStore] = None,
        llm_service: Optional[LlmMemoryService] = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService(google_api_key)
        self.vector_store = vector_store or ChromaVectorStore(persist_directory=chroma_persist_dir)
        self.llm_service = llm_service or LlmMemoryService(google_api_key=google_api_key)

    def process_user_input(self, user_input: str, user_id: str) -> Tuple[str, List[MemorySearchResult]]:
        note = self.create_memory_note(user_input, user_id)
        retrieved = self.ingest_note(note)
        response = self.llm_service.generate_contextual_response(
            user_query=user_input, retrieved_memories=[r.memory for r in retrieved], user_id=user_id
        )
        return response, retrieved

    def create_memory_note(self, content: str, user_id: str, metadata: Optional[NoteMetadata] = None) -> MemoryNote:
        metadata = metadata or self.llm_service.generate_memory_metadata(content)
        note = MemoryNote(user_id=user_id, content=content, metadata=metadata)
        note.embedding = self.embedding_service.create_memory_embedding(note)
        return note

    def ingest_note(self, note: MemoryNote) -> List[MemorySearchResult]:
        retrieved = self.vector_store.retrieve_memories(
            query_embedding=note.embedding or [],
            user_id=note.user_id,
            limit=CONFIG.max_memory_retrieval,
        )
        self._apply_evolution(note, retrieved)
        self._link_to_neighbors(note, retrieved)
        self.vector_store.store_memory(note)
        return retrieved

    def retrieve_memories(self, query: str, user_id: str, limit: Optional[int] = None) -> List[MemorySearchResult]:
        embedding = self.embedding_service.generate_embedding(query)
        results = self.vector_store.retrieve_memories(
            query_embedding=embedding,
            user_id=user_id,
            limit=limit or CONFIG.max_memory_retrieval,
        )
        for result in results:
            result.memory.register_access()
            self.vector_store.update_memory(result.memory)
        return results

    def link_notes(
        self, note_a: MemoryNote, note_b: MemoryNote, reason: str = "semantic", persist_source: bool = False
    ) -> None:
        similarity = 0.5
        if note_a.embedding and note_b.embedding:
            similarity = self.embedding_service.calculate_similarity(note_a.embedding, note_b.embedding)
        note_a.link_to(note_b.note_id, similarity, reason)
        note_b.link_to(note_a.note_id, similarity, reason)
        if persist_source:
            self.vector_store.update_memory(note_a)
        self.vector_store.update_memory(note_b)

    def evolve_memory(self, updates: List[MemoryEvolutionUpdate]) -> None:
        for update in updates:
            memory = self.vector_store.get_memory_by_id(update.memory_id)
            if not memory:
                continue
            self._merge_update(memory, update)
            memory.embedding = self.embedding_service.create_memory_embedding(memory)
            self.vector_store.update_memory(memory)

    def _apply_evolution(self, new_note: MemoryNote, retrieved: List[MemorySearchResult]) -> None:
        existing_notes = [result.memory for result in retrieved]
        updates = self.llm_service.analyze_memory_connections(new_note, existing_notes)
        self.evolve_memory(updates)

    def _link_to_neighbors(self, new_note: MemoryNote, retrieved: List[MemorySearchResult]) -> None:
        for result in retrieved[: CONFIG.max_links]:
            if result.similarity_score < CONFIG.similarity_threshold:
                continue
            self.link_notes(new_note, result.memory, reason=result.retrieval_reason)

    @staticmethod
    def _merge_update(memory: MemoryNote, update: MemoryEvolutionUpdate) -> None:
        if update.updated_summary:
            memory.metadata.context = update.updated_summary
        if update.new_tags:
            merged = set(memory.metadata.tags)
            merged.update(update.new_tags)
            memory.metadata.tags = list(merged)
        if update.new_connections:
            for target in update.new_connections:
                memory.link_to(target, similarity=0.4, reason="evolution")
        if update.importance_adjustment:
            memory.importance_score = max(0.0, memory.importance_score + update.importance_adjustment)

    def ingest_zettel_note(self, zettel_note: BaseMemoryNote) -> MemoryNote:
        """
        Ingest a Zettelkasten note into A-MEM.
        Creates a mutable interpretation note that references the immutable Zettel note.
        """
        # Create metadata referencing the Zettel note
        metadata = NoteMetadata(
            source="zettelkasten",
            source_id=zettel_note.note_id,
            context=f"Ingested from Zettelkasten note ({zettel_note.note_id})",
            tags=zettel_note.metadata.tags,
            keywords=zettel_note.metadata.keywords if hasattr(zettel_note.metadata, 'keywords') else [],
            domain=getattr(zettel_note.metadata, 'domain', DEFAULT_DOMAIN)
        )
        
        # Create A-MEM note with reference content
        # We don't duplicate full content if large, but for now we keep it to allow interpretation
        amem_note = self.create_memory_note(
            content=zettel_note.content,
            user_id=zettel_note.user_id,
            metadata=metadata
        )
        
        # Ingest into A-MEM graph
        self.ingest_note(amem_note)
        
        return amem_note
