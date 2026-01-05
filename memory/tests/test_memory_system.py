from __future__ import annotations

import pytest

from memory.embeddings import EmbeddingService
from memory.gemini_service import GeminiMemoryService
from memory.memory_manager import MemoryManager
from memory.models import MemoryEvolutionUpdate
from memory.store import ChromaVectorStore


@pytest.fixture()
def manager() -> MemoryManager:
    store = ChromaVectorStore(ephemeral=True)
    embedding = EmbeddingService()
    gemini = GeminiMemoryService()
    return MemoryManager(embedding_service=embedding, vector_store=store, gemini_service=gemini)


def _add_note(manager: MemoryManager, content: str, user_id: str = "tester"):
    note = manager.create_memory_note(content, user_id)
    manager.ingest_note(note)
    return note


def test_create_memory_note_has_embedding(manager: MemoryManager):
    note = manager.create_memory_note("capture this detail", "user")
    assert note.embedding is not None
    assert len(note.embedding) == manager.embedding_service.dimension


def test_ingest_note_stores_and_retrieves(manager: MemoryManager):
    note = _add_note(manager, "remember to ship the MVP")
    results = manager.retrieve_memories("ship the MVP", user_id="tester", limit=1)
    assert results
    assert results[0].memory.note_id == note.note_id


def test_link_notes_bidirectional(manager: MemoryManager):
    note_a = _add_note(manager, "alpha launch plan")
    note_b = _add_note(manager, "beta launch feedback")
    manager.link_notes(note_a, note_b, reason="similar phase", persist_source=True)
    refreshed_a = manager.vector_store.get_memory_by_id(note_a.note_id)
    refreshed_b = manager.vector_store.get_memory_by_id(note_b.note_id)
    assert refreshed_a and note_b.note_id in refreshed_a.links.linked_note_ids
    assert refreshed_b and note_a.note_id in refreshed_b.links.linked_note_ids


def test_evolution_update_applied(manager: MemoryManager):
    note = _add_note(manager, "customer interviews highlight retention")
    update = MemoryEvolutionUpdate(
        memory_id=note.note_id,
        updated_summary="Retention risk flagged",
        new_tags=["retention"],
        new_connections=["trend"],
        importance_adjustment=0.5,
    )
    manager.evolve_memory([update])
    refreshed = manager.vector_store.get_memory_by_id(note.note_id)
    assert refreshed
    assert "retention" in refreshed.metadata.tags
    assert refreshed.metadata.context == "Retention risk flagged"
    assert "trend" in refreshed.connected_memory_ids
    assert refreshed.importance_score >= note.importance_score


def test_retrieve_limits_results(manager: MemoryManager):
    for idx in range(3):
        _add_note(manager, f"note {idx} about experiments")
    results = manager.retrieve_memories("experiments", user_id="tester", limit=2)
    assert len(results) <= 2


def test_retrieve_updates_access_stats(manager: MemoryManager):
    note = _add_note(manager, "metrics dashboard should refresh daily")
    _ = manager.retrieve_memories("dashboard", user_id="tester", limit=1)
    refreshed = manager.vector_store.get_memory_by_id(note.note_id)
    assert refreshed is not None
    assert refreshed.access_count >= 1


def test_process_user_input_returns_context(manager: MemoryManager):
    response, retrieved = manager.process_user_input("draft a launch checklist", user_id="tester")
    assert isinstance(response, str)
    assert isinstance(retrieved, list)


def test_link_persists_through_store(manager: MemoryManager):
    note_a = _add_note(manager, "first note linking")
    note_b = _add_note(manager, "second note linking")
    manager.link_notes(note_a, note_b, reason="manual", persist_source=True)
    stored = manager.vector_store.get_memory_by_id(note_a.note_id)
    assert stored is not None
    assert note_b.note_id in stored.links.linked_note_ids
