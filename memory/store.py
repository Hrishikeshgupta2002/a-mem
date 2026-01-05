from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings

from .config import CONFIG
from .models import MemoryNote, MemorySearchResult, NoteLinks, NoteMetadata

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Chroma-backed vector store with persistence or ephemeral mode."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        ephemeral: bool = False,
    ):
        self.persist_directory = str(persist_directory or CONFIG.chroma_persist_directory)
        self.collection_name = collection_name or CONFIG.chroma_collection
        self.client = self._build_client(ephemeral)
        self.collection = self._get_or_create_collection()

    def _build_client(self, ephemeral: bool):
        settings = Settings(anonymized_telemetry=False)
        if ephemeral:
            return chromadb.EphemeralClient(settings=settings)
        return chromadb.PersistentClient(path=self.persist_directory, settings=settings)

    def _get_or_create_collection(self):
        try:
            return self.client.get_collection(name=self.collection_name)
        except Exception:
            return self.client.create_collection(
                name=self.collection_name, 
                metadata={"hnsw:space": "cosine", "description": "A-MEM memories"}
            )

    def store_memory(self, memory_note: MemoryNote) -> bool:
        if memory_note.embedding is None:
            logger.error("Cannot store memory without embedding: %s", memory_note.note_id)
            return False
        metadata = self._prepare_chroma_metadata(memory_note)
        self.collection.add(
            ids=[memory_note.note_id],
            embeddings=[memory_note.embedding],
            documents=[memory_note.content],
            metadatas=[metadata],
        )
        return True

    def retrieve_memories(
        self,
        query_embedding: List[float],
        user_id: str,
        limit: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[MemorySearchResult]:
        limit_val = limit or CONFIG.max_memory_retrieval
        threshold = similarity_threshold or CONFIG.similarity_threshold
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit_val * 2,
            where={"user_id": user_id},
            include=["embeddings", "documents", "metadatas", "distances"],
        )
        return self._build_results(results, limit_val, threshold)

    def get_memory_by_id(self, memory_id: str) -> Optional[MemoryNote]:
        results = self.collection.get(ids=[memory_id], include=["embeddings", "documents", "metadatas"])
        if not results.get("ids"):
            return None
        
        embeddings = results.get("embeddings")
        embedding = embeddings[0] if embeddings is not None and len(embeddings) > 0 else None
        
        if embedding is not None:
            if hasattr(embedding, "tolist"):
                embedding = embedding.tolist()
            else:
                embedding = [float(val) for val in embedding]
            
        return self._reconstruct_memory_note(
            memory_id=memory_id,
            document=results["documents"][0],
            metadata=results["metadatas"][0],
            embedding=embedding,
        )

    def update_memory(self, memory_note: MemoryNote) -> bool:
        metadata = self._prepare_chroma_metadata(memory_note)
        kwargs = {
            "ids": [memory_note.note_id],
            "documents": [memory_note.content],
            "metadatas": [metadata],
        }
        if memory_note.embedding is not None:
            kwargs["embeddings"] = [memory_note.embedding]
            
        self.collection.update(**kwargs)
        return True

    def delete_memory(self, memory_id: str) -> bool:
        self.collection.delete(ids=[memory_id])
        return True

    def get_user_memory_count(self, user_id: str) -> int:
        results = self.collection.get(where={"user_id": user_id})
        ids = results.get("ids") or []
        return len(ids)

    def _build_results(self, results: Dict, limit: int, threshold: float) -> List[MemorySearchResult]:
        search_results: List[MemorySearchResult] = []
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]
        
        # Results from collection.query have embeddings nested: [ [emb1, emb2, ...] ]
        all_embeddings = results.get("embeddings") or []
        embeddings = all_embeddings[0] if all_embeddings and len(all_embeddings) > 0 else [None] * len(ids)

        for memory_id, document, metadata, distance, embedding in zip(ids, docs, metas, distances, embeddings):
            similarity = 1.0 - float(distance)
            if similarity < threshold:
                continue
            
            if embedding is not None:
                if hasattr(embedding, "tolist"):
                    embedding = embedding.tolist()
                else:
                    embedding = [float(v) for v in embedding]

            memory = self._reconstruct_memory_note(memory_id, document, metadata, embedding=embedding)
            search_results.append(
                MemorySearchResult(
                    memory=memory,
                    similarity_score=similarity,
                    retrieval_reason=f"semantic::{similarity:.3f}",
                )
            )
            if len(search_results) >= limit:
                break
        return search_results

    @staticmethod
    def _prepare_chroma_metadata(memory_note: MemoryNote) -> Dict[str, object]:
        return {
            "user_id": memory_note.user_id,
            "note_type": memory_note.note_type,
            "timestamp": memory_note.timestamp.isoformat(),
            "tags": json.dumps(memory_note.metadata.tags),
            "keywords": json.dumps(memory_note.metadata.keywords),
            "context": memory_note.metadata.context,
            "domain": memory_note.metadata.domain,
            "user_intent": memory_note.metadata.user_intent or "",
            "emotional_tone": memory_note.metadata.emotional_tone or "",
            "source": memory_note.metadata.source or "",
            "linked_note_ids": json.dumps(memory_note.links.linked_note_ids),
            "similarity_scores": json.dumps(memory_note.links.similarity_scores),
            "link_reasons": json.dumps(memory_note.links.link_reasons),
            "version": memory_note.version,
            "last_accessed": memory_note.last_accessed.isoformat(),
            "access_count": memory_note.access_count,
            "importance_score": memory_note.importance_score,
            "user_marked_important": memory_note.user_marked_important,
            "connected_memory_ids": json.dumps(memory_note.connected_memory_ids),
            "connection_count": memory_note.connection_count,
        }

    @staticmethod
    def _reconstruct_memory_note(
        memory_id: str, 
        document: str, 
        metadata: Dict[str, object], 
        embedding: Optional[List[float]] = None
    ) -> MemoryNote:
        tags = json.loads(str(metadata.get("tags", "[]")))
        keywords = json.loads(str(metadata.get("keywords", "[]")))
        links = NoteLinks(
            linked_note_ids=json.loads(str(metadata.get("linked_note_ids", "[]"))),
            similarity_scores=json.loads(str(metadata.get("similarity_scores", "{}"))),
            link_reasons=json.loads(str(metadata.get("link_reasons", "{}"))),
        )
        note_metadata = NoteMetadata(
            tags=tags,
            keywords=keywords,
            context=str(metadata.get("context", "")),
            domain=str(metadata.get("domain", CONFIG.domain)),
            user_intent=str(metadata.get("user_intent", "")) or None,
            emotional_tone=str(metadata.get("emotional_tone", "")) or None,
            source=str(metadata.get("source", "")) or None,
        )
        timestamp_str = str(metadata.get("timestamp", datetime.utcnow().isoformat()))
        last_accessed_str = str(metadata.get("last_accessed", timestamp_str))
        return MemoryNote(
            note_id=memory_id,
            user_id=str(metadata.get("user_id")),
            content=document,
            note_type=str(metadata.get("note_type", "conversation")),
            timestamp=datetime.fromisoformat(timestamp_str),
            metadata=note_metadata,
            embedding=embedding,
            links=links,
            version=int(metadata.get("version", 1)),
            access_count=int(metadata.get("access_count", 0)),
            last_accessed=datetime.fromisoformat(last_accessed_str),
            importance_score=float(metadata.get("importance_score", CONFIG.default_importance)),
            user_marked_important=bool(metadata.get("user_marked_important", False)),
            connected_memory_ids=json.loads(str(metadata.get("connected_memory_ids", "[]"))),
            connection_count=int(metadata.get("connection_count", 0)),
        )
