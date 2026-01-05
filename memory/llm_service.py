from __future__ import annotations

import json
import logging
from typing import List, Optional

try:
    import google.generativeai as genai
except Exception:  # pragma: no cover - optional dependency at runtime
    genai = None

try:
    from langchain_ollama import ChatOllama
except Exception:
    ChatOllama = None

from .config import CONFIG
from .models import MemoryEvolutionUpdate, MemoryNote, NoteMetadata

logger = logging.getLogger(__name__)


class LlmMemoryService:
    """LLM-powered metadata and evolution service with Ollama and Google fallbacks."""

    def __init__(self, google_api_key: Optional[str] = None, domain: Optional[str] = None):
        # google_api_key kept for signature compatibility but ignored for Ollama default
        self.domain = domain or CONFIG.domain
        self.model_type, self.model = self._init_model()

    def _init_model(self):
        # Prioritize Ollama if configured or requested
        if ChatOllama is not None:
             return "ollama", ChatOllama(model=CONFIG.ollama_model, temperature=CONFIG.response_temperature)
             
        if google_api_key and genai is not None:
             # Fallback if key provided explicitly
             genai.configure(api_key=google_api_key)
             return "google", genai.GenerativeModel(CONFIG.gemini_model)
            
        return "none", None

    def _generate(self, prompt: str) -> str:
        if self.model_type == "google":
            return self.model.generate_content(prompt).text.strip()
        if self.model_type == "ollama":
            return self.model.invoke(prompt).content.strip()
        raise RuntimeError("No LLM model available")

    def generate_memory_metadata(self, user_input: str) -> NoteMetadata:
        if not self.model:
            return self._fallback_metadata(user_input)
        prompt = self._create_metadata_prompt(user_input)
        try:
            response_text = self._generate(prompt)
            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                lines = response_text.splitlines()
                if lines[0].startswith("```json"):
                    response_text = "\n".join(lines[1:-1])
                elif lines[0].startswith("```"):
                    response_text = "\n".join(lines[1:-1])
            metadata_dict = json.loads(response_text)
            return NoteMetadata(**metadata_dict)
        except Exception as exc:  # pragma: no cover - guarded by fallback
            logger.warning("LLM metadata generation failed; using heuristic fallback: %s", exc)
            return self._fallback_metadata(user_input)

    def analyze_memory_connections(self, new_memory: MemoryNote, existing_memories: List[MemoryNote]) -> List[MemoryEvolutionUpdate]:
        if not existing_memories:
            return []
        if not self.model:
            return self._fallback_evolution(new_memory, existing_memories)
        prompt = self._create_connection_analysis_prompt(new_memory, existing_memories)
        try:
            response_text = self._generate(prompt)
            if response_text.startswith("```"):
                lines = response_text.splitlines()
                if lines[0].startswith("```json"):
                    response_text = "\n".join(lines[1:-1])
                elif lines[0].startswith("```"):
                    response_text = "\n".join(lines[1:-1])
            updates_data = json.loads(response_text)
            updates = updates_data.get("updates", [])
            
            validated_updates = []
            for update_dict in updates:
                # Ensure new_connections is only strings (memory IDs)
                if "new_connections" in update_dict and isinstance(update_dict["new_connections"], list):
                    update_dict["new_connections"] = [
                        conn if isinstance(conn, str) else str(conn.get("target_memory_id", conn))
                        for conn in update_dict["new_connections"]
                    ]
                validated_updates.append(MemoryEvolutionUpdate(**update_dict))
            return validated_updates
        except Exception as exc:  # pragma: no cover - guarded by fallback
            logger.warning("LLM connection analysis failed; using heuristic fallback: %s", exc)
            return self._fallback_evolution(new_memory, existing_memories)

    def generate_contextual_response(self, user_query: str, retrieved_memories: List[MemoryNote], user_id: str) -> str:
        if not self.model:
            return self._fallback_response(user_query, retrieved_memories)
        prompt = self._create_response_prompt(user_query, retrieved_memories, user_id)
        try:
            return self._generate(prompt)
        except Exception as exc:  # pragma: no cover - guarded by fallback
            logger.warning("LLM response generation failed; using heuristic fallback: %s", exc)
            return self._fallback_response(user_query, retrieved_memories)

    def _fallback_metadata(self, user_input: str) -> NoteMetadata:
        snippet = user_input[:120]
        tags = [self.domain, "memory"] if self.domain else ["memory"]
        keywords = snippet.split()[:5]
        return NoteMetadata(tags=tags, keywords=keywords, context=snippet)

    def _fallback_evolution(self, new_memory: MemoryNote, existing_memories: List[MemoryNote]) -> List[MemoryEvolutionUpdate]:
        updates: List[MemoryEvolutionUpdate] = []
        for memory in existing_memories:
            shared = set(memory.metadata.keywords).intersection(new_memory.metadata.keywords)
            if not shared:
                continue
            updates.append(
                MemoryEvolutionUpdate(
                    memory_id=memory.note_id,
                    updated_summary=f"Linked to {new_memory.note_id} via {', '.join(shared)}",
                    new_tags=list(shared),
                    new_connections=[new_memory.note_id],
                    importance_adjustment=0.05,
                )
            )
        return updates

    @staticmethod
    def _fallback_response(user_query: str, retrieved_memories: List[MemoryNote]) -> str:
        if not retrieved_memories:
            return f"Echoing goal: {user_query}"
        top = retrieved_memories[0].metadata.context or retrieved_memories[0].content
        return f"Reusing prior context: {top}\nCurrent query: {user_query}"

    def _create_metadata_prompt(self, user_input: str) -> str:
        return f"""
You are a research assistant helping an autonomous agent build durable memory in the {self.domain} domain.
Extract concise JSON metadata:
{{
  "tags": ["concise", "tags"],
  "keywords": ["up to 6 keywords"],
  "context": "single sentence summary",
  "user_intent": "intent phrase",
  "emotional_tone": "tone",
  "source": "user"
}}
User input: {user_input}
Return JSON only.
"""

    def _create_connection_analysis_prompt(self, new_memory: MemoryNote, existing_memories: List[MemoryNote]) -> str:
        serialized = [
            {
                "id": memory.note_id,
                "summary": memory.metadata.context,
                "keywords": memory.metadata.keywords,
                "tags": memory.metadata.tags,
            }
            for memory in existing_memories
        ]
        return (
            "Assess which memories should evolve given the new entry. "
            "Propose bidirectional links and small importance adjustments. "
            "Return JSON with an 'updates' array containing objects with: "
            "memory_id (string), updated_summary (string), "
            "new_tags (list of strings), new_connections (list of memory_id strings), "
            "and importance_adjustment (float between -0.2 and 0.3).\n"
            f"New memory summary: {new_memory.metadata.context}. Keywords: {', '.join(new_memory.metadata.keywords)}.\n"
            f"Existing: {serialized}\n"
            "CRITICAL: new_connections MUST be a list of memory_id strings only."
        )

    def _create_response_prompt(self, user_query: str, retrieved_memories: List[MemoryNote], user_id: str) -> str:
        memories_text = "\n".join(
            f"- {m.metadata.context or m.content}" for m in retrieved_memories
        )
        return f"""
You are coaching an autonomous agent. Domain: {self.domain}. User id: {user_id}.
Use prior memory naturally. Keep answers concise and actionable.
Query: {user_query}
Relevant memory:\n{memories_text}
"""
