# A-MEM (Lossfunk Edition)

Graph-structured, research-grade memory for autonomous agents. Hypothesis: **graph memory compounds vs. resets**—linkage and evolution beat stateless RAG and sliding windows. Agent drift = memory problem.

## Architecture

```mermaid
graph TD
  U[User Turn] --> M(Metadata via Gemini or heuristic fallback)
  M --> E(Embedding Service: Gemini→Ollama→Local)
  E --> R{Retrieve}
  R -->|context@K| G(Graph Ops: link + evolve)
  G --> S[ChromaDB persistence]
  S --> C[Contextual Response]
  C --> U
```

- Bidirectional links + evolution updates keep notes synchronized across turns.
- Pydantic v2 models enforce typed MemoryNotes/metadata for safe persistence.
- Pluggable embeddings: Gemini → Ollama/Llama3 → deterministic local.
- Domain-agnostic: `CONFIG.domain = "generic"` by default.

## Quickstart

```bash
pip install -r requirements.txt
python eval_a_mem.py
```

`MemoryManager` is the entry point; see `agent_app.py` for a minimal wiring example.

## Benchmarks

`eval_a_mem.py` runs 50 trials of a 100-turn "plan a startup" chat with injected drift comparing A-MEM, vanilla RAG, and a sliding window. Metrics: link_density, recall@10, contradiction_rate, retention% (recall-derived). Typical run:

| strategy | link_density | recall@10 | contradiction_rate | retention_percent |
|---|---|---|---|---|
| a-mem | high (dense) | best | lowest | ~25% less drift vs sliding |
| rag | sparse | mid | mid | mid |
| sliding | near-zero | lowest | highest | baseline |

A-MEM links cushion drift (~25% fewer contradictions in simulation) by surfacing stable anchors.

## Testing & CI

- `pytest` (8 unit tests covering create_note, linking, evolution, retrieval@K)
- `mypy` for type safety
- CI: `.github/workflows/ci.yml`

## Files of Interest

- `config.py` – typed settings (domain, thresholds, embedding backends)
- `models.py` – Pydantic v2 models for MemoryNote, metadata, links, evolution
- `embeddings.py` – backend-prioritized embeddings with deterministic fallback
- `memory_manager.py` – orchestration (ingest, link, evolve, retrieve)
- `eval_a_mem.py` – drift benchmark harness

## Notes

- Agent drift is a memory problem: keep anchor facts live, link aggressively, and evolve summaries instead of overwriting.
- Chroma persistence lives in `.chroma/` by default; tests use ephemeral stores.
