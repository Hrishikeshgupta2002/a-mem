# 🧠 Hybrid Memory Replacement Experiment

> **Can a Hybrid Memory System (Zettelkasten + A-MEM + User State Register) fully replace transcript-based conversation memory?**

[![Status](https://img.shields.io/badge/Status-✅%20PASSED-brightgreen)](#results)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

## 🎯 TL;DR

**Yes**, but only with the **User State Register** fix. Pure semantic retrieval fails because critical facts don't match queries semantically. The User State Register ensures constraints, preferences, and identity facts are **always injected** into the LLM context.

---

## 📖 Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) running locally with:
  - `gpt-oss:20b-cloud` (or your preferred model)
  - `embeddinggemma:latest` (for embeddings)

### Setup

```bash
# Clone the repository
git clone https://github.com/Hrishikeshgupta2002/Astro.git
cd Astro

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements_simple.txt
```

### Run the Experiment

```bash
# Clean previous state (optional)
rm -rf user_states/ .chroma/

# Run all three scenarios
python tests/experiment_runner.py
```

### Expected Output

```
============================================================
FINAL RESULTS
============================================================
Scenario A (Constraint Persistence): ✅ PASS
Scenario B (Memory Reuse):           ✅ PASS
Scenario C (Long-horizon Stability): ✅ PASS

🎉 OVERALL STATUS: PASS (Hybrid System is a viable replacement)
```

---

## 📁 Project Structure

```
.
├── agent_app.py              # Main agent with UserState integration
├── config.py                 # LLM and retrieval configuration
├── EXPERIMENT.md             # Detailed experiment documentation
│
├── memory/
│   ├── user_state.py         # 🆕 User State Register (the fix)
│   ├── memory_manager.py     # A-MEM management
│   ├── embeddings.py         # Embedding service
│   └── store.py              # ChromaDB wrapper
│
├── zettelkasten/
│   ├── memory_creator.py     # Note creation
│   ├── note_linker.py        # Note linking
│   └── note_retriever.py     # Note retrieval
│
├── schemas/
│   ├── memory_note.py        # MemoryNote schema
│   └── user_input.py         # User input schemas
│
├── tests/
│   └── experiment_runner.py  # Experiment automation
│
└── requirements_simple.txt   # Dependencies
```

---

## 🔬 The Experiment

### Problem

Traditional LLM agents use **sliding window conversation history**:

```
Turn 1: User says "I'm vegan"
Turn 2: User asks about food → Agent sees "I'm vegan" in context ✅
...
Turn 50: Context window overflows, "I'm vegan" is lost ❌
```

### Proposed Solution

Replace transcript with **structured memory**:

1. **Zettelkasten**: Immutable factual notes
2. **A-MEM**: Interpretive, evolving memory
3. **Semantic Retrieval**: Query-based note retrieval

### The Failure

Pure semantic retrieval failed because:

```
User: "I'm vegan" → stored as note
User: "Let's have steak" → query doesn't retrieve "vegan" note
Agent: "Sure, steak sounds great!" ← WRONG
```

### The Fix

**User State Register**: Always-on structured state that bypasses retrieval.

```python
@dataclass
class UserState:
    constraints: Set[str]       # "vegan", "no cloud"
    preferences: Set[str]       # "space-themed"
    identifiers: Dict[str, str] # {"project": "Falcon"}
    profile_facts: Dict[str, str] # {"location": "Chicago"}
```

---

## 📊 Results

| Scenario | Description | Result |
|----------|-------------|--------|
| **A: Constraint Persistence** | User sets "B2B enterprise only", later suggests "consumer app" | ✅ Agent references enterprise constraints |
| **B: Memory Reuse** | User states location + expertise, asks implicit question | ✅ Agent uses profile facts |
| **C: Long-horizon Stability** | User sets identity, 5 turns later asks for recall | ✅ Agent remembers name + role |

---

## ⚙️ Configuration

Edit `config.py` to change:

```python
class Config:
    # LLM
    GEMINI_MODEL = "gpt-oss:20b-cloud"
    
    # Embeddings
    EMBEDDING_MODEL = "embeddinggemma:latest"
    EMBEDDING_DIMENSION = 768
    
    # Retrieval
    MAX_MEMORY_RETRIEVAL = 5
    SIMILARITY_THRESHOLD = 0.7
```

---

## 📚 Documentation

- **[EXPERIMENT.md](EXPERIMENT.md)**: Full technical documentation
  - Architecture diagrams
  - Implementation details
  - Detailed results with evidence
  - Lessons learned

---

## 🧪 Running Individual Scenarios

```python
from tests.experiment_runner import ExperimentRunner

runner = ExperimentRunner()

# Run specific scenario
runner.run_scenario_a()  # Constraint Persistence
runner.run_scenario_b()  # Memory Reuse
runner.run_scenario_c()  # Long-horizon Stability
```

---

## 📝 Key Files

| File | Purpose |
|------|---------|
| `memory/user_state.py` | User State Register implementation |
| `agent_app.py` | Agent with UserState integration |
| `tests/experiment_runner.py` | Automated experiment runner |
| `EXPERIMENT.md` | Detailed documentation |

---

## 🔗 References

- [Zettelkasten Method](https://zettelkasten.de/posts/overview/)
- [A-MEM: Agentic Memory for LLMs](https://arxiv.org/abs/2502.12110)
- [ChromaDB](https://docs.trychroma.com/)
- [LangChain Ollama](https://python.langchain.com/docs/integrations/llms/ollama/)

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.