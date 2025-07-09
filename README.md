# 🪐 Agentic Vedic Astrology App

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.0-blue)](https://github.com/langchain-ai/langchain)

## Overview

**Agentic Vedic Astrology App** is an advanced, agent-driven CLI application that combines:
- **LangChain** for orchestration
- **Gemini 2.5 Flash** for LLM and metadata
- **ChromaDB** for persistent, semantic vector storage
- **Zettelkasten-style memory system** for atomic, linked notes
- **Indian astrology textbook** as a retrievable knowledge base

The app provides personalized Vedic astrology consultations, persistent user memory, and semantic linking of insights, all via a Windows-friendly command-line interface.

---

## ✨ Features
- **User Profile & Birth Details:** Collects and stores user details as the first memory note (embedded with `text-embedding-004`).
- **Textbook Ingestion:** Ingests a full Indian astrology textbook (PDF), splits into retrievable chunks (`chunk_size=800`, `overlap=200`), and stores in ChromaDB for persistent semantic retrieval.
- **Dual Retrieval:** For each user question, retrieves relevant context from both user notes and the textbook.
- **Agentic Reasoning:** Sends context to Gemini 2.5 Flash with a structured prompt, and stores the response as a new note (with tags, keywords, vector, and links).
- **Zettelkasten Memory:** Implements semantic linking between notes using cosine similarity, and evolves notes when new insights overlap existing ones.
- **Persistent Knowledge Base:** All memory and knowledge are stored in ChromaDB and are persistent across runs.
- **Windows CLI:** Simple batch file for Windows users to launch the app with one click.

---

## 🏗️ Architecture

```mermaid
graph TD;
    A[User CLI] -->|Input| B[AgenticAstrologyApp]
    B --> C[MemoryCreator]
    B --> D[NoteRetriever]
    B --> E[NoteLinker]
    B --> F[VedicKnowledgeBase]
    F -->|Chunks| G[ChromaDB]
    D -->|Notes| G
    E -->|Links| G
    B --> H[Gemini 2.5 Flash]
    B --> I[Zettelkasten Memory]
    I -->|Semantic Links| G
```

---

## 🚀 Quickstart (Windows)

1. **Clone the repository:**
   ```sh
   git clone https://github.com/Hrishikeshgupta2002/Astro.git
   cd Astro
   ```

2. **(Optional) Create a virtual environment:**
   ```sh
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install requirements:**
   ```sh
   pip install -r requirements_simple.txt
   ```

4. **Add your API key:**
   - The app uses a hardcoded Google API key by default (see `config.py`).
   - For production, create a `.env` file and set `GOOGLE_API_KEY=your_key_here`.

5. **Place the textbook PDF:**
   - Ensure `vedic_astro_textbook.pdf` is in the project root (or update `TEXTBOOK_PATH` in `config.py`).

6. **Start the app (Windows):**
   ```sh
   start_app.bat
   ```
   Or manually:
   ```sh
   python run_app.py
   ```

---

## 🧠 Zettelkasten Memory System
- Each user interaction is stored as an atomic note (JSON-like, with metadata, tags, links, and vector embedding).
- Notes are semantically linked using cosine similarity (bidirectional links).
- When new insights overlap with existing notes, the system evolves and merges them.
- All notes and links are stored persistently in ChromaDB.

---

## 📚 Knowledge Base
- The app ingests an Indian astrology textbook (PDF) and splits it into retrievable chunks.
- Chunks are embedded and stored in ChromaDB for fast, semantic retrieval.
- The knowledge base is persistent and does not need to be reprocessed on every run.

---

## ⚙️ Configuration
- All config is in `config.py` (API keys, chunk size, paths, etc.).
- Environment variables can be set in a `.env` file (see `main.py` for a sample).
- ChromaDB data is stored in `chroma_db/` (excluded from git).
- PDF and large files are excluded from git via `.gitignore`.

---

## 🖥️ CLI Usage
- The app runs in interactive CLI mode by default.
- On first run, you will be prompted for your name, date/time/place of birth.
- Ask any Vedic astrology question; the agent will retrieve context and respond.
- All your questions and answers are stored as linked notes for future reference.

---

## 📝 Project Structure

```
├── agent/                # Agent logic and prompts
├── knowledge/            # Textbook ingestion and retrieval
├── memory/               # Zettelkasten memory system
├── schemas/              # Data models for notes and user input
├── hybrid/               # Dual retrieval and hybrid manager
├── zettelkasten/         # Note creation, linking, and retrieval
├── chroma_db/            # Persistent vector database (ignored by git)
├── run_app.py            # Main entry point for CLI
├── start_app.bat         # Windows batch launcher
├── config.py             # Configuration
├── requirements.txt      # Pinned dependencies
├── requirements_simple.txt # Minimal requirements
├── vedic_astro_textbook.pdf # Indian astrology textbook (ignored by git)
```

---

## 🛠️ Dependencies
- Python 3.9+
- [LangChain](https://github.com/langchain-ai/langchain)
- [ChromaDB](https://www.trychroma.com/)
- [Google Generative AI](https://ai.google.dev/)
- [PyPDF2](https://pypi.org/project/PyPDF2/)
- [pydantic](https://pydantic-docs.helpmanual.io/)
- [numpy](https://numpy.org/)
- [pandas](https://pandas.pydata.org/)

Install all dependencies:
```sh
pip install -r requirements_simple.txt
```

---

## 🔒 Security & Privacy
- User data and notes are stored locally in ChromaDB and are not sent to any server (except for LLM API calls).
- API keys should be kept private and not committed to git.

---

## 📣 Contributing
Pull requests and issues are welcome! Please open an issue for bugs, feature requests, or questions.

---

## 📄 License
MIT License. See [LICENSE](LICENSE) for details. 