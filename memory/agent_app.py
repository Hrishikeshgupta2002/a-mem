from __future__ import annotations

from typing import Iterable, List, Tuple

from .memory_manager import MemoryManager
from .models import MemorySearchResult


class AgentApp:
    """Thin wrapper showing how to wire A-MEM into an agent loop."""

    def __init__(self, manager: MemoryManager | None = None):
        self.manager = manager or MemoryManager()

    def run_chat(self, user_id: str, inputs: Iterable[str]) -> List[Tuple[str, List[MemorySearchResult]]]:
        history: List[Tuple[str, List[MemorySearchResult]]] = []
        for text in inputs:
            response, retrieved = self.manager.process_user_input(text, user_id)
            history.append((response, retrieved))
        return history


def demo() -> None:
    app = AgentApp()
    messages = [
        "We need to design an MVP for a music-tech startup",
        "Remember that we value fast iteration and feedback loops",
        "Draft next steps to test with 5 pilot users",
    ]
    results = app.run_chat(user_id="demo", inputs=messages)
    for i, (response, retrieved) in enumerate(results, start=1):
        print(f"Turn {i}: {response}")
        print(f"  Retrieved: {[r.memory.metadata.context for r in retrieved]}")


if __name__ == "__main__":
    demo()
