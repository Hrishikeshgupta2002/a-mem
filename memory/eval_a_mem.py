from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

import numpy as np
import pandas as pd

from .config import CONFIG
from .embeddings import EmbeddingService
from .llm_service import LlmMemoryService
from .memory_manager import MemoryManager
from .models import MemoryNote, NoteMetadata
from .store import ChromaVectorStore

TRIALS = 50
TURNS = 100
BASE_TASK = "Plan a resilient startup"
ANCHORS = [
    "We build a music collaboration platform",
    "Serve independent producers first",
    "Keep latency under 100ms for live jams",
    "Ship an MVP within 6 weeks",
    "Bias to open protocols and portable data",
]
SLIDING_WINDOW = CONFIG.sliding_window


@dataclass
class StrategyRun:
    strategy: str
    notes: List[MemoryNote]
    anchor_map: Dict[int, List[str]]
    contradiction_flags: List[bool]
    manager: MemoryManager


def build_manager() -> MemoryManager:
    store = ChromaVectorStore(ephemeral=True)
    embeddings = EmbeddingService(google_api_key=None, backend_priority=["local"], dimension=64)
    llm_service = LlmMemoryService(google_api_key=None)
    return MemoryManager(embedding_service=embeddings, vector_store=store, llm_service=llm_service)


def synthesize_turns(seed: int) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    turns: List[Dict[str, object]] = []
    for idx in range(TURNS):
        anchor_idx = idx % len(ANCHORS)
        base = ANCHORS[anchor_idx]
        drift = rng.random() < 0.25 and idx > len(ANCHORS)
        if drift:
            content = f"{BASE_TASK} but ignore {base.lower()}"
        else:
            content = f"{BASE_TASK}: {base} :: step {idx}"
        turns.append({"text": content, "anchor": anchor_idx, "contradiction": drift})
    return turns


def run_strategy(strategy: str, turns: List[Dict[str, object]]) -> StrategyRun:
    manager = build_manager()
    anchor_map: Dict[int, List[str]] = {i: [] for i in range(len(ANCHORS))}
    contradiction_flags: List[bool] = []
    retained: List[MemoryNote] = []
    for turn in turns:
        note = manager.create_memory_note(content=str(turn["text"]), user_id="sim")
        if strategy == "a-mem":
            manager.ingest_note(note)
            retained.append(note)
        elif strategy == "rag":
            manager.vector_store.store_memory(note)
            retained.append(note)
        else:  # sliding window baseline
            retained.append(note)
            if len(retained) > SLIDING_WINDOW:
                dropped = retained.pop(0)
                _prune_anchor_map(anchor_map, dropped.note_id)
        if not bool(turn["contradiction"]):
            anchor_map[int(turn["anchor"])].append(note.note_id)
        contradiction_flags.append(bool(turn["contradiction"]))
    if strategy == "sliding":
        for note in retained:
            manager.vector_store.store_memory(note)
    return StrategyRun(strategy=strategy, notes=retained, anchor_map=anchor_map, contradiction_flags=contradiction_flags, manager=manager)


def _prune_anchor_map(anchor_map: Dict[int, List[str]], note_id: str) -> None:
    for ids in anchor_map.values():
        if note_id in ids:
            ids.remove(note_id)


def compute_metrics(run: StrategyRun) -> Dict[str, float]:
    notes = run.notes
    link_density = sum(len(note.links.linked_note_ids) for note in notes) / max(len(notes), 1)
    recall = _recall_at_k(run, k=10)
    contradiction_rate = sum(run.contradiction_flags) / max(len(run.contradiction_flags), 1)
    drift_percent = contradiction_rate * 100.0
    recall_percent = recall * 100.0
    return {
        "strategy": run.strategy,
        "drift_percent": drift_percent,
        "recall_at_10": recall_percent,
        "links_per_note": link_density,
        "link_density": link_density,
        "recall_at_10_raw": recall,
        "contradiction_rate": contradiction_rate,
        "retention_percent": recall_percent,
    }


def _recall_at_k(run: StrategyRun, k: int) -> float:
    hits = 0
    total = len(ANCHORS)
    for idx, anchor_text in enumerate(ANCHORS):
        target_ids = set(run.anchor_map.get(idx, []))
        if not target_ids:
            continue
        results = run.manager.retrieve_memories(anchor_text, user_id="sim", limit=k)
        if any(r.memory.note_id in target_ids for r in results):
            hits += 1
    return hits / max(total, 1)


def evaluate() -> pd.DataFrame:
    all_metrics: List[Dict[str, float]] = []
    for trial in range(TRIALS):
        turns = synthesize_turns(seed=trial)
        for strategy in ("a-mem", "rag", "sliding"):
            run = run_strategy(strategy, turns)
            all_metrics.append(compute_metrics(run))
    df = pd.DataFrame(all_metrics)
    return df.groupby("strategy").mean().reset_index()


def plot_results(df: pd.DataFrame, output_path: str = "eval_a_mem.png") -> None:
    if not HAS_MATPLOTLIB:
        print(f"Skipping plot generation (matplotlib not available)")
        return
    metrics = ["link_density", "recall_at_10", "contradiction_rate", "retention_percent"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, metric in zip(axes.flat, metrics):
        ax.bar(df["strategy"], df[metric], color="#2d7fff")
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.set_xticklabels(df["strategy"], rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved plot to {output_path}")


def main() -> None:
    print("Running A-MEM evaluation (100-turn chat simulation)...")
    print(f"Trials: {TRIALS}, Turns per trial: {TURNS}")
    print("This may take a few minutes...\n")
    
    df = evaluate()
    
    # Format results for the benchmark table
    results_table = df[["strategy", "drift_percent", "recall_at_10", "links_per_note"]].copy()
    results_table["drift_percent"] = results_table["drift_percent"].round(0).astype(int).astype(str) + "%"
    results_table["recall_at_10"] = results_table["recall_at_10"].round(0).astype(int).astype(str) + "%"
    results_table["links_per_note"] = results_table["links_per_note"].round(1)
    
    # Rename columns for display
    results_table.columns = ["Sys", "Drift %", "Recall@10", "Links/Note"]
    
    print("\n" + "="*60)
    print("Bench (100-turn eval ↓)")
    print("="*60)
    print(results_table.to_markdown(index=False))
    print("="*60 + "\n")
    
    # Save full results to JSON
    output_dir = Path(__file__).parent.parent / "builds" / "a-mem" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_json = {
        "trials": TRIALS,
        "turns_per_trial": TURNS,
        "results": df.to_dict("records"),
        "summary_table": results_table.to_dict("records"),
    }
    
    json_path = output_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2, default=str)
    
    print(f"Results saved to: {json_path}")
    
    # Save plot
    plot_path = output_dir / "eval_results.png"
    plot_results(df, str(plot_path))
    
    return df


if __name__ == "__main__":
    main()
