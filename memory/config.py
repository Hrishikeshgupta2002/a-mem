"""Configuration for the A-MEM memory stack.

Uses environment variables with the ``A_MEM_`` prefix to override defaults.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Application configuration with reasonable defaults for research use."""

    model_config = SettingsConfigDict(env_prefix="A_MEM_", env_file=None, extra="ignore")

    domain: str = Field(default="generic", description="Domain descriptor for prompts")
    chroma_persist_directory: Path = Field(default=Path(".chroma"))
    chroma_collection: str = Field(default="a_mem_notes")
    gemini_model: str = Field(default="gpt-oss:20b-cloud")
    embedding_model: str = Field(default="embeddinggemma:latest")
    embedding_dimension: int = Field(default=768)
    max_memory_retrieval: int = Field(default=8)
    similarity_threshold: float = Field(default=0.35)
    default_importance: float = Field(default=1.0)
    max_links: int = Field(default=12)
    embedding_backend_priority: List[str] = Field(
        default_factory=lambda: ["ollama", "local"]
    )
    ollama_model: str = Field(default="gpt-oss:20b-cloud")
    response_temperature: float = Field(default=0.3)
    sliding_window: int = Field(default=12)


CONFIG = AppConfig()
