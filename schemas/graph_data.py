"""
Graph Data Schemas for UI Visualization.

This module provides the three primitives the UI needs:
1. Node - Every memory unit as a node
2. Edge - Relationships between nodes
3. ViewMetadata - Graph-level metadata

All memory systems (UserState, Zettelkasten, A-MEM) are surfaced through these schemas.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
import uuid


# =============================================================================
# Node Types
# =============================================================================

class NodeType(str, Enum):
    """Types of nodes in the memory graph."""
    USER_STATE = "user_state"  # From UserState: constraints, preferences, identifiers, profile_facts
    ZETTEL = "zettel"          # Immutable Zettelkasten notes
    AMEM = "amem"              # A-MEM synthesized insights


class NodeSourceType(str, Enum):
    """Source of the node data."""
    EXPLICIT_USER_STATEMENT = "explicit_user_statement"
    CONVERSATION_EXTRACTION = "conversation_extraction"
    ZETTELKASTEN_NOTE = "zettelkasten_note"
    AMEM_SYNTHESIS = "amem_synthesis"
    CONFLICT_DETECTION = "conflict_detection"
    PATTERN_RECOGNITION = "pattern_recognition"


class Node(BaseModel):
    """
    UI-facing Node schema.
    
    Every memory unit must be representable as a node.
    """
    id: str = Field(description="Graph identity (unique)")
    type: NodeType = Field(description="Node type: user_state | zettel | amem")
    label: str = Field(description="What the user sees on the node")
    summary: str = Field(description="Hover / side panel description")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confidence score")
    importance: float = Field(default=0.5, ge=0.0, le=1.0, description="Node size indicator")
    active: bool = Field(default=True, description="Faded vs visible")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extensibility (UI-safe)")

    class Config:
        use_enum_values = True


# =============================================================================
# Edge Types
# =============================================================================

class EdgeType(str, Enum):
    """Types of edges explaining why nodes are connected."""
    SUPPORTS = "supports"       # Fact supports insight
    CONFLICTS = "conflicts"     # Node violates constraint
    DERIVES = "derives"         # Insight derived from facts
    REFERENCES = "references"   # Memory referenced together
    OVERRIDES = "overrides"     # Newer state overrides older


class Edge(BaseModel):
    """
    UI-facing Edge schema.
    
    Edges explain why nodes are connected.
    Without edges, your graph is decorative.
    With edges, it becomes explanatory.
    """
    id: str = Field(default_factory=lambda: f"edge_{uuid.uuid4().hex[:8]}")
    from_node: str = Field(alias="from", description="Source node ID")
    to_node: str = Field(alias="to", description="Target node ID")
    type: EdgeType = Field(description="Edge type: supports | conflicts | derives | references | overrides")
    strength: float = Field(default=0.5, ge=0.0, le=1.0, description="Edge strength/weight")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    explanation: str = Field(default="", description="Human-readable explanation")

    class Config:
        use_enum_values = True
        populate_by_name = True


# =============================================================================
# View Metadata
# =============================================================================

class ViewMetadata(BaseModel):
    """
    Graph-level metadata for the UI.
    """
    user_id: str
    total_nodes: int = 0
    total_edges: int = 0
    node_type_counts: Dict[str, int] = Field(default_factory=dict)
    edge_type_counts: Dict[str, int] = Field(default_factory=dict)
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    active_conflicts: int = 0


# =============================================================================
# Graph Data Container
# =============================================================================

class GraphData(BaseModel):
    """
    Complete graph data for UI consumption.
    """
    nodes: List[Node] = Field(default_factory=list)
    edges: List[Edge] = Field(default_factory=list)
    metadata: ViewMetadata


# =============================================================================
# Convenience Exports
# =============================================================================

__all__ = [
    "NodeType",
    "NodeSourceType", 
    "Node",
    "EdgeType",
    "Edge",
    "ViewMetadata",
    "GraphData",
]
