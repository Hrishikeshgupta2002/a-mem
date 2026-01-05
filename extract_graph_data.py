"""
Extract graph data (Nodes + Edges) from previous run.

This script reads:
1. UserState files from user_states/
2. A-MEM notes from ChromaDB

And outputs the data in the UI-facing Node/Edge format.
"""

import json
import os
from datetime import datetime
from typing import List, Dict, Any

# Add project root to path
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory.store import ChromaVectorStore
from memory.config import CONFIG


def generate_node_id(prefix: str, value: str) -> str:
    """Generate a short node ID."""
    import hashlib
    hash_val = hashlib.md5(f"{prefix}:{value}".encode()).hexdigest()[:4]
    return f"node_{hash_val}"


def generate_edge_id() -> str:
    """Generate a short edge ID."""
    import uuid
    return f"edge_{uuid.uuid4().hex[:4]}"


def extract_user_state_nodes(user_states_dir: str = "user_states") -> List[Dict[str, Any]]:
    """
    Extract nodes from UserState JSON files.
    
    Each key-value pair becomes one node:
    - constraints → user_state nodes
    - preferences → user_state nodes  
    - identifiers → user_state nodes
    - profile_facts → user_state nodes
    """
    nodes = []
    
    if not os.path.exists(user_states_dir):
        print(f"⚠️  No user_states directory found")
        return nodes
    
    for filename in os.listdir(user_states_dir):
        if not filename.endswith('.json'):
            continue
            
        filepath = os.path.join(user_states_dir, filename)
        with open(filepath, 'r') as f:
            state = json.load(f)
        
        user_id = state.get("user_id", filename.replace(".json", ""))
        
        # Extract constraints
        for constraint in state.get("constraints", []):
            nodes.append({
                "id": generate_node_id("constraint", f"{user_id}:{constraint}"),
                "type": "user_state",
                "label": constraint,
                "summary": f"Constraint: {constraint}",
                "created_at": datetime.utcnow().isoformat() + "Z",
                "confidence": 1.0,
                "importance": 0.9,
                "active": True,
                "metadata": {
                    "category": "constraint",
                    "source": "explicit_user_statement",
                    "user_id": user_id
                }
            })
        
        # Extract preferences
        for preference in state.get("preferences", []):
            nodes.append({
                "id": generate_node_id("preference", f"{user_id}:{preference}"),
                "type": "user_state",
                "label": preference,
                "summary": f"Preference: {preference}",
                "created_at": datetime.utcnow().isoformat() + "Z",
                "confidence": 1.0,
                "importance": 0.6,
                "active": True,
                "metadata": {
                    "category": "preference",
                    "source": "explicit_user_statement",
                    "user_id": user_id
                }
            })
        
        # Extract identifiers
        for key, value in state.get("identifiers", {}).items():
            nodes.append({
                "id": generate_node_id("identifier", f"{user_id}:{key}:{value}"),
                "type": "user_state",
                "label": value,
                "summary": f"{key}: {value}",
                "created_at": datetime.utcnow().isoformat() + "Z",
                "confidence": 1.0,
                "importance": 0.8,
                "active": True,
                "metadata": {
                    "category": "identifier",
                    "key": key,
                    "source": "explicit_user_statement",
                    "user_id": user_id
                }
            })
        
        # Extract profile facts
        for key, value in state.get("profile_facts", {}).items():
            nodes.append({
                "id": generate_node_id("profile", f"{user_id}:{key}:{value}"),
                "type": "user_state",
                "label": value,
                "summary": f"{key}: {value}",
                "created_at": datetime.utcnow().isoformat() + "Z",
                "confidence": 1.0,
                "importance": 0.7,
                "active": True,
                "metadata": {
                    "category": "profile_fact",
                    "key": key,
                    "source": "explicit_user_statement",
                    "user_id": user_id
                }
            })
    
    return nodes


def extract_amem_nodes_and_edges(chroma_dir: str = ".chroma") -> tuple[List[Dict], List[Dict]]:
    """
    Extract nodes and edges from A-MEM (ChromaDB).
    
    Each MemoryNote becomes a node.
    Each link becomes an edge.
    """
    nodes = []
    edges = []
    
    if not os.path.exists(chroma_dir):
        print(f"⚠️  No .chroma directory found")
        return nodes, edges
    
    try:
        store = ChromaVectorStore(persist_directory=chroma_dir)
        
        # Get all memories from the collection
        results = store.collection.get(
            include=["documents", "metadatas"]
        )
        
        if not results.get("ids"):
            print("⚠️  No A-MEM notes found in ChromaDB")
            return nodes, edges
        
        ids = results["ids"]
        docs = results["documents"]
        metas = results["metadatas"]
        
        for note_id, content, metadata in zip(ids, docs, metas):
            # Determine if this is a Zettelkasten-sourced note or pure A-MEM
            source = metadata.get("source", "")
            node_type = "zettel" if source == "zettelkasten" else "amem"
            
            # Create node
            importance = float(metadata.get("importance_score", 1.0))
            # Normalize importance to 0-1 range (original is 0-5)
            normalized_importance = min(importance / 5.0, 1.0)
            
            nodes.append({
                "id": f"node_{note_id[:8]}",
                "type": node_type,
                "label": content[:50] + "..." if len(content) > 50 else content,
                "summary": content,
                "created_at": metadata.get("timestamp", datetime.utcnow().isoformat() + "Z"),
                "confidence": 1.0,
                "importance": normalized_importance,
                "active": True,
                "metadata": {
                    "category": metadata.get("note_type", "conversation"),
                    "source": source or "amem_synthesis",
                    "user_id": metadata.get("user_id", "unknown"),
                    "tags": json.loads(metadata.get("tags", "[]")),
                    "keywords": json.loads(metadata.get("keywords", "[]")),
                    "context": metadata.get("context", ""),
                    "domain": metadata.get("domain", "generic"),
                    "access_count": metadata.get("access_count", 0),
                    "version": metadata.get("version", 1)
                }
            })
            
            # Extract edges from links
            linked_ids = json.loads(metadata.get("linked_note_ids", "[]"))
            similarity_scores = json.loads(metadata.get("similarity_scores", "{}"))
            link_reasons = json.loads(metadata.get("link_reasons", "{}"))
            
            for linked_id in linked_ids:
                # Determine edge type based on link reason
                reason = link_reasons.get(linked_id, "semantic")
                if "conflict" in reason.lower():
                    edge_type = "conflicts"
                elif "derive" in reason.lower() or "evolution" in reason.lower():
                    edge_type = "derives"
                elif "support" in reason.lower():
                    edge_type = "supports"
                elif "override" in reason.lower():
                    edge_type = "overrides"
                else:
                    edge_type = "references"
                
                edges.append({
                    "id": generate_edge_id(),
                    "from": f"node_{note_id[:8]}",
                    "to": f"node_{linked_id[:8]}",
                    "type": edge_type,
                    "strength": similarity_scores.get(linked_id, 0.5),
                    "created_at": metadata.get("timestamp", datetime.utcnow().isoformat() + "Z"),
                    "explanation": reason
                })
        
        return nodes, edges
        
    except Exception as e:
        print(f"❌ Error reading ChromaDB: {e}")
        import traceback
        traceback.print_exc()
        return nodes, edges


def create_conflict_edges(user_state_nodes: List[Dict], amem_nodes: List[Dict]) -> List[Dict]:
    """
    Create conflict edges between user_state constraints and A-MEM notes.
    
    This detects implicit conflicts that the system would flag.
    """
    edges = []
    
    # Get constraint nodes
    constraint_nodes = [n for n in user_state_nodes if n["metadata"].get("category") == "constraint"]
    
    # Define conflict keywords (same as detect_conflicts in user_state.py)
    CONFLICT_TRIGGERS = {
        "no cloud": ["cloud", "aws", "azure", "gcp", "saas"],
        "on-premise only": ["cloud", "hosted", "saas"],
        "no external funding": ["vc", "venture", "investor", "funding", "series"],
        "enterprise customers only": ["consumer", "b2c", "retail"],
        "vegan": ["steak", "beef", "pork", "meat"],
    }
    
    for constraint_node in constraint_nodes:
        constraint_label = constraint_node["label"].lower()
        triggers = CONFLICT_TRIGGERS.get(constraint_label, [])
        
        for amem_node in amem_nodes:
            content = amem_node["summary"].lower()
            for trigger in triggers:
                if trigger in content:
                    edges.append({
                        "id": generate_edge_id(),
                        "from": amem_node["id"],
                        "to": constraint_node["id"],
                        "type": "conflicts",
                        "strength": 0.9,
                        "created_at": datetime.utcnow().isoformat() + "Z",
                        "explanation": f"'{trigger}' violates constraint '{constraint_node['label']}'"
                    })
                    break  # One conflict per pair is enough
    
    return edges


def main():
    """Extract and print all graph data from previous run."""
    
    print("=" * 60)
    print("📊 EXTRACTING GRAPH DATA FROM PREVIOUS RUN")
    print("=" * 60)
    
    # 1. Extract UserState nodes
    print("\n🟦 USER STATE NODES")
    print("-" * 40)
    user_state_nodes = extract_user_state_nodes()
    print(f"Found {len(user_state_nodes)} user_state nodes")
    
    # 2. Extract A-MEM nodes and edges
    print("\n🟨 A-MEM / ZETTEL NODES")
    print("-" * 40)
    amem_nodes, amem_edges = extract_amem_nodes_and_edges()
    print(f"Found {len(amem_nodes)} amem/zettel nodes")
    print(f"Found {len(amem_edges)} edges from links")
    
    # 3. Create conflict edges
    print("\n🔴 CONFLICT EDGES")
    print("-" * 40)
    conflict_edges = create_conflict_edges(user_state_nodes, amem_nodes)
    print(f"Detected {len(conflict_edges)} potential conflicts")
    
    # Combine all data
    all_nodes = user_state_nodes + amem_nodes
    all_edges = amem_edges + conflict_edges
    
    # Create view metadata
    view_metadata = {
        "total_nodes": len(all_nodes),
        "total_edges": len(all_edges),
        "node_type_counts": {
            "user_state": len(user_state_nodes),
            "amem": len([n for n in amem_nodes if n["type"] == "amem"]),
            "zettel": len([n for n in amem_nodes if n["type"] == "zettel"])
        },
        "edge_type_counts": {
            "references": len([e for e in all_edges if e["type"] == "references"]),
            "conflicts": len([e for e in all_edges if e["type"] == "conflicts"]),
            "derives": len([e for e in all_edges if e["type"] == "derives"]),
            "supports": len([e for e in all_edges if e["type"] == "supports"]),
            "overrides": len([e for e in all_edges if e["type"] == "overrides"])
        },
        "last_updated": datetime.utcnow().isoformat() + "Z",
        "active_conflicts": len(conflict_edges)
    }
    
    # Final output
    graph_data = {
        "nodes": all_nodes,
        "edges": all_edges,
        "metadata": view_metadata
    }
    
    print("\n" + "=" * 60)
    print("📦 COMPLETE GRAPH DATA (JSON)")
    print("=" * 60)
    print(json.dumps(graph_data, indent=2))
    
    # Also save to file
    output_path = "graph_data_export.json"
    with open(output_path, "w") as f:
        json.dump(graph_data, f, indent=2)
    print(f"\n✅ Saved to {output_path}")
    
    return graph_data


if __name__ == "__main__":
    main()
