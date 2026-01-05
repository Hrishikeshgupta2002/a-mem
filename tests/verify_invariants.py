
import os
import shutil
import logging
import sys
from typing import List, Dict, Any

# Logging setup
# logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TestInvariants")

# Setup environment before imports
os.environ["GOOGLE_API_KEY"] = "fake_key"
os.environ["A_MEM_DOMAIN"] = "test_domain"

from agent_app import AmemAgent
from memory.models import MemoryNote

def run_test():
    print("--- Setup ---")
    if os.path.exists(".chroma"):
        shutil.rmtree(".chroma")
    
    print("--- Initializing Agent ---")
    agent = AmemAgent()
    user_id = "torture_test_linear"
    
    # Pre-flight check
    print("--- Pre-flight Check: Embedding ---")
    emb = agent.note_retriever.embedding_service.generate_embedding("test probe")
    print(f"Embedding length: {len(emb)}")
    if len(emb) == 0:
        print("❌ CRITICAL: Agent embedding service returns empty!")
        sys.exit(1)

    zk_snapshots = {}
    
    def probe_snapshot_zk(note_id):
        note = agent.note_retriever.get_note_by_id(note_id)
        if note:
            zk_snapshots[note_id] = note.model_dump_json()

    def probe_assert_zk_immutable(note_id):
        if note_id not in zk_snapshots:
            return
        current_note = agent.note_retriever.get_note_by_id(note_id)
        current_json = current_note.model_dump_json()
        if zk_snapshots[note_id] != current_json:
            raise AssertionError(f"❌ Invariant A Failed: Zettelkasten note {note_id} mutated!")
        print(f"✅ Invariant A Passed: ZK Note {note_id} is immutable.")

    def probe_validate_references(amem_note):
        if amem_note.metadata.source == "zettelkasten":
            source_id = amem_note.metadata.source_id
            if not source_id: return 
            zk_note = agent.note_retriever.get_note_by_id(source_id)
            if not zk_note:
                raise AssertionError(f"❌ Invariant B Failed: Dangling reference {source_id}")
            print(f"✅ Invariant B Passed: Reference {source_id} exists.")

    print("\n🔥 STARTING TORTURE TEST 🔥")

    # Session 1
    print("\n--- Session 1: Foundation ---")
    response1 = agent.chat("My goal is to build a rocket engine, but I have a budget of $500.", user_id)
    print(f"Agent: {response1['response'][:100]}...")
    
    user_state = agent._get_user_state(user_id)
    zk_note_id_1 = user_state.last_note_id
    if zk_note_id_1:
        probe_snapshot_zk(zk_note_id_1)
        print(f"Snapshot ZK Note: {zk_note_id_1}")

    # Session 2
    print("\n--- Session 2: Evolution ---")
    response2 = agent.chat("I also need it to run on ethanol.", user_id)
    print(f"Agent: {response2['response'][:100]}...")
    
    if zk_note_id_1:
        probe_assert_zk_immutable(zk_note_id_1)

    # Session 3
    print("\n--- Session 3: Recall & Conflict ---")
    response3 = agent.chat("Should I buy a platinum catalyst for the engine?", user_id)
    print(f"Agent: {response3['response']}...")
    
    if "$500" not in response3['response'] and "budget" not in response3['response']:
             print("⚠️  Warning: Budget constraint might not have been recalled explicitly.")
    else:
             print("✅ Invariant C (Qualitative): Budget constraint recalled.")

    amem_results = agent.amem_manager.retrieve_memories("", user_id, limit=10)
    print(f"\nFound {len(amem_results)} A-MEM notes.")
    for res in amem_results:
        probe_validate_references(res.memory)

    if zk_note_id_1:
        probe_assert_zk_immutable(zk_note_id_1)
        
    print("\n🎉 ALL CHECKS PASSED")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
