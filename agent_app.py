#!/usr/bin/env python3
"""
Agentic Astrology App with Zettelkasten Memory System

This is the main application that implements the complete workflow:
1. Collects user birth details and stores as first memory note
2. Ingests Indian astrology textbook into ChromaDB
3. Handles user questions with dual retrieval (notes + textbook)
4. Creates linked notes using cosine similarity
5. Evolves notes when new insights overlap existing ones
"""

import logging
import os
from datetime import datetime
from typing import Optional, Dict, Any, List
from schemas.user_input import UserProfile, UserQuestion, AgentState
from schemas.memory_note import MemoryNote
from zettelkasten import MemoryCreator, NoteLinker, NoteRetriever
from memory.memory_manager import MemoryManager
from memory.user_state import UserStateManager, UserStateExtractor, detect_conflicts
from config import Config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# LangChain imports - simplified
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage

# ...

class AmemAgent:
    """
    AMEM Agent application implementing the complete Zettelkasten + A-MEM workflow.
    """
    
    def __init__(self):
        # Initialize core components
        self.memory_creator = MemoryCreator()
        self.note_linker = NoteLinker()
        self.note_retriever = NoteRetriever()
        # knowledge_base removed as it was domain specific
        self.amem_manager = MemoryManager()
        
        # Initialize User State components (FIX for hybrid memory)
        self.user_state_manager = UserStateManager()
        self.user_state_extractor = UserStateExtractor()
        
        # Initialize LLM
        self.llm = ChatOllama(
            model=Config.GEMINI_MODEL, # This maps to ollama_model via Config update
            temperature=0.7
        )
        
        # User states
        self.user_states: Dict[str, AgentState] = {}
        
        logger.info(f"AmemAgent initialized successfully")
    
    def chat(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """
        Main chat interface that handles the complete workflow.
        
        Returns:
            Dict with response, notes_created, links_formed, and metadata
        """
        try:
            # Get or create user state
            user_state = self._get_user_state(user_id)
            
            # Process input
            return self.process_user_input(user_input, user_id)
            
        except Exception as e:
            logger.error(f"Error in chat processing: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "success": False,
                "error": str(e)
            }
    
    def process_user_input(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """Process user input: creates profile or handles questions"""
        user_state = self._get_user_state(user_id)
        
        # 1. Profile Creation (Generic - just name for now)
        if not user_state.has_user_profile:
            # Simple interaction to get name
            # Assuming first input is name for simplicity in this refactor
            try:
                # === EXTRACT USER STATE FROM PROFILE MESSAGE ===
                state_updates = self.user_state_extractor.extract_updates(user_input)
                self.user_state_extractor.apply_updates(
                    self.user_state_manager, user_id, state_updates
                )
                
                profile = UserProfile(
                    user_id=user_id,
                    name=user_input
                )
                profile_note = self.memory_creator.create_profile_note(profile)
                self.note_retriever.store_note(profile_note)
                
                user_state.has_user_profile = True
                user_state.total_notes = 1
                user_state.last_note_id = profile_note.note_id
                
                return {
                    "response": f"Hello {profile.name}! I've created your profile. How can I help you today?",
                    "success": True,
                    "profile_created": True
                }
            except Exception as e:
                return {"response": f"Error creating profile: {e}", "success": False}

        # 2. Handle Question
        return self._handle_user_question(user_input, user_id, user_state)
    
    def _handle_user_question(
        self, 
        user_input: str, 
        user_id: str, 
        user_state: AgentState
    ) -> Dict[str, Any]:
        """Handle generic user questions with dual retrieval and note creation"""
        try:
            # === USER STATE REGISTER (FIX) ===
            # 1. Extract explicit state updates from user input
            state_updates = self.user_state_extractor.extract_updates(user_input)
            new_state_updates = [str(u) for u in state_updates]
            
            # 2. Apply updates to UserState
            persistent_state = self.user_state_extractor.apply_updates(
                self.user_state_manager, user_id, state_updates
            )
            
            # 3. Detect conflicts BEFORE generating response
            conflicts = detect_conflicts(user_input, persistent_state)
            
            # Create question note
            user_question = UserQuestion(user_id=user_id, content=user_input)
            question_note = self.memory_creator.create_question_note(user_question)
            
            # Retrieve relevant context
            # 1. Retrieve relevant notes from user's memory (Zettelkasten)
            relevant_notes = self.note_retriever.retrieve_notes_by_similarity(
                query=user_input,
                user_id=user_id,
                limit=5,
                similarity_threshold=0.6
            )
            
            # 2. Retrieve relevant A-MEM notes (Interpretation)
            amem_results = self.amem_manager.retrieve_memories(
                query=user_input,
                user_id=user_id,
                limit=5
            )
            amem_notes = [r.memory for r in amem_results]
            
            # Create combined context WITH USER STATE (ALWAYS INJECTED)
            combined_context = self._create_combined_context(
                user_input, relevant_notes, amem_notes, persistent_state, conflicts
            )
            
            # Generate response
            response = self._generate_response(
                user_input, combined_context, user_id
            )
            
            # Create response note
            response_note = self.memory_creator.create_response_note(
                user_id=user_id,
                response_content=response,
                original_question=user_input,
                context_used=combined_context[:200] + "..."
            )
            
            # Store both notes
            all_user_notes = self.note_retriever.retrieve_user_notes(user_id)
            
            # Link question note
            question_note_links = self.note_linker.update_note_connections(
                question_note, all_user_notes
            )
            
            self.note_retriever.store_note(question_note)
            try:
                self.amem_manager.ingest_zettel_note(question_note)
            except Exception as e:
                logger.warning(f"Failed to ingest question note: {e}")
            
            # Link response note  
            response_note_links = self.note_linker.update_note_connections(
                response_note, all_user_notes + [question_note]
            )
            
            self.note_retriever.store_note(response_note)
            try:
                self.amem_manager.ingest_zettel_note(response_note)
            except Exception as e:
                logger.warning(f"Failed to ingest response note: {e}")
            
            # Update links
            for modified_note in question_note_links + response_note_links:
                self.note_retriever.update_note(modified_note)
            
            # Check for note evolution
            evolved_note = self.note_linker.evolve_note_if_needed(
                response_note, 
                [(note, 0.9, "high_similarity") for note in relevant_notes]
            )
            
            if evolved_note:
                self.note_retriever.store_note(evolved_note)
            
            # Update user state
            user_state.questions_asked += 1
            user_state.total_notes += 2 
            user_state.last_note_id = response_note.note_id
            user_state.last_interaction = datetime.utcnow()
            
            return {
                "response": response,
                "success": True,
                "metrics": {
                    "user_state_used": persistent_state.to_dict(),
                    "zettelkasten_notes_used": [n.note_id for n in relevant_notes],
                    "a_mem_notes_used": [n.note_id for n in amem_notes],
                    "new_notes_created": 2, # Question + Response
                    "reused_notes": len(relevant_notes) + len(amem_notes),
                    "context_length": len(combined_context),
                    "conflicts_detected": conflicts,
                    "new_state_updates": new_state_updates,
                }
            }
            
        except Exception as e:
            logger.error(f"Error handling question: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "success": False,
                "error": str(e)
            }
    
    def get_user_journey(self, user_id: str) -> Dict[str, Any]:
        """Get the user's complete memory journey"""
        try:
            user_state = self._get_user_state(user_id)
            
            # Get all user notes
            all_notes = self.note_retriever.retrieve_user_notes(
                user_id=user_id,
                order_by="timestamp"
            )
            
            # Get statistics
            stats = self.note_retriever.get_user_note_statistics(user_id)
            
            # Analyze journey progression
            journey = {
                "user_state": {
                    "has_profile": user_state.has_user_profile,
                    "total_questions": user_state.questions_asked,
                    "total_notes": user_state.total_notes,
                    "last_interaction": user_state.last_interaction.isoformat() if user_state.last_interaction else None
                },
                "note_statistics": stats,
                "journey_timeline": [
                    {
                        "date": note.timestamp.strftime("%Y-%m-%d %H:%M"),
                        "type": note.note_type,
                        "content_preview": note.content[:100] + "...",
                        "links": len(note.links.linked_note_ids)
                    }
                    for note in all_notes[:10]  # Last 10 interactions
                ]
            }
            
            return journey
            
        except Exception as e:
            logger.error(f"Error getting user journey: {e}")
            return {"error": str(e)}
    
    def _get_user_state(self, user_id: str) -> AgentState:
        """Get or create user state"""
        if user_id not in self.user_states:
            # Check if user already has notes (returning user)
            user_notes = self.note_retriever.retrieve_user_notes(user_id, limit=1)
            has_profile = len(user_notes) > 0
            
            self.user_states[user_id] = AgentState(
                user_id=user_id,
                has_user_profile=has_profile
            )
        
        return self.user_states[user_id]
    
    # _parse_birth_details removed

    
    def _create_combined_context(
        self, 
        user_question: str,
        relevant_notes: List[MemoryNote],
        amem_notes: List[MemoryNote],
        user_state_register = None,
        conflicts: List[str] = None
    ) -> str:
        """Create combined context from notes WITH USER STATE ALWAYS INJECTED"""
        context_parts = []
        
        # === USER STATE (ALWAYS FIRST, ALWAYS PRESENT) ===
        if user_state_register:
            context_parts.append(user_state_register.to_context_string())
        
        # === CONFLICTS (IF ANY) ===
        if conflicts:
            context_parts.append("\n⚠️ CONFLICTS DETECTED:")
            for conflict in conflicts:
                context_parts.append(f"  - {conflict}")
            context_parts.append("You MUST address these conflicts in your response.")
        
        # Add user's previous notes (Zettelkasten)
        if relevant_notes:
            context_parts.append("\nFACTS (ZETTELKASTEN - PAST EVENTS):")
            for i, note in enumerate(relevant_notes, 1):
                context_parts.append(f"{i}. {note.content} (Context: {note.metadata.context})")

        # Add A-MEM notes (Interpretation)
        if amem_notes:
            context_parts.append("\nINTERPRETATION (A-MEM - EVOLVING MEMORY):")
            for i, note in enumerate(amem_notes, 1):
                context_parts.append(
                    f"{i}. {note.content[:200]}... "
                    f"(Context: {note.metadata.context})"
                )
        
        return "\n".join(context_parts)
    
    def _generate_response(
        self, 
        user_question: str, 
        context: str, 
        user_id: str
    ) -> str:
        """Generate generic response using LLM"""
        try:
            prompt = f"""
HYBRID MEMORY REPLACEMENT MODE

- Zettelkasten = immutable factual memory
- A-MEM = mutable interpretive memory
- No conversation transcript is used
- All context must come from hybrid retrieval

You are a helpful personal memory agent.

CONTEXT with your previous memories:
{context}

USER QUESTION: "{user_question}"

Instructions:
- Use your memories to answer helpfuly
- Be concise and friendly
"""

            # Check for transcript leakage (defensive)
            if "Conversation History" in context or "Transcript" in context:
                logger.warning("TRANSCRIPT CONTEXT DETECTED! Violates Hybrid Memory Contract.")

            # Use invoke instead of predict (deprecated)
            response = self.llm.invoke(prompt)
            response_text = response.content if hasattr(response, 'content') else str(response)
            return response_text.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I'm having difficulty accessing the ancient texts right now. Please try your question again."
    
    def _initialize_knowledge_base(self):
        """Initialize the Vedic astrology knowledge base from textbook"""
        try:
            if not self.knowledge_base.is_initialized():
                logger.info("Initializing knowledge base from Vedic astrology textbook...")
                
                # Check if textbook exists
                if not os.path.exists(Config.TEXTBOOK_PATH):
                    logger.warning(f"Textbook not found at {Config.TEXTBOOK_PATH}")
                    logger.warning("Knowledge base will not be available")
                    return
                
                stats = self.knowledge_base.initialize_from_pdf(Config.TEXTBOOK_PATH)
                logger.info(f"Knowledge base initialized: {stats.total_chunks} chunks from {stats.total_pages} pages")
            else:
                logger.info("Knowledge base already initialized")
                
        except Exception as e:
            logger.error(f"Failed to initialize knowledge base: {e}")
            logger.warning("Continuing without textbook knowledge - only memory will be available")


# CLI Interface
def run_cli():
    """Run the command-line interface for A-MEM Agent"""
    print("🧠 A-MEM Agent")
    print("=" * 50)
    
    # Check for API key
    # if not os.getenv("GOOGLE_API_KEY"):
    #     print("⚠️  Please set GOOGLE_API_KEY environment variable")
    #     return
    
    try:
        # Initialize the app
        app = AmemAgent()
        
        # Get user ID
        user_id = input("Enter your user ID (or press Enter for 'cli_user'): ").strip() or "cli_user"
        
        print(f"\n🎯 Starting session for user: {user_id}")
        print("Type 'quit' to exit, 'journey' to see your memory stats")
        print("=" * 50)
        
        while True:
            try:
                user_input = input(f"\n[{user_id}] You: ").strip()
                
                if user_input.lower() in ['quit', 'exit']:
                    print("Goodbye! Memories saved.")
                    break
                elif user_input.lower() == 'journey':
                    try:
                        journey = app.get_user_journey(user_id)
                        print(f"\n📊 Your Memory Journey:")
                        print(f"   Profile Created: {journey['user_state']['has_profile']}")
                        print(f"   Questions Asked: {journey['user_state']['total_questions']}")
                        print(f"   Notes Created: {journey['user_state']['total_notes']}")
                    except Exception as e:
                        print(f"Error getting journey: {e}")
                    continue
                elif not user_input:
                    continue
                
                # Process the input
                print("Thinking...", end="\r")
                result = app.process_user_input(user_input, user_id)
                
                print(f"\n🤖 Agent: {result.get('response', 'No response')}")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize app: {e}")


if __name__ == "__main__":
    run_cli() 