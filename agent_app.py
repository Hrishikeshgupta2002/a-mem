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
from typing import Optional, Dict, Any, List
from datetime import datetime, date, time

# LangChain imports
from langchain.agents import AgentExecutor, create_structured_chat_agent
from langchain.tools import Tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, AIMessage

# Local imports
from schemas.user_input import UserProfile, BirthDetails, UserQuestion, AgentState
from schemas.memory_note import MemoryNote
from zettelkasten import MemoryCreator, NoteLinker, NoteRetriever
from knowledge import VedicKnowledgeBase
from config import Config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgenticAstrologyApp:
    """
    Main agentic astrology application implementing the complete Zettelkasten workflow.
    """
    
    def __init__(self, google_api_key: Optional[str] = None):
        self.google_api_key = google_api_key or Config.GOOGLE_API_KEY
        
        # Initialize core components
        self.memory_creator = MemoryCreator(self.google_api_key)
        self.note_linker = NoteLinker()
        self.note_retriever = NoteRetriever()
        self.knowledge_base = VedicKnowledgeBase()
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=Config.GEMINI_MODEL,
            google_api_key=self.google_api_key,
            temperature=0.7
        )
        
        # User states
        self.user_states: Dict[str, AgentState] = {}
        
        # Initialize knowledge base
        self._initialize_knowledge_base()
        
        logger.info("AgenticAstrologyApp initialized successfully")
    
    def chat(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """
        Main chat interface that handles the complete workflow.
        
        Returns:
            Dict with response, notes_created, links_formed, and metadata
        """
        try:
            # Get or create user state
            user_state = self._get_user_state(user_id)
            
            # Handle different states of the conversation
            if user_state.awaiting_birth_details and not user_state.has_user_profile:
                return self._handle_birth_details_collection(user_input, user_id, user_state)
            
            else:
                return self._handle_astrological_question(user_input, user_id, user_state)
            
        except Exception as e:
            logger.error(f"Error in chat processing: {e}")
            return {
                "response": "I apologize, but I encountered an error. Please try again.",
                "success": False,
                "error": str(e)
            }
    
    def _handle_birth_details_collection(
        self, 
        user_input: str, 
        user_id: str, 
        user_state: AgentState
    ) -> Dict[str, Any]:
        """Handle collecting and storing user's birth details as the first memory note"""
        try:
            # Parse birth details from user input
            birth_profile = self._parse_birth_details(user_input, user_id)
            
            if not birth_profile:
                return {
                    "response": "I need your complete birth details to create your astrological profile. Please provide:\n\n1. Your full name\n2. Date of birth (e.g., March 15, 1990)\n3. Time of birth (e.g., 3:30 PM) - if known\n4. Place of birth (city, country)\n\nFor example: 'My name is John Doe, I was born on March 15, 1990 at 3:30 PM in New York, USA'",
                    "success": True,
                    "awaiting_birth_details": True
                }
            
            # Create the profile note (first memory note)
            profile_note = self.memory_creator.create_profile_note(birth_profile)
            
            # Store the profile note
            stored = self.note_retriever.store_note(profile_note)
            
            if not stored:
                return {
                    "response": "I had trouble saving your birth details. Please try again.",
                    "success": False
                }
            
            # Update user state
            user_state.has_user_profile = True
            user_state.awaiting_birth_details = False
            user_state.total_notes = 1
            user_state.last_note_id = profile_note.note_id
            
            # Generate welcome response
            response = f"Namaste {birth_profile.name}! 🙏\n\nI have recorded your birth details: {birth_profile.birth_details.to_readable_string()}\n\nThis information forms the foundation of your astrological profile. I can now help you explore:\n\n• Your Vedic birth chart (Kundali)\n• Planetary periods (Dashas) and their effects\n• Current transits and their impact\n• Relationship compatibility\n• Career and life purpose guidance\n• Remedial measures for planetary imbalances\n\nWhat aspect of your astrological journey would you like to explore first?"
            
            return {
                "response": response,
                "success": True,
                "profile_created": True,
                "notes_created": 1,
                "first_note_id": profile_note.note_id
            }
            
        except Exception as e:
            logger.error(f"Error handling birth details: {e}")
            return {
                "response": "I had trouble processing your birth details. Please provide them in a clear format.",
                "success": False,
                "error": str(e)
            }
    
    def _handle_astrological_question(
        self, 
        user_input: str, 
        user_id: str, 
        user_state: AgentState
    ) -> Dict[str, Any]:
        """Handle astrological questions with dual retrieval and note creation"""
        try:
            # Create question note
            user_question = UserQuestion(user_id=user_id, content=user_input)
            question_note = self.memory_creator.create_question_note(user_question)
            
            # Retrieve relevant context from both sources
            # 1. Retrieve relevant notes from user's memory
            relevant_notes = self.note_retriever.retrieve_notes_by_similarity(
                query=user_input,
                user_id=user_id,
                limit=5,
                similarity_threshold=0.6
            )
            
            # 2. Retrieve relevant textbook knowledge
            textbook_chunks = []
            if self.knowledge_base.is_initialized():
                textbook_results = self.knowledge_base.search_knowledge(
                    query=user_input,
                    limit=3,
                    similarity_threshold=0.6
                )
                textbook_chunks = [result.chunk for result in textbook_results]
            
            # Create combined context
            combined_context = self._create_combined_context(
                user_input, relevant_notes, textbook_chunks
            )
            
            # Generate response using Gemini with structured prompt
            response = self._generate_astrological_response(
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
            
            # Store question note
            self.note_retriever.store_note(question_note)
            
            # Link response note  
            response_note_links = self.note_linker.update_note_connections(
                response_note, all_user_notes + [question_note]
            )
            
            # Store response note
            self.note_retriever.store_note(response_note)
            
            # Update any modified notes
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
            user_state.total_notes += 2  # question + response
            user_state.last_note_id = response_note.note_id
            user_state.last_interaction = datetime.utcnow()
            
            # Prepare metadata
            metadata = {
                "notes_retrieved": len(relevant_notes),
                "textbook_chunks": len(textbook_chunks),
                "new_notes_created": 2,
                "links_formed": len(question_note_links) + len(response_note_links),
                "note_evolved": evolved_note is not None,
                "question_note_id": question_note.note_id,
                "response_note_id": response_note.note_id
            }
            
            return {
                "response": response,
                "success": True,
                "metadata": metadata,
                "relevant_context": {
                    "past_notes": len(relevant_notes),
                    "textbook_references": len(textbook_chunks)
                }
            }
            
        except Exception as e:
            logger.error(f"Error handling astrological question: {e}")
            return {
                "response": "I apologize, but I encountered an error while consulting the ancient texts and your previous notes. Please try again.",
                "success": False,
                "error": str(e)
            }
    
    def get_user_journey(self, user_id: str) -> Dict[str, Any]:
        """Get the user's complete astrological journey"""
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
                        "topics": note.metadata.astrological_topics,
                        "links": len(note.links.linked_note_ids)
                    }
                    for note in all_notes[:10]  # Last 10 interactions
                ],
                "knowledge_areas_explored": list(set([
                    topic for note in all_notes 
                    for topic in note.metadata.astrological_topics
                ])),
                "sanskrit_terms_learned": list(set([
                    term for note in all_notes
                    for term in note.metadata.sanskrit_terms
                ]))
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
                has_user_profile=has_profile,
                awaiting_birth_details=not has_profile
            )
        
        return self.user_states[user_id]
    
    def _parse_birth_details(self, user_input: str, user_id: str) -> Optional[UserProfile]:
        """Parse birth details from user input using Gemini"""
        try:
            prompt = f"""
Extract birth details from the following text and return as JSON:

User Input: "{user_input}"

Extract:
- name (full name)
- date_of_birth (YYYY-MM-DD format)
- time_of_birth (HH:MM format, null if not provided)
- place_of_birth (city, country)

Return JSON in this exact format:
{{
    "name": "extracted name",
    "date_of_birth": "YYYY-MM-DD",
    "time_of_birth": "HH:MM or null",
    "place_of_birth": "city, country"
}}

If any required information is missing, return null.
"""
            
            response = self.llm.predict(prompt)
            
            import json
            data = json.loads(response.strip())
            
            if not all([data.get("name"), data.get("date_of_birth"), data.get("place_of_birth")]):
                return None
            
            # Parse the data
            birth_date = datetime.strptime(data["date_of_birth"], "%Y-%m-%d").date()
            birth_time = None
            if data.get("time_of_birth") and data["time_of_birth"] != "null":
                birth_time = datetime.strptime(data["time_of_birth"], "%H:%M").time()
            
            birth_details = BirthDetails(
                date_of_birth=birth_date,
                time_of_birth=birth_time,
                place_of_birth=data["place_of_birth"]
            )
            
            return UserProfile(
                user_id=user_id,
                name=data["name"],
                birth_details=birth_details
            )
            
        except Exception as e:
            logger.error(f"Error parsing birth details: {e}")
            return None
    
    def _create_combined_context(
        self, 
        user_question: str,
        relevant_notes: List[MemoryNote],
        textbook_chunks: List[Any]
    ) -> str:
        """Create combined context from notes and textbook"""
        context_parts = []
        
        # Add textbook knowledge
        if textbook_chunks:
            context_parts.append("VEDIC ASTROLOGY KNOWLEDGE:")
            for i, chunk in enumerate(textbook_chunks, 1):
                context_parts.append(f"{i}. {chunk.content[:300]}...")
        
        # Add user's previous notes
        if relevant_notes:
            context_parts.append("\nUSER'S PREVIOUS CONSULTATIONS:")
            for i, note in enumerate(relevant_notes, 1):
                context_parts.append(
                    f"{i}. {note.content[:200]}... "
                    f"(Context: {note.metadata.context})"
                )
        
        return "\n".join(context_parts)
    
    def _generate_astrological_response(
        self, 
        user_question: str, 
        context: str, 
        user_id: str
    ) -> str:
        """Generate astrological response using Gemini with structured prompt"""
        try:
            prompt = f"""
You are a learned Vedic astrology advisor (Jyotishi) providing personalized guidance.

CONTEXT:
{context}

USER QUESTION: "{user_question}"

Instructions:
- Provide authentic Vedic astrological guidance
- Reference the textbook knowledge when explaining concepts
- Acknowledge previous consultations naturally if relevant
- Use Sanskrit terms with explanations when appropriate
- Offer practical remedies if beneficial
- Keep response focused and insightful (2-3 paragraphs)
- Maintain the respectful tone of a traditional Jyotishi

Generate your response:
"""
            
            response = self.llm.predict(prompt)
            return response.strip()
            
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
    """Run the command-line interface"""
    print("🌟 Agentic Astrology App with Zettelkasten Memory")
    print("=" * 50)
    
    # Check for API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  Please set GOOGLE_API_KEY environment variable")
        return
    
    try:
        # Initialize the app
        app = AgenticAstrologyApp()
        
        # Get user ID
        user_id = input("Enter your user ID (or press Enter for 'user123'): ").strip() or "user123"
        
        print(f"\n🎯 Starting session for user: {user_id}")
        print("Type 'quit' to exit, 'journey' to see your astrological journey")
        print("=" * 50)
        
        while True:
            try:
                user_input = input(f"\n[{user_id}] You: ").strip()
                
                if user_input.lower() == 'quit':
                    print("🙏 Namaste! Your astrological journey has been preserved.")
                    break
                elif user_input.lower() == 'journey':
                    journey = app.get_user_journey(user_id)
                    print(f"\n📊 Your Astrological Journey:")
                    print(f"   Profile Created: {journey['user_state']['has_profile']}")
                    print(f"   Questions Asked: {journey['user_state']['total_questions']}")
                    print(f"   Notes Created: {journey['user_state']['total_notes']}")
                    print(f"   Knowledge Areas: {len(journey['knowledge_areas_explored'])}")
                    print(f"   Sanskrit Terms: {len(journey['sanskrit_terms_learned'])}")
                    continue
                elif not user_input:
                    continue
                
                # Process the input
                result = app.chat(user_input, user_id)
                
                print(f"\n🌟 Jyotishi: {result['response']}")
                
                # Show metadata if available
                if result.get('metadata'):
                    meta = result['metadata']
                    if meta.get('notes_retrieved', 0) > 0 or meta.get('textbook_chunks', 0) > 0:
                        print(f"   (Drew from {meta.get('notes_retrieved', 0)} past notes + {meta.get('textbook_chunks', 0)} textbook references)")
                
            except KeyboardInterrupt:
                print("\n🙏 Namaste! Your astrological journey has been preserved.")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize app: {e}")


if __name__ == "__main__":
    run_cli() 