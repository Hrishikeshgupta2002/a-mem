import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
# Note: ConversationSummaryBufferMemory removed - using simple conversation chain without memory
# from langchain.memory import ConversationSummaryBufferMemory  # Not available in current langchain version
from langchain_google_genai import ChatGoogleGenerativeAI
# Note: ConversationChain not available in langchain 1.2.0 - using LLM directly
# from langchain.chains import ConversationChain

from memory import MemoryManager
# Note: knowledge module not available - making optional
try:
    from knowledge import VedicKnowledgeBase
except ImportError:
    VedicKnowledgeBase = None
from agent.prompts import AstrologicalPrompts
from .dual_retrieval import DualRetrieval
from config import Config

logger = logging.getLogger(__name__)


class HybridManager:
    """
    Complete Vedic Astrology AI Assistant that combines:
    - Textbook knowledge base (RAG)
    - User memory system (Zettelkasten-style)
    - LangChain orchestration with Gemini 2.5 Flash
    """
    
    def __init__(
        self,
        google_api_key: Optional[str] = None,
        chroma_persist_dir: Optional[str] = None,
        textbook_path: Optional[str] = None
    ):
        # Initialize core components
        self.memory_manager = MemoryManager(
            google_api_key=google_api_key,
            chroma_persist_dir=chroma_persist_dir
        )
        
        # Initialize knowledge base if available
        if VedicKnowledgeBase is not None:
            self.knowledge_base = VedicKnowledgeBase(
                persist_directory=chroma_persist_dir
            )
        else:
            self.knowledge_base = None
            logger.warning("VedicKnowledgeBase not available - running in memory-only mode")
        
        self.dual_retrieval = DualRetrieval(
            memory_manager=self.memory_manager,
            knowledge_base=self.knowledge_base
        )
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=Config.GEMINI_MODEL,
            google_api_key=google_api_key or Config.GOOGLE_API_KEY,
            temperature=0.7
        )
        
        # Prompts
        self.prompts = AstrologicalPrompts()
        
        # Session memories for conversation continuity (simplified - no memory buffer)
        self.session_memories: Dict[str, Any] = {}
        
        # Initialize knowledge base if needed
        self._ensure_knowledge_base_ready(textbook_path)
        
        logger.info("HybridManager (Vedic Astrology AI) initialized successfully")
    
    def _ensure_knowledge_base_ready(self, textbook_path: Optional[str] = None):
        """Ensure knowledge base is initialized from textbook"""
        try:
            if not self.knowledge_base.is_initialized():
                logger.info("Knowledge base not found. Initializing from textbook...")
                pdf_path = textbook_path or Config.TEXTBOOK_PATH
                
                stats = self.knowledge_base.initialize_from_pdf(pdf_path)
                logger.info(f"Knowledge base initialized: {stats.total_chunks} chunks from {stats.total_pages} pages")
            else:
                logger.info("Knowledge base already initialized")
                
        except Exception as e:
            logger.error(f"Failed to initialize knowledge base: {e}")
            logger.warning("Continuing without knowledge base - only memory will be available")
    
    def chat(
        self, 
        user_input: str, 
        user_id: str, 
        session_id: Optional[str] = None,
        search_strategy: str = "adaptive"
    ) -> Dict[str, Any]:
        """
        Main chat interface for the Vedic Astrology AI Assistant.
        
        Args:
            user_input: User's question or message
            user_id: Unique identifier for the user
            session_id: Optional session identifier
            search_strategy: "adaptive", "knowledge_heavy", "memory_heavy", "balanced"
            
        Returns:
            Dict with response, context, and metadata
        """
        try:
            logger.info(f"Processing Vedic astrology query for user {user_id}")
            
            # Step 1: Dual retrieval (knowledge + memory)
            dual_results = self.dual_retrieval.search(
                query=user_input,
                user_id=user_id,
                search_strategy=search_strategy
            )
            
            # Step 2: Store user input as memory (async with response generation)
            self._store_user_interaction(user_input, user_id)
            
            # Step 3: Create enhanced prompt with dual context
            enhanced_prompt = self._create_vedic_prompt(
                user_input=user_input,
                dual_results=dual_results,
                user_id=user_id
            )
            
            # Step 4: Generate response using LangChain + Gemini
            # Note: Using LLM directly since ConversationChain not available in langchain 1.2.0
            response = self.llm.invoke(enhanced_prompt)
            if hasattr(response, 'content'):
                response = response.content
            else:
                response = str(response)
            
            # Step 5: Prepare comprehensive metadata
            metadata = {
                "user_id": user_id,
                "session_id": session_id,
                "timestamp": datetime.utcnow().isoformat(),
                "search_strategy": dual_results.search_strategy,
                "knowledge_chunks_found": len(dual_results.knowledge_results),
                "memory_entries_found": len(dual_results.memory_results),
                "textbook_references": [
                    {
                        "page": chunk.chunk.metadata.page_number,
                        "topics": chunk.chunk.metadata.topics[:3],
                        "similarity": round(chunk.similarity_score, 3)
                    }
                    for chunk in dual_results.knowledge_results[:3]
                ],
                "previous_context": [
                    {
                        "date": memory.memory.timestamp.strftime('%Y-%m-%d'),
                        "summary": memory.memory.metadata.contextual_summary[:100] + "...",
                        "similarity": round(memory.similarity_score, 3)
                    }
                    for memory in dual_results.memory_results[:3]
                ],
                "knowledge_base_status": "initialized" if self.knowledge_base.is_initialized() else "unavailable"
            }
            
            logger.info(f"Vedic astrology response generated for user {user_id}")
            
            return {
                "response": response,
                "dual_context": dual_results.combined_context,
                "metadata": metadata,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in Vedic astrology chat: {e}")
            return {
                "response": "I apologize, but I encountered an error while consulting the ancient texts and your previous sessions. Please try again.",
                "dual_context": "",
                "metadata": {"error": str(e)},
                "success": False
            }
    
    def get_user_astrological_profile(self, user_id: str) -> Dict[str, Any]:
        """Get comprehensive astrological profile for a user"""
        try:
            # Get memory insights
            memory_summary = self.memory_manager.get_user_memory_summary(user_id)
            
            # Get relevant memories for pattern analysis
            life_areas_query = "birth chart, career, relationships, health, spiritual growth, dashas, transits"
            relevant_memories = self.memory_manager.retrieve_memories(
                query=life_areas_query,
                user_id=user_id,
                limit=20
            )
            
            # Analyze astrological patterns
            astrological_interests = self._analyze_astrological_patterns(relevant_memories)
            
            # Get system statistics
            dual_stats = self.dual_retrieval.get_search_statistics()
            
            profile = {
                "user_id": user_id,
                "consultation_summary": {
                    "total_sessions": memory_summary.get("total_memories", 0),
                    "engagement_level": self._calculate_engagement_level(memory_summary),
                    "primary_concerns": astrological_interests.get("main_topics", []),
                    "astrological_focus_areas": astrological_interests.get("focus_areas", [])
                },
                "vedic_journey": {
                    "birth_chart_analyzed": astrological_interests.get("has_birth_chart", False),
                    "dasha_periods_discussed": astrological_interests.get("dasha_analysis", False),
                    "remedies_suggested": astrological_interests.get("remedies_given", False),
                    "spiritual_guidance": astrological_interests.get("spiritual_focus", False)
                },
                "recommendations": self._generate_vedic_recommendations(user_id, relevant_memories),
                "system_info": {
                    "knowledge_base": dual_stats.get("knowledge_base", {}),
                    "last_consultation": datetime.utcnow().isoformat()
                }
            }
            
            return profile
            
        except Exception as e:
            logger.error(f"Error getting astrological profile: {e}")
            return {"error": str(e)}
    
    def initialize_knowledge_base(self, textbook_path: str, force_reindex: bool = False) -> Dict[str, Any]:
        """Initialize or refresh the knowledge base from textbook"""
        try:
            logger.info(f"Initializing knowledge base from: {textbook_path}")
            
            stats = self.knowledge_base.initialize_from_pdf(
                pdf_path=textbook_path,
                force_reindex=force_reindex
            )
            
            return {
                "success": True,
                "stats": {
                    "total_pages": stats.total_pages,
                    "total_chunks": stats.total_chunks,
                    "avg_chunk_size": round(stats.avg_chunk_size, 2),
                    "processing_time": round(stats.processing_time_seconds, 2),
                    "embedded_chunks": stats.embedded_chunks,
                    "failed_chunks": stats.failed_chunks
                },
                "message": f"Knowledge base initialized with {stats.total_chunks} chunks from {stats.total_pages} pages"
            }
            
        except Exception as e:
            logger.error(f"Error initializing knowledge base: {e}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to initialize knowledge base"
            }
    
    def _store_user_interaction(self, user_input: str, user_id: str):
        """Store user interaction in memory system"""
        try:
            # This will be handled by the dual retrieval process
            # The memory manager will automatically store when processing
            pass
        except Exception as e:
            logger.error(f"Error storing user interaction: {e}")
    
    def _get_session_memory(self, user_id: str, session_id: Optional[str]) -> None:
        """Get or create session memory for conversation continuity"""
        # Simplified: ConversationSummaryBufferMemory not available in current langchain
        # Using ConversationChain without memory buffer
        key = f"{user_id}_{session_id or 'default'}"
        if key not in self.session_memories:
            self.session_memories[key] = None  # Placeholder
        return None
    
    def _create_vedic_prompt(
        self, 
        user_input: str, 
        dual_results, 
        user_id: str
    ) -> str:
        """Create Vedic-specific prompt with dual context"""
        
        # Base system prompt
        system_context = self.prompts.system_prompt()
        
        # Add dual context
        if dual_results.combined_context:
            vedic_prompt = f"""
{system_context}

CURRENT CONSULTATION CONTEXT:
{dual_results.combined_context}

USER QUERY: "{user_input}"

INSTRUCTIONS:
- Draw primarily from the Vedic astrology textbook knowledge when providing technical explanations
- Reference the user's previous consultations naturally when relevant
- Use traditional Vedic terminology with clear explanations
- Provide practical guidance rooted in dharmic principles
- Suggest appropriate remedies (upayas) when beneficial
- Maintain the respectful tone of a traditional Jyotishi

Generate a comprehensive response that honors both the ancient wisdom and the user's personal journey:
"""
        else:
            # No context available - first interaction or no relevant matches
            vedic_prompt = f"""
{system_context}

This appears to be a new consultation or the user's query doesn't match previous interactions.

USER QUERY: "{user_input}"

INSTRUCTIONS:
- Provide guidance based on traditional Vedic astrology principles
- Use appropriate Sanskrit terminology with explanations
- Ask for birth details if needed for specific analysis
- Maintain the warm, respectful approach of a traditional Jyotishi

Generate a helpful response rooted in Vedic wisdom:
"""
        
        return vedic_prompt
    
    def _analyze_astrological_patterns(self, memories: List) -> Dict[str, Any]:
        """Analyze astrological patterns from user's consultation history"""
        patterns = {
            "main_topics": [],
            "focus_areas": [],
            "has_birth_chart": False,
            "dasha_analysis": False,
            "remedies_given": False,
            "spiritual_focus": False
        }
        
        if not memories:
            return patterns
        
        # Analyze memory content for patterns
        all_tags = []
        all_content = []
        
        for memory_result in memories:
            memory = memory_result.memory
            all_tags.extend(memory.metadata.tags)
            all_content.append(memory.content.lower())
        
        # Count tag frequencies
        tag_counts = {}
        for tag in all_tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
        
        patterns["main_topics"] = [tag for tag, count in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)[:5]]
        
        # Check for specific Vedic elements
        combined_content = " ".join(all_content)
        
        patterns["has_birth_chart"] = any(term in combined_content for term in ["birth chart", "kundali", "natal", "ascendant"])
        patterns["dasha_analysis"] = any(term in combined_content for term in ["dasha", "mahadasha", "antardasha", "period"])
        patterns["remedies_given"] = any(term in combined_content for term in ["remedy", "mantra", "gemstone", "donation", "puja"])
        patterns["spiritual_focus"] = any(term in combined_content for term in ["spiritual", "dharma", "karma", "moksha", "meditation"])
        
        return patterns
    
    def _calculate_engagement_level(self, memory_summary: Dict) -> str:
        """Calculate user's engagement level with the system"""
        total_memories = memory_summary.get("total_memories", 0)
        
        if total_memories > 20:
            return "highly_engaged"
        elif total_memories > 10:
            return "regularly_engaged"
        elif total_memories > 3:
            return "moderately_engaged"
        else:
            return "new_seeker"
    
    def _generate_vedic_recommendations(self, user_id: str, memories: List) -> List[str]:
        """Generate personalized Vedic astrology recommendations"""
        recommendations = []
        
        if not memories:
            recommendations.extend([
                "Share your birth details (date, time, place) for a comprehensive Kundali analysis",
                "Explore your current Dasha period for timing insights",
                "Learn about your Nakshatra (birth star) for deeper self-understanding"
            ])
            return recommendations
        
        # Analyze what areas have been covered
        covered_areas = set()
        for memory_result in memories:
            covered_areas.update(memory_result.memory.metadata.tags)
        
        # Suggest unexplored areas
        vedic_areas = {
            "houses": "Explore the 12 Bhavas (houses) in your Kundali",
            "nakshatras": "Dive deeper into Nakshatra analysis for personality insights",
            "yogas": "Identify powerful Yogas in your chart for special results",
            "dashas": "Understand your current and upcoming Dasha periods",
            "transits": "Learn about current planetary transits (Gochara) affecting you",
            "remedies": "Explore Vedic remedies (Upayas) for planetary harmony",
            "compatibility": "Analyze relationship compatibility using Vedic methods"
        }
        
        for area, recommendation in vedic_areas.items():
            if area not in covered_areas:
                recommendations.append(recommendation)
        
        return recommendations[:4]  # Limit to top 4 recommendations 