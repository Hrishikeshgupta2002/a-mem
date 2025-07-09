import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

from langchain.schema import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain.memory import ConversationSummaryBufferMemory
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationChain
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

from memory import MemoryManager, MemorySearchResult
from config import Config
from .prompts import AstrologicalPrompts

logger = logging.getLogger(__name__)


class AstrologicalAgent:
    """
    Main astrological agent with long-term memory capabilities.
    Integrates LangChain with ChromaDB-based persistent memory.
    """
    
    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
        chroma_persist_dir: Optional[str] = None
    ):
        # Initialize memory manager
        self.memory_manager = MemoryManager(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
            chroma_persist_dir=chroma_persist_dir
        )
        
        # Initialize LangChain LLM
        self.llm = ChatGoogleGenerativeAI(
            model=Config.GEMINI_MODEL,
            google_api_key=google_api_key or Config.GOOGLE_API_KEY,
            temperature=0.7
        )
        
        # Prompt templates
        self.prompts = AstrologicalPrompts()
        
        # Session-specific conversation memory (short-term)
        self.session_memories: Dict[str, ConversationSummaryBufferMemory] = {}
        
        logger.info("AstrologicalAgent initialized successfully")
    
    def chat(self, user_input: str, user_id: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Main chat interface that processes user input and returns contextual response.
        
        Args:
            user_input: User's message/question
            user_id: Unique identifier for the user
            session_id: Optional session identifier for conversation grouping
            
        Returns:
            Dict containing response, retrieved memories, and metadata
        """
        try:
            logger.info(f"Processing chat for user {user_id}")
            
            # Step 1: Process input through memory manager (stores + retrieves)
            response, retrieved_memories = self.memory_manager.process_user_input(
                user_input=user_input,
                user_id=user_id
            )
            
            # Step 2: Get session memory for conversation continuity
            session_memory = self._get_session_memory(user_id, session_id)
            
            # Step 3: Create enhanced prompt with memory context
            enhanced_prompt = self._create_enhanced_prompt(
                user_input=user_input,
                retrieved_memories=retrieved_memories,
                user_id=user_id
            )
            
            # Step 4: Generate response using LangChain
            conversation_chain = ConversationChain(
                llm=self.llm,
                memory=session_memory,
                verbose=False
            )
            
            # Update conversation chain with system message
            messages = [
                SystemMessage(content=self.prompts.system_prompt()),
                HumanMessage(content=enhanced_prompt)
            ]
            
            final_response = conversation_chain.predict(input=enhanced_prompt)
            
            # Step 5: Analyze conversation patterns (if enough history)
            patterns = self._analyze_user_patterns(user_id)
            
            # Step 6: Prepare response metadata
            response_metadata = {
                "user_id": user_id,
                "session_id": session_id,
                "timestamp": datetime.utcnow().isoformat(),
                "retrieved_memory_count": len(retrieved_memories),
                "memory_themes": self._extract_memory_themes(retrieved_memories),
                "user_patterns": patterns,
                "response_type": self._classify_response_type(user_input)
            }
            
            logger.info(f"Successfully generated response for user {user_id}")
            
            return {
                "response": final_response,
                "retrieved_memories": retrieved_memories,
                "metadata": response_metadata,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in chat processing: {e}")
            return {
                "response": "I apologize, but I encountered an error processing your request. Please try again.",
                "retrieved_memories": [],
                "metadata": {"error": str(e)},
                "success": False
            }
    
    def get_user_insights(self, user_id: str) -> Dict[str, Any]:
        """Get insights and patterns about a user's astrological journey"""
        try:
            # Get memory summary
            memory_summary = self.memory_manager.get_user_memory_summary(user_id)
            
            # Get recent memories for pattern analysis
            recent_memories = self.memory_manager.retrieve_memories(
                query="recent conversations and patterns",
                user_id=user_id,
                limit=15
            )
            
            # Analyze patterns
            patterns = self._analyze_user_patterns(user_id)
            
            # Create insights
            insights = {
                "memory_summary": memory_summary,
                "astrological_journey": {
                    "primary_interests": [theme[0] for theme in memory_summary.get("top_themes", [])[:3]],
                    "interaction_count": memory_summary.get("total_memories", 0),
                    "engagement_level": "high" if memory_summary.get("total_memories", 0) > 10 else "moderate" if memory_summary.get("total_memories", 0) > 3 else "new"
                },
                "patterns": patterns,
                "recommendations": self._generate_recommendations(user_id, recent_memories)
            }
            
            return insights
            
        except Exception as e:
            logger.error(f"Error getting user insights: {e}")
            return {"error": str(e)}
    
    def _get_session_memory(self, user_id: str, session_id: Optional[str]) -> ConversationSummaryBufferMemory:
        """Get or create session-specific conversation memory"""
        key = f"{user_id}_{session_id or 'default'}"
        
        if key not in self.session_memories:
            self.session_memories[key] = ConversationSummaryBufferMemory(
                llm=self.llm,
                max_token_limit=1000,
                return_messages=True
            )
        
        return self.session_memories[key]
    
    def _create_enhanced_prompt(
        self, 
        user_input: str, 
        retrieved_memories: List[MemorySearchResult],
        user_id: str
    ) -> str:
        """Create enhanced prompt with memory context"""
        # Extract memory notes
        memory_notes = [result.memory for result in retrieved_memories]
        
        # Determine prompt type based on context
        if not retrieved_memories:
            # First interaction
            return self.prompts.first_interaction_prompt() + f"\n\nUser Query: {user_input}"
        
        # Check for special contexts
        if any("crisis" in memory.metadata.emotional_tone.lower() 
               for memory in memory_notes 
               if memory.metadata.emotional_tone):
            return self.prompts.crisis_support_prompt() + f"\n\nUser Query: {user_input}"
        
        if any("compatibility" in tag or "relationship" in tag 
               for memory in memory_notes 
               for tag in memory.metadata.tags):
            past_relationships = [
                memory.metadata.contextual_summary 
                for memory in memory_notes 
                if any(rel_word in memory.metadata.contextual_summary.lower() 
                      for rel_word in ["relationship", "partner", "dating"])
            ]
            return self.prompts.compatibility_analysis_prompt(user_input, past_relationships)
        
        # Default memory integration
        return self.prompts.memory_integration_prompt(user_input, memory_notes)
    
    def _analyze_user_patterns(self, user_id: str) -> Dict[str, Any]:
        """Analyze patterns in user's astrological interests and growth"""
        try:
            # Get broader set of memories for pattern analysis
            pattern_memories = self.memory_manager.retrieve_memories(
                query="astrological interests and patterns over time",
                user_id=user_id,
                limit=20
            )
            
            if len(pattern_memories) < 3:
                return {"message": "Not enough interaction history for pattern analysis"}
            
            memory_notes = [result.memory for result in pattern_memories]
            
            # Analyze evolution of interests
            early_memories = memory_notes[-5:]  # Oldest memories
            recent_memories = memory_notes[:5]   # Most recent memories
            
            early_themes = set()
            recent_themes = set()
            
            for memory in early_memories:
                early_themes.update(memory.metadata.tags)
            
            for memory in recent_memories:
                recent_themes.update(memory.metadata.tags)
            
            # Calculate theme evolution
            new_interests = recent_themes - early_themes
            consistent_interests = recent_themes & early_themes
            dropped_interests = early_themes - recent_themes
            
            return {
                "total_interactions": len(pattern_memories),
                "theme_evolution": {
                    "new_interests": list(new_interests),
                    "consistent_interests": list(consistent_interests),
                    "dropped_interests": list(dropped_interests)
                },
                "engagement_pattern": self._calculate_engagement_pattern(memory_notes),
                "emotional_journey": self._analyze_emotional_journey(memory_notes)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing user patterns: {e}")
            return {"error": str(e)}
    
    def _calculate_engagement_pattern(self, memories: List) -> str:
        """Determine user's engagement pattern"""
        if not memories:
            return "unknown"
        
        # Analyze frequency and depth
        total_interactions = len(memories)
        avg_importance = sum(memory.importance_score for memory in memories) / total_interactions
        
        if total_interactions > 15 and avg_importance > 1.2:
            return "highly_engaged"
        elif total_interactions > 8 and avg_importance > 1.0:
            return "regularly_engaged"
        elif total_interactions > 3:
            return "moderately_engaged"
        else:
            return "exploring"
    
    def _analyze_emotional_journey(self, memories: List) -> Dict[str, Any]:
        """Analyze emotional progression through interactions"""
        emotional_tones = []
        for memory in memories:
            if memory.metadata.emotional_tone:
                emotional_tones.append(memory.metadata.emotional_tone)
        
        if not emotional_tones:
            return {"message": "No emotional tone data available"}
        
        # Simple analysis of emotional progression
        tone_counts = {}
        for tone in emotional_tones:
            tone_counts[tone] = tone_counts.get(tone, 0) + 1
        
        most_common_tone = max(tone_counts.items(), key=lambda x: x[1])[0]
        
        return {
            "most_common_tone": most_common_tone,
            "tone_variety": len(set(emotional_tones)),
            "recent_tone": emotional_tones[0] if emotional_tones else "unknown"
        }
    
    def _extract_memory_themes(self, retrieved_memories: List[MemorySearchResult]) -> List[str]:
        """Extract themes from retrieved memories"""
        themes = set()
        for result in retrieved_memories:
            themes.update(result.memory.metadata.tags)
        return list(themes)
    
    def _classify_response_type(self, user_input: str) -> str:
        """Classify the type of user input/response needed"""
        input_lower = user_input.lower()
        
        if any(word in input_lower for word in ["birth chart", "natal", "chart"]):
            return "birth_chart_analysis"
        elif any(word in input_lower for word in ["transit", "current", "now"]):
            return "transit_analysis"
        elif any(word in input_lower for word in ["compatibility", "relationship", "partner"]):
            return "compatibility_analysis"
        elif any(word in input_lower for word in ["career", "job", "work"]):
            return "career_guidance"
        elif any(word in input_lower for word in ["love", "romance", "dating"]):
            return "love_guidance"
        else:
            return "general_guidance"
    
    def _generate_recommendations(self, user_id: str, recent_memories: List) -> List[str]:
        """Generate personalized recommendations based on user history"""
        recommendations = []
        
        if not recent_memories:
            recommendations.append("Explore your birth chart to understand your fundamental astrological makeup")
            return recommendations
        
        # Analyze what areas haven't been explored
        covered_topics = set()
        for result in recent_memories:
            covered_topics.update(result.memory.metadata.tags)
        
        all_topics = set(Config.ASTROLOGICAL_TAGS)
        unexplored = all_topics - covered_topics
        
        if "transits" not in covered_topics:
            recommendations.append("Consider exploring current planetary transits affecting your chart")
        
        if "compatibility" not in covered_topics and len(recent_memories) > 5:
            recommendations.append("Explore astrological compatibility in your relationships")
        
        if "progressions" not in covered_topics and len(recent_memories) > 8:
            recommendations.append("Look into your progressed chart for deeper personal evolution insights")
        
        # Add more personalized recommendations based on patterns
        return recommendations[:3]  # Limit to top 3 recommendations 