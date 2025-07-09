import logging
import json
from typing import List, Optional, Dict, Any
import google.generativeai as genai
from config import Config
from .models import MemoryMetadata, MemoryNote, MemoryEvolutionUpdate

logger = logging.getLogger(__name__)


class GeminiService:
    """Service for using Gemini 1.5 Flash for metadata generation and analysis"""
    
    def __init__(self, api_key: Optional[str] = None):
        genai.configure(api_key=api_key or Config.GOOGLE_API_KEY)
        self.model = genai.GenerativeModel(Config.GEMINI_MODEL)
        
    def generate_memory_metadata(self, user_input: str) -> MemoryMetadata:
        """Generate metadata for a user input using Gemini"""
        try:
            prompt = self._create_metadata_prompt(user_input)
            response = self.model.generate_content(prompt)
            
            # Parse the JSON response
            metadata_dict = json.loads(response.text.strip())
            
            return MemoryMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating metadata: {e}")
            # Return basic metadata as fallback
            return MemoryMetadata(
                tags=["general"],
                keywords=[],
                contextual_summary=user_input[:100] + "..." if len(user_input) > 100 else user_input,
                astrological_focus=None,
                user_intent="question",
                emotional_tone="neutral"
            )
    
    def analyze_memory_connections(
        self, 
        new_memory: MemoryNote, 
        existing_memories: List[MemoryNote]
    ) -> List[MemoryEvolutionUpdate]:
        """Analyze if new memory should update existing memories"""
        try:
            if not existing_memories:
                return []
                
            prompt = self._create_connection_analysis_prompt(new_memory, existing_memories)
            response = self.model.generate_content(prompt)
            
            # Parse the JSON response
            updates_data = json.loads(response.text.strip())
            
            updates = []
            for update_dict in updates_data.get("updates", []):
                updates.append(MemoryEvolutionUpdate(**update_dict))
                
            return updates
            
        except Exception as e:
            logger.error(f"Error analyzing memory connections: {e}")
            return []
    
    def generate_contextual_response(
        self, 
        user_query: str,
        retrieved_memories: List[MemoryNote],
        user_id: str
    ) -> str:
        """Generate a contextual response based on query and memories"""
        try:
            prompt = self._create_response_prompt(user_query, retrieved_memories, user_id)
            response = self.model.generate_content(prompt)
            
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I apologize, but I'm having trouble processing your request right now. Please try again."
    
    def _create_metadata_prompt(self, user_input: str) -> str:
        """Create prompt for metadata extraction"""
        astrological_tags = ", ".join(Config.ASTROLOGICAL_TAGS)
        
        return f"""
You are an expert astrological assistant. Analyze the following user input and extract metadata in JSON format.

User Input: "{user_input}"

Extract the following information and return as valid JSON:

{{
    "tags": [list of relevant astrological tags from: {astrological_tags}],
    "keywords": [list of 3-7 key topics/concepts],
    "contextual_summary": "A concise 2-3 sentence summary of the input's astrological context",
    "astrological_focus": "The main astrological theme (e.g., 'birth chart analysis', 'transit prediction')",
    "user_intent": "The user's intent (e.g., 'seeking guidance', 'asking question', 'sharing experience')",
    "emotional_tone": "The emotional tone (e.g., 'curious', 'concerned', 'excited', 'neutral')"
}}

Guidelines:
- Only use tags from the provided list
- Keep keywords specific and relevant
- Focus on astrological significance
- Be concise but informative
- Return only valid JSON, no additional text
"""

    def _create_connection_analysis_prompt(
        self, 
        new_memory: MemoryNote, 
        existing_memories: List[MemoryNote]
    ) -> str:
        """Create prompt for analyzing memory connections"""
        existing_summaries = []
        for i, memory in enumerate(existing_memories):
            existing_summaries.append(
                f"Memory {i+1} (ID: {memory.id}):\n"
                f"  Content: {memory.content[:100]}...\n"
                f"  Summary: {memory.metadata.contextual_summary}\n"
                f"  Tags: {', '.join(memory.metadata.tags)}\n"
                f"  Keywords: {', '.join(memory.metadata.keywords)}"
            )
        
        existing_text = "\n\n".join(existing_summaries)
        
        return f"""
You are an expert astrological assistant analyzing memory connections.

NEW MEMORY:
Content: {new_memory.content}
Summary: {new_memory.metadata.contextual_summary}
Tags: {', '.join(new_memory.metadata.tags)}
Keywords: {', '.join(new_memory.metadata.keywords)}

EXISTING MEMORIES:
{existing_text}

Analyze if the new memory provides additional context or insights that should update any existing memories. Consider:
- Thematic connections
- Astrological progressions or developments
- Related experiences or patterns
- Complementary information

Return JSON in this format:
{{
    "updates": [
        {{
            "memory_id": "existing_memory_id",
            "updated_summary": "Enhanced summary incorporating new insights",
            "new_tags": ["additional", "tags"],
            "new_connections": ["{new_memory.id}"],
            "importance_adjustment": 0.1
        }}
    ]
}}

Guidelines:
- Only suggest updates if there's meaningful connection
- Enhanced summaries should integrate both memories
- New tags should add relevant context
- Importance adjustment: -0.3 to +0.3
- Return empty updates array if no connections found
- Return only valid JSON, no additional text
"""

    def _create_response_prompt(
        self, 
        user_query: str,
        retrieved_memories: List[MemoryNote],
        user_id: str
    ) -> str:
        """Create prompt for generating contextual responses"""
        memory_context = ""
        if retrieved_memories:
            memory_summaries = []
            for memory in retrieved_memories:
                memory_summaries.append(
                    f"- {memory.metadata.contextual_summary} "
                    f"(Tags: {', '.join(memory.metadata.tags[:3])})"
                )
            memory_context = f"""

RELEVANT PAST CONTEXT:
{chr(10).join(memory_summaries)}"""

        return f"""
You are a knowledgeable and empathetic astrological assistant. Respond to the user's query using your astrological expertise and any relevant past context.

USER QUERY: "{user_query}"{memory_context}

Guidelines for your response:
- Be warm, insightful, and personally relevant
- Reference past context naturally when relevant
- Provide practical astrological guidance
- Use accessible language while maintaining depth
- If past context shows patterns, acknowledge them
- Keep responses focused and helpful (2-4 paragraphs)
- Include specific astrological insights when appropriate

Generate a thoughtful, contextual response:
""" 