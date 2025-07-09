import logging
import json
from typing import List, Optional, Dict, Any
import google.generativeai as genai
from datetime import datetime

from schemas.memory_note import MemoryNote, NoteMetadata, NoteLinks
from schemas.user_input import UserProfile, UserQuestion
from memory.embeddings import EmbeddingService
from config import Config

logger = logging.getLogger(__name__)


class MemoryCreator:
    """
    Creates atomic memory notes following Zettelkasten principles.
    Uses Gemini 2.5 Flash for metadata generation and text-embedding-004 for vectors.
    """
    
    def __init__(self, google_api_key: Optional[str] = None):
        # Initialize Gemini for metadata generation
        genai.configure(api_key=google_api_key or Config.GOOGLE_API_KEY)
        self.llm = genai.GenerativeModel(Config.GEMINI_MODEL)
        
        # Initialize embedding service
        self.embedding_service = EmbeddingService(api_key=google_api_key)
        
        logger.info("MemoryCreator initialized with Gemini 2.5 Flash and text-embedding-004")
    
    def create_profile_note(self, user_profile: UserProfile) -> MemoryNote:
        """Create the initial profile note for a new user"""
        try:
            content = f"User Profile: {user_profile.get_profile_summary()}"
            
            # Generate metadata using Gemini
            metadata = self._generate_profile_metadata(user_profile)
            
            # Create the note
            note = MemoryNote(
                user_id=user_profile.user_id,
                content=content,
                note_type="profile",
                metadata=metadata
            )
            
            # Generate embedding
            note.embedding = self._create_embedding(note)
            
            logger.info(f"Created profile note for user {user_profile.user_id}")
            return note
            
        except Exception as e:
            logger.error(f"Error creating profile note: {e}")
            raise
    
    def create_question_note(self, user_question: UserQuestion) -> MemoryNote:
        """Create a note from a user's question"""
        try:
            content = f"Question: {user_question.content}"
            
            # Generate metadata using Gemini
            metadata = self._generate_question_metadata(user_question)
            
            # Create the note  
            note = MemoryNote(
                user_id=user_question.user_id,
                content=content,
                note_type="question",
                metadata=metadata
            )
            
            # Generate embedding
            note.embedding = self._create_embedding(note)
            
            logger.info(f"Created question note {note.note_id}")
            return note
            
        except Exception as e:
            logger.error(f"Error creating question note: {e}")
            raise
    
    def create_response_note(
        self, 
        user_id: str, 
        response_content: str,
        original_question: str,
        context_used: str = ""
    ) -> MemoryNote:
        """Create a note from the agent's response"""
        try:
            content = f"Response: {response_content}"
            
            # Generate metadata using Gemini
            metadata = self._generate_response_metadata(
                response_content, original_question, context_used
            )
            
            # Create the note
            note = MemoryNote(
                user_id=user_id,
                content=content,
                note_type="response", 
                metadata=metadata
            )
            
            # Generate embedding
            note.embedding = self._create_embedding(note)
            
            logger.info(f"Created response note {note.note_id}")
            return note
            
        except Exception as e:
            logger.error(f"Error creating response note: {e}")
            raise
    
    def create_insight_note(
        self,
        user_id: str,
        insight_content: str,
        connected_notes: List[str] = None
    ) -> MemoryNote:
        """Create a higher-level insight note connecting multiple interactions"""
        try:
            content = f"Insight: {insight_content}"
            
            # Generate metadata for insight
            metadata = self._generate_insight_metadata(insight_content)
            
            # Create the note with pre-existing connections
            links = NoteLinks()
            if connected_notes:
                for note_id in connected_notes:
                    links.add_link(note_id, 0.8, "insight_connection")
            
            note = MemoryNote(
                user_id=user_id,
                content=content,
                note_type="insight",
                metadata=metadata,
                links=links,
                importance_score=1.5  # Insights are more important
            )
            
            # Generate embedding
            note.embedding = self._create_embedding(note)
            
            logger.info(f"Created insight note {note.note_id}")
            return note
            
        except Exception as e:
            logger.error(f"Error creating insight note: {e}")
            raise
    
    def _create_embedding(self, note: MemoryNote) -> List[float]:
        """Create embedding for a note combining content and metadata"""
        try:
            # Combine content with rich metadata for better semantic search
            embedding_text = self._prepare_embedding_text(note)
            return self.embedding_service.generate_embedding(embedding_text)
            
        except Exception as e:
            logger.error(f"Error creating embedding for note {note.note_id}: {e}")
            raise
    
    def _prepare_embedding_text(self, note: MemoryNote) -> str:
        """Prepare rich text for embedding generation"""
        components = [
            f"Content: {note.content}",
            f"Context: {note.metadata.context}",
            f"Keywords: {', '.join(note.metadata.keywords)}",
            f"Tags: {', '.join(note.metadata.tags)}"
        ]
        
        if note.metadata.astrological_topics:
            components.append(f"Astrology: {', '.join(note.metadata.astrological_topics)}")
        
        if note.metadata.sanskrit_terms:
            components.append(f"Sanskrit: {', '.join(note.metadata.sanskrit_terms)}")
            
        if note.metadata.birth_chart_elements:
            components.append(f"Chart Elements: {', '.join(note.metadata.birth_chart_elements)}")
        
        return " | ".join(components)
    
    def _generate_profile_metadata(self, user_profile: UserProfile) -> NoteMetadata:
        """Generate metadata for a user profile note"""
        try:
            prompt = self._create_profile_metadata_prompt(user_profile)
            response = self.llm.generate_content(prompt)
            
            # Parse JSON response
            metadata_dict = json.loads(response.text.strip())
            
            return NoteMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating profile metadata: {e}")
            # Fallback basic metadata
            return NoteMetadata(
                tags=["profile", "birth_details"],
                keywords=["birth", "profile", user_profile.birth_details.place_of_birth.lower()],
                context=f"Initial profile for {user_profile.name}",
                astrological_topics=["birth_chart"],
                insight_level="basic"
            )
    
    def _generate_question_metadata(self, user_question: UserQuestion) -> NoteMetadata:
        """Generate metadata for a user question note"""
        try:
            prompt = self._create_question_metadata_prompt(user_question)
            response = self.llm.generate_content(prompt)
            
            # Parse JSON response
            metadata_dict = json.loads(response.text.strip())
            
            return NoteMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating question metadata: {e}")
            # Fallback basic metadata
            return NoteMetadata(
                tags=["question"],
                keywords=user_question.content.lower().split()[:5],
                context=f"User question about astrology",
                insight_level="basic"
            )
    
    def _generate_response_metadata(
        self, 
        response_content: str, 
        original_question: str,
        context_used: str
    ) -> NoteMetadata:
        """Generate metadata for an agent response note"""
        try:
            prompt = self._create_response_metadata_prompt(
                response_content, original_question, context_used
            )
            response = self.llm.generate_content(prompt)
            
            # Parse JSON response
            metadata_dict = json.loads(response.text.strip())
            
            return NoteMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating response metadata: {e}")
            # Fallback basic metadata
            return NoteMetadata(
                tags=["response", "guidance"],
                keywords=response_content.lower().split()[:7],
                context="Astrological guidance provided",
                insight_level="intermediate"
            )
    
    def _generate_insight_metadata(self, insight_content: str) -> NoteMetadata:
        """Generate metadata for an insight note"""
        try:
            prompt = self._create_insight_metadata_prompt(insight_content)
            response = self.llm.generate_content(prompt)
            
            # Parse JSON response
            metadata_dict = json.loads(response.text.strip())
            
            return NoteMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating insight metadata: {e}")
            # Fallback basic metadata
            return NoteMetadata(
                tags=["insight", "synthesis"],
                keywords=insight_content.lower().split()[:5],
                context="Synthesized insight from multiple interactions",
                insight_level="advanced"
            )
    
    def _create_profile_metadata_prompt(self, user_profile: UserProfile) -> str:
        """Create prompt for generating profile metadata"""
        return f"""
You are an expert Vedic astrology assistant analyzing a user's birth profile.

User Profile: {user_profile.get_profile_summary()}

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags like "profile", "birth_details", "new_user"],
    "keywords": [list of 5-7 key terms from the profile],
    "context": "Brief 1-2 sentence summary of this profile note",
    "astrological_topics": [list of relevant Vedic astrology concepts like "birth_chart", "natal_analysis"],
    "sanskrit_terms": [any relevant Sanskrit terms],
    "birth_chart_elements": [elements that can be derived like "ascendant", "moon_sign", etc],
    "question_type": null,
    "user_intent": "profile_creation",
    "emotional_tone": "neutral",
    "insight_level": "basic",
    "has_remedies": false,
    "references_past": false
}}

Guidelines:
- Focus on astrological significance of birth details
- Include birth location and time context
- Keep it atomic and focused
- Return only valid JSON
"""

    def _create_question_metadata_prompt(self, user_question: UserQuestion) -> str:
        """Create prompt for generating question metadata"""
        return f"""
You are an expert Vedic astrology assistant analyzing a user's question.

User Question: "{user_question.content}"

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags relevant to the question],
    "keywords": [list of 5-7 key terms and concepts],
    "context": "Brief 1-2 sentence summary of what this question is about",
    "astrological_topics": [list of Vedic astrology concepts mentioned or implied],
    "sanskrit_terms": [any Sanskrit astrological terms mentioned],
    "birth_chart_elements": [any chart elements like planets, houses, signs mentioned],
    "question_type": "classification of question type",
    "user_intent": "detected user intention",
    "emotional_tone": "emotional context of the question",
    "insight_level": "basic",
    "has_remedies": false,
    "references_past": false
}}

Guidelines:
- Identify Vedic astrology concepts
- Detect question categories (birth chart, timing, remedies, etc.)
- Note emotional context
- Keep atomic and focused
- Return only valid JSON
"""

    def _create_response_metadata_prompt(
        self, 
        response_content: str,
        original_question: str, 
        context_used: str
    ) -> str:
        """Create prompt for generating response metadata"""
        return f"""
You are an expert Vedic astrology assistant analyzing an astrological response.

Original Question: "{original_question}"
Response Given: "{response_content[:500]}..."
Context Used: "{context_used[:200]}..."

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags describing the response],
    "keywords": [list of 5-7 key astrological terms and concepts],
    "context": "Brief 1-2 sentence summary of the guidance provided",
    "astrological_topics": [list of Vedic astrology concepts covered],
    "sanskrit_terms": [Sanskrit astrological terms used],
    "birth_chart_elements": [chart elements discussed like planets, houses, signs],
    "question_type": "type of question this responds to",
    "user_intent": "what the user was seeking",
    "emotional_tone": "tone of the response",
    "insight_level": "depth of insight provided (basic/intermediate/advanced)",
    "has_remedies": boolean if remedies were suggested,
    "references_past": boolean if past consultations were referenced
}}

Guidelines:
- Focus on astrological guidance provided
- Identify remedies or practical advice
- Note depth and complexity of response
- Keep atomic and focused
- Return only valid JSON
"""

    def _create_insight_metadata_prompt(self, insight_content: str) -> str:
        """Create prompt for generating insight metadata"""
        return f"""
You are an expert Vedic astrology assistant analyzing a synthesized insight.

Insight: "{insight_content}"

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags including "insight", "synthesis"],
    "keywords": [list of 5-7 key concepts and connections],
    "context": "Brief 1-2 sentence summary of this insight",
    "astrological_topics": [list of Vedic astrology concepts synthesized],
    "sanskrit_terms": [Sanskrit terms relevant to the insight],
    "birth_chart_elements": [chart elements if relevant],
    "question_type": "insight_synthesis",
    "user_intent": "deeper_understanding",
    "emotional_tone": "wise",
    "insight_level": "advanced",
    "has_remedies": boolean if remedies are included,
    "references_past": true
}}

Guidelines:
- Emphasize synthesis and connections
- Mark as advanced insight level
- Focus on deeper astrological understanding
- Keep atomic and focused
- Return only valid JSON
""" 