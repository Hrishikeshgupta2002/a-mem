import logging
import json
from typing import List, Optional, Dict, Any
from langchain_ollama import ChatOllama
from datetime import datetime
import re

from schemas.memory_note import MemoryNote, NoteMetadata, NoteLinks
from schemas.user_input import UserProfile, UserQuestion
from memory.embeddings import EmbeddingService
from config import Config

logger = logging.getLogger(__name__)


class MemoryCreator:
    """
    Creates atomic memory notes following Zettelkasten principles.
    Uses Ollama for metadata generation and text-embedding-004 for vectors.
    """
    
    def __init__(self):
        # Initialize Ollama for metadata generation
        self.llm = ChatOllama(
            model=Config.GEMINI_MODEL, # Maps to gpt-oss-120b-cloud
            temperature=0.3
        )
        
        # Initialize embedding service
        self.embedding_service = EmbeddingService(google_api_key=None)
        
        logger.info(f"MemoryCreator initialized with Ollama ({Config.GEMINI_MODEL})")
    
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
        
        return " | ".join(components)
    
    def _generate_profile_metadata(self, user_profile: UserProfile) -> NoteMetadata:
        """Generate metadata for a user profile note"""
        try:
            prompt = self._create_profile_metadata_prompt(user_profile)
            response = self.llm.invoke(prompt)
            
            # Parse JSON response with robust extraction
            response_text = response.content.strip()
            
            # Clean response - extract JSON if wrapped in other text
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
            else:
                json_str = response_text
            
            metadata_dict = json.loads(json_str)
            
            return NoteMetadata(**metadata_dict)
            
        except Exception as e:
            logger.error(f"Error generating profile metadata: {e}")
            # Fallback basic metadata
            return NoteMetadata(
                tags=["profile", "birth_details"],
                keywords=["birth", "profile", user_profile.name.lower()],
                context=f"Initial profile for {user_profile.name}",
            )
    
    def _generate_question_metadata(self, user_question: UserQuestion) -> NoteMetadata:
        """Generate metadata for a user question note"""
        try:
            prompt = self._create_question_metadata_prompt(user_question)
            response = self.llm.invoke(prompt)
            
            # Parse JSON response with robust extraction
            response_text = response.content.strip()
            
            # Clean response - extract JSON if wrapped in other text
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
            else:
                json_str = response_text
            
            metadata_dict = json.loads(json_str)
            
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
            response = self.llm.invoke(prompt)
            
            # Parse JSON response with robust extraction
            response_text = response.content.strip()
            
            # Clean response - extract JSON if wrapped in other text
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
            else:
                json_str = response_text
            
            metadata_dict = json.loads(json_str)
            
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
            response = self.llm.invoke(prompt)
            
            # Parse JSON response with robust extraction
            response_text = response.content.strip()
            
            # Clean response - extract JSON if wrapped in other text
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
            else:
                json_str = response_text
            
            metadata_dict = json.loads(json_str)
            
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
You are an expert personal memory assistant analyzing a user's profile.

User Profile: {user_profile.get_profile_summary()}

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags like "profile", "user_info", "new_user"],
    "keywords": [list of 5-7 key terms from the profile],
    "context": "Brief 1-2 sentence summary of this profile note",
    "question_type": null,
    "user_intent": "profile_creation",
    "emotional_tone": "neutral",
    "insight_level": "basic"
}}

Guidelines:
- Focus on key personal details
- Keep it atomic and focused
- Return only valid JSON
"""

    def _create_question_metadata_prompt(self, user_question: UserQuestion) -> str:
        """Create prompt for generating question metadata"""
        return f"""
You are an expert personal memory assistant analyzing a user's question.

User Question: "{user_question.content}"

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags relevant to the question],
    "keywords": [list of 5-7 key terms and concepts],
    "context": "Brief 1-2 sentence summary of what this question is about",
    "question_type": "classification of question type",
    "user_intent": "detected user intention",
    "emotional_tone": "emotional context of the question",
    "insight_level": "basic"
}}

Guidelines:
- Detect question categories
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
You are an expert personal memory assistant analyzing a response.

Original Question: "{original_question}"
Response Given: "{response_content[:500]}..."
Context Used: "{context_used[:200]}..."

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags describing the response],
    "keywords": [list of 5-7 key terms and concepts],
    "context": "Brief 1-2 sentence summary of the guidance provided",
    "question_type": "type of question this responds to",
    "user_intent": "what the user was seeking",
    "emotional_tone": "tone of the response",
    "insight_level": "depth of insight provided (basic/intermediate/advanced)"
}}

Guidelines:
- Focus on guidance provided
- Note depth and complexity of response
- Keep atomic and focused
- Return only valid JSON
"""

    def _create_insight_metadata_prompt(self, insight_content: str) -> str:
        """Create prompt for generating insight metadata"""
        return f"""
You are an expert personal memory assistant analyzing a synthesized insight.

Insight: "{insight_content}"

Extract metadata in JSON format:

{{
    "tags": [list of 3-5 categorical tags including "insight", "synthesis"],
    "keywords": [list of 5-7 key concepts and connections],
    "context": "Brief 1-2 sentence summary of this insight",
    "question_type": "insight_synthesis",
    "user_intent": "deeper_understanding",
    "emotional_tone": "wise",
    "insight_level": "advanced"
}}

Guidelines:
- Emphasize synthesis and connections
- Mark as advanced insight level
- Keep atomic and focused
- Return only valid JSON
""" 