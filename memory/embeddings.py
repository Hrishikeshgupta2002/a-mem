import logging
from typing import List, Optional
import google.generativeai as genai
from config import Config
from .models import MemoryNote, MemoryMetadata

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating embeddings using Google's text embedding model"""
    
    def __init__(self, api_key: Optional[str] = None):
        genai.configure(api_key=api_key or Config.GOOGLE_API_KEY)
        self.model = Config.EMBEDDING_MODEL
        self.dimension = Config.EMBEDDING_DIMENSION
        
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        try:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="retrieval_document"
            )
            return result['embedding']
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts in batch"""
        try:
            embeddings = []
            for text in texts:
                result = genai.embed_content(
                    model=self.model,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])
            return embeddings
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            raise
    
    def create_memory_embedding(self, memory_note: MemoryNote) -> List[float]:
        """Create embedding for a memory note by combining content and metadata"""
        # Combine content with contextual information for richer embeddings
        embedding_text = self._prepare_embedding_text(
            content=memory_note.content,
            metadata=memory_note.metadata
        )
        return self.generate_embedding(embedding_text)
    
    def _prepare_embedding_text(self, content: str, metadata: MemoryMetadata) -> str:
        """Prepare text for embedding by combining content with metadata"""
        # Create a rich text representation that includes all relevant information
        embedding_components = [
            f"Content: {content}",
            f"Summary: {metadata.contextual_summary}",
            f"Keywords: {', '.join(metadata.keywords)}",
            f"Tags: {', '.join(metadata.tags)}"
        ]
        
        # Add optional metadata if available
        if metadata.astrological_focus:
            embedding_components.append(f"Astrological Focus: {metadata.astrological_focus}")
        
        if metadata.user_intent:
            embedding_components.append(f"Intent: {metadata.user_intent}")
            
        if metadata.emotional_tone:
            embedding_components.append(f"Tone: {metadata.emotional_tone}")
        
        return " | ".join(embedding_components)
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        import numpy as np
        
        # Convert to numpy arrays
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        # Calculate cosine similarity
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        similarity = dot_product / (norm1 * norm2)
        return max(0.0, min(1.0, similarity))  # Clamp to [0, 1] 