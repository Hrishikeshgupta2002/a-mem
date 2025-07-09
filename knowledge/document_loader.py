import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from config import Config
from .models import KnowledgeChunk, KnowledgeMetadata, ProcessingStats
from memory.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Loads and processes the Vedic astrology textbook PDF"""
    
    def __init__(self, embedding_service: Optional[EmbeddingService] = None):
        self.embedding_service = embedding_service or EmbeddingService()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def load_pdf(self, pdf_path: str) -> List[Document]:
        """Load PDF and extract text by pages"""
        try:
            pdf_path = Path(pdf_path)
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            documents = []
            
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                total_pages = len(pdf_reader.pages)
                
                logger.info(f"Loading PDF with {total_pages} pages: {pdf_path}")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():  # Only add non-empty pages
                            doc = Document(
                                page_content=text,
                                metadata={
                                    "source": str(pdf_path),
                                    "page": page_num + 1,
                                    "total_pages": total_pages
                                }
                            )
                            documents.append(doc)
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1}: {e}")
                        continue
            
            logger.info(f"Successfully loaded {len(documents)} pages from PDF")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading PDF {pdf_path}: {e}")
            raise
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks using the configured text splitter"""
        try:
            logger.info(f"Chunking {len(documents)} documents...")
            
            chunks = self.text_splitter.split_documents(documents)
            
            logger.info(f"Created {len(chunks)} chunks from documents")
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking documents: {e}")
            raise
    
    def process_textbook(
        self, 
        pdf_path: Optional[str] = None,
        generate_embeddings: bool = True
    ) -> tuple[List[KnowledgeChunk], ProcessingStats]:
        """
        Complete processing pipeline: load PDF, chunk, and optionally embed
        
        Returns:
            Tuple of (knowledge_chunks, processing_stats)
        """
        start_time = time.time()
        pdf_path = pdf_path or Config.TEXTBOOK_PATH
        
        try:
            logger.info(f"Starting textbook processing: {pdf_path}")
            
            # Step 1: Load PDF
            documents = self.load_pdf(pdf_path)
            if not documents:
                raise ValueError("No content extracted from PDF")
            
            # Step 2: Chunk documents
            chunks = self.chunk_documents(documents)
            
            # Step 3: Convert to KnowledgeChunk objects
            knowledge_chunks = []
            failed_chunks = 0
            embedded_chunks = 0
            
            for i, chunk in enumerate(chunks):
                try:
                    # Extract metadata
                    metadata = KnowledgeMetadata(
                        source_file=chunk.metadata["source"],
                        page_number=chunk.metadata.get("page"),
                        topics=self._extract_topics(chunk.page_content),
                        concepts=self._extract_concepts(chunk.page_content),
                        sanskrit_terms=self._extract_sanskrit_terms(chunk.page_content)
                    )
                    
                    # Create knowledge chunk
                    knowledge_chunk = KnowledgeChunk(
                        content=chunk.page_content,
                        metadata=metadata,
                        chunk_index=i,
                        char_count=len(chunk.page_content),
                        embedding_model=Config.EMBEDDING_MODEL
                    )
                    
                    # Generate embedding if requested
                    if generate_embeddings:
                        try:
                            embedding = self.embedding_service.generate_embedding(chunk.page_content)
                            knowledge_chunk.embedding = embedding
                            embedded_chunks += 1
                        except Exception as e:
                            logger.warning(f"Failed to generate embedding for chunk {i}: {e}")
                            failed_chunks += 1
                    
                    knowledge_chunks.append(knowledge_chunk)
                    
                    # Log progress
                    if (i + 1) % 50 == 0:
                        logger.info(f"Processed {i + 1}/{len(chunks)} chunks")
                    
                except Exception as e:
                    logger.error(f"Error processing chunk {i}: {e}")
                    failed_chunks += 1
                    continue
            
            # Calculate stats
            processing_time = time.time() - start_time
            avg_chunk_size = sum(chunk.char_count for chunk in knowledge_chunks) / len(knowledge_chunks) if knowledge_chunks else 0
            
            stats = ProcessingStats(
                total_pages=len(documents),
                total_chunks=len(knowledge_chunks),
                avg_chunk_size=avg_chunk_size,
                processing_time_seconds=processing_time,
                embedded_chunks=embedded_chunks,
                failed_chunks=failed_chunks
            )
            
            logger.info(f"Textbook processing completed in {processing_time:.2f}s")
            logger.info(f"Created {len(knowledge_chunks)} chunks with {embedded_chunks} embeddings")
            
            return knowledge_chunks, stats
            
        except Exception as e:
            logger.error(f"Error in textbook processing: {e}")
            raise
    
    def _extract_topics(self, text: str) -> List[str]:
        """Extract astrological topics from text (basic keyword matching)"""
        topics = []
        
        # Common Vedic astrology topics
        vedic_topics = {
            "houses": ["house", "bhava", "1st house", "2nd house", "ascendant"],
            "planets": ["sun", "moon", "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "ketu", "surya", "chandra", "mangal", "budha", "guru", "shukra", "shani"],
            "signs": ["aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces", "mesha", "vrishabha", "mithuna", "karka", "simha", "kanya", "tula", "vrishchika", "dhanu", "makara", "kumbha", "meena"],
            "nakshatras": ["nakshatra", "ashwini", "bharani", "krittika", "rohini", "mrigashira", "ardra", "punarvasu", "pushya", "ashlesha", "magha", "purva phalguni", "uttara phalguni", "hasta", "chitra", "swati", "vishakha", "anuradha", "jyeshtha", "mula", "purva ashadha", "uttara ashadha", "shravana", "dhanishta", "shatabhisha", "purva bhadrapada", "uttara bhadrapada", "revati"],
            "yogas": ["yoga", "raja yoga", "dhana yoga", "parivartana", "neecha bhanga"],
            "dashas": ["dasha", "mahadasha", "antardasha", "vimshottari", "ashtottari"],
            "transits": ["transit", "gochar", "saturn transit", "jupiter transit"],
            "remedies": ["remedy", "mantra", "yantra", "gemstone", "donation", "puja"],
            "timing": ["muhurta", "electional", "marriage timing", "business timing"]
        }
        
        text_lower = text.lower()
        
        for topic_category, keywords in vedic_topics.items():
            if any(keyword in text_lower for keyword in keywords):
                topics.append(topic_category)
        
        return list(set(topics))  # Remove duplicates
    
    def _extract_concepts(self, text: str) -> List[str]:
        """Extract key astrological concepts from text"""
        concepts = []
        
        # Key Vedic astrology concepts
        concept_keywords = [
            "birth chart", "horoscope", "kundali", "natal chart", "divisional chart",
            "planetary strength", "dignity", "exaltation", "debilitation", "own sign",
            "aspects", "conjunctions", "oppositions", "trines", "squares",
            "karmic", "past life", "dharma", "karma", "moksha", "artha",
            "prediction", "timing", "results", "effects", "influence",
            "compatibility", "marriage", "career", "health", "wealth"
        ]
        
        text_lower = text.lower()
        
        for concept in concept_keywords:
            if concept in text_lower:
                concepts.append(concept)
        
        return list(set(concepts))
    
    def _extract_sanskrit_terms(self, text: str) -> List[str]:
        """Extract Sanskrit terms from text"""
        sanskrit_terms = []
        
        # Common Sanskrit terms in Vedic astrology
        sanskrit_keywords = [
            "graha", "rashi", "bhava", "nakshatra", "dasha", "yoga", "dosha",
            "kendra", "trikona", "dusthana", "upachaya", "panaphara", "apoklima",
            "moolatrikona", "swakshetra", "uccha", "neecha", "sama",
            "vargottama", "pushkara", "gandanta", "sarpa", "kala sarpa",
            "manglik", "mangal dosha", "shani", "rahu", "ketu", "chandra",
            "surya", "mangal", "budha", "guru", "shukra", "lagna", "arudha"
        ]
        
        # Simple extraction - look for these terms in the text
        text_lower = text.lower()
        
        for term in sanskrit_keywords:
            if term in text_lower:
                sanskrit_terms.append(term)
        
        return list(set(sanskrit_terms)) 