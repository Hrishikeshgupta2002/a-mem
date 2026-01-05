import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "AIzaSyCWP7cW_eyMN836EoBmBRMz2UZ1sv_gUYw")
    
    # ChromaDB Settings
    CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    CHROMA_MEMORY_COLLECTION = "astrological_memories"
    CHROMA_KNOWLEDGE_COLLECTION = "vedic_knowledge_base"
    
    # Document Processing Settings
    TEXTBOOK_PATH = os.getenv("TEXTBOOK_PATH", "C:/Users/hrish/OneDrive/Desktop/memory/vedic_astro_textbook.pdf")
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 200
    
    # Embedding Settings
    EMBEDDING_MODEL = "embeddinggemma:latest"
    EMBEDDING_DIMENSION = 768
    
    # LLM Settings
    GEMINI_MODEL = "gpt-oss:20b-cloud"
    
    # Memory Settings
    MAX_MEMORY_RETRIEVAL = 5
    SIMILARITY_THRESHOLD = 0.7
    
    # Knowledge Base Settings
    MAX_KNOWLEDGE_RETRIEVAL = 8
    KNOWLEDGE_SIMILARITY_THRESHOLD = 0.6
    
    # Astrological Context
    ASTROLOGICAL_TAGS = [
        "natal_chart", "transits", "compatibility", "venus_retrograde", 
        "mercury_retrograde", "mars_transit", "jupiter_transit", 
        "saturn_return", "full_moon", "new_moon", "eclipse",
        "zodiac_signs", "houses", "aspects", "progressions"
    ] 