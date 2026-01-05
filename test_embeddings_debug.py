
import os
import logging
# logging.basicConfig(level=logging.INFO)

from memory.embeddings import EmbeddingService
from memory.config import CONFIG

print("--- Testing EmbeddingService Isolated ---")
try:
    service = EmbeddingService()
    print(f"Service initialized. Backend: {service.backend}")
    print(f"Dimension: {service.dimension}")
    
    text = "Hello world"
    vector = service.generate_embedding(text)
    print(f"Vector type: {type(vector)}")
    print(f"Vector length: {len(vector)}")
    print(f"Vector first 5: {vector[:5]}")
    
    if len(vector) == 0:
        print("❌ CRITICAL: Vector is empty!")
    else:
        print("✅ Vector generated successfully.")
        
except Exception as e:
    print(f"❌ Exception caught: {e}")
    import traceback
    traceback.print_exc()
