
import os
import sys
import logging
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

# Set fake API key for testing imports if not present
if not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = "fake_key_for_test"

def test_amem_agent():
    print("🧪 Testing A-MEM Agent...")
    
    try:
        from agent_app import AmemAgent
        print("✅ Successfully imported AmemAgent")
        
        # Test initialization
        agent = AmemAgent()
        print("✅ Successfully initialized AmemAgent")
        
        # Test imports of schemas to ensure no astrology remnants
        from schemas.user_input import UserProfile, UserQuestion
        from schemas.memory_note import MemoryNote
        print("✅ Successfully imported generic schemas")
        
        # Verify no astrology fields in schema
        try:
            from schemas.user_input import BirthDetails
            print("❌ Failed: BirthDetails still exists in schemas!")
            return False
        except ImportError:
            print("✅ Verified BirthDetails is removed")
            
        print("\n🎉 Validation Successful! The agent is now generic.")
        return True
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False

if __name__ == "__main__":
    success = test_amem_agent()
    sys.exit(0 if success else 1)
