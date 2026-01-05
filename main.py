#!/usr/bin/env python3
"""
Vedic Astrology AI Assistant with Knowledge Base + Memory
Complete implementation with textbook RAG and Zettelkasten-style memory
"""

import os
import logging
from datetime import datetime
from hybrid import HybridManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def setup_environment():
    """Setup environment and API keys"""
    # Load environment variables from .env file if present
    from dotenv import load_dotenv
    load_dotenv()
    
    # Check for required API keys
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  Warning: GOOGLE_API_KEY not found in environment variables")
        print("   Please set it in your .env file or environment")

def create_sample_env_file():
    """Create a sample .env file if it doesn't exist"""
    env_file = ".env"
    if not os.path.exists(env_file):
        sample_content = """# API Keys for Vedic Astrology AI Assistant
GOOGLE_API_KEY=your_google_api_key_here

# Optional: Custom paths
# TEXTBOOK_PATH=./path/to/your/vedic_astro_textbook.pdf
# CHROMA_PERSIST_DIRECTORY=./custom_chroma_db
"""
        with open(env_file, 'w') as f:
            f.write(sample_content)
        print(f"📝 Created sample {env_file} file. Please add your API keys.")

def demonstrate_agent_capabilities():
    """Demonstrate the Vedic astrology AI with dual knowledge system"""
    print("\n🌟 Initializing Vedic Astrology AI Assistant...")
    print("   - Loading textbook knowledge base...")
    print("   - Setting up memory system...")
    
    # Initialize the hybrid agent
    agent = HybridManager()
    
    # Simulate a user's astrological journey over time
    user_id = "demo_user_001"
    
    print(f"\n👤 Simulating conversations for user: {user_id}")
    print("=" * 60)
    
    # Conversation 1: First interaction
    print("\n📅 Conversation 1: First Interaction")
    print("-" * 30)
    
    response1 = agent.chat(
        user_input="Namaste! I'm new to Vedic astrology and want to understand my Kundali. I was born on March 15, 1990 at 3:30 PM in New York. Can you help me understand my dharmic path?",
        user_id=user_id,
        session_id="session_1"
    )
    
    print(f"User: Hi! I'm new to astrology and curious about my birth chart...")
    print(f"Agent: {response1['response']}")
    print(f"Memory Count: {response1['metadata']['retrieved_memory_count']}")
    
    # Conversation 2: Follow-up about specific topic
    print("\n📅 Conversation 2: Follow-up (Same Day)")
    print("-" * 30)
    
    response2 = agent.chat(
        user_input="That's enlightening! Can you tell me more about my Meena Rashi (Pisces)? I've always felt very intuitive and drawn to spiritual practices. What does my Nakshatra reveal?",
        user_id=user_id,
        session_id="session_1"
    )
    
    print(f"User: Can you tell me more about my Pisces sun sign?...")
    print(f"Agent: {response2['response']}")
    print(f"Memory Count: {response2['metadata']['retrieved_memory_count']}")
    print(f"Memory Themes: {response2['metadata']['memory_themes']}")
    
    # Conversation 3: Different topic (relationship)
    print("\n📅 Conversation 3: Relationship Question (A Week Later)")
    print("-" * 30)
    
    response3 = agent.chat(
        user_input="I'm in a relationship with someone born on September 5th (Kanya Rashi). Can you analyze our Kundali matching? What does Vedic astrology say about Meena-Kanya compatibility?",
        user_id=user_id,
        session_id="session_2"
    )
    
    print(f"User: I'm dating someone who's a Virgo...")
    print(f"Agent: {response3['response']}")
    print(f"Memory Count: {response3['metadata']['retrieved_memory_count']}")
    print(f"Response Type: {response3['metadata']['response_type']}")
    
    # Conversation 4: Current transits
    print("\n📅 Conversation 4: Transit Question (A Month Later)")
    print("-" * 30)
    
    response4 = agent.chat(
        user_input="I've been feeling really restless and wanting change lately. Could this be related to any planetary transits affecting my chart?",
        user_id=user_id,
        session_id="session_3"
    )
    
    print(f"User: I've been feeling really restless...")
    print(f"Agent: {response4['response']}")
    print(f"Memory Count: {response4['metadata']['retrieved_memory_count']}")
    
    # Get user insights
    print("\n📊 User Insights & Patterns")
    print("-" * 30)
    
    insights = agent.get_user_insights(user_id)
    
    print(f"Total Memories: {insights['memory_summary']['total_memories']}")
    print(f"Primary Interests: {insights['astrological_journey']['primary_interests']}")
    print(f"Engagement Level: {insights['astrological_journey']['engagement_level']}")
    print(f"Recommendations: {insights['recommendations']}")
    
    return agent, user_id

def interactive_mode(agent, user_id=None):
    """Run interactive mode for live Vedic astrology consultations"""
    if not user_id:
        user_id = input("Enter your user ID (or press Enter for 'demo_user'): ") or "demo_user"
    
    print(f"\n🎯 Vedic Astrology Consultation - User: {user_id}")
    print("Commands: 'quit' to exit, 'profile' for astrological profile, 'clear' for new session")
    print("=" * 60)
    
    session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M')}"
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() == 'quit':
                print("🙏 Goodbye! Your astrological consultations have been preserved.")
                break
            elif user_input.lower() == 'profile':
                profile = agent.get_user_astrological_profile(user_id)
                print(f"\n📊 Your Vedic Astrological Profile:")
                print(f"   Total consultations: {profile['consultation_summary']['total_sessions']}")
                print(f"   Engagement level: {profile['consultation_summary']['engagement_level']}")
                print(f"   Primary concerns: {profile['consultation_summary']['primary_concerns'][:3]}")
                print(f"   Birth chart analyzed: {profile['vedic_journey']['birth_chart_analyzed']}")
                print(f"   Recommendations: {profile['recommendations'][:2]}")
                continue
            elif user_input.lower() == 'clear':
                session_id = f"interactive_{datetime.now().strftime('%Y%m%d_%H%M')}"
                print("🔄 Started new session")
                continue
            elif not user_input:
                continue
            
            # Get response from agent
            response = agent.chat(
                user_input=user_input,
                user_id=user_id,
                session_id=session_id
            )
            
            print(f"\n🌟 Jyotishi: {response['response']}")
            
            # Show enhanced metadata
            metadata = response['metadata']
            context_info = []
            if metadata['knowledge_chunks_found'] > 0:
                context_info.append(f"{metadata['knowledge_chunks_found']} textbook references")
            if metadata['memory_entries_found'] > 0:
                context_info.append(f"{metadata['memory_entries_found']} past consultations")
                
            if context_info:
                print(f"   (Based on {', '.join(context_info)})")
            
        except KeyboardInterrupt:
            print("\n👋 Goodbye! Your memories have been saved.")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    """Main function"""
    print("🌟 Vedic Astrology AI Assistant")
    print("📚 Textbook Knowledge + 🧠 Memory System + 🤖 Gemini 2.5 Flash")
    print("=" * 60)
    
    # Setup
    setup_environment()
    create_sample_env_file()
    
    # Choose mode
    print("\nChoose mode:")
    print("1. Demo Mode (automated conversation examples)")
    print("2. Interactive Mode (chat with the agent)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        agent, demo_user = demonstrate_agent_capabilities()
        
        # Ask if user wants to continue with interactive mode
        continue_interactive = input("\n🎯 Continue with interactive mode? (y/n): ").strip().lower()
        if continue_interactive == 'y':
            interactive_mode(agent, demo_user)
    
    elif choice == "2":
        try:
            agent = HybridManager()
            interactive_mode(agent)
        except Exception as e:
            print(f"❌ Error initializing Vedic AI assistant: {e}")
            print("Please check your API key and textbook path, then try again.")
    
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main() 