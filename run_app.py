#!/usr/bin/env python3
"""
Run the Agentic Astrology App
This script initializes the knowledge base and starts the interactive chat.
"""

import os
import sys
import logging
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

def setup_environment():
    """Setup environment and check dependencies"""
    print("🔧 Setting up Agentic Astrology App...")
    
    # Set hardcoded API key if not in environment
    if not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = "AIzaSyCWP7cW_eyMN836EoBmBRMz2UZ1sv_gUYw"
        print("✅ Google API key configured")
    
    # Check if textbook exists
    textbook_path = "C:/Users/hrish/OneDrive/Desktop/memory/vedic_astro_textbook.pdf"
    if not os.path.exists(textbook_path):
        print(f"⚠️  Textbook not found at: {textbook_path}")
        print("   The app will run with memory-only mode")
    else:
        print(f"✅ Textbook found: {textbook_path}")
    
    print("🚀 Initializing app...")

def main():
    """Main function to run the app"""
    try:
        setup_environment()
        
        # Import and run the app
        from agent_app import AgenticAstrologyApp, run_cli
        
        print("\n" + "="*60)
        print("🌟 AGENTIC ASTROLOGY APP WITH ZETTELKASTEN MEMORY")
        print("📚 Vedic Textbook Knowledge + 🧠 Personal Memory System")
        print("🤖 Powered by Gemini 2.5 Flash + text-embedding-004")
        print("="*60)
        
        # Check if we want to just initialize or run interactively
        if len(sys.argv) > 1 and sys.argv[1] == "init":
            print("\n🔄 Initializing knowledge base from textbook...")
            app = AgenticAstrologyApp()
            print("✅ Knowledge base initialization complete!")
        else:
            # Run interactive CLI
            run_cli()
            
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n💡 Make sure you've installed the requirements:")
        print("   pip install -r requirements_simple.txt")
    except Exception as e:
        print(f"❌ Error running app: {e}")
        print("\nPlease check the error above and try again.")

if __name__ == "__main__":
    main() 