#!/usr/bin/env python3
"""
Run the Generic Memory Agent App
This script initializes the agent and starts the interactive chat.
"""

import os
import sys
import logging
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

def setup_environment():
    """Setup environment and check dependencies"""
    print("🔧 Setting up A-MEM Agent...")
    
    print("🚀 Initializing app...")

def main():
    """Main function to run the app"""
    try:
        setup_environment()
        
        # Import and run the app
        from agent_app import AmemAgent, run_cli
        
        print("\n" + "="*60)
        print("🧠 A-MEM AGENT")
        print("Memory Systems: Zettelkasten + A-MEM")
        print("Powered by Ollama (gpt-oss:20b-cloud)")
        print("="*60)
        
        # Run interactive CLI
        run_cli()
            
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\n💡 Make sure you've installed the requirements:")
        print("   pip install -r requirements.txt")
    except Exception as e:
        print(f"❌ Error running app: {e}")
        print("\nPlease check the error above and try again.")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 