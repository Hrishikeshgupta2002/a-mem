#!/usr/bin/env python3
"""
Hybrid Memory Experiment Runner

Quick script to run the full experiment with clean state.

Usage:
    python run_experiment.py [--clean]
    
Options:
    --clean     Remove existing state before running
"""

import os
import sys
import shutil
import argparse


def clean_state():
    """Remove existing experiment state."""
    dirs_to_clean = ['user_states', '.chroma', 'chroma_db', 'notes']
    
    for dir_name in dirs_to_clean:
        dir_path = os.path.join(os.path.dirname(__file__), dir_name)
        if os.path.exists(dir_path):
            print(f"🧹 Cleaning {dir_name}/...")
            shutil.rmtree(dir_path)
    
    print("✅ State cleaned\n")


def run_experiment():
    """Run the experiment."""
    print("="*60)
    print("🧠 HYBRID MEMORY REPLACEMENT EXPERIMENT")
    print("="*60)
    print()
    
    # Import and run
    from tests.experiment_runner import ExperimentRunner
    
    runner = ExperimentRunner()
    
    success_a = runner.run_scenario_a()
    success_b = runner.run_scenario_b()
    success_c = runner.run_scenario_c()
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Scenario A (Constraint Persistence): {'✅ PASS' if success_a else '❌ FAIL'}")
    print(f"Scenario B (Memory Reuse):           {'✅ PASS' if success_b else '❌ FAIL'}")
    print(f"Scenario C (Long-horizon Stability): {'✅ PASS' if success_c else '❌ FAIL'}")
    
    if success_a and success_b and success_c:
        print("\n🎉 OVERALL STATUS: PASS (Hybrid System is a viable replacement)")
        return 0
    else:
        print("\n⚠️ OVERALL STATUS: FAIL")
        return 1


def main():
    parser = argparse.ArgumentParser(description='Run the Hybrid Memory Experiment')
    parser.add_argument('--clean', action='store_true', 
                        help='Clean existing state before running')
    args = parser.parse_args()
    
    if args.clean:
        clean_state()
    
    sys.exit(run_experiment())


if __name__ == "__main__":
    main()
