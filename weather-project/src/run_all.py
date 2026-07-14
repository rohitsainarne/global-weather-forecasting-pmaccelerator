"""
run_all.py
Runs the full pipeline end-to-end in order.
Usage: python src/run_all.py
"""
import subprocess
import sys
import os

STEPS = [
    "01_data_cleaning.py",
    "02_eda.py",
    "03_anomaly_detection.py",
    "04_forecasting.py",
    "05_advanced_analysis.py",
]

def main():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    for step in STEPS:
        print(f"\n{'='*70}\nRunning {step}\n{'='*70}")
        result = subprocess.run([sys.executable, os.path.join(src_dir, step)])
        if result.returncode != 0:
            print(f"FAILED at {step}")
            sys.exit(1)
    print("\nPipeline complete. See /figures, /outputs, and /data for results.")

if __name__ == "__main__":
    main()
