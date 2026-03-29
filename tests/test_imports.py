
import sys
import os

# Add current directory to path so we can import pipeline
sys.path.append(os.getcwd())

try:
    import main
    from pipeline import io, render, ai, legend, topology, matching, output, verify, cluster
    print("Successfully imported all modules.")
except ImportError as e:
    print(f"Import failed: {e}")
    sys.exit(1)
