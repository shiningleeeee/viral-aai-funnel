"""Backward-compatible CLI shim -> viral_aai.predict_v3."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from viral_aai.predict_v3 import main
if __name__ == "__main__":
    main()
