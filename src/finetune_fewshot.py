"""Backward-compatible CLI shim -> viral_aai.finetune_fewshot."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from viral_aai.finetune_fewshot import main
if __name__ == "__main__":
    main()
