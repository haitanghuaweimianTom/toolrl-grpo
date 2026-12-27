"""Compatibility entrypoint: python scripts/toolrl_ctl.py <command> ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolrl.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
