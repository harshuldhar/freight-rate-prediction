"""Convenience entry point: python run.py [--skip-backtest]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from freight.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
