#!/usr/bin/env python3
"""Compatibility entrypoint; use ``python run.py --gui``."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from run import main as run_main
    return run_main(["--gui", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
