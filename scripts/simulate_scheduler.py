#!/usr/bin/env python3
"""Compare D' priority rankings at early, mid, and late stages of a 9-hour ARC-AGI-3 run."""

from __future__ import annotations

import sys

from arc3_agent.cli import main

if __name__ == "__main__":
    for frac in (0.95, 0.50, 0.10):
        main(["simulate", "--remaining-fraction", str(frac), *sys.argv[1:]])
    sys.exit(0)
