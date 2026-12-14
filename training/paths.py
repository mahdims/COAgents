"""Repository root and the inference modules' folders on sys.path (problem-independent)."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def ensure(*subs: str) -> None:
    for sub in subs:
        p = os.path.join(ROOT, sub)
        if p not in sys.path:
            sys.path.append(p)


ensure("core", "model", "")
