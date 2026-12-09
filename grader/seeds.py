"""Private-seed support for held-out grading data.

The public repository contains every grader, so any fixed seed used by a grader can be
memorised. If the environment variable ``FORGEEVAL_PRIVATE_SEED`` is set, every grader seed
is re-derived from it, which gives a *private test split* that cannot be overfitted from the
repository alone. Without it, the published (development) seeds are used.
"""

from __future__ import annotations

import hashlib
import os


def derive_seed(base: int, label: str = "") -> int:
    secret = os.environ.get("FORGEEVAL_PRIVATE_SEED")
    if not secret:
        return base
    digest = hashlib.sha256(f"{secret}:{label}:{base}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def split_name() -> str:
    return "private" if os.environ.get("FORGEEVAL_PRIVATE_SEED") else "dev"
