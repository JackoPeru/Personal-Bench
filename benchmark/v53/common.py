"""Version and deterministic seeds for the v5.3 catalog."""

import random

from benchmark.v52 import common as previous

compact = previous.compact
grade = previous.grade
reference = previous.reference


def seeded(seed, identifier, purpose="instance"):
    return random.Random(f"NOEMA/v5.3/{identifier}/{purpose}/{seed}")


def structured(*args, **kwargs):
    return {**previous.structured(*args, **kwargs), "version": "5.3"}
