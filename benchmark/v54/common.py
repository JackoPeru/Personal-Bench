"""Deterministic fixtures and the existing structured scoring contract."""

import random

from benchmark.v52 import common as previous

compact = previous.compact
grade = previous.grade
reference = previous.reference


def seeded(seed, identifier, purpose="instance"):
    return random.Random(f"NOEMA/v5.4/{identifier}/{purpose}/{seed}")


def structured(*args, **kwargs):
    return {**previous.structured(*args, **kwargs), "version": "5.4"}
