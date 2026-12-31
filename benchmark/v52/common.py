"""Shared public contracts and strict structured scoring for v5.2."""

import json
import random

from benchmark import reasoning


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def seeded(seed, identifier, purpose="instance"):
    return random.Random(f"NOEMA/v5.2/full/{identifier}/{purpose}/{seed}")


def structured(
    identifier, category, seed, title, family, rules, data, answer, *, max_tokens=15000, timeout=600, metadata=None
):
    prompt = (
        f"{title}\n\n{rules}\n\nInput (JSON)\n{compact(data)}"
        '\n\nReturn one JSON object with the key "answer" containing the requested fields.'
    )
    return {
        "id": identifier,
        "category": category,
        "version": "5.2",
        "seed": seed,
        "title": title,
        "difficulty": "expert",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "timeout": timeout,
        "metadata": {"task_type": "full_frontier", "family": family, **(metadata or {})},
        "_answer": json.loads(compact(answer)),
    }


def reference(case):
    return reasoning.reference({**case, "category": "reasoning"})


def grade(case, response):
    return reasoning.grade({**case, "category": "reasoning"}, response)
