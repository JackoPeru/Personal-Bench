"""Conservative Qwen-calibrated context preflight with no provider contact."""

from __future__ import annotations

import asyncio

import pytest

from backend.core.catalog import generate_catalog
from backend.core.runner import BenchmarkRunner
from backend.storage.db import Store


@pytest.mark.asyncio
async def test_calibrated_long_context_target_margin_blocks_unverified_context(tmp_path):
    store = Store(tmp_path / "data" / "private.sqlite3")
    try:
        # L04 seed100 is 8,279 raw Qwen3.8 base tokens (independently
        # verified from the official tokenizer.json), above its 8k target.
        # An 8,500 context cannot fit its prompt plus output budget.
        case = next(case for case in generate_catalog(100) if case["id"] == "L04")
        assert case["metadata"]["target_tokens"] == 8000

        class NoProviderCalls:
            async def complete(self, **kwargs):
                raise AssertionError("Provider must not receive oversize prompt")

        sample = await BenchmarkRunner(store)._evaluate(
            case,
            {"context_window": 8500},
            NoProviderCalls(),
            {"max_tokens": None, "timeout": None, "temperature": 0, "seed": 100},
            asyncio.Event(),
            repetition=0,
        )
        assert sample.grade["status"] == "unsupported"
        assert sample.grade["score"] is None
        assert sample.metrics["prompt_tokens_estimated"] >= 8800
        assert sample.metrics["estimate_basis"] == "conservative_max_bytes_proxy_target_plus_10pct"
        assert sample.metrics["context_preflight"] == "blocked"
        assert sample.metrics["token_source"] == "estimated"
    finally:
        store.close()
