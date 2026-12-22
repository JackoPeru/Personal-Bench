"""NOEMA-100 command line frontend. Uses the exact API engine and scoring code."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys

from backend.core.catalog import MODULES, catalog_hash, category_from_suite, generate_catalog, grade_case, public_case, reference_answer, source_hashes
from backend.core.runner_runtime import BenchmarkRunner
from backend.core.resource_lock import resource_lease
from backend.core.scoring_runtime import compare_manifests
from backend.metrics.performance import measure
from backend.reporting import save_report, summarize_run
from backend.storage.db import Store


def validate(seed: int) -> dict:
    cases = generate_catalog(seed)
    categories = {}
    failures = []
    statuses = {}
    for case in cases:
        category = case["category"]
        categories[category] = categories.get(category, 0) + 1
        try:
            reference = reference_answer(case)
            answer = grade_case(case, reference)
            negative = grade_case(case, "NOEMA_INVALID_SENTINEL_3A61")
            statuses[case["id"]] = {"reference": answer["status"], "reference_score": answer.get("score"),
                                   "negative": negative["status"], "negative_score": negative.get("score")}
            if answer["status"] not in {"graded", "unsupported"} or (answer["status"] == "graded" and answer["score"] != 1):
                failures.append(f"{case['id']}: reference failed: {answer['status']} score={answer['score']}")
            if negative["score"] == 1:
                failures.append(f"{case['id']}: deliberately invalid response scored 1")
            if answer["status"] == "benchmark_error" or negative["status"] == "benchmark_error":
                failures.append(f"{case['id']}: grader returned benchmark_error")
        except Exception as exc:
            failures.append(f"{case['id']}: {type(exc).__name__}: {exc}")
    return {"test_count": len(cases), "unique_ids": len({x["id"] for x in cases}), "category_counts": categories,
            "dataset_hash": catalog_hash(seed), "grader_source_sha256": source_hashes(), "failures": failures,
            "reference_verified": sum(v["reference"] == "graded" and v["reference_score"] == 1 for v in statuses.values()),
            "reference_unsupported": [test_id for test_id, s in statuses.items() if s["reference"] == "unsupported"],
            "validation_status": "failed" if failures else "partial" if any(s["reference"] == "unsupported" for s in statuses.values()) else "complete",
            "details": statuses}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="noema", description="NOEMA-100 private local AI benchmark")
    p.add_argument("--results-dir", help="Results directory (defaults to the project root)")
    p.add_argument("--json", action="store_true", help="Machine-readable output")
    commands = p.add_subparsers(dest="command", required=True)
    x = commands.add_parser("validate", help="Check dataset/oracles, reference and wrong responses")
    x.add_argument("--seed", type=int, default=100)
    x = commands.add_parser("list", help="List the 100 private test descriptions")
    x.add_argument("--seed", type=int, default=100)
    x.add_argument("--suite", default="full")
    x.add_argument("--show-prompt", action="store_true")
    x = commands.add_parser("models", help="List or configure provider endpoints")
    x.add_argument("--add", action="store_true")
    x.add_argument("--id")
    x.add_argument("--name")
    x.add_argument("--base-url", default="http://127.0.0.1:5000/v1")
    x.add_argument("--provider-model")
    x.add_argument("--family", default="")
    x.add_argument("--parameters", default="")
    x.add_argument("--quantization", default="")
    x.add_argument("--engine", default="OpenAI-compatible")
    x.add_argument("--context-window", type=int, default=32768)
    x.add_argument("--hardware", default="")
    x.add_argument("--tool-protocol", choices=["native", "json"], default="native")
    x.add_argument("--temperature", type=float)
    x.add_argument("--top-p", type=float)
    x.add_argument("--top-k", type=int)
    x.add_argument("--min-p", type=float)
    x.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"])
    x.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    x.add_argument("--api-key")
    x = commands.add_parser("run", help="Run a capability suite")
    x.add_argument("--model", help="Configured model UUID, required unless --resume is used")
    x.add_argument("--resume", metavar="RUN_ID", help="Resume existing run with only missing repetitions")
    x.add_argument("--suite", default="full")
    x.add_argument("--test-id", dest="test_ids", action="append", help="Run selected ID(s) only")
    x.add_argument("--repeats", type=int, default=1)
    x.add_argument("--seed", type=int, default=100)
    x.add_argument("--temperature", type=float)
    x.add_argument("--max-tokens", type=int)
    x.add_argument("--timeout", type=float)
    x.add_argument("--timeout-multiplier", type=float, default=1.0)
    x.add_argument("--auto-compact", action=argparse.BooleanOptionalAction, default=None,
                   help="Automatically compact context (default: enabled)")
    x.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"])
    x.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    x.add_argument("--top-p", type=float)
    x.add_argument("--top-k", type=int)
    x.add_argument("--min-p", type=float)
    x = commands.add_parser("compare", help="Compare two completed or partial runs")
    x.add_argument("run_a")
    x.add_argument("run_b")
    x = commands.add_parser("report", help="Export a run")
    x.add_argument("run_id")
    x.add_argument("--format", choices=["json", "csv", "html", "pdf"], default="html")
    x.add_argument("--output-dir")
    x = commands.add_parser("serve", help="Launch local dashboard and REST API")
    x.add_argument("--host", default="127.0.0.1")
    x.add_argument("--port", type=int, default=8765)
    x = commands.add_parser("performance", help="Measure streaming latency and aggregate throughput")
    x.add_argument("--model", required=True)
    x.add_argument("--concurrency", type=int, action="append", dest="concurrencies")
    x.add_argument("--output-tokens", type=int, default=128)
    x.add_argument("--prompt-size", type=int, default=512)
    x.add_argument("--timeout", type=float, default=120)
    x.add_argument("--no-hardware", action="store_true")
    x = commands.add_parser("history", help="List past benchmark runs")
    x.add_argument("--limit", type=int, default=50)
    return p


def _emit(value, as_json: bool = False) -> None:
    if as_json or not isinstance(value, str):
        print(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    else:
        print(value)


async def _execute(args, store: Store):
    if args.command == "run":
        runner = BenchmarkRunner(store)
        if args.resume:
            if args.model:
                raise ValueError("--resume uses the frozen model manifest; omit --model")
            if args.auto_compact is not None:
                raise ValueError("--resume uses the frozen compaction setting; omit --auto-compact/--no-auto-compact")
            # A SIGKILL cannot publish 'interrupted'. Acquire the global lease
            # before reconciling so an active executor is never misclassified.
            # Unlike runner.start(), this direct path does not enqueue unrelated
            # queued runs or modify any persisted result rows.
            async with resource_lease():
                store.mark_interrupted()
                resumed, _ = store.resume_if_stopped(args.resume)
                if not resumed:
                    raise ValueError("Run cannot resume from its current state")
            await runner._execute(args.resume)
            run = store.run(args.resume)
        else:
            if not args.model:
                raise ValueError("--model is required unless --resume is specified")
            run = await runner.execute_direct(
                args.model, suite=args.suite, seed=args.seed, test_ids=args.test_ids,
                repeats=args.repeats, temperature=args.temperature, max_tokens=args.max_tokens,
                timeout=args.timeout, timeout_multiplier=args.timeout_multiplier,
                auto_compact=True if args.auto_compact is None else args.auto_compact,
                reasoning_effort=args.reasoning_effort, enable_thinking=args.enable_thinking,
                top_p=args.top_p, top_k=args.top_k, min_p=args.min_p,
            )
        result = {"run_id": run["id"], "status": run["status"], "summary": summarize_run(run, store.results(run["id"]))}
        if run["status"] == "completed":
            target = store.path.parent.parent / "reports"
            result["report_json"] = str(save_report(store, run["id"], "json", target))
            result["report_html"] = str(save_report(store, run["id"], "html", target))
        return result
    if args.command == "performance":
        model = store.model(args.model)
        if model is None:
            raise ValueError("Unknown model")
        config = {"concurrencies": args.concurrencies or [1, 2, 4, 8], "output_tokens": args.output_tokens,
                  "prompt_size": args.prompt_size, "timeout": args.timeout, "capture_hardware": not args.no_hardware}
        async with resource_lease():
            data = await measure(model, **config)
        return store.save_performance(args.model, config, data)
    raise ValueError("Unknown async command")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.command == "serve":
        import uvicorn
        from backend.api.app import create_app
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            print("NOEMA server access is restricted to loopback; remote binding requires a separate authenticated reverse proxy.", file=sys.stderr)
            return 1
        db_path = Path(args.results_dir) / "data" / "noema.sqlite3" if args.results_dir else None
        uvicorn.run(create_app(db_path), host=args.host, port=args.port, access_log=False)
        return 0
    if args.command == "validate":
        data = validate(args.seed)
        _emit(data if args.json else {k: v for k, v in data.items() if k != "details"}, args.json)
        return 1 if data["failures"] or data["test_count"] != 100 else 2 if data["reference_unsupported"] else 0
    if args.command == "list":
        selected = [public_case(c, args.show_prompt) for c in generate_catalog(args.seed)]
        category = category_from_suite(args.suite)
        if category == "coding":
            selected = [c for c in selected if c["category"] in {"programming", "debugging"}]
        elif category:
            selected = [c for c in selected if c["category"] == category]
        _emit(selected, args.json)
        return 0
    db_path = Path(args.results_dir) / "data" / "noema.sqlite3" if args.results_dir else None
    store = Store(db_path)
    try:
        if args.command == "models":
            if args.add:
                if not args.name:
                    raise ValueError("--name is required with --add")
                model = {"id": args.id, "name": args.name, "base_url": args.base_url,
                         "provider_model": args.provider_model or args.name, "family": args.family,
                         "parameters": args.parameters, "quantization": args.quantization,
                         "engine": args.engine, "context_window": args.context_window,
                         "hardware": args.hardware, "tool_protocol": args.tool_protocol, "api_key": args.api_key,
                         "temperature": args.temperature,
                         "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
                         "reasoning_effort": args.reasoning_effort, "enable_thinking": args.enable_thinking}
                stored = store.put_model(model)
                _emit({k: v for k, v in stored.items() if k != "api_key"}, args.json)
            else:
                _emit([{k: v for k, v in m.items() if k != "api_key"} for m in store.models()], args.json)
        elif args.command == "history":
            _emit([{**run, "summary": summarize_run(run, store.results(run["id"]))}
                   for run in store.runs(args.limit)], args.json)
        elif args.command in ("run", "performance"):
            _emit(asyncio.run(_execute(args, store)), args.json)
        elif args.command == "report":
            folder = args.output_dir or store.path.parent.parent / "reports"
            _emit(str(save_report(store, args.run_id, args.format, folder)), args.json)
        elif args.command == "compare":
            a, b = store.run(args.run_a), store.run(args.run_b)
            if not a or not b:
                raise ValueError("Run not found")
            _emit({"compatibility": compare_manifests(a["manifest"], b["manifest"]),
                   "a": summarize_run(a, store.results(a["id"])),
                   "b": summarize_run(b, store.results(b["id"]))}, args.json)
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"NOEMA error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
