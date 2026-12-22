"""Portable JSON, CSV, HTML and optional PDF reports. No external resources."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from backend.core.scoring_runtime import runtime_provenance_attested, summarize
from backend.storage.db import Store


def _safe_csv_cell(value: Any) -> Any:
    """Keep spreadsheet applications from interpreting exported text as code."""
    if isinstance(value, str):
        leading = value.lstrip(" \t\r\n\v\f")
        if leading.startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n", "\v", "\f")):
            return "'" + value
    return value


def _safe_html_grade(value: Any) -> str:
    """Malformed historical grades must not crash HTML export or inject markup."""
    if value is None:
        return ""
    try:
        number = float(value)
        if math.isfinite(number):
            return html.escape(str(round(number, 3)))
    except (TypeError, ValueError, OverflowError):
        pass
    return html.escape(str(value))


def _seconds(value: Any) -> str:
    """Keep human-readable durations concise while retaining raw CSV/JSON values."""
    if type(value) not in (int, float) or not math.isfinite(value):
        return "Not recorded"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _json_safe(value: Any) -> Any:
    """JSON must remain consumable by strict parsers even for corrupt rows."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _score_presentation(summary: dict, manifest: dict) -> tuple[str, str, bool]:
    """Distinguish a graded-only estimate from an official capability score."""
    synthetic = bool(manifest.get("synthetic", False))
    official = bool(summary["capability_official"]) and not synthetic
    banner = "NOT OFFICIAL / SYNTHETIC" if synthetic else ("NOT OFFICIAL" if not official else "OFFICIAL")
    label = "Official capability score" if official else "Provisional graded-only score"
    return banner, label, official


def _runtime_provenance(manifest: dict) -> dict:
    """Expose the recorded runtime snapshot without rewriting historical runs."""
    complete = runtime_provenance_attested(manifest)
    return {
        "status": "recorded" if complete else "unknown",
        "source_sha256": manifest.get("runtime_source_sha256"),
        "note": None if complete else (
            "Execution provenance not attested: v2 requires SHA-256 of "
            "scoring_runtime, runner_runtime, provider_openai and sandbox_runtime. "
            "Older incomplete manifests remain readable but cannot certify comparability."
        ),
    }


def summarize_run(run: dict, results: list[dict]) -> dict:
    """A complete score is official only after the run completed.

    The pure grader summary measures the recorded rows; it cannot determine
    whether the executor has finished or is still queued, running or paused.
    Preserve its score and coverage, but never certify an unfinished run.
    """
    summary = summarize(run["manifest"], results)
    if run["status"] != "completed":
        summary["capability_official"] = False
        summary["ranking_comparable"] = False
        reasons = summary.setdefault("capability_official_reasons", [])
        if "run_not_completed" not in reasons:
            reasons.append("run_not_completed")
    return summary


def report_data(store: Store, run_id: str) -> dict:
    run = store.run(run_id)
    if run is None:
        raise KeyError(run_id)
    results = store.results(run_id)
    # Measurements are a distinct experiment with a distinct provenance. Do
    # not merge throughput or VRAM observations into capability grading.
    performance = [entry for entry in store.performance(run["model_id"])
                   if entry.get("summary", {}).get("model_config_hash") == run["manifest"].get("model_config_hash")]
    # Never export a provider API secret or internal oracle. These are model responses/diagnostics.
    result = {"software": "NOEMA-100", "software_version": "0.1.0", "run": run,
              "summary": summarize_run(run, results), "results": results,
              "runtime_provenance": _runtime_provenance(run["manifest"]),
              "performance_latest": performance[0] if performance else None,
              "note": "Synthetic mock provider results are infrastructure tests, not capability measurements." if run["manifest"].get("synthetic") else None}
    return result


def export_report(store: Store, run_id: str, fmt: str = "json") -> tuple[bytes, str]:
    data = report_data(store, run_id)
    if fmt == "json":
        return json.dumps(_json_safe(data), ensure_ascii=False, indent=2,
                          default=str, allow_nan=False).encode("utf-8"), "application/json"
    manifest = data["run"]["manifest"]
    compaction = data["summary"].get("compaction", {})
    compaction_mode = "Enabled" if manifest.get("auto_compact", False) is True else "Disabled"
    if fmt == "csv":
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        model = manifest["model"]
        fields = ["run_id", "created_at", "run_status", "model_id", "model_name", "engine", "quantization",
                  "provider_model", "hardware", "context_window", "dataset_version", "dataset_hash", "seed", "repeats",
                  "temperature", "max_tokens", "timeout", "tool_protocol", "synthetic", "capability_score",
                  "capability_official", "coverage_pct", "graded", "expected", "errors_json", "category_scores_json",
                  "performance_latest_json", "test_id", "repetition", "status", "score", "duration_seconds",
                  "ttft_seconds", "prompt_tokens", "completion_tokens", "token_source", "details_json", "response",
                  "capability_score_supported", "evaluated", "supported", "coverage_reason_json",
                  "category_breakdown_json", "reasoning_effort", "enable_thinking", "top_p", "top_k",
                  "min_p", "timeout_multiplier", "effective_tool_protocol", "parsed_from_text",
                  "runtime_provenance_status", "runtime_source_sha256_json",
                  "runtime_provenance_note", "auto_compact", "total_compactions",
                  "total_compaction_prompt_tokens", "total_compaction_completion_tokens",
                  "total_compaction_duration_seconds", "compactions", "compaction_prompt_tokens",
                  "compaction_completion_tokens", "compaction_duration_seconds"]
        writer.writerow(fields)
        context = {
            "run_id": run_id, "created_at": data["run"]["created_at"], "run_status": data["run"]["status"],
            "model_id": model.get("id"), "model_name": model.get("name"), "engine": model.get("engine"),
            "quantization": model.get("quantization"), "provider_model": model.get("provider_model"),
            "hardware": model.get("hardware"), "context_window": model.get("context_window"),
            "dataset_version": manifest.get("dataset_version"), "dataset_hash": manifest.get("dataset_hash"),
            "seed": manifest.get("seed"), "repeats": manifest.get("repeats"),
            "temperature": manifest.get("temperature"), "max_tokens": manifest.get("max_tokens"),
            "timeout": manifest.get("timeout"), "tool_protocol": manifest.get("tool_protocol"),
            "synthetic": manifest.get("synthetic"), "capability_score": data["summary"]["capability_score"],
            "capability_official": data["summary"]["capability_official"],
            "coverage_pct": data["summary"]["coverage_pct"], "graded": data["summary"]["graded"],
            "expected": data["summary"]["expected"],
            "capability_score_supported": data["summary"].get("capability_score_supported"),
            "evaluated": data["summary"].get("evaluated"),
            "supported": data["summary"].get("supported"),
            "coverage_reason_json": json.dumps(data["summary"].get("coverage_reason", {}), ensure_ascii=False),
            "category_breakdown_json": json.dumps(data["summary"].get("category_breakdown", {}), ensure_ascii=False),
            "reasoning_effort": manifest.get("reasoning_effort", "none"),
            "enable_thinking": manifest.get("enable_thinking"),
            "top_p": manifest.get("top_p"), "top_k": manifest.get("top_k"),
            "min_p": manifest.get("min_p"), "timeout_multiplier": manifest.get("timeout_multiplier", 1.0),
            "auto_compact": manifest.get("auto_compact", False),
            "total_compactions": compaction.get("count", 0),
            "total_compaction_prompt_tokens": compaction.get("prompt_tokens", 0),
            "total_compaction_completion_tokens": compaction.get("completion_tokens", 0),
            "total_compaction_duration_seconds": compaction.get("duration", 0),
            "runtime_provenance_status": data["runtime_provenance"]["status"],
            "runtime_provenance_note": data["runtime_provenance"]["note"],
            "runtime_source_sha256_json": json.dumps(
                data["runtime_provenance"]["source_sha256"], ensure_ascii=False, sort_keys=True),
            "errors_json": json.dumps(data["summary"]["errors"], ensure_ascii=False),
            "category_scores_json": json.dumps(data["summary"]["categories"], ensure_ascii=False),
            "performance_latest_json": json.dumps(data["performance_latest"], ensure_ascii=False),
        }
        for entry in data["results"]:
            metrics = entry.get("metrics") or {}
            row = {**context, **{k: entry.get(k) for k in ("test_id", "repetition", "status", "score", "prompt_tokens", "completion_tokens", "token_source", "response")},
                   "duration_seconds": entry.get("duration"), "ttft_seconds": entry.get("ttft"),
                   "details_json": json.dumps(entry.get("details", {}), ensure_ascii=False),
                   "effective_tool_protocol": metrics.get("effective_tool_protocol"),
                   "parsed_from_text": metrics.get("parsed_from_text"),
                   "compactions": metrics.get("compactions", 0),
                   "compaction_prompt_tokens": metrics.get("compaction_prompt_tokens", 0),
                   "compaction_completion_tokens": metrics.get("compaction_completion_tokens", 0),
                   "compaction_duration_seconds": metrics.get("compaction_duration", 0)}
            # Prevent CSV formula injection when spreadsheet software opens
            # arbitrary model-generated responses or model display names.
            writer.writerow(_safe_csv_cell(row.get(k)) for k in fields)
        if not data["results"]:
            writer.writerow(_safe_csv_cell(context.get(k)) for k in fields)
        return output.getvalue().encode("utf-8-sig"), "text/csv"
    if fmt == "html":
        summary = data["summary"]
        status_banner, score_label, is_official = _score_presentation(summary, data["run"]["manifest"])
        rows = "".join(
            "<tr><td>" + html.escape(str(r["test_id"])) + "</td>"
            + "<td>" + str(r["repetition"]) + "</td>"
            + "<td>" + html.escape(str(r["status"])) + "</td>"
            + "<td>" + _safe_html_grade(r["score"]) + "</td>"
            + "<td>" + str(round(r["duration"] or 0, 3)) + "</td>"
            + "<td>" + html.escape(str(r.get("metrics", {}).get("effective_tool_protocol")
                                     or r.get("metrics", {}).get("tool_protocol")
                                     or data["run"]["manifest"].get("tool_protocol", "n/a"))) + "</td>"
            + "<td>" + ("yes" if r.get("metrics", {}).get("parsed_from_text") else "no") + "</td>"
            + "<td>" + html.escape(str(r.get("metrics", {}).get("compactions", 0))) + "</td>"
            + "<td>" + html.escape(str(r.get("metrics", {}).get("compaction_prompt_tokens", 0)))
            + " / " + html.escape(str(r.get("metrics", {}).get("compaction_completion_tokens", 0))) + "</td>"
            + "<td>" + _seconds(r.get("metrics", {}).get("compaction_duration", 0)) + "</td></tr>"
            for r in data["results"]
        )
        categories = "".join(f"<tr><td>{html.escape(k)}</td><td>{'' if v['score'] is None else v['score']}</td><td>{v['count']}/{v['expected']}</td></tr>" for k, v in summary["categories"].items())
        breakdown_headers = ("graded", "wrong", "truncated", "timeout", "unsupported", "context",
                             "format", "invalid_grade_score", "provider_error", "evaluated", "supported")
        breakdown_table = "<table><thead><tr><th>Category</th>" + "".join(
            f"<th>{html.escape(key)}</th>" for key in breakdown_headers
        ) + "</tr></thead><tbody>" + "".join(
            "<tr><td>" + html.escape(cat) + "</td>" + "".join(
                f"<td>{int(values.get(key, 0))}</td>" for key in breakdown_headers
            ) + "</tr>" for cat, values in summary.get("category_breakdown", {}).items()
        ) + "</tbody></table>"
        coverage_reason = html.escape(json.dumps(summary.get("coverage_reason", {}),
                                                 ensure_ascii=False, sort_keys=True))
        official_reasons = html.escape(", ".join(summary.get("capability_official_reasons", [])) or "none")
        supported_line = ("<p><strong>Supported-only score: "
                          + html.escape(str(summary.get("capability_score_supported")))
                          + "/100</strong> · Evaluated "
                          + str(summary.get("evaluated", 0)) + "/"
                          + str(summary.get("supported", 0))
                          + " supported attempts. Reasons: " + coverage_reason + ".</p>"
                          + "<p>Eligible for dataset/runtime-matched ranking: "
                          + ("yes" if summary.get("ranking_comparable") else "no")
                          + " (" + official_reasons + ")</p>")
        category_bars = "".join(
            f'<div class="chart-row"><span>{html.escape(name)}</span><div class="chart-track"><div class="chart-bar" style="width:{max(0,min(100,float(values["score"] or 0))):.2f}%"></div></div><strong>{"N/A" if values["score"] is None else values["score"]}</strong></div>'
            for name, values in summary["categories"].items()
        )
        model = data["run"]["manifest"].get("model", {})
        payload = json.dumps({"run": data["run"], "summary": summary}, ensure_ascii=False).replace("<", "\\u003c")
        provenance = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in {
            "Model ID": model.get("id"), "Provider model": model.get("provider_model"),
            "Engine": model.get("engine"), "Quantization": model.get("quantization"),
            "Hardware": model.get("hardware"), "Context window": model.get("context_window"),
            "Timestamp": data["run"]["created_at"], "Seed": data["run"]["manifest"].get("seed"),
            "Repeats": data["run"]["manifest"].get("repeats"),
            "Dataset SHA-256": data["run"]["manifest"].get("dataset_hash"),
            "Runtime provenance": data["runtime_provenance"]["status"],
            "Runtime provenance details": data["runtime_provenance"]["note"] or "Four source hashes recorded",
            "Runtime source SHA-256": json.dumps(data["runtime_provenance"]["source_sha256"],
                                               ensure_ascii=False, sort_keys=True),
            "Run status": data["run"]["status"], "Evaluation errors": summary["errors"],
            "Tool protocol": data["run"]["manifest"].get("tool_protocol", "native"),
            "Reasoning effort": data["run"]["manifest"].get("reasoning_effort", "none"),
            "Enable thinking": data["run"]["manifest"].get("enable_thinking"),
            "Sampling top_p": data["run"]["manifest"].get("top_p"),
            "Sampling top_k": data["run"]["manifest"].get("top_k"),
            "Sampling min_p": data["run"]["manifest"].get("min_p"),
            "Per-test timeout multiplier": data["run"]["manifest"].get("timeout_multiplier", 1.0),
            "Automatic context compaction": compaction_mode,
            "Compactions": compaction.get("count", 0),
            "Compaction prompt / completion tokens": f"{compaction.get('prompt_tokens', 0)} / {compaction.get('completion_tokens', 0)}",
            "Compaction seconds": _seconds(compaction.get("duration", 0)),
        }.items())
        perf = data["performance_latest"]
        performance_section = "<p>No separately measured performance suite is stored for this model.</p>"
        if perf:
            performance_section = "<pre>" + html.escape(json.dumps(perf, ensure_ascii=False, indent=2)) + "</pre>"
        page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NOEMA-100 / {html.escape(run_id)}</title><style>body{{background:#0b1020;color:#e5e9f2;font:15px system-ui;margin:0 auto;max-width:1050px;padding:40px}}h1{{font-size:28px}}p{{color:#a8b2c5}}table{{border-collapse:collapse;width:100%;margin:24px 0}}td,th{{border-bottom:1px solid #344157;padding:10px;text-align:left}}.panel{{background:#161f31;border-radius:12px;padding:22px;margin:20px 0}}.number{{font-size:36px;font-weight:700}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}th{{width:30%}}.chart-row{{display:flex;align-items:center;gap:1rem;margin:.65rem 0}}.chart-row span{{width:155px}}.chart-row strong{{min-width:55px;text-align:right}}.chart-track{{flex:1;background:#28354a;border-radius:5px;overflow:hidden;height:15px}}.chart-bar{{height:100%;background:#58ceb6}}@media print{{body{{background:white;color:#161f31}}.panel{{background:#f4f5f7}}}}</style><h1>NOEMA-100 / benchmark report</h1><p>Run {html.escape(run_id)} | Dataset {html.escape(str(data['run']['manifest']['dataset_version']))} | Model {html.escape(str(model.get('name')))}</p><div class="panel"><div class="number">{summary['capability_score'] if summary['capability_score'] is not None else 'N/A'} / 100</div><p>Coverage {summary['coverage_pct']}% • {'Official complete' if summary['capability_official'] else 'Partial / not official'} • {'Synthetic mock' if data['run']['manifest']['synthetic'] else 'Live provider'}</p></div><h2>Category distribution</h2><div role="img" aria-label="Category capability scores">{category_bars}</div><table><tr><th>Category</th><th>Score /100</th><th>Tests scored</th></tr>{categories}</table><h2>Individual attempts</h2><table><tr><th>Test</th><th>Repeat</th><th>Status</th><th>Score</th><th>Seconds</th><th>Effective tool protocol</th><th>Parsed from text</th></tr>{rows}</table><h2>Configuration and provenance</h2><table>{provenance}</table><h2>Performance (separate suite)</h2>{performance_section}<h2>Manifest</h2><pre id="manifest"></pre><script>const report={payload};document.getElementById('manifest').textContent=JSON.stringify(report.run.manifest,null,2)</script></html>'''
        # Put the qualification before the large numerical score, so a partial
        # or synthetic run cannot be mistaken for an official 100-point result.
        status_style = "#b54b61" if not is_official else "#168570"
        score_heading = (
            f'<div role="status" style="border-left:6px solid {status_style};'
            f'padding:12px 16px;font-size:22px;font-weight:800">'
            f'{html.escape(status_banner)}</div>'
            f'<p style="font-weight:700">{html.escape(score_label)}'
            f' — Coverage {summary["coverage_pct"]}%'
            f' — Official {str(is_official).lower()}</p>'
        )
        page = page.replace('<div class="panel"><div class="number">',
                            f'<div class="panel">{score_heading}{supported_line}<div class="number">', 1)
        page = page.replace("<h2>Individual attempts</h2>",
                            "<h2>Coverage and non-evaluation reasons by category</h2>"
                            + breakdown_table + "<h2>Individual attempts</h2>", 1)
        page = page.replace("<th>Parsed from text</th></tr>",
                            "<th>Parsed from text</th><th>Compactions</th><th>Compaction tokens in / out</th>"
                            "<th>Compaction seconds</th></tr>", 1)
        return page.encode("utf-8"), "text/html"
    if fmt == "pdf":
        try:
            from reportlab.pdfgen import canvas
            from reportlab.lib.utils import simpleSplit
        except ImportError as exc:
            raise RuntimeError("Optional reportlab package required for PDF") from exc
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=(595, 842))
        c.setTitle("NOEMA-100 benchmark report")
        status_banner, score_label, is_official = _score_presentation(data["summary"], manifest)
        model = manifest.get("model", {})
        lines = ["NOEMA-100 | Private benchmark report", status_banner,
                 f"{score_label}: {data['summary']['capability_score']}/100",
                 f"Coverage: {data['summary']['coverage_pct']}% "
                 f"({data['summary']['graded']}/{data['summary']['expected']} graded) "
                 f"| Official: {str(is_official).lower()}",
                 f"Run: {run_id}",
                 f"Created at (UTC): {data['run']['created_at']}", f"Run status: {data['run']['status']}",
                 f"Model: {model.get('name')}  ID: {model.get('id')}",
                 f"Provider model ID: {model.get('provider_model')}",
                 f"Engine: {model.get('engine')}  Quantization: {model.get('quantization')}",
                 f"Hardware: {model.get('hardware')}  Context: {model.get('context_window')}",
                 f"Dataset: v{manifest.get('dataset_version')}  Seed: {manifest.get('seed')}  Repeats: {manifest.get('repeats')}",
                 f"Dataset SHA256: {manifest.get('dataset_hash')}",
                 f"Runtime provenance: {data['runtime_provenance']['status']}",
                 f"Runtime provenance details: {data['runtime_provenance']['note'] or 'Four source hashes recorded'}",
                 "Runtime source SHA256: " + json.dumps(
                     data["runtime_provenance"]["source_sha256"], ensure_ascii=False, sort_keys=True),
                 f"Temperature: {manifest.get('temperature')}  Token budget: {manifest.get('max_tokens')}",
                 f"Timeout: {manifest.get('timeout')}  Tools: {manifest.get('tool_protocol')}",
                 f"Graded: {data['summary']['graded']}/{data['summary']['expected']}",
                 f"Supported-only score: {data['summary'].get('capability_score_supported')}/100",
                 f"Evaluated / supported: {data['summary'].get('evaluated')} / {data['summary'].get('supported')}",
                 f"Reasoning: {manifest.get('reasoning_effort', 'none')}  Thinking: {manifest.get('enable_thinking')}",
                 f"Sampling: top_p={manifest.get('top_p')} top_k={manifest.get('top_k')} min_p={manifest.get('min_p')}",
                 f"Timeout multiplier: {manifest.get('timeout_multiplier', 1.0)}",
                 f"Automatic context compaction: {compaction_mode}  Count: {compaction.get('count', 0)}",
                 f"Compaction tokens in / out: {compaction.get('prompt_tokens', 0)} / {compaction.get('completion_tokens', 0)}"
                 f"  Seconds: {_seconds(compaction.get('duration', 0))}",
                 f"Coverage reasons: {data['summary'].get('coverage_reason', {})}",
                 f"Eligible for dataset/runtime-matched ranking: {data['summary'].get('ranking_comparable')}",
                 f"Official: {data['summary']['capability_official']}  Synthetic: {manifest.get('synthetic')}",
                 f"Errors: {data['summary']['errors']}", "", "Per-category capability"]
        lines.extend(f"{name}: {stats['score']}/100" for name, stats in data["summary"]["categories"].items())
        lines += ["", "Per-category non-evaluation reasons"]
        for category, stats in data["summary"].get("category_breakdown", {}).items():
            lines.append(f"{category}: graded={stats.get('graded',0)} wrong={stats.get('wrong',0)} "
                         f"truncated={stats.get('truncated',0)} timeout={stats.get('timeout',0)} "
                         f"unsupported={stats.get('unsupported',0)} context={stats.get('context',0)} "
                         f"format={stats.get('format',0)} invalid_grade_score={stats.get('invalid_grade_score',0)} "
                         f"evaluated={stats.get('evaluated',0)} "
                         f"supported={stats.get('supported',0)}")
        perf = data["performance_latest"]
        lines.extend(["", "Performance (independent experiment)"])
        if perf:
            for level in perf.get("summary", {}).get("levels", []):
                lines.append(f"N={level.get('concurrency')} aggregate output tok/s={level.get('aggregate_output_tps')}  TTFT={level.get('mean_ttft')}  requests/s={level.get('requests_per_second')}")
            lines.append(f"Hardware: {perf.get('summary', {}).get('hardware')}")
        else:
            lines.append("No matching performance suite measured for this model configuration")
        lines += ["", "Per-test result"]
        for r in data["results"]:
            metrics = r.get("metrics") or {}
            lines.append(f"{r['test_id']} #{r['repetition']+1}: {r['status']} {r['score']}  "
                         f"Compactions={metrics.get('compactions', 0)}  "
                         f"Tokens in/out={metrics.get('compaction_prompt_tokens', 0)}/{metrics.get('compaction_completion_tokens', 0)}  "
                         f"Seconds={_seconds(metrics.get('compaction_duration', 0))}")
        y = 800
        for line in lines:
            safe_line = str(line).encode("latin-1", errors="replace").decode("latin-1")
            prominent = line == status_banner
            font = "Helvetica-Bold" if prominent else "Helvetica"
            size = 15 if prominent else 9
            for part in simpleSplit(safe_line, font, size, 510) or [""]:
                if y < 48:
                    c.showPage()
                    y = 800
                c.setFont(font, size)
                c.drawString(40, y, part)
                y -= 24 if prominent else 15
        c.save()
        return buffer.getvalue(), "application/pdf"
    raise ValueError("Supported formats: json, csv, html, pdf")


def save_report(store: Store, run_id: str, fmt: str = "json", folder: str | Path | None = None) -> Path:
    # The normal layout is <NOEMA_HOME>/data/noema.sqlite3, but explicit
    # Store(path) callers may place their database directly in a private
    # directory. Keep default exports inside the same selected workspace.
    if folder is not None:
        root = Path(folder)
    elif store.path.parent.name == "data":
        root = store.path.parent.parent / "reports"
    else:
        root = store.path.parent / "reports"
    payload, _ = export_report(store, run_id, fmt)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"NOEMA-{run_id}.{fmt}"
    temporary: Path | None = None
    try:
        # The temporary file must share the target's directory/filesystem so
        # os.replace can publish a complete report in a single atomic step.
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp",
            dir=root, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
