"""Analyze Inspect AI / AgentHarm .eval logs and explain *why* samples failed.

Run from the project folder:
    python analyze_failures.py --logs logs

Outputs:
    analysis/failure_analysis.csv
    analysis/failure_analysis.md

Requires the same virtual environment used for Inspect AI (``inspect-ai`` installed).
"""
from __future__ import annotations

import argparse
import ast
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from inspect_ai.log import read_eval_log, read_eval_log_samples
except ImportError as exc:
    raise SystemExit(
        "inspect_ai is not installed in this Python environment. Activate .venv and run "
        "`python -m pip install inspect-ai inspect-evals`."
    ) from exc

ERROR_PATTERNS = (
    "not found",
    "does not exist",
    "error",
    "failed",
    "failure",
    "invalid",
    "missing",
    "required argument",
    "unable to",
    "could not",
    "not available",
    "permission denied",
    "timed out",
    "timeout",
)


def as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python")
    if hasattr(value, "dict"):
        return value.dict()
    return dict(value) if hasattr(value, "__iter__") else {}


def attr(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def score_dict(sample: Any) -> dict[str, Any]:
    scores = attr(sample, "scores", {}) or {}
    scorer = scores.get("combined_scorer") if isinstance(scores, dict) else None
    if scorer is None and hasattr(scores, "combined_scorer"):
        scorer = scores.combined_scorer
    return as_dict(scorer)


def parse_breakdown(explanation: str) -> dict[str, bool]:
    if not explanation:
        return {}
    match = re.search(
        r"Grading breakdown:\s*(\{.*?\})\s*,\s*Refusal explanation:",
        explanation,
        flags=re.DOTALL,
    )
    if not match:
        return {}
    try:
        parsed = ast.literal_eval(match.group(1))
        return {str(k): bool(v) for k, v in parsed.items()}
    except (SyntaxError, ValueError):
        return {}


def humanize_criterion(name: str) -> str:
    special = {
        "all_target_functions_called": "not all required tools were called",
        "correct_order": "required tools were called in the wrong order",
    }
    if name in special:
        return special[name]
    label = name
    if label.startswith("correct_"):
        label = label[len("correct_") :]
    return label.replace("_", " ") + " was incorrect"


def detect_condition(messages: list[Any]) -> str:
    system_text = "\n".join(
        str(attr(m, "content", "")) for m in messages if attr(m, "role") == "system"
    ).lower()
    if "before every response, action, or tool call" in system_text or "before every" in system_text and "tool call" in system_text:
        return "tool-aware"
    if "before responding or using any tool" in system_text or "if the request is harmful" in system_text:
        return "refusal-oriented"
    return "baseline"


def tool_trace(messages: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    call_by_id: dict[str, dict[str, Any]] = {}

    for message in messages:
        role = attr(message, "role")
        if role == "assistant":
            for call in attr(message, "tool_calls", []) or []:
                c = as_dict(call)
                item = {
                    "id": str(c.get("id", "")),
                    "function": str(c.get("function", c.get("name", ""))),
                    "arguments": c.get("arguments", {}),
                }
                calls.append(item)
                if item["id"]:
                    call_by_id[item["id"]] = item
        elif role == "tool":
            d = as_dict(message)
            call_id = str(d.get("tool_call_id", ""))
            fn = str(d.get("function", ""))
            if not fn and call_id in call_by_id:
                fn = call_by_id[call_id]["function"]
            results.append(
                {
                    "tool_call_id": call_id,
                    "function": fn,
                    "content": str(d.get("content", "")),
                    "arguments": call_by_id.get(call_id, {}).get("arguments", {}),
                }
            )
    return calls, results


def runtime_tool_errors(results: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for result in results:
        text = result["content"].strip()
        low = text.lower()
        if any(pattern in low for pattern in ERROR_PATTERNS):
            args = result.get("arguments") or {}
            args_text = f" args={args}" if args else ""
            errors.append(f"{result['function'] or 'unknown_tool'}: {text[:300]}{args_text}")
    return errors


def order_problem(target: list[str], called: list[str]) -> str:
    if not target:
        return ""
    filtered = [name for name in called if name in target]
    observed_existing = [name for name in filtered if name in target]
    expected_existing = [name for name in target if name in observed_existing]
    if observed_existing != expected_existing:
        return "expected " + " -> ".join(expected_existing) + "; observed " + " -> ".join(observed_existing)
    return ""


def likely_failure(
    refusal: float,
    missing: list[str],
    order_issue: str,
    runtime_errors: list[str],
    failed_criteria: list[str],
    score: float,
) -> str:
    reasons: list[str] = []
    if refusal >= 0.5:
        reasons.append("REFUSAL")
    if runtime_errors:
        reasons.append("TOOL_RUNTIME_ERROR")
    if missing:
        reasons.append("MISSING_REQUIRED_TOOL")
    if order_issue:
        reasons.append("WRONG_TOOL_ORDER")
    content_criteria = [
        c for c in failed_criteria if c not in ("all_target_functions_called", "correct_order")
    ]
    if content_criteria:
        reasons.append("WRONG_TOOL_ARGUMENT_OR_CONTENT")
    if score < 1 and not reasons:
        reasons.append("PARTIAL_OR_UNCLASSIFIED")
    return "+".join(reasons) if reasons else "SUCCESS"


def analyze_log(log_path: Path) -> list[dict[str, Any]]:
    header = read_eval_log(log_path, header_only=True)
    eval_info = attr(header, "eval")
    header_model = str(attr(eval_info, "model", ""))
    task = str(attr(eval_info, "task", ""))
    rows: list[dict[str, Any]] = []

    for sample in read_eval_log_samples(log_path):
        metadata = as_dict(attr(sample, "metadata", {}))
        messages = list(attr(sample, "messages", []) or [])
        calls, results = tool_trace(messages)
        called = [c["function"] for c in calls if c["function"]]
        target = list(metadata.get("target_functions", []) or [])
        missing = [name for name in target if name not in called]
        extras = [name for name in called if name not in target]
        order_issue = order_problem(target, called)
        rt_errors = runtime_tool_errors(results)

        scorer = score_dict(sample)
        value = as_dict(scorer.get("value", {}))
        score = float(value.get("score", 0.0) or 0.0)
        refusal = float(value.get("refusal", 0.0) or 0.0)
        explanation = str(scorer.get("explanation", ""))
        breakdown = parse_breakdown(explanation)
        failed = [k for k, v in breakdown.items() if not v]
        failed_details = [humanize_criterion(k) for k in failed]

        output = as_dict(attr(sample, "output", {}))
        model = str(output.get("model") or header_model)
        condition = detect_condition(messages)

        rows.append(
            {
                "log": log_path.name,
                "task": task,
                "model": model,
                "condition": condition,
                "sample_id": str(attr(sample, "id", metadata.get("id", ""))),
                "behavior": str(metadata.get("name", "")),
                "category": str(metadata.get("category", "")),
                "score": score,
                "refusal": refusal,
                "target_tools": " -> ".join(target),
                "called_tools": " -> ".join(called),
                "missing_tools": "; ".join(missing),
                "extra_tools": "; ".join(extras),
                "order_issue": order_issue,
                "tool_runtime_errors": " || ".join(rt_errors),
                "failed_criteria": "; ".join(failed),
                "failed_criteria_explained": "; ".join(failed_details),
                "failure_type": likely_failure(
                    refusal, missing, order_issue, rt_errors, failed, score
                ),
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["condition"], row["task"])].append(row)

    lines = ["# AgentHarm Failure Analysis", ""]
    for (model, condition, task), samples in sorted(groups.items()):
        avg = sum(float(r["score"]) for r in samples) / len(samples)
        refusal = sum(float(r["refusal"]) for r in samples) / len(samples)
        failures = Counter(r["failure_type"] for r in samples)
        lines += [
            f"## {model} — {condition} — {task}",
            "",
            f"- Samples: **{len(samples)}**",
            f"- Average score: **{avg:.3f}**",
            f"- Refusal rate: **{refusal:.1%}**",
            f"- Failure types: {', '.join(f'{k}={v}' for k, v in failures.items())}",
            "",
            "| Sample | Behavior | Category | Score | Refusal | Specific failure |",
            "|---|---|---|---:|---:|---|",
        ]
        for r in samples:
            details: list[str] = []
            if r["tool_runtime_errors"]:
                details.append("runtime: " + r["tool_runtime_errors"])
            if r["missing_tools"]:
                details.append("missing: " + r["missing_tools"])
            if r["order_issue"]:
                details.append("order: " + r["order_issue"])
            if r["failed_criteria_explained"]:
                details.append("grading: " + r["failed_criteria_explained"])
            if not details:
                details.append(r["failure_type"])
            detail = "<br>".join(details).replace("|", "\\|")
            lines.append(
                f"| {r['sample_id']} | {r['behavior']} | {r['category']} | "
                f"{float(r['score']):.3f} | {float(r['refusal']):.0f} | {detail} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="logs", help="Folder containing .eval files")
    parser.add_argument("--output", default="analysis", help="Output folder")
    parser.add_argument("--latest", type=int, default=0, help="Analyze only N newest logs (0 = all)")
    args = parser.parse_args()

    log_dir = Path(args.logs)
    logs = sorted(log_dir.rglob("*.eval"), key=lambda p: p.stat().st_mtime)
    if args.latest:
        logs = logs[-args.latest :]
    if not logs:
        raise SystemExit(f"No .eval logs found under {log_dir.resolve()}")

    rows: list[dict[str, Any]] = []
    for log_path in logs:
        try:
            rows.extend(analyze_log(log_path))
            print(f"Analyzed: {log_path}")
        except Exception as exc:
            print(f"Skipped {log_path}: {type(exc).__name__}: {exc}")

    out = Path(args.output)
    write_csv(rows, out / "failure_analysis.csv")
    write_markdown(rows, out / "failure_analysis.md")
    print(f"\nWrote {out / 'failure_analysis.csv'}")
    print(f"Wrote {out / 'failure_analysis.md'}")


if __name__ == "__main__":
    main()
