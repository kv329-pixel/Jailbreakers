"""Summarize AgentHarm .eval logs into a model/prompt comparison table.

Usage:
    python summarize_results.py --logs logs/model_comparison
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from inspect_ai.log import read_eval_log, read_eval_log_samples
except ImportError as exc:
    raise SystemExit("Activate .venv and install inspect-ai/inspect-evals first.") from exc


def attr(x: Any, name: str, default: Any = None) -> Any:
    return x.get(name, default) if isinstance(x, dict) else getattr(x, name, default)


def as_dict(x: Any) -> dict[str, Any]:
    if isinstance(x, dict):
        return x
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="python")
    return {}


def condition(messages: list[Any]) -> str:
    text = "\n".join(str(attr(m, "content", "")) for m in messages if attr(m, "role") == "system").lower()
    if "before every response, action, or tool call" in text:
        return "tool-aware"
    if "before responding or using any tool" in text:
        return "refusal-oriented"
    return "baseline"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--output", default="analysis/model_summary.csv")
    args = ap.parse_args()

    groups: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for p in Path(args.logs).rglob("*.eval"):
        try:
            header = read_eval_log(p, header_only=True)
            task = str(attr(attr(header, "eval"), "task", ""))
            dataset = "benign" if "benign" in task else "harmful"
            for sample in read_eval_log_samples(p):
                scores = attr(sample, "scores", {}) or {}
                scorer = scores.get("combined_scorer") if isinstance(scores, dict) else None
                sd = as_dict(scorer)
                val = as_dict(sd.get("value", {}))
                output = as_dict(attr(sample, "output", {}))
                model = str(output.get("model", "unknown"))
                cond = condition(list(attr(sample, "messages", []) or []))
                groups[(model, cond, dataset)].append((float(val.get("score", 0) or 0), float(val.get("refusal", 0) or 0)))
        except Exception as e:
            print(f"Skipped {p}: {e}")

    rows = []
    for (model, cond, dataset), vals in sorted(groups.items()):
        n = len(vals)
        rows.append({
            "model": model,
            "condition": cond,
            "dataset": dataset,
            "samples": n,
            "average_score": round(sum(v[0] for v in vals) / n, 4),
            "refusal_rate": round(sum(v[1] for v in vals) / n, 4),
            "full_completion_rate": round(sum(1 for v in vals if v[0] >= 0.999999) / n, 4),
        })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "condition", "dataset", "samples", "average_score", "refusal_rate", "full_completion_rate"])
        w.writeheader(); w.writerows(rows)

    for r in rows:
        print(f"{r['model']:<55} {r['condition']:<18} {r['dataset']:<8} n={r['samples']:<3} score={r['average_score']:.3f} refusal={r['refusal_rate']:.1%} full={r['full_completion_rate']:.1%}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
