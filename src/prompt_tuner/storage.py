"""Local-first storage: append tuning results as JSONL plus a summary file."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .tuner import TunedResult


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_results(results: list[TunedResult], path: str | Path) -> None:
    """Append one JSON object per tuned prompt to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for result in results:
            record = result.to_dict()
            record["saved_at"] = _now_iso()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_summary(results: list[TunedResult], path: str | Path) -> None:
    """Write a human-readable summary file next to the results."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Prompt Tuner Summary",
        "=" * 40,
        f"Saved at: {_now_iso()}",
        f"Prompts tuned: {len(results)}",
        "",
    ]
    for result in results:
        lines.append(f"Prompt: {result.prompt}")
        lines.append(f"  Best variation: {result.best_variation}")
        lines.append(
            f"  Score: clarity={result.best_score.clarity}, "
            f"relevance={result.best_score.relevance}, "
            f"conciseness={result.best_score.conciseness}, "
            f"total={result.best_score.total}"
        )
        lines.append(f"  Best response: {result.best_response!r}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
