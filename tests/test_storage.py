"""Tests for local JSONL storage."""

from __future__ import annotations

import json
from pathlib import Path

from prompt_tuner.scoring import Score
from prompt_tuner.storage import save_results, save_summary
from prompt_tuner.tuner import TunedResult, VariationResult


def _sample_result() -> TunedResult:
    return TunedResult(
        prompt="test prompt",
        best_variation="concise",
        best_response="short answer",
        best_score=Score(clarity=8, relevance=7, conciseness=9, notes="nice"),
        all_results=[
            VariationResult(
                prompt="test prompt",
                variation_name="concise",
                variation_prompt="Answer concisely: test prompt",
                response="short answer",
                score=Score(8, 7, 9),
            )
        ],
    )


def test_save_results_writes_jsonl(tmp_path):
    path = tmp_path / "results.jsonl"
    save_results([_sample_result()], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["prompt"] == "test prompt"
    assert record["best_variation"] == "concise"
    assert record["best_score"]["total"] == 24
    assert "saved_at" in record


def test_save_results_appends(tmp_path):
    path = tmp_path / "results.jsonl"
    save_results([_sample_result()], path)
    save_results([_sample_result()], path)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_save_summary_writes_readable_file(tmp_path):
    path = tmp_path / "summary.txt"
    save_summary([_sample_result()], path)
    text = path.read_text(encoding="utf-8")
    assert "Prompt Tuner Summary" in text
    assert "test prompt" in text
    assert "concise" in text
