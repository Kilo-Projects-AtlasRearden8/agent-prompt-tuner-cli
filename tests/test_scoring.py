"""Tests for scoring parsing and dataclasses."""

from __future__ import annotations

from prompt_tuner.scoring import Score, clamp, parse_score_json


def test_score_total_defaults_to_sum():
    score = Score(clarity=7, relevance=8, conciseness=6)
    assert score.total == 21


def test_score_total_can_be_set_explicitly():
    score = Score(clarity=1, relevance=1, conciseness=1, total=99)
    assert score.total == 99


def test_clamp_bounds():
    assert clamp(15) == 10
    assert clamp(-5) == 0
    assert clamp(5) == 5


def test_parse_score_json_plain():
    score = parse_score_json(
        '{"clarity": 8, "relevance": 6, "conciseness": 7, "notes": "clear"}'
    )
    assert score.clarity == 8
    assert score.relevance == 6
    assert score.conciseness == 7
    assert score.total == 21
    assert score.notes == "clear"


def test_parse_score_json_tolerates_wrapping_text():
    text = 'Here is the JSON: {"clarity": 10, "relevance": 10, "conciseness": 10} end.'
    score = parse_score_json(text)
    assert score.total == 30


def test_parse_score_json_missing_fields_defaults_to_zero():
    score = parse_score_json('{"clarity": 3}')
    assert score.clarity == 3
    assert score.relevance == 0
    assert score.conciseness == 0
    assert score.total == 3
