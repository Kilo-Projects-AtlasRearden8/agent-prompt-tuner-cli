"""Tests for PromptTuner variation generation and scoring loop."""

from __future__ import annotations

from prompt_tuner.client import OpenAICompatibleClient
from prompt_tuner.tuner import DEFAULT_VARIATIONS, PromptTuner


def _canned_client(responses):
    """Build a client whose session returns canned responses in order."""

    class Session:
        def __init__(self, responses):
            self.responses = list(responses)

        def post(self, url, payload):
            return self.responses.pop(0)

    client = OpenAICompatibleClient(
        base_url="http://mock/v1",
        model="mock-model",
        session=Session(responses),
    )
    return client


SCORE_LOW = '{"clarity": 4, "relevance": 4, "conciseness": 4, "notes": "ok"}'
SCORE_HIGH = '{"clarity": 9, "relevance": 9, "conciseness": 8, "notes": "great"}'
SCORE_MID = '{"clarity": 5, "relevance": 5, "conciseness": 5, "notes": "x"}'


def test_default_variations_include_expected_templates():
    assert "original" in DEFAULT_VARIATIONS
    assert "{prompt}" in DEFAULT_VARIATIONS["original"]
    assert "concise" in DEFAULT_VARIATIONS
    assert "step-by-step" in DEFAULT_VARIATIONS


def test_add_variation_and_generate():
    client = _canned_client([])
    tuner = PromptTuner(client)
    tuner.add_variation("shout", "SHOUT: {prompt}!!")
    pairs = tuner.generate_variations("hello")
    names = [name for name, _ in pairs]
    assert "shout" in names
    assert dict(pairs)["shout"] == "SHOUT: hello!!"


def test_tune_picks_highest_scoring_variation():
    # Two variations only: gen, score, gen, score for a single prompt.
    two_variations = {
        "original": "{prompt}",
        "concise": "Answer concisely: {prompt}",
    }
    responses = [
        {"choices": [{"message": {"content": "short reply"}}]},   # gen original
        {"choices": [{"message": {"content": SCORE_LOW}}]},       # score original
        {"choices": [{"message": {"content": "a longer, clearer reply"}}]},  # gen concise
        {"choices": [{"message": {"content": SCORE_HIGH}}]},      # score concise
    ]
    client = _canned_client(responses)
    tuner = PromptTuner(
        client,
        model="mock-model",
        judge_model="judge-model",
        variations=two_variations,
    )
    results = tuner.tune(["explain prompt tuning"])

    assert len(results) == 1
    result = results[0]
    assert result.prompt == "explain prompt tuning"
    assert result.best_variation == "concise"
    assert result.best_response == "a longer, clearer reply"
    assert result.best_score.total == 26
    assert len(result.all_results) == 2


def test_tune_multiple_prompts():
    two_variations = {
        "original": "{prompt}",
        "concise": "Answer concisely: {prompt}",
    }
    responses = [
        {"choices": [{"message": {"content": f"response {i}"}}]} for i in range(4)
    ] + [
        {"choices": [{"message": {"content": SCORE_MID}}]}
        for _ in range(4)
    ]
    client = _canned_client(responses)
    tuner = PromptTuner(client, variations=two_variations)
    results = tuner.tune(["prompt one", "prompt two"])
    assert len(results) == 2
    assert [r.prompt for r in results] == ["prompt one", "prompt two"]
