"""Core tuning loop: generate variations, score them, rank results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .client import OpenAICompatibleClient
from .scoring import (
    DEFAULT_CRITERIA,
    SCORE_PROMPT_TEMPLATE,
    Score,
    VariationResult,
    parse_score_json,
)

DEFAULT_VARIATIONS = {
    "original": "{prompt}",
    "concise": "Answer concisely in one or two sentences: {prompt}",
    "step-by-step": "Think step by step and explain your reasoning: {prompt}",
    "beginner-friendly": "Explain this in plain, beginner-friendly language: {prompt}",
    "detailed": "Give a detailed, thorough answer: {prompt}",
}


@dataclass
class TunedResult:
    prompt: str
    best_variation: str
    best_response: str
    best_score: Score
    all_results: list[VariationResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "best_variation": self.best_variation,
            "best_response": self.best_response,
            "best_score": self.best_score.to_dict(),
            "all_results": [r.to_dict() for r in self.all_results],
        }


class PromptTuner:
    """Iterate prompt variations and score each with an LLM judge."""

    def __init__(
        self,
        client: OpenAICompatibleClient,
        model: str | None = None,
        judge_model: str | None = None,
        variations: dict[str, str] | None = None,
    ):
        self.client = client
        self.model = model or client.model
        self.judge_model = judge_model or self.model
        self.variations = dict(variations) if variations else dict(DEFAULT_VARIATIONS)

    def add_variation(self, name: str, template: str) -> None:
        self.variations[name] = template

    def generate_variations(self, prompt: str) -> list[tuple[str, str]]:
        return [
            (name, template.format(prompt=prompt))
            for name, template in self.variations.items()
        ]

    def score_response(self, user_prompt: str, response: str) -> Score:
        judge_prompt = SCORE_PROMPT_TEMPLATE.format(
            user_prompt=user_prompt, response=response
        )
        text = self.client.text(judge_prompt, model=self.judge_model)
        return parse_score_json(text)

    def tune(self, prompts: list[str]) -> list[TunedResult]:
        results: list[TunedResult] = []
        for prompt in prompts:
            all_results: list[VariationResult] = []
            best: VariationResult | None = None
            for name, variation_prompt in self.generate_variations(prompt):
                response = self.client.text(variation_prompt, model=self.model)
                score = self.score_response(prompt, response)
                result = VariationResult(
                    prompt=prompt,
                    variation_name=name,
                    variation_prompt=variation_prompt,
                    response=response,
                    score=score,
                )
                all_results.append(result)
                if best is None or score.total > best.score.total:
                    best = result
            assert best is not None
            results.append(
                TunedResult(
                    prompt=prompt,
                    best_variation=best.variation_name,
                    best_response=best.response,
                    best_score=best.score,
                    all_results=all_results,
                )
            )
        return results
