"""LLM-judge scoring for prompt variations.

The tuner asks a second model (the judge) to score each generated response
on simple 1-10 criteria. Results are kept as small dataclasses so the CLI
can rank variations and save them locally as JSON.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_CRITERIA = ("clarity", "relevance", "conciseness")

SCORE_PROMPT_TEMPLATE = """You are a helpful scoring assistant. Score the assistant's response below
for how well it answers the user's request.

User request: {user_prompt}

Assistant response: {response}

Score each criterion from 1 to 10: clarity, relevance, conciseness.
Return ONLY a JSON object like:
{{"clarity": 8, "relevance": 7, "conciseness": 9, "notes": "short reason"}}
"""


@dataclass
class Score:
    clarity: int = 0
    relevance: int = 0
    conciseness: int = 0
    total: int = 0
    notes: str = ""

    def __post_init__(self):
        if self.total == 0:
            self.total = self.clarity + self.relevance + self.conciseness

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VariationResult:
    prompt: str
    variation_name: str
    variation_prompt: str
    response: str
    score: Score

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "variation_name": self.variation_name,
            "variation_prompt": self.variation_prompt,
            "response": self.response,
            "score": self.score.to_dict(),
        }


def clamp(value: int, low: int = 0, high: int = 10) -> int:
    return max(low, min(high, value))


def parse_score_json(text: str) -> Score:
    """Parse a judge JSON response into a Score, tolerating extra text."""
    data: dict[str, Any] = {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {}
    return Score(
        clarity=clamp(int(data.get("clarity", 0) or 0)),
        relevance=clamp(int(data.get("relevance", 0) or 0)),
        conciseness=clamp(int(data.get("conciseness", 0) or 0)),
        notes=str(data.get("notes", "")),
    )
