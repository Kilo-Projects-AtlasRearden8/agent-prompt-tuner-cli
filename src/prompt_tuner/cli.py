"""Command-line interface for the Prompt Tuner.

Example:
    prompt-tuner --prompt "Explain RAG" --prompt "What is an MCP server?"
    prompt-tuner --prompts-file prompts.txt --endpoint http://localhost:11434/v1 \
        --model llama3.2 --judge-model llama3.2 --output results.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from .client import OpenAICompatibleClient
from .scoring import DEFAULT_CRITERIA
from .storage import save_results, save_summary
from .tuner import DEFAULT_VARIATIONS, PromptTuner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-tuner",
        description=(
            "Iterate and score prompt variations for agents using an "
            "OpenAI-compatible endpoint (default Ollama). Results are saved "
            "locally as JSONL."
        ),
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Prompt to tune (repeatable).",
    )
    parser.add_argument(
        "--prompts-file",
        help="File with one prompt per line.",
    )
    parser.add_argument(
        "--endpoint",
        default="http://localhost:11434/v1",
        help="OpenAI-compatible base URL (default Ollama).",
    )
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Model used to generate variations (default: llama3.2).",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Model used to score responses (defaults to --model).",
    )
    parser.add_argument(
        "--output",
        default="prompt_tuner_results.jsonl",
        help="JSONL results file (default: prompt_tuner_results.jsonl).",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="Optional human-readable summary file.",
    )
    parser.add_argument(
        "--list-variations",
        action="store_true",
        help="Print built-in variation templates and exit.",
    )
    return parser


def load_prompts(args) -> list[str]:
    prompts = list(args.prompt)
    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line and not line.startswith("#"):
                    prompts.append(line)
    return prompts


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_variations:
        print("Built-in prompt variations:")
        for name, template in DEFAULT_VARIATIONS.items():
            print(f"  {name}: {template}")
        return 0

    prompts = load_prompts(args)
    if not prompts:
        parser.error("Provide at least one --prompt or --prompts-file.")

    client = OpenAICompatibleClient(base_url=args.endpoint, model=args.model)
    tuner = PromptTuner(
        client,
        model=args.model,
        judge_model=args.judge_model,
    )

    try:
        results = tuner.tune(prompts)
    except ConnectionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "hint: start Ollama or pass --endpoint to another OpenAI-compatible "
            "endpoint.",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary, report and exit
        print(f"error: {exc}", file=sys.stderr)
        return 1

    save_results(results, args.output)
    summary_path = args.summary or str(Path(args.output).with_suffix(".txt"))
    try:
        from pathlib import Path

        save_summary(results, summary_path)
    except Exception as exc:  # noqa: BLE001 - storage failure shouldn't hide success
        print(f"warning: could not write summary: {exc}", file=sys.stderr)

    print(f"Tuned {len(results)} prompt(s). Results saved to {args.output}")
    for result in results:
        print(
            f"  [{result.best_variation}] score={result.best_score.total} "
            f":: {result.prompt!r}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
