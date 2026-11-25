# STATUS

## What was built

`prompt-tuner` — a local-first Python CLI that iterates prompt variations for
agents, scores each variation with an LLM judge, and saves the results locally.

It targets any OpenAI-compatible chat/completions endpoint (Ollama by default
at `http://localhost:11434/v1`) and requires no API keys or secrets.

## What it does

For each prompt provided on the command line (or in a file):

1. Rewrites the prompt into several variations (original, concise, step-by-step,
   beginner-friendly, detailed — plus any custom variations you add).
2. Generates a response for every variation through the configured endpoint.
3. Scores every response with an LLM judge on clarity, relevance, and
   conciseness (1–10 each).
4. Picks the best variation per prompt and appends everything to a local JSONL
   results file, plus an optional human-readable summary file.

## Files

```
pyproject.toml          project metadata + console entry point (prompt-tuner)
src/prompt_tuner/__init__.py
src/prompt_tuner/client.py     OpenAI-compatible HTTP client (stdlib only)
src/prompt_tuner/scoring.py    LLM-judge score parsing + dataclasses
src/prompt_tuner/tuner.py      variation generation, scoring, ranking loop
src/prompt_tuner/storage.py    local JSONL + summary file writing
src/prompt_tuner/cli.py        argparse CLI
tests/conftest.py              mock endpoint fixtures (fake session + real HTTP server)
tests/test_client.py
tests/test_scoring.py
tests/test_tuner.py
tests/test_storage.py
tests/test_cli.py
LICENSE                   MIT, Copyright (c) 2026 Asdale Dynamics, LLC
README.md                 usage guide, credits Asdale Dynamics, LLC
STATUS.md                 this file
```

## How to run it

Install:

```bash
pip install .
```

or editable:

```bash
pip install -e .
```

List built-in variations:

```bash
prompt-tuner --list-variations
```

Tune prompts against local Ollama (default endpoint):

```bash
prompt-tuner --prompt "Explain RAG like I'm new to AI" \
             --prompt "What is an MCP server?" \
             --model llama3.2 \
             --output results.jsonl
```

Use another OpenAI-compatible endpoint:

```bash
prompt-tuner --prompts-file prompts.txt \
             --endpoint http://localhost:9000/v1 \
             --model qwen2.5 \
             --judge-model qwen2.5 \
             --output results.jsonl \
             --summary summary.txt
```

## Verification results

Test suite: **21 passed, 0 failed**.

Tests use a mock endpoint — no network to real providers, no API keys. Two
fixture styles are provided: a scripted fake session (fast, deterministic) and
a real localhost HTTP server that exercises the stdlib `urllib` client
end-to-end.

Package installs cleanly (`pip install -e .`) and the `prompt-tuner` console
entry point works (`--list-variations` exits 0).

No `.github/workflows` files were added. No lint/typecheck tooling is
configured in this project (kept dependency-free for beginners); Python 3.9+.

## Known gaps

- No lint/typecheck configuration or pre-commit hooks (intentional: keep the
  project dependency-free and beginner-friendly).
- The LLM judge score parsing tolerates extra text but expects the judge to
  return JSON; a non-JSON judge response degrades gracefully to zero scores.
- No retry/backoff for transient endpoint failures.
- Only the `/v1/chat/completions` OpenAI-compatible shape is supported (covers
  Ollama and most OpenAI-compatible endpoints).
- Results are appended to JSONL; there is no dedup or update of existing
  records.

## Credits

Built by Asdale Dynamics, LLC (Indiana, formed October 2026). MIT License.
Copyright (c) 2026 Asdale Dynamics, LLC.
