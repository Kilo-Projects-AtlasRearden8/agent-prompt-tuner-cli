# prompt-tuner

A local-first Python CLI that iterates prompt variations for agents, scores
each variation with an LLM judge, and saves the results locally — no API
keys required.

Built by **Asdale Dynamics, LLC** (Indiana, formed October 2026) as part of
its open-source tools for beginner-friendly AI education. See
[Dylan Asdale's hub](https://dylanasdale.github.io) and *The Massive AI Manual*
for plain-English AI guides written "like a friend would."

## What it does

Given one or more prompts, `prompt-tuner`:

1. Rewrites each prompt into several variations (original, concise,
   step-by-step, beginner-friendly, detailed — and any you add).
2. Generates a response for every variation through an OpenAI-compatible
   endpoint (Ollama by default).
3. Scores every response with an LLM judge on clarity, relevance, and
   conciseness (1–10 each).
4. Picks the best variation per prompt and appends everything to a local
   JSONL file, plus an optional human-readable summary.

Everything runs against your local endpoint; nothing is sent to a hosted AI
provider and no secrets or keys are ever stored.

## Install

```bash
pip install .
```

Or for editable development:

```bash
pip install -e .
```

No dependencies beyond the Python standard library (Python 3.9+).

## Usage

Run against your local Ollama (default endpoint `http://localhost:11434/v1`):

```bash
prompt-tuner --prompt "Explain RAG like I'm new to AI" \
             --prompt "What is an MCP server?" \
             --model llama3.2 \
             --output results.jsonl
```

Use a different OpenAI-compatible endpoint:

```bash
prompt-tuner --prompts-file prompts.txt \
             --endpoint http://localhost:9000/v1 \
             --model qwen2.5 \
             --judge-model qwen2.5 \
             --output results.jsonl \
             --summary summary.txt
```

List built-in variations:

```bash
prompt-tuner --list-variations
```

## Results

Each line of the JSONL output is one tuned prompt, including every
variation, its response, its judge scores, and the best variation chosen.
The summary file is a short plain-text recap you can read or share.

## Tests

Tests use a mock endpoint — no network, no keys:

```bash
pip install pytest
pytest
```

## License

MIT. Copyright (c) 2026 Asdale Dynamics, LLC. See LICENSE.

## About

Asdale Dynamics, LLC focuses on beginner-friendly AI education, books and
guides, and practical open-source tools — prompt tuners, local-LLM
utilities, MCP servers, agent skills — that the LLC can publish or sell.
This tool is one of them: clear, warm, polished, tested, and local-first.
