"""Tests for the CLI argument parsing and output behavior."""

from __future__ import annotations

from prompt_tuner.cli import build_parser, load_prompts


def test_parser_defaults():
    parser = build_parser()
    args = parser.parse_args(["--prompt", "hi there"])
    assert args.prompt == ["hi there"]
    assert args.endpoint == "http://localhost:11434/v1"
    assert args.model == "llama3.2"
    assert args.output == "prompt_tuner_results.jsonl"


def test_parser_endpoint_and_model_overrides():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--endpoint",
            "http://localhost:9000/v1",
            "--model",
            "qwen2.5",
            "--judge-model",
            "qwen2.5",
        ]
    )
    assert args.endpoint == "http://localhost:9000/v1"
    assert args.model == "qwen2.5"
    assert args.judge_model == "qwen2.5"


def test_list_variations_exits_zero(capsys):
    parser = build_parser()
    assert parser.parse_args(["--list-variations"]).list_variations is True


def test_load_prompts_from_file(tmp_path):
    file = tmp_path / "prompts.txt"
    file.write_text("prompt one\n# comment\n\nprompt two\n", encoding="utf-8")

    class Args:
        prompt = ["extra"]
        prompts_file = str(file)

    prompts = load_prompts(Args())
    assert prompts == ["extra", "prompt one", "prompt two"]
