#!/usr/bin/env python3
"""Answer one question per line with Gemini and save each answer as Markdown."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path


SYSTEM_INSTRUCTION = """
You are a careful teacher. Answer the user's question accurately and clearly.

Requirements:
- Start with any prerequisites or background concepts the learner should know.
- Explain unfamiliar terms before using them heavily.
- Give a direct answer first, then a simple step-by-step explanation.
- Use examples when they make the answer easier to understand.
- If the question is ambiguous, state your assumptions before answering.
- If you are not certain, say what would need to be checked instead of guessing.
- Format the answer in clean Markdown with headings and bullet points where useful.
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read questions from a text file and save Gemini answers as Markdown files."
    )
    parser.add_argument(
        "questions_file",
        type=Path,
        help="Text file with one question per line.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("answers"),
        help="Folder where Markdown answer files will be saved. Default: answers",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="gemini-flash-lite-latest",
        help="Gemini model to use. Default: gemini-flash-lite-latest",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path("config.json"),
        help="JSON file containing your Gemini API key. Default: config.json",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to wait between questions. Useful for rate limits. Default: 0",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Maximum seconds to wait for each Gemini request. Default: 60",
    )
    parser.add_argument(
        "--retry-attempts",
        type=int,
        default=1,
        help="How many times the SDK should try each request. Default: 1",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only answer the first N questions. Useful for testing.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing answer files instead of creating numbered alternatives.",
    )
    return parser.parse_args()


def read_api_key(config_path: Path) -> str:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}. Create it with "
            '{"gemini_api_key": "your_api_key_here"}'
        )

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc

    api_key = config.get("gemini_api_key") or config.get("GEMINI_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError(
            f"{config_path} must contain a non-empty 'gemini_api_key' value."
        )

    return api_key.strip()


def read_questions(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")

    questions = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if not questions:
        raise ValueError(f"No questions found in {path}")

    return questions


def slugify(text: str, max_length: int = 60) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug[:max_length].strip("-") or "question")


def unique_path(path: Path, overwrite: bool) -> Path:
    if overwrite or not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    counter = 2
    while True:
        candidate = path.with_name(f"{stem}-{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def build_prompt(question: str) -> str:
    return f"""
Question:
{question}

Write an answer for a learner. Make it easy to understand, explain prerequisites,
and avoid unsupported claims.
""".strip()


def ask_gemini(client: object, generate_config: object, model: str, question: str) -> str:
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(question),
        config=generate_config,
    )

    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer


def format_markdown(index: int, question: str, answer: str, model: str) -> str:
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""# Question {index}: {question}

**Model:** `{model}`  
**Generated:** {created_at}

## Question

{question}

## Answer

{answer}
"""


def main() -> int:
    args = parse_args()

    try:
        questions = read_questions(args.questions_file)
        api_key = read_api_key(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.limit is not None:
        if args.limit < 1:
            print("Error: --limit must be at least 1.", file=sys.stderr)
            return 1
        questions = questions[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from google import genai
        from google.genai import types
    except ModuleNotFoundError:
        print(
            "Error: Missing dependency. Install it with: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    http_options = types.HttpOptions(
        timeout=args.timeout * 1000,
        retryOptions=types.HttpRetryOptions(attempts=args.retry_attempts),
    )
    client = genai.Client(api_key=api_key, http_options=http_options)
    generate_config = types.GenerateContentConfig(
        systemInstruction=SYSTEM_INSTRUCTION,
    )

    total = len(questions)
    saved_count = 0
    failed_count = 0
    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{total}] Asking Gemini: {question}", flush=True)

        try:
            answer = ask_gemini(client, generate_config, args.model, question)
        except Exception as exc:
            failed_count += 1
            print(f"  Failed: {exc}", file=sys.stderr, flush=True)
            continue

        filename = f"{index:03d}-{slugify(question)}.md"
        output_path = unique_path(args.output_dir / filename, args.overwrite)
        output_path.write_text(
            format_markdown(index, question, answer, args.model),
            encoding="utf-8",
        )
        saved_count += 1
        print(f"  Saved: {output_path}", flush=True)

        if args.delay and index < total:
            time.sleep(args.delay)

    print(f"Done. Saved {saved_count} answer(s), failed {failed_count}.", flush=True)
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
