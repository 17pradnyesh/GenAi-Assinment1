#!/usr/bin/env python3
"""Run two prompting strategies on three paper pairs with the Gemini API.

    python run.py --dry-run        # no API key needed: renders and checks the 6 prompts
    python run.py --list-models    # shows which model IDs your key can call
    python run.py                  # 3 pairs x 2 strategies = 6 requests -> outputs/

The API key is read from the GEMINI_API_KEY environment variable (or from a local
.env file that is git-ignored). It is never printed or written anywhere.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import prompts

ROOT = Path(__file__).resolve().parent
ABSTRACT_DIR = ROOT / "data" / "abstracts"
GOLD_DIR = ROOT / "gold"
OUTPUT_DIR = ROOT / "outputs"
RENDERED_DIR = ROOT / "prompts_rendered"
EVAL_DIR = ROOT / "evaluation"

PAIRS = ("pair1", "pair2", "pair3")
DEFAULT_MODEL = "gemini-3.8-flash"
THINKING_LEVELS = ("none", "minimal", "low", "medium", "high")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=value lines). Existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_abstracts(pair: str) -> tuple[str, str]:
    a = (ABSTRACT_DIR / f"{pair}_a.txt").read_text(encoding="utf-8").strip()
    b = (ABSTRACT_DIR / f"{pair}_b.txt").read_text(encoding="utf-8").strip()
    return a, b


def build_prompt(pair: str, strategy: str) -> str:
    a, b = load_abstracts(pair)
    return prompts.render_prompt(strategy, a, b)


_ABBREV = re.compile(r"\b(et al|e\.g|i\.e|vs|approx|fig|tab|sec|eq)\.", re.IGNORECASE)


def count_sentences(text: str) -> int:
    """Rough sentence counter that does not split on 'et al.', 'e.g.', 'Fig.' ..."""
    protected = _ABBREV.sub(lambda m: m.group(0).replace(".", "<DOT>"), text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'“(\[]?[A-Z0-9])", protected)
    return len([p for p in parts if p.strip()])


def parse_json(text: str | None):
    """Parse model output as JSON; tolerate code fences or stray text around the object."""
    if not text:
        raise ValueError("empty response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def validate_output(strategy: str, obj) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors make the run 'invalid'; warnings are only noted."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(obj, dict):
        return ["output is not a JSON object"], warnings
    expected = prompts.OUTPUT_KEYS[strategy]
    for key in expected:
        value = obj.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"missing or empty key: {key}")
    extra = sorted(set(obj) - set(expected))
    if extra:
        warnings.append(f"unexpected extra keys: {extra}")
    label = obj.get("conflict_type")
    if isinstance(label, str) and label not in prompts.CONFLICT_TYPES:
        errors.append(f"conflict_type {label!r} is not one of the six allowed labels")
    explanation = obj.get("explanation")
    if isinstance(explanation, str) and explanation.strip():
        n = count_sentences(explanation)
        if not 2 <= n <= 4:
            warnings.append(f"explanation has {n} sentences (target: 2-4)")
    return errors, warnings


def load_gold_type(pair: str) -> str | None:
    path = GOLD_DIR / f"{pair}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("conflict_type")


# --------------------------------------------------------------------------- #
# Model backend (kept separate so tests can swap in a fake)
# --------------------------------------------------------------------------- #
@dataclass
class GenResult:
    text: str | None
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)


class ApiProblem(Exception):
    """An API failure with a short code so the caller can decide to stop or retry."""

    def __init__(self, code: int | None, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class GeminiBackend:
    """Thin wrapper around google-genai's generate_content."""

    def __init__(self, model: str, thinking_level: str, use_schema: bool,
                 seed: int | None, max_output_tokens: int):
        from google import genai  # imported lazily so --dry-run works without the SDK
        from google.genai import errors, types

        self._types, self._errors = types, errors
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model = model
        self.thinking_level = thinking_level
        self.use_schema = use_schema
        self.seed = seed
        self.max_output_tokens = max_output_tokens
        self.sdk_version = getattr(genai, "__version__", "unknown")

    def config_summary(self) -> dict:
        return {
            "model": self.model,
            "thinking_level": self.thinking_level,
            "structured_output_schema": self.use_schema,
            "seed": self.seed,
            "max_output_tokens": self.max_output_tokens,
            "temperature": "not sent (API default)",
            "sdk": f"google-genai {self.sdk_version}",
        }

    def generate(self, prompt: str, schema: dict | None) -> GenResult:
        t = self._types
        kwargs: dict = {
            "response_mime_type": "application/json",
            "max_output_tokens": self.max_output_tokens,
        }
        if self.use_schema and schema:
            kwargs["response_json_schema"] = schema
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.thinking_level != "none":
            kwargs["thinking_config"] = t.ThinkingConfig(thinking_level=self.thinking_level)
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=prompt, config=t.GenerateContentConfig(**kwargs)
            )
        except self._errors.APIError as exc:  # ClientError (4xx) and ServerError (5xx)
            raise ApiProblem(getattr(exc, "code", None), str(exc)) from exc

        try:
            text = resp.text
        except Exception:  # blocked / empty candidates
            text = None
        finish = None
        if getattr(resp, "candidates", None):
            fr = resp.candidates[0].finish_reason
            finish = getattr(fr, "name", str(fr)) if fr is not None else None
        um = getattr(resp, "usage_metadata", None)
        usage = {}
        if um is not None:
            for name in ("prompt_token_count", "candidates_token_count",
                         "thoughts_token_count", "total_token_count"):
                usage[name] = getattr(um, name, None)
        return GenResult(text=text, finish_reason=finish, usage=usage)


def explain_api_problem(err: ApiProblem) -> str:
    msg = err.message
    low = msg.lower()
    if err.code == 404 or "not found" in low:
        return ("The model ID was not found for your key. Run `python run.py --list-models` "
                "and pass an ID from that list with --model (e.g. gemini-3.5-flash-lite).")
    if err.code in (401, 403) or "api key" in low or "permission" in low:
        return ("The key was rejected. Check GEMINI_API_KEY is the full key from AI Studio. If it is "
                "an older unrestricted key, create a new key in AI Studio, or restrict this one to "
                "the Gemini API only (AI Studio -> API keys -> key -> Add restrictions).")
    if err.code == 400 and "thinking" in low:
        return "The model rejected the thinking setting. Try --thinking-level low, or none."
    if err.code == 400 and ("schema" in low or "response_json_schema" in low):
        return "The model rejected the output schema. Re-run with --no-schema."
    if err.code == 400 and "seed" in low:
        return "The model rejected the seed. Re-run without --seed."
    if err.code == 429:
        return ("Rate limit / quota reached. Free-tier request-per-day quotas reset at midnight "
                "Pacific time; completed outputs are kept, so just re-run later or use --model "
                "with a model that has more free requests per day.")
    return "Unexpected API error; see the message above."


# --------------------------------------------------------------------------- #
# One experiment run
# --------------------------------------------------------------------------- #
def call_with_retries(backend, prompt: str, schema: dict | None, max_retries: int,
                      backoff: float, log) -> GenResult:
    attempt = 0
    while True:
        try:
            return backend.generate(prompt, schema)
        except ApiProblem as err:
            retryable = err.code in (429, 500, 502, 503, 504)
            daily_quota = err.code == 429 and re.search(r"per\s*day|PerDay", err.message, re.I)
            if not retryable or daily_quota or attempt >= max_retries:
                raise
            attempt += 1
            wait = backoff * (2 ** (attempt - 1))
            log(f"    transient error {err.code}; retry {attempt}/{max_retries} in {wait:.0f}s")
            time.sleep(wait)


def run_one(backend, pair: str, strategy: str, args, log) -> dict:
    prompt = build_prompt(pair, strategy)
    a, b = load_abstracts(pair)
    schema = prompts.response_schema(strategy)
    started = dt.datetime.now(dt.timezone.utc)
    result = call_with_retries(backend, prompt, schema, args.max_retries, args.backoff, log)

    parse_error = None
    parsed = None
    try:
        parsed = parse_json(result.text)
    except Exception as exc:  # noqa: BLE001 - recorded in the output file
        parse_error = f"{type(exc).__name__}: {exc}"

    errors, warnings = ([f"could not parse JSON ({parse_error})"], []) if parse_error else \
        validate_output(strategy, parsed)
    if result.finish_reason and result.finish_reason not in ("STOP", "FinishReason.STOP"):
        errors.append(f"finish_reason={result.finish_reason}")

    obj = parsed if isinstance(parsed, dict) else {}
    record = {
        "pair_id": pair,
        "strategy": strategy,
        "conflicting_claim": obj.get("conflicting_claim"),
        "conflict_type": obj.get("conflict_type"),
        "explanation": obj.get("explanation"),
        "valid": not errors,
        "validation_errors": errors,
        "validation_warnings": warnings,
        "scaffold": {k: obj.get(k) for k in prompts.SCAFFOLD_KEYS} if strategy == "structured" else None,
        "meta": {
            **backend.config_summary(),
            "timestamp_utc": started.isoformat(timespec="seconds"),
            "prompt_sha256": sha256(prompt),
            "abstracts_block_sha256": sha256(prompts.papers_block(a, b)),
            "finish_reason": result.finish_reason,
            "usage": result.usage,
        },
        "raw_response": result.text,
    }
    return record


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rendered_prompts(pairs, strategies) -> None:
    for pair in pairs:
        for strategy in strategies:
            path = RENDERED_DIR / f"{pair}_{strategy}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(build_prompt(pair, strategy) + "\n", encoding="utf-8")


def check_prompts_consistent(pairs, strategies) -> list[str]:
    """Both strategies must show the model byte-identical abstracts and type definitions."""
    problems = []
    for pair in pairs:
        a, b = load_abstracts(pair)
        block = prompts.papers_block(a, b)
        for strategy in strategies:
            text = build_prompt(pair, strategy)
            if block not in text:
                problems.append(f"{pair}/{strategy}: abstract block missing or altered")
            if prompts.TYPES_BLOCK not in text:
                problems.append(f"{pair}/{strategy}: conflict-type definitions missing")
            if prompts.RULES_BLOCK not in text:
                problems.append(f"{pair}/{strategy}: rules block missing")
    return problems


def write_summaries(pairs, strategies) -> None:
    """outputs/summary_auto.csv (always refreshed) + evaluation/evaluation.csv (created once)."""
    rows = []
    for pair in pairs:
        gold = load_gold_type(pair)
        for strategy in strategies:
            path = OUTPUT_DIR / f"{pair}_{strategy}.json"
            if not path.is_file():
                continue
            rec = json.loads(path.read_text(encoding="utf-8"))
            pred = rec.get("conflict_type")
            rows.append({
                "pair_id": pair, "strategy": strategy,
                "gold_conflict_type": gold, "predicted_conflict_type": pred,
                "type_correct_auto": "yes" if pred and pred == gold else "no",
                "valid_output": "yes" if rec.get("valid") else "no",
            })
    if not rows:
        return
    auto_path = OUTPUT_DIR / "summary_auto.csv"
    with auto_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    eval_path = EVAL_DIR / "evaluation.csv"
    if not eval_path.exists():
        EVAL_DIR.mkdir(exist_ok=True)
        fields = ["pair_id", "strategy", "type_correct", "claim_correct",
                  "explanation_score_1to5", "notes"]
        with eval_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({"pair_id": r["pair_id"], "strategy": r["strategy"],
                                 "type_correct": r["type_correct_auto"],
                                 "claim_correct": "", "explanation_score_1to5": "", "notes": ""})


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def list_models() -> int:
    from google import genai

    client = genai.Client()
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None)
        if actions is not None and "generateContent" not in actions:
            continue
        name = (m.name or "").removeprefix("models/")
        if "gemini" in name:
            names.append(name)
    print("Models your key can call with generateContent:")
    for name in sorted(names):
        print("  ", name)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
                   help=f"Gemini model ID (default: $GEMINI_MODEL or {DEFAULT_MODEL})")
    p.add_argument("--thinking-level", default="low", choices=THINKING_LEVELS,
                   help="fixed for every run so only the prompt changes (default: low). "
                        "gemini-3.8-flash does not accept 'minimal'; 'none' omits the setting")
    p.add_argument("--no-schema", action="store_true",
                   help="do not send a JSON schema (still requests JSON output)")
    p.add_argument("--seed", type=int, default=None, help="optional sampling seed (not sent by default)")
    p.add_argument("--max-output-tokens", type=int, default=16384)
    p.add_argument("--pairs", nargs="+", choices=PAIRS, default=list(PAIRS))
    p.add_argument("--strategies", nargs="+", choices=prompts.STRATEGIES, default=list(prompts.STRATEGIES))
    p.add_argument("--force", action="store_true", help="re-run even if an output file already exists")
    p.add_argument("--sleep", type=float, default=15.0,
                   help="seconds to wait between requests to stay under per-minute limits (default 15)")
    p.add_argument("--max-retries", type=int, default=2, help="retries for 429/5xx errors (default 2)")
    p.add_argument("--backoff", type=float, default=20.0, help="first retry delay in seconds (default 20)")
    p.add_argument("--dry-run", action="store_true", help="render and check prompts only; no API call")
    p.add_argument("--list-models", action="store_true", help="list model IDs available to your key")
    return p


def main(argv=None, backend_factory=None) -> int:
    args = build_parser().parse_args(argv)
    load_dotenv(ROOT / ".env")
    log = lambda msg: print(msg, flush=True)  # noqa: E731

    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    no_key_msg = ("No API key found. Put GEMINI_API_KEY=... in your shell or in a local .env file "
                  "(copy .env.example). See README.md.")

    if args.list_models:
        if not has_key:
            log(no_key_msg)
            return 2
        return list_models()

    # Always render + check the prompts (this is also all that a dry run does).
    write_rendered_prompts(args.pairs, args.strategies)
    problems = check_prompts_consistent(args.pairs, args.strategies)
    if problems:
        log("Prompt consistency check FAILED:\n  " + "\n  ".join(problems))
        return 2
    if args.dry_run:
        log(f"Dry run OK: {len(args.pairs) * len(args.strategies)} prompts written to {RENDERED_DIR.name}/ "
            "and the abstract blocks are identical across strategies. No API call was made.")
        return 0

    if not has_key and backend_factory is None:
        log(no_key_msg)
        return 2

    factory = backend_factory or (lambda: GeminiBackend(
        model=args.model, thinking_level=args.thinking_level, use_schema=not args.no_schema,
        seed=args.seed, max_output_tokens=args.max_output_tokens))
    backend = factory()

    jobs = [(p, s) for p in args.pairs for s in args.strategies]
    log(f"Model: {args.model} | thinking: {args.thinking_level} | jobs: {len(jobs)} | "
        f"outputs -> {OUTPUT_DIR.name}/")
    made_call = False
    for pair, strategy in jobs:
        path = OUTPUT_DIR / f"{pair}_{strategy}.json"
        if path.exists() and not args.force:
            log(f"  skip {pair}/{strategy} (already exists; use --force to redo)")
            continue
        if made_call and args.sleep > 0:
            time.sleep(args.sleep)
        log(f"  run  {pair}/{strategy} ...")
        try:
            record = run_one(backend, pair, strategy, args, log)
        except ApiProblem as err:
            log(f"\nSTOPPED at {pair}/{strategy}: HTTP {err.code}\n{err.message}\n-> {explain_api_problem(err)}")
            write_summaries(args.pairs, args.strategies)
            return 1
        made_call = True
        write_json(path, record)
        flag = "ok" if record["valid"] else "INVALID: " + "; ".join(record["validation_errors"])
        log(f"       {record['conflict_type']}  [{flag}]")

    write_summaries(args.pairs, args.strategies)
    log("\nDone. See outputs/*.json and outputs/summary_auto.csv.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
