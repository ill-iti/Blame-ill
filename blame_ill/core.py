"""Core scoring and command-line helpers for Blame-ill.

The module intentionally avoids external dependencies so the project can be
checked in minimal environments.  The analyzer is not a medical diagnosis tool;
it simply gives deterministic scores for text that mentions illness-oriented
signals from the large signal block.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

from .large_block import ILLNESS_SIGNAL_BLOCK

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


@dataclass(frozen=True)
class AnalysisResult:
    """Result returned by :func:`analyze_text`.

    Attributes:
        token_count: Number of normalized tokens in the input text.
        match_count: Number of unique signal phrases found.
        score: Match density per token, capped at 1.0 for stable output.
        matches: Sorted unique signal phrases found in the input text.
    """

    token_count: int
    match_count: int
    score: float
    matches: tuple[str, ...]


def normalize_text(text: object) -> str:
    """Return lowercase, whitespace-normalized text for matching.

    Non-string input is converted with ``str``.  This prevents callers and the
    CLI from crashing on values such as numbers while still producing stable
    results.  Punctuation remains as separators because token extraction handles
    it explicitly.
    """

    if text is None:
        return ""
    return " ".join(str(text).casefold().split())


def tokenize(text: object) -> tuple[str, ...]:
    """Split text into deterministic lowercase tokens."""

    return tuple(_WORD_RE.findall(normalize_text(text)))


def _phrase_in_tokens(phrase_tokens: Sequence[str], tokens: Sequence[str]) -> bool:
    """Return whether a normalized phrase appears in the token stream."""

    phrase_length = len(phrase_tokens)
    if phrase_length == 0 or phrase_length > len(tokens):
        return False
    for start in range(0, len(tokens) - phrase_length + 1):
        if tuple(tokens[start : start + phrase_length]) == tuple(phrase_tokens):
            return True
    return False


def extract_matches(text: object, signals: Iterable[str] = ILLNESS_SIGNAL_BLOCK) -> tuple[str, ...]:
    """Return sorted unique illness signal phrases found in ``text``.

    The implementation fixes common matching bugs by comparing token sequences
    instead of doing naive substring checks.  For example, ``ill`` does not match
    ``will``, duplicate signals are collapsed, and empty signals are ignored.
    """

    tokens = tokenize(text)
    if not tokens:
        return ()

    matches: set[str] = set()
    for signal in signals:
        normalized_signal = normalize_text(signal)
        if not normalized_signal:
            continue
        phrase_tokens = tokenize(normalized_signal)
        if _phrase_in_tokens(phrase_tokens, tokens):
            matches.add(normalized_signal)
    return tuple(sorted(matches))


def analyze_text(text: object, signals: Iterable[str] = ILLNESS_SIGNAL_BLOCK) -> AnalysisResult:
    """Analyze text and return a stable illness-signal score.

    Empty inputs now safely return zero score instead of dividing by zero.  The
    score is capped at 1.0 so extremely dense signal text remains predictable.
    """

    tokens = tokenize(text)
    matches = extract_matches(text, signals)
    token_count = len(tokens)
    if token_count == 0:
        score = 0.0
    else:
        score = min(1.0, round(len(matches) / token_count, 4))
    return AnalysisResult(
        token_count=token_count,
        match_count=len(matches),
        score=score,
        matches=matches,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score text for illness signal phrases.")
    parser.add_argument("text", nargs="*", help="Text to analyze. Reads stdin when omitted.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    text = " ".join(args.text) if args.text else sys.stdin.read()
    result = analyze_text(text)
    indent = 2 if args.pretty else None
    print(json.dumps(asdict(result), indent=indent, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
