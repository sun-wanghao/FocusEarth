"""MME option extraction and pooled question-level accuracy."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
import json
import re
from typing import Any

from .mme_dataset import CATEGORY_COUNTS

_FINAL_LINE = re.compile(
    r"^[ \t]*Final[ \t]+answer\b([^\r\n]*)", re.IGNORECASE | re.MULTILINE
)
_FINAL_VALUE = re.compile(r"[ \t]*:[ \t]*(.*)")
_FINAL_OPTION = re.compile(r"^[ \t]*(?:([A-E])|\(([A-E])\))[.)]?[ \t]*$", re.IGNORECASE)
PARSER_PROTOCOL = "mme_tag_json_prompt_format_first_line_v2"
_EVIDENCE_LINE = re.compile(r"^[ \t]*Evidence[ \t]*:", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedAnswer:
    extracted_candidate: str
    extraction_method: str
    answer: str | None
    valid: bool


def normalize_option(candidate: str | None) -> str | None:
    """Validate one A–E letter with the supported option punctuation."""
    if candidate is None:
        return None
    token = candidate.strip().removeprefix("(")
    if not token or token[0].upper() not in "ABCDE":
        return None
    return token[0].upper() if token[1:] in ("", ")", ".", ").", "))") else None


def _structured_candidate(text: str) -> tuple[str, str] | None:
    """Extract an answer-tag span or a recognized JSON answer."""
    content_start = None
    for boundary in re.finditer(r"</?answer>", text, re.IGNORECASE):
        closing = boundary.group()[1] == "/"
        if content_start is None and not closing:
            content_start = boundary.end()
        elif content_start is not None and closing:
            return text[content_start : boundary.start()].strip(), "answer_tag"

    start = text.find("{")
    end = text.find("}", start + 1) if start >= 0 else -1
    if end >= 0:
        try:
            fields = json.loads(text[start : end + 1])
        except (ValueError, RecursionError):
            fields = {}
        if isinstance(fields, dict):
            for name in ("response", "answer", "final_answer", "prediction"):
                if name in fields:
                    return str(fields[name]).strip(), "json"

    return None


def parse_mme_answer(raw_response: str) -> ParsedAnswer:
    """Prefer answer tags, then recognized JSON keys, then plain-text output.

    Read the final-answer label in Evidence-formatted or standalone labeled
    responses before the first-line fallback. A malformed structured answer
    is invalid.
    """
    if not isinstance(raw_response, str):
        raise TypeError("raw_response must be the original decoded string")
    text = raw_response.strip()
    structured = _structured_candidate(text)
    if structured is not None:
        candidate, method = structured
        answer = normalize_option(candidate)
        return ParsedAnswer(candidate, method, answer, answer is not None)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    final_matches = list(_FINAL_LINE.finditer(text))
    # Parse final-answer labels in Evidence-formatted or standalone responses.
    prompt_format = bool(lines and (_EVIDENCE_LINE.match(lines[0]) or
                                    _FINAL_LINE.match(lines[0])))
    if final_matches and prompt_format:
        is_last = final_matches[-1].group(0).strip() == lines[-1]
        value = (_FINAL_VALUE.fullmatch(final_matches[0].group(1))
                 if len(final_matches) == 1 and is_last else None)
        candidate = value.group(1).strip() if value else ""
        option = _FINAL_OPTION.fullmatch(candidate) if value else None
        answer = (option.group(1) or option.group(2)).upper() if option else None
        return ParsedAnswer(candidate, "final_answer_line", answer, answer is not None)
    candidate, method = (lines[0], "first_line") if lines else ("", "empty")
    answer = normalize_option(candidate)
    return ParsedAnswer(candidate, method, answer, answer is not None)


def score_response(raw_response: str, ground_truth: str) -> dict[str, Any]:
    """Parse and score one response without removing invalid predictions."""
    truth = normalize_option(str(ground_truth))
    if truth is None:
        raise ValueError(f"invalid MME ground truth: {ground_truth!r}")
    parsed = parse_mme_answer(raw_response)
    return {
        **asdict(parsed),
        "ground_truth": truth,
        "correct": parsed.answer is not None and parsed.answer == truth,
        "error": None if parsed.valid else "invalid_option_format",
    }


def compute_metrics(
    records: Iterable[Mapping[str, Any]],
    *,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    """Report pooled and category accuracy, counting invalid/failed rows incorrect.

    Each record requires ``question_id``, ``category``, ``ground_truth``, and
    ``raw_response``. Scores are computed from the raw responses. Execution
    failures count as incorrect.
    """
    totals = {
        key: {"correct": 0, "total": 0, "invalid": 0, "failed": 0}
        for key in CATEGORY_COUNTS
    }
    seen: set[str] = set()
    for row in records:
        qid = row["question_id"]
        if not isinstance(qid, str) or qid in seen:
            raise ValueError(f"invalid or duplicate metric question ID: {qid!r}")
        category = row["category"]
        if category not in totals:
            raise ValueError(f"unsupported MME category: {category!r}")
        seen.add(qid)
        parsed = score_response(row["raw_response"], row["ground_truth"])
        failed = row.get("status") in {"ERROR", "FAILED", "FAILURE"}
        bucket = totals[category]
        bucket["total"] += 1
        bucket["correct"] += int(parsed["correct"] and not failed)
        bucket["invalid"] += int(not parsed["valid"])
        bucket["failed"] += int(failed)
    total = sum(row["total"] for row in totals.values())
    if not total or (expected_rows is not None and total != expected_rows):
        raise ValueError(
            f"metric population mismatch: expected {expected_rows}, got {total}"
        )
    result = {
        name: sum(row[name] for row in totals.values())
        for name in ("correct", "total", "invalid", "failed")
    }
    result["parser_protocol"] = PARSER_PROTOCOL
    result["accuracy"] = result["correct"] / total
    result["accuracy_percent"] = 100 * result["accuracy"]
    result["categories"] = {
        category: {
            **value,
            "accuracy": value["correct"] / value["total"] if value["total"] else None,
            "accuracy_percent": (
                100 * value["correct"] / value["total"] if value["total"] else None
            ),
        }
        for category, value in totals.items()
    }
    return result
