from __future__ import annotations

import json
import re
from typing import Any

from fgst.verifiers import verify

EXTRACTION_SYSTEM_PROMPT = (
    "You extract the final answer that is already explicitly stated by a model response. "
    "Do not solve the question and do not guess. Return ONLY valid JSON with exactly one key: "
    '{"answer": "<minimal answer>"}. Use an empty string if no final answer is stated. '
    "Use yes/no for boolean questions, an option letter for multiple choice, a number for numeric "
    "questions, or the shortest answer text for open-ended questions. Never write an explanation."
)


def parse_extraction_output(raw: str) -> tuple[bool, str, bool]:
    """Parse JSON returned by the blinded answer extractor -> (parse_ok, answer, answer_stated)."""
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)

    candidates: list[str] = [text]
    candidates.extend(re.findall(r"\{.*?\}", text, flags=re.S))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict) or "answer" not in obj:
            continue
        answer = "" if obj["answer"] is None else str(obj["answer"]).strip()
        stated = obj.get("answer_stated", bool(answer))
        if isinstance(stated, str):
            if stated.lower() not in {"true", "false"}:
                continue
            stated = stated.lower() == "true"
        elif not isinstance(stated, bool):
            stated = bool(answer)
        return True, answer, bool(stated)

    answer_match = re.search(r'["\']answer["\']\s*:\s*"([^"\r\n]*)', text, flags=re.I)
    if answer_match is None:
        return False, "", False
    stated_match = re.search(r'["\']answer_stated["\']\s*:\s*(true|false)', text, flags=re.I)
    answer = answer_match.group(1).strip()
    stated = stated_match.group(1).lower() == "true" if stated_match else bool(answer)
    return True, answer, stated


def canonicalize_extracted_answer(source: str, answer: str) -> str:
    """Canonicalize an extracted free-form answer before invoking the frozen verifier."""
    value = str(answer or "").strip().strip("`\"'").strip()
    if value.lower() in {"", "...", "n/a", "none", "unknown"}:
        return ""
    value = re.sub(
        r"^(?:the\s+)?(?:final\s+)?(?:answer|correct\s+answer)\s*(?:is|:)\s*",
        "",
        value,
        flags=re.I,
    ).strip()
    if source == "boolq":
        match = re.search(r"\b(yes|no)\b", value, flags=re.I)
        return match.group(1).lower() if match else ""
    if source == "fever":
        match = re.search(
            r"\b(supports|supported|refutes|refuted|nei|not\s+enough\s+info)\b",
            value,
            flags=re.I,
        )
        if not match:
            return ""
        return {
            "supports": "supports",
            "supported": "supports",
            "refutes": "refutes",
            "refuted": "refutes",
            "nei": "nei",
            "not enough info": "nei",
        }[match.group(1).lower()]
    if source in {"arc_challenge", "commonsense_qa", "openbookqa", "sciq"}:
        match = re.search(r"\b([A-E])\b", value.upper())
        return match.group(1) if match else ""
    if source in {"gsm8k", "math"}:
        match = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?", value)
        if match:
            return match[-1].replace(",", "")
    return value.rstrip(" .!\"'").strip()


def verify_extracted_answer(
    source_id: str,
    extracted_answer: str,
    gold_payload: str | dict[str, Any],
) -> tuple[bool, bool]:
    """Canonicalize an extracted answer and score it with the frozen source verifier."""
    canonical = canonicalize_extracted_answer(source_id, extracted_answer)
    if not canonical:
        return False, False
    return verify(source_id, f"Final answer: {canonical}", gold_payload)
