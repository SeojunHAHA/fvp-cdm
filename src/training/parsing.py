import re
from typing import Any


VALID_DIAGNOSES = {"appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"}


def normalize_diagnosis(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).lower()
    return cleaned if cleaned in VALID_DIAGNOSES else "unknown"


def completion_to_text(completion: Any) -> str:
    text = completion
    if isinstance(completion, list):
        # TRL chat completions can arrive as [{"role": ..., "content": ...}].
        text = completion[-1].get("content", "") if completion else ""
    return str(text)


def parse_prediction(completion: Any) -> tuple[str | None, float | None]:
    text = completion_to_text(completion)
    diagnosis_match = re.search(r"Hypothesis: (.*)", text)
    confidence_match = re.search(r"Confidence: (\d+)", text)

    diagnosis = normalize_diagnosis(diagnosis_match.group(1)) if diagnosis_match else "unknown"
    confidence = confidence_match.group(1) if confidence_match else None
    try:
        confidence = int(confidence) / 10
    except (TypeError, ValueError):
        confidence = None
    return diagnosis, confidence
