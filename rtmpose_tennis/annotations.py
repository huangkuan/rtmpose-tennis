from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_LABELS = {
    "forehand",
    "backhand",
    "forehand_volley",
    "backhand_volley",
    "serve",
    "overhead",
    "recovery",
    "unknown",
}


@dataclass(frozen=True)
class AnnotationSegment:
    start: float
    end: float
    label: str


def load_annotations(path: Path) -> tuple[dict[str, Any], tuple[AnnotationSegment, ...]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    raw_segments = document.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise ValueError("annotation file must contain a non-empty 'segments' list")

    segments: list[AnnotationSegment] = []
    previous_end: float | None = None
    for index, raw in enumerate(raw_segments):
        try:
            segment = AnnotationSegment(
                start=float(raw["start"]),
                end=float(raw["end"]),
                label=str(raw["label"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid annotation segment {index}") from error
        if segment.label not in ALLOWED_LABELS:
            raise ValueError(f"unsupported label {segment.label!r} in segment {index}")
        if segment.start < 0 or segment.end <= segment.start:
            raise ValueError(f"invalid time range in segment {index}")
        if previous_end is not None and segment.start < previous_end:
            raise ValueError(f"segment {index} overlaps the previous segment")
        segments.append(segment)
        previous_end = segment.end
    return document, tuple(segments)
