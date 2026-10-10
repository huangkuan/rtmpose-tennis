from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    score: float = 0.0
    label: str | None = None
    peak: float | None = None


def interval_iou(first: Interval, second: Interval) -> float:
    intersection = max(
        0.0,
        min(first.end, second.end) - max(first.start, second.start),
    )
    union = max(first.end, second.end) - min(first.start, second.start)
    return intersection / union if union > 0.0 else 0.0


def match_intervals(
    proposals: list[Interval],
    truth: tuple[Interval, ...],
    minimum_iou: float = 0.30,
) -> tuple[list[tuple[Interval, Interval, float]], list[Interval], list[Interval]]:
    """Greedily match predicted and labeled intervals by descending IoU."""
    candidates = sorted(
        (
            (interval_iou(proposal, actual), proposal_index, truth_index)
            for proposal_index, proposal in enumerate(proposals)
            for truth_index, actual in enumerate(truth)
        ),
        reverse=True,
    )
    used_proposals: set[int] = set()
    used_truth: set[int] = set()
    matches: list[tuple[Interval, Interval, float]] = []
    for iou, proposal_index, truth_index in candidates:
        if iou < minimum_iou:
            break
        if proposal_index in used_proposals or truth_index in used_truth:
            continue
        used_proposals.add(proposal_index)
        used_truth.add(truth_index)
        matches.append((proposals[proposal_index], truth[truth_index], iou))
    false_positives = [
        proposal
        for index, proposal in enumerate(proposals)
        if index not in used_proposals
    ]
    misses = [
        actual for index, actual in enumerate(truth) if index not in used_truth
    ]
    return matches, false_positives, misses
