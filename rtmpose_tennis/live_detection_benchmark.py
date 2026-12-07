from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .intervals import Interval
from .serve_detection import (
    COMPLETION_OVERHEAD_HEIGHT_SHOULDER_WIDTHS,
    COMPLETION_OVERHEAD_MINIMUM_SAMPLES,
    COMPLETION_TOSS_TRAVEL_SHOULDER_WIDTHS,
    ServeParameters,
    build_timeline,
    propose_field_session,
)


FIELD_PARAMETERS = ServeParameters(
    threshold_quantile=0.0,
    minimum_separation=3.0,
    before_peak=0.9,
    after_peak=0.8,
    require_complete_sequence=True,
    require_completed_motion=True,
)

BASELINE_FIELD_PARAMETERS = ServeParameters(
    threshold_quantile=0.0,
    minimum_separation=3.0,
    before_peak=0.9,
    after_peak=0.8,
    require_complete_sequence=True,
    require_completed_motion=False,
)


@dataclass(frozen=True)
class ReviewedProposal:
    proposal_number: int
    start: float
    end: float
    anchor: float
    classification: str


def load_review(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "live_session_detection_review_v2":
        raise ValueError(
            f"{path} must use live_session_detection_review_v2 with timestamped proposals"
        )
    return document


def reviewed_proposals(session: dict[str, Any]) -> list[ReviewedProposal]:
    return [
        ReviewedProposal(
            proposal_number=int(item["proposal_number"]),
            start=float(item["start"]),
            end=float(item["end"]),
            anchor=float(item["anchor"]),
            classification=str(item["classification"]),
        )
        for item in session["reviewed_proposals"]
    ]


def _match_candidates(
    candidates: Iterable[Interval],
    reviewed: list[ReviewedProposal],
) -> tuple[list[tuple[Interval, ReviewedProposal]], list[Interval], list[ReviewedProposal]]:
    remaining_candidates = list(candidates)
    remaining_reviewed = list(reviewed)
    possible: list[tuple[float, int, int]] = []
    for candidate_index, candidate in enumerate(remaining_candidates):
        if candidate.peak is None:
            continue
        for review_index, item in enumerate(remaining_reviewed):
            if item.start <= candidate.peak <= item.end:
                possible.append(
                    (abs(candidate.peak - item.anchor), candidate_index, review_index)
                )
    matches: list[tuple[Interval, ReviewedProposal]] = []
    used_candidates: set[int] = set()
    used_reviewed: set[int] = set()
    for _, candidate_index, review_index in sorted(possible):
        if candidate_index in used_candidates or review_index in used_reviewed:
            continue
        used_candidates.add(candidate_index)
        used_reviewed.add(review_index)
        matches.append(
            (remaining_candidates[candidate_index], remaining_reviewed[review_index])
        )
    unmatched_candidates = [
        item for index, item in enumerate(remaining_candidates) if index not in used_candidates
    ]
    unmatched_reviewed = [
        item for index, item in enumerate(remaining_reviewed) if index not in used_reviewed
    ]
    return matches, unmatched_candidates, unmatched_reviewed


def evaluate_session(
    session: dict[str, Any], candidates: Iterable[Interval]
) -> dict[str, Any]:
    reviewed = reviewed_proposals(session)
    matches, unmatched_candidates, unmatched_reviewed = _match_candidates(
        candidates, reviewed
    )
    completed_matches = [
        pair for pair in matches if pair[1].classification == "completed_serve"
    ]
    negative_matches = [
        pair for pair in matches if pair[1].classification != "completed_serve"
    ]
    completed_truth = int(session["player_counts"]["completed_serves"])
    true_positives = len(completed_matches)
    false_positives = len(negative_matches) + len(unmatched_candidates)
    false_negatives = completed_truth - true_positives
    proposals = true_positives + false_positives
    precision = true_positives / proposals if proposals else 0.0
    recall = true_positives / completed_truth if completed_truth else 0.0
    return {
        "session": session["session"],
        "completed_serve_truth": completed_truth,
        "proposals": proposals,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "matched_negative_classes": {
            name: sum(pair[1].classification == name for pair in negative_matches)
            for name in ("toss_only_attempt", "unrelated_movement")
        },
        "unmatched_candidate_peaks": [item.peak for item in unmatched_candidates],
        "missed_reviewed_completed_proposals": [
            item.proposal_number
            for item in unmatched_reviewed
            if item.classification == "completed_serve"
        ],
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    truth = sum(item["completed_serve_truth"] for item in results)
    proposals = sum(item["proposals"] for item in results)
    true_positives = sum(item["true_positives"] for item in results)
    false_positives = sum(item["false_positives"] for item in results)
    false_negatives = sum(item["false_negatives"] for item in results)
    precision = true_positives / proposals if proposals else 0.0
    recall = true_positives / truth if truth else 0.0
    return {
        "completed_serve_truth": truth,
        "proposals": proposals,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "sessions": results,
    }


def evaluate_current_detector(
    review: dict[str, Any],
    live_output_dir: Path,
    parameters: ServeParameters = FIELD_PARAMETERS,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for session in review["sessions"]:
        pose_log = live_output_dir / f"{session['session']}.jsonl"
        if not pose_log.exists():
            raise FileNotFoundError(f"missing pose log: {pose_log}")
        timeline = build_timeline(
            pose_log,
            video=session["session"],
            camera_view=str(review.get("camera_view", "rear")),
        )
        candidates = propose_field_session(timeline, parameters)
        results.append(evaluate_session(session, candidates))
    report = aggregate(results)
    report["review_schema"] = review["schema"]
    report["matching_rule"] = (
        "one candidate peak per reviewed proposal window; nearest anchor wins"
    )
    if parameters.require_completed_motion:
        report["completed_motion_gate"] = {
            "toss_vertical_travel_shoulder_widths": (
                COMPLETION_TOSS_TRAVEL_SHOULDER_WIDTHS
            ),
            "overhead_height_shoulder_widths": (
                COMPLETION_OVERHEAD_HEIGHT_SHOULDER_WIDTHS
            ),
            "minimum_overhead_samples": COMPLETION_OVERHEAD_MINIMUM_SAMPLES,
            "development_status": (
                "replayed on three same-player development sessions; fresh-player "
                "and fresh-session validation is still required"
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark completed-serve proposals on reviewed live sessions"
    )
    parser.add_argument(
        "--review",
        type=Path,
        default=Path(
            "data/serve_annotations/"
            "court_normal_20261105_afternoon_detection_review.json"
        ),
    )
    parser.add_argument(
        "--live-output-dir", type=Path, default=Path("data/output/live")
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    review = load_review(args.review)
    baseline = evaluate_current_detector(
        review, args.live_output_dir, BASELINE_FIELD_PARAMETERS
    )
    report = evaluate_current_detector(review, args.live_output_dir)
    print(
        "Baseline: "
        f"TP={baseline['true_positives']}/{baseline['completed_serve_truth']}, "
        f"proposals={baseline['proposals']}, FP={baseline['false_positives']}, "
        f"precision={baseline['precision']:.1%}, recall={baseline['recall']:.1%}"
    )
    print(
        "Completed-serve detection: "
        f"TP={report['true_positives']}/{report['completed_serve_truth']}, "
        f"proposals={report['proposals']}, FP={report['false_positives']}, "
        f"precision={report['precision']:.1%}, recall={report['recall']:.1%}"
    )
    for session in report["sessions"]:
        print(
            f"  {session['session']}: TP={session['true_positives']}/"
            f"{session['completed_serve_truth']}, proposals={session['proposals']}, "
            f"FP={session['false_positives']}, precision={session['precision']:.1%}, "
            f"recall={session['recall']:.1%}"
        )
    if args.report is not None:
        report["baseline_without_completed_motion_gate"] = baseline
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
