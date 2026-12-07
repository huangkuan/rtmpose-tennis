from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .annotations import load_annotations
from .intervals import Interval, match_intervals


LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
TOSS_WRIST = 9
DOMINANT_WRIST = 10

COMPLETION_TOSS_TRAVEL_SHOULDER_WIDTHS = 1.50
COMPLETION_OVERHEAD_HEIGHT_SHOULDER_WIDTHS = 0.50
COMPLETION_OVERHEAD_MINIMUM_SAMPLES = 2


@dataclass(frozen=True)
class ServeTimeline:
    video: str
    camera_view: str
    timestamps: np.ndarray
    activation: np.ndarray
    contact_eligible: np.ndarray
    truth: tuple[Interval, ...]
    verified_contacts: tuple[Interval | None, ...]
    serve_sequence_valid: np.ndarray | None = None
    dominant_height: np.ndarray | None = None
    completed_motion_valid: np.ndarray | None = None


@dataclass(frozen=True)
class ServeParameters:
    threshold_quantile: float
    minimum_separation: float
    before_peak: float
    after_peak: float
    require_complete_sequence: bool = False
    require_completed_motion: bool = False


def _odd_window(timestamps: np.ndarray, seconds: float) -> int:
    if timestamps.size < 3:
        return 1
    step = max(float(np.median(np.diff(timestamps))), 1e-3)
    size = max(1, int(round(seconds / step)))
    if size % 2 == 0:
        size += 1
    maximum = timestamps.size if timestamps.size % 2 else timestamps.size - 1
    return min(size, maximum)


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.convolve(padded, np.full(window, 1.0 / window), mode="valid")


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    radius = window // 2
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.asarray(
        [np.median(padded[index : index + window]) for index in range(values.size)],
        dtype=np.float64,
    )


def _past_maximum(
    values: np.ndarray,
    timestamps: np.ndarray,
    seconds: float,
    delay: float = 0.0,
) -> np.ndarray:
    result = np.empty_like(values)
    left = 0
    for right, timestamp in enumerate(timestamps):
        while timestamps[left] < timestamp - seconds:
            left += 1
        delayed_right = int(np.searchsorted(timestamps, timestamp - delay, side="right"))
        if delayed_right <= left:
            result[right] = -np.inf
        else:
            result[right] = np.max(values[left:delayed_right])
    return result


def _repair_joint(
    timestamps: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    joint: int,
    frame_valid: np.ndarray,
) -> np.ndarray:
    repaired = np.empty((timestamps.size, 2), dtype=np.float64)
    for dimension in (0, 1):
        values = keypoints[:, joint, dimension]
        valid = (
            frame_valid
            & (scores[:, joint] >= 0.35)
            & np.isfinite(values)
            & (np.abs(values) <= 6.0)
        )
        if np.count_nonzero(valid) < 2:
            raise ValueError(f"not enough valid samples for keypoint {joint}")
        values = np.interp(timestamps, timestamps[valid], values[valid])
        values = _rolling_median(values, _odd_window(timestamps, 0.10))
        repaired[:, dimension] = _rolling_mean(
            values, _odd_window(timestamps, 0.10)
        )
    return repaired


def _bounded(value: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip((value - low) / (high - low), 0.0, 1.0)


def _serve_sequence_gate(
    timestamps: np.ndarray,
    toss_height: np.ndarray,
    dominant_height: np.ndarray,
) -> np.ndarray:
    """Keep overhead candidates with serve-specific preparation evidence.

    A normal serve has a toss that leads the overhead action or a substantial
    rise of the hitting wrist. The overhead-height alternative retains clips
    whose preparation was truncated by an edit. The gate is intentionally
    permissive: it rejects a candidate only when all three signals are absent.
    """
    valid = np.zeros(timestamps.size, dtype=bool)
    for index, timestamp in enumerate(timestamps):
        toss_start = int(np.searchsorted(timestamps, timestamp - 1.50, side="left"))
        preparation_end = int(
            np.searchsorted(timestamps, timestamp - 0.10, side="right")
        )
        rise_start = int(np.searchsorted(timestamps, timestamp - 0.90, side="left"))
        if preparation_end <= toss_start or preparation_end <= rise_start:
            continue
        toss_slice = toss_height[toss_start:preparation_end]
        toss_peak_index = toss_start + int(np.argmax(toss_slice))
        toss_lead_seconds = timestamp - float(timestamps[toss_peak_index])
        dominant_slice = dominant_height[rise_start:preparation_end]
        dominant_rise = float(np.ptp(dominant_slice))
        valid[index] = (
            toss_lead_seconds >= 0.15
            or dominant_rise >= 1.00
            or dominant_height[index] >= 1.00
        )
    return valid


def _image_keypoints_from_records(
    records: list[dict[str, Any]],
    keypoints: np.ndarray,
    torso_scale: np.ndarray,
) -> np.ndarray | None:
    if not all(
        record.get("hip_center_px") is not None
        and record.get("shoulder_center_px") is not None
        and record.get("features", {}).get("shoulder_angle_rad") is not None
        for record in records
    ):
        return None
    hip_centers = np.asarray(
        [record["hip_center_px"] for record in records], dtype=np.float64
    )
    shoulder_centers = np.asarray(
        [record["shoulder_center_px"] for record in records], dtype=np.float64
    )
    shoulder_angles = np.asarray(
        [record["features"]["shoulder_angle_rad"] for record in records],
        dtype=np.float64,
    )
    image_keypoints = np.full_like(keypoints, np.nan)
    for index, angle in enumerate(shoulder_angles):
        if not np.isfinite(angle) or not np.isfinite(torso_scale[index]):
            continue
        x_axis = np.asarray([np.cos(angle), np.sin(angle)])
        y_axis = np.asarray([-x_axis[1], x_axis[0]])
        if np.dot(y_axis, hip_centers[index] - shoulder_centers[index]) < 0.0:
            y_axis *= -1.0
        image_keypoints[index] = hip_centers[index] + torso_scale[index] * (
            keypoints[index, :, 0, None] * x_axis
            + keypoints[index, :, 1, None] * y_axis
        )
    return image_keypoints


def _completed_motion_gate(
    timestamps: np.ndarray,
    image_keypoints: np.ndarray,
    torso_scale: np.ndarray,
) -> np.ndarray:
    """Confirm a toss followed by a genuinely overhead hitting-wrist reach.

    The check runs after a candidate has had time to develop. Image-space
    vertical motion is used because the torso-aligned coordinates rotate with
    the player and can make a lowered wrist appear high during a tracking error.
    """
    shoulder_y = (
        image_keypoints[:, LEFT_SHOULDER, 1]
        + image_keypoints[:, RIGHT_SHOULDER, 1]
    ) / 2.0
    toss_y = image_keypoints[:, TOSS_WRIST, 1]
    dominant_y = image_keypoints[:, DOMINANT_WRIST, 1]
    valid = np.zeros(timestamps.size, dtype=bool)
    for index, timestamp in enumerate(timestamps):
        evidence_start = int(
            np.searchsorted(timestamps, timestamp - 1.80, side="left")
        )
        toss_end = int(np.searchsorted(timestamps, timestamp + 0.20, side="right"))
        overhead_start = int(
            np.searchsorted(timestamps, timestamp - 0.10, side="left")
        )
        overhead_end = int(
            np.searchsorted(timestamps, timestamp + 1.50, side="right")
        )
        scale_end = max(toss_end, overhead_end)
        if toss_end - evidence_start < 2 or overhead_end - overhead_start < 2:
            continue
        stable_scale = float(np.nanmedian(torso_scale[evidence_start:scale_end]))
        if not np.isfinite(stable_scale) or stable_scale <= 1.0:
            continue
        # RTMPose still supplies a temporally useful coordinate during brief
        # wrist occlusions. Requiring every extreme to cross a single-frame
        # score threshold removed real serves in the reviewed court sessions.
        # Candidate-level wrist confidence remains enforced by the detector.
        toss_valid = np.isfinite(toss_y[evidence_start:toss_end])
        overhead_valid = (
            np.isfinite(dominant_y[overhead_start:overhead_end])
            & np.isfinite(shoulder_y[overhead_start:overhead_end])
        )
        if np.count_nonzero(toss_valid) < 2 or not np.any(overhead_valid):
            continue
        toss_values = toss_y[evidence_start:toss_end][toss_valid]
        toss_travel = float(np.ptp(toss_values) / stable_scale)
        overhead_heights = (
            (
                shoulder_y[overhead_start:overhead_end]
                - dominant_y[overhead_start:overhead_end]
            )[overhead_valid]
            / stable_scale
        )
        valid[index] = (
            toss_travel >= COMPLETION_TOSS_TRAVEL_SHOULDER_WIDTHS
            and np.count_nonzero(
                overhead_heights >= COMPLETION_OVERHEAD_HEIGHT_SHOULDER_WIDTHS
            )
            >= COMPLETION_OVERHEAD_MINIMUM_SAMPLES
        )
    return valid


def build_timeline_from_records(
    records: list[dict[str, Any]],
    *,
    video: str = "live-session",
    camera_view: str = "rear",
) -> ServeTimeline:
    """Build the body-only serve signal from in-memory or logged pose records."""
    if len(records) < 3:
        raise ValueError("not enough pose records")
    timestamps = np.asarray([float(record["time_seconds"]) for record in records])
    keypoints = np.asarray(
        [record["normalized_keypoints"] for record in records], dtype=np.float64
    )
    scores = np.asarray([record["scores"] for record in records], dtype=np.float64)

    torso_scale = np.asarray(
        [float(record["features"]["torso_scale_px"]) for record in records]
    )
    local_torso_scale = _rolling_median(
        torso_scale, _odd_window(timestamps, 1.00)
    )
    frame_valid = (
        np.isfinite(torso_scale)
        & (torso_scale >= 0.35 * np.maximum(local_torso_scale, 1.0))
    )

    left_shoulder = _repair_joint(
        timestamps, keypoints, scores, LEFT_SHOULDER, frame_valid
    )
    right_shoulder = _repair_joint(
        timestamps, keypoints, scores, RIGHT_SHOULDER, frame_valid
    )
    toss_wrist = _repair_joint(
        timestamps, keypoints, scores, TOSS_WRIST, frame_valid
    )
    dominant_wrist = _repair_joint(
        timestamps, keypoints, scores, DOMINANT_WRIST, frame_valid
    )
    shoulder_y = (left_shoulder[:, 1] + right_shoulder[:, 1]) / 2.0

    toss_height = shoulder_y - toss_wrist[:, 1]
    dominant_height = shoulder_y - dominant_wrist[:, 1]
    dominant_speed = np.hypot(
        np.gradient(dominant_wrist[:, 0], timestamps),
        np.gradient(dominant_wrist[:, 1], timestamps),
    )
    dominant_speed = _rolling_mean(
        np.log1p(dominant_speed), _odd_window(timestamps, 0.18)
    )
    prior_toss_height = _past_maximum(
        toss_height, timestamps, seconds=1.50, delay=0.10
    )

    raw_velocity = np.hypot(
        np.gradient(keypoints[:, :, 0], timestamps, axis=0),
        np.gradient(keypoints[:, :, 1], timestamps, axis=0),
    )
    reliable = (
        (scores >= 0.35)
        & np.all(np.isfinite(keypoints), axis=2)
        & np.all(np.abs(keypoints) <= 6.0, axis=2)
    )
    global_motion = np.nanmedian(np.where(reliable, raw_velocity, np.nan), axis=1)
    global_motion = _rolling_mean(
        np.log1p(np.nan_to_num(global_motion, nan=0.0)),
        _odd_window(timestamps, 0.10),
    )

    # A serve is an ordered two-arm event: the toss arm rises, then the dominant
    # arm becomes fast and usually rises above the shoulder. Coordinates are
    # torso-normalized, so these fixed ranges transfer across image resolution.
    activation = (
        0.40 * _bounded(prior_toss_height, 0.10, 1.60)
        + 0.40 * _bounded(dominant_speed, 1.40, 3.20)
        + 0.20 * _bounded(dominant_height, -0.20, 1.50)
    )
    # Edited compilations can jump directly between athletes. Such cuts move most
    # landmarks together, unlike a serve where wrist motion dominates body motion.
    activation *= 1.0 - 0.90 * _bounded(global_motion, 3.20, 4.40)
    activation = _rolling_mean(activation, _odd_window(timestamps, 0.16))
    contact_eligible = (
        frame_valid
        & (scores[:, DOMINANT_WRIST] >= 0.35)
        & (dominant_height >= 0.20)
        & (dominant_speed >= 1.60)
    )
    activation = np.where(contact_eligible, activation, 0.0)
    serve_sequence_valid = _serve_sequence_gate(
        timestamps,
        toss_height,
        dominant_height,
    )
    image_keypoints = _image_keypoints_from_records(records, keypoints, torso_scale)
    completed_motion_valid = (
        None
        if image_keypoints is None
        else _completed_motion_gate(
            timestamps,
            image_keypoints,
            torso_scale,
        )
    )
    return ServeTimeline(
        video=video,
        camera_view=camera_view,
        timestamps=timestamps,
        activation=activation,
        contact_eligible=contact_eligible,
        truth=(),
        verified_contacts=(),
        serve_sequence_valid=serve_sequence_valid,
        dominant_height=dominant_height,
        completed_motion_valid=completed_motion_valid,
    )


def build_timeline(
    pose_log: Path,
    annotation_path: Path | None = None,
    *,
    video: str | None = None,
    camera_view: str = "unknown",
) -> ServeTimeline:
    if annotation_path is None:
        metadata: dict[str, Any] = {
            "video": video or pose_log.stem,
            "camera_view": camera_view,
            "player_handedness": "right",
        }
        segments = []
    else:
        metadata, segments = load_annotations(annotation_path)
    if metadata.get("player_handedness") != "right":
        raise ValueError(
            f"{annotation_path or pose_log} must contain right-handed canonical pose records"
        )
    records = [json.loads(line) for line in pose_log.open() if line.strip()]
    base = build_timeline_from_records(
        records,
        video=str(metadata.get("video", pose_log.stem)),
        camera_view=str(metadata.get("camera_view", "unknown")),
    )
    truth = tuple(
        Interval(segment.start, segment.end, label="serve")
        for segment in segments
        if segment.label == "serve"
    )
    if annotation_path is None:
        verified_contacts: tuple[Interval | None, ...] = ()
    else:
        raw_document = json.loads(annotation_path.read_text(encoding="utf-8"))
        verified_contacts = tuple(
            Interval(float(segment["contact_start"]), float(segment["contact_end"]))
            if "contact_start" in segment and "contact_end" in segment
            else None
            for segment in raw_document["segments"]
            if segment["label"] == "serve"
        )
    return ServeTimeline(
        video=base.video,
        camera_view=base.camera_view,
        timestamps=base.timestamps,
        activation=base.activation,
        contact_eligible=base.contact_eligible,
        truth=truth,
        verified_contacts=verified_contacts,
        serve_sequence_valid=base.serve_sequence_valid,
        dominant_height=base.dominant_height,
        completed_motion_valid=base.completed_motion_valid,
    )


def discover_timelines(pose_dir: Path, annotation_dir: Path) -> list[ServeTimeline]:
    timelines: list[ServeTimeline] = []
    for annotation_path in sorted(annotation_dir.glob("*.json")):
        if annotation_path.name == "manifest.json":
            continue
        document = json.loads(annotation_path.read_text(encoding="utf-8"))
        if document.get("evaluation_role") in {
            "stress_test",
            "pending_labels",
            "blind_test",
            "v2_development",
        }:
            continue
        pose_log = pose_dir / f"{annotation_path.stem}-pose.jsonl"
        if pose_log.exists():
            timelines.append(build_timeline(pose_log, annotation_path))
    if not timelines:
        raise ValueError("no matching serve annotations and pose logs found")
    return timelines


def propose(timeline: ServeTimeline, parameters: ServeParameters) -> list[Interval]:
    eligible_activation = timeline.activation[timeline.contact_eligible]
    if eligible_activation.size == 0:
        return []
    threshold = float(np.quantile(eligible_activation, parameters.threshold_quantile))
    local = np.flatnonzero(
        (timeline.activation >= np.roll(timeline.activation, 1))
        & (timeline.activation > np.roll(timeline.activation, -1))
        & (timeline.activation >= threshold)
    )
    local = local[(local > 0) & (local < timeline.timestamps.size - 1)]
    clusters: list[list[int]] = []
    for index in local:
        if (
            not clusters
            or timeline.timestamps[index] - timeline.timestamps[clusters[-1][-1]] > 0.75
        ):
            clusters.append([int(index)])
        else:
            clusters[-1].append(int(index))
    contact_candidates: list[int] = []
    for cluster in clusters:
        maximum = max(float(timeline.activation[index]) for index in cluster)
        near_maximum = [
            index
            for index in cluster
            if timeline.activation[index] >= 0.90 * maximum
        ]
        # Acceleration and trophy-position peaks can precede contact. Among
        # similarly strong valid peaks in one motion burst, contact is the last.
        contact_candidates.append(near_maximum[-1])
    selected: list[int] = []
    for index in sorted(
        contact_candidates,
        key=lambda item: timeline.activation[item],
        reverse=True,
    ):
        timestamp = float(timeline.timestamps[index])
        if all(
            abs(timestamp - float(timeline.timestamps[kept]))
            >= parameters.minimum_separation
            for kept in selected
        ):
            selected.append(int(index))
    if parameters.require_complete_sequence and timeline.serve_sequence_valid is not None:
        selected = [
            index for index in selected if timeline.serve_sequence_valid[index]
        ]
    video_start = float(timeline.timestamps[0])
    video_end = float(timeline.timestamps[-1])
    return [
        Interval(
            start=max(video_start, float(timeline.timestamps[index]) - parameters.before_peak),
            end=min(video_end, float(timeline.timestamps[index]) + parameters.after_peak),
            score=float(timeline.activation[index]),
            label="serve",
            peak=float(timeline.timestamps[index]),
        )
        for index in sorted(selected)
    ]


def propose_field_session(
    timeline: ServeTimeline,
    parameters: ServeParameters,
    *,
    minimum_overhead_height: float = 0.75,
) -> list[Interval]:
    """Propose continuous-court serves from the hitting-wrist high point.

    The activation detector is intentionally permissive for edited video, where
    short clips may start midway through a serve. In a continuous field session
    that permissiveness can emit both a preparation peak and the later overhead
    peak. The hitting-wrist high point is a more stable event anchor when the
    complete motion is available.
    """
    height = timeline.dominant_height
    if height is None or height.size != timeline.timestamps.size:
        return propose(timeline, parameters)
    local = np.flatnonzero(
        (height >= np.roll(height, 1))
        & (height > np.roll(height, -1))
        & (height >= minimum_overhead_height)
    )
    local = local[(local > 0) & (local < timeline.timestamps.size - 1)]
    if timeline.serve_sequence_valid is not None:
        local = local[timeline.serve_sequence_valid[local]]
    selected: list[int] = []
    for index in sorted(local, key=lambda item: height[item], reverse=True):
        timestamp = float(timeline.timestamps[index])
        if all(
            abs(timestamp - float(timeline.timestamps[kept]))
            >= parameters.minimum_separation
            for kept in selected
        ):
            selected.append(int(index))
    # Classify the selected motion event rather than filtering every local
    # wrist peak before non-maximum suppression. Otherwise rejecting one event
    # can expose a weaker nearby peak from the same non-serve motion.
    if parameters.require_completed_motion:
        if timeline.completed_motion_valid is None:
            return []
        selected = [
            index for index in selected if timeline.completed_motion_valid[index]
        ]
    video_start = float(timeline.timestamps[0])
    video_end = float(timeline.timestamps[-1])
    return [
        Interval(
            start=max(video_start, float(timeline.timestamps[index]) - parameters.before_peak),
            end=min(video_end, float(timeline.timestamps[index]) + parameters.after_peak),
            score=float(timeline.activation[index]),
            label="serve",
            peak=float(timeline.timestamps[index]),
        )
        for index in sorted(selected)
    ]


def _evaluate_video(
    timeline: ServeTimeline,
    parameters: ServeParameters,
    minimum_iou: float,
) -> dict[str, Any]:
    proposals = propose(timeline, parameters)
    matches, false_positives, misses = match_intervals(
        proposals, timeline.truth, minimum_iou
    )
    contact_checks: list[dict[str, Any]] = []
    for proposal, actual, _ in matches:
        contact = timeline.verified_contacts[timeline.truth.index(actual)]
        if contact is None or proposal.peak is None:
            continue
        inside = contact.start <= proposal.peak <= contact.end
        error = 0.0 if inside else min(
            abs(proposal.peak - contact.start), abs(proposal.peak - contact.end)
        )
        contact_checks.append(
            {
                "verified_start": contact.start,
                "verified_end": contact.end,
                "predicted": proposal.peak,
                "inside_verified_range": inside,
                "error_ms": error * 1000.0,
            }
        )
    contact_checks.sort(key=lambda item: item["verified_start"])
    precision = len(matches) / len(proposals) if proposals else 0.0
    recall = len(matches) / len(timeline.truth) if timeline.truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "video": timeline.video,
        "camera_view": timeline.camera_view,
        "truth": len(timeline.truth),
        "proposals": len(proposals),
        "matches": len(matches),
        "false_positives": len(false_positives),
        "misses": len(misses),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean([item[2] for item in matches])) if matches else 0.0,
        "start_error_ms": float(
            np.mean([abs(item[0].start - item[1].start) for item in matches]) * 1000
        ) if matches else 0.0,
        "end_error_ms": float(
            np.mean([abs(item[0].end - item[1].end) for item in matches]) * 1000
        ) if matches else 0.0,
        "proposed_intervals": [
            {
                "start": proposal.start,
                "end": proposal.end,
                "peak": proposal.peak,
                "score": proposal.score,
                "matched": proposal not in false_positives,
            }
            for proposal in proposals
        ],
        "missed_intervals": [
            {"start": interval.start, "end": interval.end} for interval in misses
        ],
        "verified_contact_checks": contact_checks,
    }


def _aggregate(results: list[dict[str, Any]], minimum_iou: float) -> dict[str, Any]:
    truth = sum(item["truth"] for item in results)
    proposals = sum(item["proposals"] for item in results)
    matches = sum(item["matches"] for item in results)
    precision = matches / proposals if proposals else 0.0
    recall = matches / truth if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    contact_checks = [
        check
        for result in results
        for check in result["verified_contact_checks"]
    ]
    return {
        "minimum_iou": minimum_iou,
        "truth": truth,
        "proposals": proposals,
        "matches": matches,
        "false_positives": proposals - matches,
        "misses": truth - matches,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": (
            sum(item["mean_iou"] * item["matches"] for item in results) / matches
            if matches
            else 0.0
        ),
        "start_error_ms": (
            sum(item["start_error_ms"] * item["matches"] for item in results) / matches
            if matches
            else 0.0
        ),
        "end_error_ms": (
            sum(item["end_error_ms"] * item["matches"] for item in results) / matches
            if matches
            else 0.0
        ),
        "verified_contacts": len(contact_checks),
        "contacts_inside_verified_range": sum(
            check["inside_verified_range"] for check in contact_checks
        ),
        "contacts_within_50_ms": sum(
            check["error_ms"] <= 50.0 for check in contact_checks
        ),
        "contact_error_ms": (
            float(np.mean([check["error_ms"] for check in contact_checks]))
            if contact_checks
            else None
        ),
        "maximum_contact_error_ms": (
            max(check["error_ms"] for check in contact_checks)
            if contact_checks
            else None
        ),
        "videos": results,
    }


def _parameter_grid() -> tuple[ServeParameters, ...]:
    return tuple(
        ServeParameters(*values)
        for values in itertools.product(
            (0.00, 0.15, 0.30, 0.45),
            (0.60, 0.75, 0.90),
            (0.90, 1.15, 1.40),
            (0.40, 0.60, 0.80),
        )
    )


def evaluate_nested(
    timelines: list[ServeTimeline], minimum_iou: float = 0.30
) -> dict[str, Any]:
    if len(timelines) < 2:
        raise ValueError("nested evaluation requires at least two videos")
    held_results: list[dict[str, Any]] = []
    for held_out in timelines:
        training = [item for item in timelines if item.video != held_out.video]
        candidates: list[tuple[tuple[float, ...], ServeParameters]] = []
        for parameters in _parameter_grid():
            training_results = [
                _evaluate_video(item, parameters, minimum_iou) for item in training
            ]
            aggregate = _aggregate(training_results, minimum_iou)
            boundary_error = aggregate["start_error_ms"] + aggregate["end_error_ms"]
            preference = -(
                abs(parameters.before_peak - 1.15)
                + abs(parameters.after_peak - 0.60)
            )
            candidates.append(
                (
                    (
                        aggregate["f1"],
                        aggregate["precision"],
                        aggregate["recall"],
                        -boundary_error,
                        preference,
                    ),
                    parameters,
                )
            )
        _, selected = max(candidates, key=lambda item: item[0])
        result = _evaluate_video(held_out, selected, minimum_iou)
        result["selected_parameters"] = selected.__dict__
        held_results.append(result)
    report = _aggregate(held_results, minimum_iou)
    report["selection"] = (
        "outer leave-one-video-out; parameters selected using only the other videos"
    )
    report["signal"] = (
        "prior toss-wrist height + dominant-wrist speed + dominant-wrist height"
    )
    view_count = len({timeline.camera_view for timeline in timelines})
    report["dataset_warning"] = (
        f"Only {len(timelines)} primary source video(s) and {view_count} camera view(s); "
        "results estimate source-video generalization, not production accuracy."
    )
    return report


def evaluate_at_iou(
    timelines: list[ServeTimeline], report: dict[str, Any], minimum_iou: float
) -> dict[str, Any]:
    by_video = {timeline.video: timeline for timeline in timelines}
    results = []
    for prior in report["videos"]:
        parameters = ServeParameters(**prior["selected_parameters"])
        result = _evaluate_video(by_video[prior["video"]], parameters, minimum_iou)
        result["selected_parameters"] = prior["selected_parameters"]
        results.append(result)
    return _aggregate(results, minimum_iou)


def print_report(report: dict[str, Any]) -> None:
    print(
        f"Serve detection @ IoU {report['minimum_iou']:.2f}: "
        f"matches={report['matches']}/{report['truth']}, proposals={report['proposals']}, "
        f"precision={report['precision']:.1%}, recall={report['recall']:.1%}, "
        f"F1={report['f1']:.1%}"
    )
    if report["verified_contacts"]:
        print(
            "Verified contacts: "
            f"{report['contacts_inside_verified_range']}/{report['verified_contacts']} "
            "inside the manually verified ranges, "
            f"{report['contacts_within_50_ms']}/{report['verified_contacts']} within 50 ms, "
            f"mean/max outside-range error={report['contact_error_ms']:.0f}/"
            f"{report['maximum_contact_error_ms']:.0f} ms"
        )
    print(
        f"Matched boundaries: mean IoU={report['mean_iou']:.3f}, "
        f"start error={report['start_error_ms']:.0f} ms, "
        f"end error={report['end_error_ms']:.0f} ms"
    )
    for video in report["videos"]:
        parameters = video["selected_parameters"]
        print(
            f"  {video['video']} [{video['camera_view']}]: "
            f"matches={video['matches']}/{video['truth']}, proposals={video['proposals']}, "
            f"precision={video['precision']:.1%}, recall={video['recall']:.1%}, "
            f"q={parameters['threshold_quantile']:.2f}, "
            f"separation={parameters['minimum_separation']:.2f}s, "
            f"window=-{parameters['before_peak']:.2f}/+{parameters['after_peak']:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate pose-only tennis serve interval detection"
    )
    parser.add_argument("--pose-dir", type=Path, default=Path("data/output/serve"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/serve_annotations")
    )
    parser.add_argument("--minimum-iou", type=float, default=0.30)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    timelines = discover_timelines(args.pose_dir, args.annotations)
    report = evaluate_nested(timelines, args.minimum_iou)
    report["strict_iou_0_50"] = evaluate_at_iou(timelines, report, 0.50)
    print_report(report)
    strict = report["strict_iou_0_50"]
    print(
        f"Strict boundary check @ IoU 0.50: matches={strict['matches']}/{strict['truth']}, "
        f"precision={strict['precision']:.1%}, recall={strict['recall']:.1%}, "
        f"F1={strict['f1']:.1%}"
    )
    print(report["dataset_warning"])
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
