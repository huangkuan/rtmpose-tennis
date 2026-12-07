from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .serve_detection import (
    ServeParameters,
    build_timeline,
    build_timeline_from_records,
    propose,
    propose_field_session,
)
from .intervals import Interval, match_intervals


LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


@dataclass(frozen=True)
class Observation:
    key: str
    label: str
    value: float | None
    unit: str
    confidence: float
    available: bool
    detail: str


@dataclass(frozen=True)
class PhaseEstimate:
    key: str
    label: str
    time: float | None
    confidence: float
    available: bool
    detail: str
    motion_status: str = "detected"


@dataclass(frozen=True)
class PhaseMeasurement:
    phase: str
    key: str
    label: str
    value: float | None
    unit: str
    confidence: float
    available: bool
    detail: str


@dataclass(frozen=True)
class CoachingCue:
    phase: str
    measurement_key: str
    direction: str
    value: float
    baseline_median: float
    difference: float
    unit: str
    confidence: float
    salience: float
    message: str
    short_message: str


FROZEN_V2_PARAMETERS = ServeParameters(
    threshold_quantile=0.0,
    minimum_separation=0.75,
    before_peak=0.90,
    after_peak=0.60,
)

# Continuous court sessions cannot contain two completed serves only a few
# seconds apart. The first two field recordings showed that a 1.20-second
# debounce could count the preparation/trophy peak and the later hitting-arm
# peak as separate serves. Three seconds removes most of those duplicate live
# events while preserving every visually reviewed serve in both recordings.
# Keep the frozen detector settings unchanged for edited-video evaluations.
FIELD_SESSION_PARAMETERS = ServeParameters(
    threshold_quantile=0.0,
    minimum_separation=3.00,
    before_peak=0.90,
    after_peak=0.80,
    require_complete_sequence=True,
    require_completed_motion=True,
)

# A slow, deliberate field serve can produce a high preparation peak more than
# two seconds before the hitting-arm high point. Hold the live decision long
# enough to see the complete motion before emitting one assessment.
LIVE_PEAK_STABILIZATION_SECONDS = 3.00
PHASE_ANALYSIS_AFTER_OVERHEAD_SECONDS = 1.05
PERSONAL_BASELINE_MIN_SAMPLES = 5
COACHING_MIN_MEASUREMENT_CONFIDENCE = 0.55
PERSONAL_BASELINE_NOISE_FLOORS = {
    "degrees": 5.0,
    "seconds": 0.05,
    "degrees_per_second": 15.0,
    "shoulder_widths": 0.12,
}


def _odd_window(timestamps: np.ndarray, seconds: float) -> int:
    if timestamps.size < 3:
        return 1
    step = max(float(np.median(np.diff(timestamps))), 1e-3)
    size = max(1, int(round(seconds / step)))
    if size % 2 == 0:
        size += 1
    maximum = timestamps.size if timestamps.size % 2 else timestamps.size - 1
    return min(size, maximum)


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    result = np.full_like(values, np.nan, dtype=np.float64)
    radius = window // 2
    for index in range(values.size):
        sample = values[max(0, index - radius) : min(values.size, index + radius + 1)]
        if np.any(np.isfinite(sample)):
            result[index] = float(np.nanmedian(sample))
    return result


def _joint_angle(
    first: np.ndarray, center: np.ndarray, second: np.ndarray
) -> np.ndarray:
    left = first - center
    right = second - center
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cosine = np.sum(left * right, axis=1) / np.maximum(denominator, 1e-9)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def _valid_joints(
    keypoints: np.ndarray,
    scores: np.ndarray,
    joints: Sequence[int],
    threshold: float = 0.35,
    coordinate_limit: float = 6.0,
) -> np.ndarray:
    selected = keypoints[:, joints]
    return (
        np.all(scores[:, joints] >= threshold, axis=1)
        & np.all(np.isfinite(selected), axis=(1, 2))
        & np.all(np.abs(selected) <= coordinate_limit, axis=(1, 2))
    )


def _mean_score(scores: np.ndarray, joints: Sequence[int], mask: np.ndarray) -> float:
    if not np.any(mask):
        return 0.0
    return float(np.clip(np.mean(np.minimum(scores[mask][:, joints], 1.0)), 0.0, 1.0))


def _confidence(
    valid: np.ndarray,
    scores: np.ndarray,
    joints: Sequence[int],
    required_fraction: float = 0.45,
    scope: np.ndarray | None = None,
) -> float:
    if scope is not None:
        scoped_samples = int(np.count_nonzero(scope))
        completeness = (
            float(np.count_nonzero(valid & scope) / scoped_samples)
            if scoped_samples
            else 0.0
        )
    else:
        completeness = float(np.mean(valid)) if valid.size else 0.0
    score = _mean_score(scores, joints, valid)
    coverage = min(1.0, completeness / max(required_fraction, 1e-6))
    return float(np.clip(coverage * score, 0.0, 1.0))


def _line_orientation_degrees(angle_radians: float) -> float:
    """Treat a line as orientationless, mapping its angle to [-90, 90)."""
    return math.degrees((angle_radians + math.pi / 2.0) % math.pi - math.pi / 2.0)


def _unavailable(key: str, label: str, unit: str, detail: str) -> Observation:
    return Observation(key, label, None, unit, 0.0, False, detail)


def _phase_unavailable(
    key: str,
    label: str,
    detail: str,
    *,
    motion_status: str = "unable_to_assess",
    confidence: float = 0.0,
) -> PhaseEstimate:
    return PhaseEstimate(
        key,
        label,
        None,
        confidence,
        False,
        detail,
        motion_status,
    )


def _measurement_unavailable(
    phase: str,
    key: str,
    label: str,
    unit: str,
    detail: str,
) -> PhaseMeasurement:
    return PhaseMeasurement(phase, key, label, None, unit, 0.0, False, detail)


def _phase_durations(phases: Sequence[PhaseEstimate]) -> list[dict[str, Any]]:
    available = {
        item.key: item
        for item in phases
        if item.available and item.time is not None
    }
    pairs = (
        ("loading_to_drive", "Loading to upward drive", "loading", "upward_drive"),
        (
            "drive_to_overhead",
            "Upward drive to overhead extension",
            "upward_drive",
            "overhead_extension",
        ),
        (
            "overhead_to_landing",
            "Overhead extension to landing",
            "overhead_extension",
            "landing",
        ),
        (
            "landing_to_finish",
            "Landing to follow-through completion",
            "landing",
            "finish",
        ),
    )
    result: list[dict[str, Any]] = []
    for key, label, first, second in pairs:
        if first not in available or second not in available:
            continue
        duration = float(available[second].time - available[first].time)
        if duration < 0.0:
            continue
        result.append(
            {
                "key": key,
                "label": label,
                "seconds": duration,
                "confidence": min(
                    available[first].confidence,
                    available[second].confidence,
                ),
            }
        )
    return result


def analyze_serve_records(
    records: Sequence[dict[str, Any]],
    start: float,
    end: float,
    overhead_time: float,
    confidence_threshold: float = 0.55,
    analysis_end: float | None = None,
) -> dict[str, Any]:
    sample_end = max(end, analysis_end if analysis_end is not None else end)
    selected = [
        record
        for record in records
        if start <= float(record["time_seconds"]) <= sample_end
    ]
    if len(selected) < 7:
        return {
            "start": start,
            "end": end,
            "overhead_phase_time": overhead_time,
            "status": "insufficient_pose_samples",
            "phases": [],
            "phase_durations": [],
            "phase_measurements": {},
            "observations": [],
        }

    timestamps = np.asarray([float(item["time_seconds"]) for item in selected])
    keypoints = np.asarray(
        [item["normalized_keypoints"] for item in selected], dtype=np.float64
    )
    scores = np.asarray([item["scores"] for item in selected], dtype=np.float64)
    features = [item.get("features", {}) for item in selected]
    smooth_window = _odd_window(timestamps, 0.12)
    before_overhead = timestamps <= min(overhead_time - 0.05, end)
    # The detector's interval intentionally begins 0.90 s before its peak and
    # can include idle posture. Loading occurs much closer to the overhead phase;
    # using a fixed local window keeps the measurement stable when proposal and
    # manually annotated boundaries differ.
    loading_window_start = max(start, overhead_time - 0.80)
    absolute_hips = [item.get("hip_center_px") for item in selected]
    absolute_shoulders = [item.get("shoulder_center_px") for item in selected]
    hip_centers: np.ndarray | None = None
    torso_scales: np.ndarray | None = None
    image_keypoints: np.ndarray | None = None
    if all(value is not None for value in absolute_hips):
        hip_centers = np.asarray(absolute_hips, dtype=np.float64)
        torso_scales = np.asarray(
            [float(item.get("features", {}).get("torso_scale_px", np.nan)) for item in selected]
        )
        normalized_jump = np.linalg.norm(np.diff(hip_centers, axis=0), axis=1) / np.maximum(
            torso_scales[1:], 1.0
        )
        cut_indices = np.flatnonzero(
            (normalized_jump >= 1.0)
            & (timestamps[1:] < overhead_time - 0.05)
            & (timestamps[1:] >= loading_window_start)
        )
        if cut_indices.size:
            loading_window_start = float(timestamps[int(cut_indices[-1]) + 1])
        if all(value is not None for value in absolute_shoulders):
            shoulder_centers = np.asarray(absolute_shoulders, dtype=np.float64)
            shoulder_angles = np.asarray(
                [float(item.get("shoulder_angle_rad", np.nan)) for item in features]
            )
            image_keypoints = np.full_like(keypoints, np.nan)
            for index, angle in enumerate(shoulder_angles):
                if not np.isfinite(angle) or not np.isfinite(torso_scales[index]):
                    continue
                x_axis = np.asarray([math.cos(angle), math.sin(angle)])
                y_axis = np.asarray([-x_axis[1], x_axis[0]])
                if np.dot(
                    y_axis,
                    hip_centers[index] - shoulder_centers[index],
                ) < 0.0:
                    y_axis *= -1.0
                image_keypoints[index] = hip_centers[index] + torso_scales[index] * (
                    keypoints[index, :, 0, None] * x_axis
                    + keypoints[index, :, 1, None] * y_axis
                )
    loading_window = (timestamps >= loading_window_start) & before_overhead

    leg_joints = (
        LEFT_HIP, LEFT_KNEE, LEFT_ANKLE,
        RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE,
    )
    # Torso-normalized ankle coordinates can exceed the general coordinate
    # guard when the person box briefly contracts, even though the absolute
    # joints remain visible and stable. Prefer reconstructed image coordinates
    # for leg geometry when the live log contains the required anchors.
    leg_keypoints = image_keypoints if image_keypoints is not None else keypoints
    leg_coordinate_limit = float("inf") if image_keypoints is not None else 6.0
    legs_all_valid = _valid_joints(
        leg_keypoints,
        scores,
        leg_joints,
        coordinate_limit=leg_coordinate_limit,
    )
    legs_valid = legs_all_valid & loading_window
    left_knee_angle = _joint_angle(
        leg_keypoints[:, LEFT_HIP],
        leg_keypoints[:, LEFT_KNEE],
        leg_keypoints[:, LEFT_ANKLE],
    )
    right_knee_angle = _joint_angle(
        leg_keypoints[:, RIGHT_HIP],
        leg_keypoints[:, RIGHT_KNEE],
        leg_keypoints[:, RIGHT_ANKLE],
    )
    raw_projected_knee_angle = (left_knee_angle + right_knee_angle) / 2.0
    raw_projected_knee_angle[~legs_all_valid] = np.nan
    projected_knee_angle = _rolling_median(
        raw_projected_knee_angle, smooth_window
    )
    visible_knee_angle = raw_projected_knee_angle.copy()
    visible_knee_angle[~loading_window] = np.nan
    visible_knee_angle = _rolling_median(visible_knee_angle, smooth_window)
    leg_confidence = _confidence(
        legs_valid,
        scores,
        leg_joints,
        scope=loading_window,
    )

    loading_time: float | None = None
    loading_angle: float | None = None
    loading_amount: float | None = None
    valid_loading_indices = np.flatnonzero(np.isfinite(visible_knee_angle) & loading_window)
    if valid_loading_indices.size >= 4:
        loading_index = int(
            valid_loading_indices[np.argmin(visible_knee_angle[valid_loading_indices])]
        )
        loading_time = float(timestamps[loading_index])
        loading_angle = float(visible_knee_angle[loading_index])
        early_end = loading_window_start + 0.35 * max(
            overhead_time - loading_window_start, 0.1
        )
        early = visible_knee_angle[
            np.isfinite(visible_knee_angle)
            & (timestamps >= loading_window_start)
            & (timestamps <= early_end)
        ]
        if early.size >= 2:
            setup_angle = float(np.nanpercentile(early, 75))
            loading_amount = max(0.0, setup_angle - loading_angle)

    observations: list[Observation] = []
    if loading_amount is None or leg_confidence < confidence_threshold:
        observations.append(
            _unavailable(
                "visible_leg_compression",
                "Visible leg compression",
                "degrees",
                "Withheld because the hips, knees, or ankles were not stable enough.",
            )
        )
    else:
        observations.append(
            Observation(
                "visible_leg_compression",
                "Visible leg compression",
                loading_amount,
                "degrees",
                leg_confidence,
                True,
                "Change in the rear-view projected knee angle; this is not a 3D knee-flexion measurement.",
            )
        )

    if loading_time is None or leg_confidence < confidence_threshold:
        observations.append(
            _unavailable(
                "loading_to_overhead_time",
                "Loading-to-overhead timing",
                "seconds",
                "Withheld because the loading-to-drive transition was not reliable.",
            )
        )
    else:
        observations.append(
            Observation(
                "loading_to_overhead_time",
                "Loading-to-overhead timing",
                max(0.0, overhead_time - loading_time),
                "seconds",
                leg_confidence,
                True,
                "Time from deepest visible loading to the body-only overhead phase estimate.",
            )
        )

    torso_joints = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
    torso_valid = _valid_joints(keypoints, scores, torso_joints)
    tilt_values = np.asarray(
        [
            _line_orientation_degrees(float(item.get("shoulder_hip_angle_rad", np.nan)))
            for item in features
        ],
        dtype=np.float64,
    )
    tilt_values[~torso_valid] = np.nan
    tilt_index = (
        int(np.argmin(np.abs(timestamps - loading_time)))
        if loading_time is not None
        else int(np.argmin(np.abs(timestamps - overhead_time)))
    )
    tilt_window = (
        np.abs(timestamps - timestamps[tilt_index]) <= 0.12
    ) & np.isfinite(tilt_values)
    tilt_confidence = _confidence(tilt_window, scores, torso_joints, 0.08)
    if not np.any(tilt_window) or tilt_confidence < confidence_threshold:
        observations.append(
            _unavailable(
                "shoulder_hip_tilt",
                "Shoulder-to-hip tilt",
                "degrees",
                "Withheld because the shoulder or hip line was unstable.",
            )
        )
    else:
        observations.append(
            Observation(
                "shoulder_hip_tilt",
                "Shoulder-to-hip tilt",
                float(abs(np.nanmedian(tilt_values[tilt_window]))),
                "degrees",
                tilt_confidence,
                True,
                "Rear-view shoulder-line orientation relative to the hip line near loading.",
            )
        )

    arm_joints = (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    arm_window = np.abs(timestamps - overhead_time) <= 0.25
    arm_valid = _valid_joints(keypoints, scores, arm_joints) & arm_window
    elbow_angle = _joint_angle(
        keypoints[:, RIGHT_SHOULDER],
        keypoints[:, RIGHT_ELBOW],
        keypoints[:, RIGHT_WRIST],
    )
    elbow_angle[~arm_valid] = np.nan
    arm_confidence = _confidence(arm_valid, scores, arm_joints, 0.12)
    plausible_extension = elbow_angle[np.isfinite(elbow_angle) & (elbow_angle >= 110.0)]
    if plausible_extension.size < 2 or arm_confidence < confidence_threshold:
        observations.append(
            _unavailable(
                "visible_arm_extension",
                "Visible hitting-arm extension",
                "degrees",
                "Withheld because the rear view did not resolve the hitting elbow consistently.",
            )
        )
    else:
        observations.append(
            Observation(
                "visible_arm_extension",
                "Visible hitting-arm extension",
                float(np.nanmedian(np.sort(plausible_extension)[-min(3, plausible_extension.size) :])),
                "degrees",
                arm_confidence,
                True,
                "Largest stable 2D hitting-elbow angle around the overhead phase.",
            )
        )

    finish_start = overhead_time + 0.20
    finish_mask = timestamps >= max(finish_start, end - 0.30 * (end - start))
    finish_joints = (LEFT_ANKLE, RIGHT_ANKLE)
    finish_valid = _valid_joints(keypoints, scores, finish_joints) & finish_mask
    foot_midpoint_x = (keypoints[:, LEFT_ANKLE, 0] + keypoints[:, RIGHT_ANKLE, 0]) / 2.0
    finish_confidence = _confidence(finish_valid, scores, finish_joints, 0.15)
    if np.count_nonzero(finish_valid) < 3 or finish_confidence < confidence_threshold:
        observations.append(
            _unavailable(
                "finish_centering",
                "Finish centering",
                "shoulder_widths",
                "Withheld because both feet were not visible after the overhead phase.",
            )
        )
    else:
        observations.append(
            Observation(
                "finish_centering",
                "Finish centering",
                float(abs(np.nanmedian(foot_midpoint_x[finish_valid]))),
                "shoulder_widths",
                finish_confidence,
                True,
                "Rear-view hip-center offset from the midpoint of the visible feet; it does not measure forward landing distance.",
            )
        )

    phases: list[PhaseEstimate] = []
    loading_reliable = (
        loading_time is not None
        and loading_angle is not None
        and leg_confidence >= confidence_threshold
    )
    if not loading_reliable or loading_amount is None:
        loading_motion_status = "unable_to_assess"
    elif loading_amount >= 10.0:
        loading_motion_status = "clear"
    elif loading_amount >= 4.0:
        loading_motion_status = "subtle"
    else:
        loading_motion_status = "not_observed"
    if loading_reliable and loading_motion_status in {"clear", "subtle"}:
        phases.append(
            PhaseEstimate(
                "loading",
                "Maximum visible loading",
                loading_time,
                leg_confidence,
                True,
                "Deepest reliable projected knee flexion before the overhead action.",
                loading_motion_status,
            )
        )
    else:
        loading_detail = (
            "Leg tracking was reliable, but no meaningful loading movement was observed."
            if loading_motion_status == "not_observed"
            else "Hips, knees, or ankles did not resolve a stable loading point."
        )
        phases.append(
            _phase_unavailable(
                "loading",
                "Maximum visible loading",
                loading_detail,
                motion_status=loading_motion_status,
                confidence=leg_confidence,
            )
        )

    knee_extension_gain: float | None = None
    if loading_reliable and loading_angle is not None:
        extension_samples = visible_knee_angle[
            np.isfinite(visible_knee_angle)
            & (timestamps > loading_time)
            & (timestamps <= min(end, overhead_time + 0.05))
        ]
        if extension_samples.size:
            knee_extension_gain = max(
                0.0,
                float(np.nanmax(extension_samples) - loading_angle),
            )

    # A player can drive upward without leaving the ground or showing a large
    # rear-view knee-angle change. Measure the visible rise of the hip midpoint
    # as a second, independent 2D signal. Absolute image coordinates avoid the
    # false motion caused by a changing person crop. Large apparent rises are
    # rejected because they are usually pose-anchor or crop discontinuities.
    hip_rise: float | None = None
    hip_drive_time: float | None = None
    hip_drive_confidence = 0.0
    if hip_centers is not None and torso_scales is not None:
        hip_window = (
            (timestamps >= loading_window_start)
            & (timestamps <= min(end, overhead_time + 0.05))
        )
        hip_joints = (LEFT_HIP, RIGHT_HIP)
        hip_valid = (
            hip_window
            & np.all(scores[:, hip_joints] >= 0.35, axis=1)
            & np.all(np.isfinite(hip_centers), axis=1)
            & np.isfinite(torso_scales)
            & (torso_scales > 1.0)
        )
        hip_drive_confidence = _confidence(
            hip_valid,
            scores,
            hip_joints,
            required_fraction=0.45,
            scope=hip_window,
        )
        valid_hip_indices = np.flatnonzero(hip_valid)
        if valid_hip_indices.size >= 4 and hip_drive_confidence >= confidence_threshold:
            smoothed_hip_y = _rolling_median(
                np.where(hip_valid, hip_centers[:, 1], np.nan),
                smooth_window,
            )
            reference_candidates = (
                valid_hip_indices[
                    np.abs(timestamps[valid_hip_indices] - loading_time) <= 0.08
                ]
                if loading_time is not None
                else np.asarray([], dtype=np.int64)
            )
            if reference_candidates.size >= 1:
                reference_index = int(
                    reference_candidates[
                        np.argmin(
                            np.abs(timestamps[reference_candidates] - loading_time)
                        )
                    ]
                )
                later_indices = valid_hip_indices[
                    (valid_hip_indices > reference_index)
                    & (timestamps[valid_hip_indices] <= overhead_time + 0.05)
                ]
                scale = float(np.nanmedian(torso_scales[hip_valid]))
                if later_indices.size >= 2 and np.isfinite(scale) and scale > 1.0:
                    peak_rise = float(
                        (
                            smoothed_hip_y[reference_index]
                            - np.nanmin(smoothed_hip_y[later_indices])
                        )
                        / scale
                    )
                    if 0.0 <= peak_rise <= 0.40:
                        hip_rise = peak_rise
                        rise_threshold = 0.05
                        rise_candidates = later_indices[
                            (
                                smoothed_hip_y[reference_index]
                                - smoothed_hip_y[later_indices]
                            )
                            / scale
                            >= rise_threshold
                        ]
                        for candidate in rise_candidates:
                            sustained = later_indices[
                                (timestamps[later_indices] >= timestamps[candidate])
                                & (
                                    timestamps[later_indices]
                                    <= timestamps[candidate] + 0.10
                                )
                            ]
                            if np.count_nonzero(
                                (
                                    smoothed_hip_y[reference_index]
                                    - smoothed_hip_y[sustained]
                                )
                                / scale
                                >= rise_threshold
                            ) >= 2:
                                hip_drive_time = float(timestamps[int(candidate)])
                                break

    knee_drive_time: float | None = None
    knee_drive_confidence = 0.0
    if loading_reliable:
        extension_needed = max(
            5.0,
            min(12.0, 0.30 * (loading_amount if loading_amount is not None else 20.0)),
        )
        drive_candidates = np.flatnonzero(
            np.isfinite(visible_knee_angle)
            & (timestamps > loading_time)
            & (timestamps <= min(end, overhead_time + 0.05))
            & (visible_knee_angle >= loading_angle + extension_needed)
        )
        for candidate in drive_candidates:
            sustained_window = (
                (timestamps >= timestamps[candidate])
                & (timestamps <= timestamps[candidate] + 0.10)
                & np.isfinite(visible_knee_angle)
            )
            if np.count_nonzero(
                visible_knee_angle[sustained_window]
                >= loading_angle + extension_needed
            ) >= 2:
                knee_drive_time = float(timestamps[int(candidate)])
                knee_drive_confidence = leg_confidence
                break

    drive_candidates_with_confidence = [
        (time, confidence)
        for time, confidence in (
            (knee_drive_time, knee_drive_confidence),
            (hip_drive_time, hip_drive_confidence),
        )
        if time is not None and confidence >= confidence_threshold
    ]
    if drive_candidates_with_confidence:
        drive_time, drive_confidence = min(
            drive_candidates_with_confidence, key=lambda item: item[0]
        )
    else:
        drive_time, drive_confidence = None, 0.0

    drive_assessable = loading_reliable or hip_rise is not None
    if (
        knee_extension_gain is not None and knee_extension_gain >= 12.0
    ) or (hip_rise is not None and hip_rise >= 0.15):
        drive_motion_status = "clear"
    elif drive_time is not None or (hip_rise is not None and hip_rise >= 0.05):
        drive_motion_status = "subtle"
    elif drive_assessable:
        drive_motion_status = "not_observed"
    else:
        drive_motion_status = "unable_to_assess"
    if drive_time is not None and drive_confidence >= confidence_threshold:
        phases.append(
            PhaseEstimate(
                "upward_drive",
                "Upward drive",
                drive_time,
                drive_confidence,
                True,
                "First sustained visible knee extension or upward hip movement.",
                drive_motion_status,
            )
        )
    else:
        drive_detail = (
            "Tracking was reliable, but no sustained upward-drive movement was observed."
            if drive_motion_status == "not_observed"
            else "The loading-to-extension transition was not stable enough."
        )
        phases.append(
            _phase_unavailable(
                "upward_drive",
                "Upward drive",
                drive_detail,
                motion_status=drive_motion_status,
                confidence=leg_confidence,
            )
        )

    phase_keypoints = image_keypoints if image_keypoints is not None else keypoints
    stable_scale: float | None = None
    shoulder_y = (
        phase_keypoints[:, LEFT_SHOULDER, 1]
        + phase_keypoints[:, RIGHT_SHOULDER, 1]
    ) / 2.0
    dominant_wrist_height = shoulder_y - phase_keypoints[:, RIGHT_WRIST, 1]
    if image_keypoints is not None and torso_scales is not None:
        stable_scale_window = (
            (timestamps >= max(start, overhead_time - 0.70))
            & (timestamps <= overhead_time - 0.25)
            & np.isfinite(torso_scales)
        )
        stable_scale = (
            float(np.nanmedian(torso_scales[stable_scale_window]))
            if np.any(stable_scale_window)
            else float(np.nanmedian(torso_scales))
        )
        dominant_wrist_height = dominant_wrist_height / max(stable_scale, 1.0)
    overhead_window_start = max(
        start,
        overhead_time - 0.45,
        drive_time if drive_time is not None else start,
    )
    overhead_window = (
        (timestamps >= overhead_window_start)
        & (timestamps <= min(end, overhead_time + 0.30))
    )
    phase_arm_joints = (RIGHT_SHOULDER, RIGHT_WRIST)
    phase_arm_valid = (
        np.all(scores[:, phase_arm_joints] >= 0.35, axis=1)
        & np.all(
            np.isfinite(phase_keypoints[:, phase_arm_joints]), axis=(1, 2)
        )
        & np.isfinite(dominant_wrist_height)
        & (dominant_wrist_height >= 0.20)
        & (dominant_wrist_height <= 3.00)
        & overhead_window
    )
    overhead_extension_time: float | None = None
    overhead_confidence = _confidence(
        phase_arm_valid,
        scores,
        phase_arm_joints,
        0.10,
    )
    if np.count_nonzero(phase_arm_valid) >= 2:
        wrist_component = np.clip(
            (dominant_wrist_height - 0.20) / 1.40,
            0.0,
            1.0,
        )
        phase_elbow_angle = _joint_angle(
            phase_keypoints[:, RIGHT_SHOULDER],
            phase_keypoints[:, RIGHT_ELBOW],
            phase_keypoints[:, RIGHT_WRIST],
        )
        elbow_component = np.clip(
            (phase_elbow_angle - 110.0) / 65.0, 0.0, 1.0
        )
        extension_score = 0.70 * wrist_component + 0.30 * np.nan_to_num(
            elbow_component,
            nan=0.0,
        )
        extension_score[~phase_arm_valid] = -np.inf
        overhead_index = int(np.argmax(extension_score))
        overhead_extension_time = float(timestamps[overhead_index])
    if (
        overhead_extension_time is not None
        and overhead_confidence >= confidence_threshold
    ):
        phases.append(
            PhaseEstimate(
                "overhead_extension",
                "Overhead extension",
                overhead_extension_time,
                overhead_confidence,
                True,
                "Strongest visible combination of hitting-wrist height and elbow extension; not racket-ball contact.",
            )
        )
    else:
        overhead_extension_time = None
        phases.append(
            _phase_unavailable(
                "overhead_extension",
                "Overhead extension",
                "The hitting shoulder or wrist did not resolve a plausible overhead position.",
            )
        )

    # When the first visible leg-extension sample is effectively simultaneous
    # with overhead extension, the recording did not resolve a distinct drive
    # landmark. Keep the overhead estimate and withhold the ambiguous drive.
    if (
        drive_time is not None
        and overhead_extension_time is not None
        and overhead_extension_time - drive_time < 0.08
    ):
        drive_time = None
        phases[1] = _phase_unavailable(
            "upward_drive",
            "Upward drive",
            "Leg extension was visible only at the overhead phase, so a separate drive landmark could not be resolved.",
            motion_status=drive_motion_status,
            confidence=drive_confidence,
        )

    landing_time: float | None = None
    landing_confidence = 0.0
    landing_joints = (LEFT_ANKLE, RIGHT_ANKLE)
    if (
        hip_centers is not None
        and torso_scales is not None
        and overhead_extension_time is not None
    ):
        landing_window = (
            (timestamps >= max(start, overhead_extension_time - 0.08))
            & (timestamps <= end)
        )
        landing_valid = (
            _valid_joints(keypoints, scores, landing_joints) & landing_window
        )
        foot_midpoint_y_px = hip_centers[:, 1] + torso_scales * (
            keypoints[:, LEFT_ANKLE, 1] + keypoints[:, RIGHT_ANKLE, 1]
        ) / 2.0
        foot_midpoint_y_px[~landing_valid] = np.nan
        foot_midpoint_y_px = _rolling_median(foot_midpoint_y_px, smooth_window)
        valid_landing_indices = np.flatnonzero(
            np.isfinite(foot_midpoint_y_px) & landing_window
        )
        if valid_landing_indices.size >= 4:
            airborne_index = int(
                valid_landing_indices[
                    np.argmin(foot_midpoint_y_px[valid_landing_indices])
                ]
            )
            after_airborne = valid_landing_indices[
                valid_landing_indices > airborne_index
            ]
            if after_airborne.size >= 2:
                airborne_y = float(foot_midpoint_y_px[airborne_index])
                landed_y = float(np.nanmax(foot_midpoint_y_px[after_airborne]))
                excursion = landed_y - airborne_y
                scale = float(np.nanmedian(torso_scales[landing_window]))
                if excursion >= 0.08 * max(scale, 1.0):
                    recovered_y = airborne_y + 0.75 * excursion
                    # A takeoff frame immediately around overhead extension can
                    # already satisfy the vertical-recovery threshold in noisy
                    # rear-view poses. Require a short post-overhead interval so
                    # that takeoff cannot be reported as landing.
                    recovered = after_airborne[
                        (foot_midpoint_y_px[after_airborne] >= recovered_y)
                        & (
                            timestamps[after_airborne]
                            >= overhead_extension_time + 0.08
                        )
                    ]
                    if recovered.size:
                        landing_index = int(recovered[0])
                        landing_time = float(timestamps[landing_index])
                        landing_confidence = _confidence(
                            landing_valid,
                            scores,
                            landing_joints,
                            0.12,
                        ) * float(np.clip(excursion / (0.20 * max(scale, 1.0)), 0.5, 1.0))
    if landing_time is not None and landing_confidence >= confidence_threshold:
        phases.append(
            PhaseEstimate(
                "landing",
                "Landing",
                landing_time,
                landing_confidence,
                True,
                "First substantial return of the visible feet after their airborne high point.",
            )
        )
    else:
        phases.append(
            _phase_unavailable(
                "landing",
                "Landing",
                "Absolute body anchors or stable feet did not resolve an airborne-to-ground transition.",
            )
        )

    finish_time: float | None = None
    finish_search_start = (
        landing_time
        if landing_time is not None
        else (overhead_extension_time or overhead_time) + 0.10
    )
    finish_phase_window = (
        (timestamps >= finish_search_start)
        & (timestamps <= min(sample_end, finish_search_start + 0.32))
    )
    wrist_y = keypoints[:, RIGHT_WRIST, 1].copy()
    finish_wrist_valid = (
        finish_phase_window
        & (scores[:, RIGHT_WRIST] >= 0.20)
        & np.isfinite(wrist_y)
        & (np.abs(wrist_y) <= 6.0)
    )
    finish_phase_confidence = (
        float(np.mean(scores[finish_wrist_valid, RIGHT_WRIST]))
        if np.any(finish_wrist_valid)
        else 0.0
    )
    if np.count_nonzero(finish_wrist_valid) >= 2:
        smoothed_wrist_y = _rolling_median(
            np.where(finish_wrist_valid, wrist_y, np.nan),
            _odd_window(timestamps, 0.08),
        )
        valid_indices = np.flatnonzero(
            finish_wrist_valid & np.isfinite(smoothed_wrist_y)
        )
        local_low_points = [
            int(index)
            for index in valid_indices
            if 0 < index < timestamps.size - 1
            and np.isfinite(smoothed_wrist_y[index - 1])
            and np.isfinite(smoothed_wrist_y[index + 1])
            and smoothed_wrist_y[index] >= smoothed_wrist_y[index - 1]
            and smoothed_wrist_y[index] >= smoothed_wrist_y[index + 1]
        ]
        low_index = (
            local_low_points[0]
            if local_low_points
            else int(valid_indices[np.argmax(smoothed_wrist_y[valid_indices])])
        )
        following = valid_indices[valid_indices > low_index]
        if (
            following.size
            and smoothed_wrist_y[int(following[0])]
            <= smoothed_wrist_y[low_index] + 0.03
        ):
            low_index = int(following[0])
        finish_time = float(timestamps[low_index])
    finish_confidence_threshold = max(0.30, confidence_threshold - 0.25)
    if (
        finish_time is not None
        and finish_phase_confidence >= finish_confidence_threshold
    ):
        phases.append(
            PhaseEstimate(
                "finish",
                "Follow-through completion",
                finish_time,
                finish_phase_confidence,
                True,
                "First resolved low point of the hitting wrist after landing, before recovery motion.",
            )
        )
    else:
        phases.append(
            _phase_unavailable(
                "finish",
                "Follow-through completion",
                "The hitting wrist did not resolve a reliable low point after landing.",
            )
        )

    phase_by_key = {item.key: item for item in phases}
    phase_measurements: dict[str, list[PhaseMeasurement]] = {
        item.key: [] for item in phases
    }

    def nearest_phase_index(phase_key: str) -> int | None:
        phase = phase_by_key[phase_key]
        if not phase.available or phase.time is None:
            return None
        index = int(np.argmin(np.abs(timestamps - phase.time)))
        if abs(float(timestamps[index]) - phase.time) > 0.08:
            return None
        return index

    def frame_confidence(
        phase_key: str,
        index: int | None,
        joints: Sequence[int],
        threshold: float = 0.35,
        coordinate_limit: float | None = 6.0,
    ) -> float:
        if index is None:
            return 0.0
        coordinates = keypoints[index, joints]
        if (
            np.any(scores[index, joints] < threshold)
            or not np.all(np.isfinite(coordinates))
            or (
                coordinate_limit is not None
                and np.any(np.abs(coordinates) > coordinate_limit)
            )
        ):
            return 0.0
        return float(
            min(
                phase_by_key[phase_key].confidence,
                np.mean(np.minimum(scores[index, joints], 1.0)),
            )
        )

    def add_frame_measurement(
        phase_key: str,
        key: str,
        label: str,
        unit: str,
        value: float | None,
        index: int | None,
        joints: Sequence[int],
        detail: str,
        coordinate_limit: float | None = 6.0,
        minimum_value: float | None = None,
        maximum_value: float | None = None,
    ) -> None:
        confidence = frame_confidence(
            phase_key, index, joints, coordinate_limit=coordinate_limit
        )
        plausible_value = (
            value is not None
            and np.isfinite(value)
            and (minimum_value is None or value >= minimum_value)
            and (maximum_value is None or value <= maximum_value)
        )
        if not plausible_value or confidence < confidence_threshold:
            phase_measurements[phase_key].append(
                _measurement_unavailable(
                    phase_key,
                    key,
                    label,
                    unit,
                    "Withheld because the phase frame or required joints were not reliable enough.",
                )
            )
            return
        phase_measurements[phase_key].append(
            PhaseMeasurement(
                phase_key,
                key,
                label,
                float(value),
                unit,
                confidence,
                True,
                detail,
            )
        )

    def add_phase_duration(
        phase_key: str,
        key: str,
        label: str,
        first_key: str,
        second_key: str,
    ) -> None:
        first = phase_by_key[first_key]
        second = phase_by_key[second_key]
        if (
            not first.available
            or first.time is None
            or not second.available
            or second.time is None
            or second.time < first.time
        ):
            phase_measurements[phase_key].append(
                _measurement_unavailable(
                    phase_key,
                    key,
                    label,
                    "seconds",
                    "Withheld because one or both phase landmarks were unavailable.",
                )
            )
            return
        phase_measurements[phase_key].append(
            PhaseMeasurement(
                phase_key,
                key,
                label,
                float(second.time - first.time),
                "seconds",
                min(first.confidence, second.confidence),
                True,
                "Elapsed time between the two resolved body-phase landmarks.",
            )
        )

    loading_frame = nearest_phase_index("loading")
    add_frame_measurement(
        "loading",
        "projected_knee_angle_at_loading",
        "Projected knee angle at loading",
        "degrees",
        loading_angle,
        loading_frame,
        leg_joints,
        "Mean left/right 2D knee angle at maximum visible loading; not a 3D flexion angle.",
        None if image_keypoints is not None else 6.0,
    )
    add_frame_measurement(
        "loading",
        "visible_leg_compression_at_loading",
        "Visible leg compression at loading",
        "degrees",
        loading_amount,
        loading_frame,
        leg_joints,
        "Reduction in projected knee angle from setup to maximum visible loading.",
        None if image_keypoints is not None else 6.0,
    )
    add_frame_measurement(
        "loading",
        "shoulder_hip_tilt_at_loading",
        "Shoulder-to-hip tilt at loading",
        "degrees",
        abs(float(tilt_values[loading_frame]))
        if loading_frame is not None and np.isfinite(tilt_values[loading_frame])
        else None,
        loading_frame,
        torso_joints,
        "Absolute rear-view shoulder-line orientation relative to the hip line.",
    )

    drive_frame = nearest_phase_index("upward_drive")
    add_phase_duration(
        "upward_drive",
        "loading_to_drive_time",
        "Loading-to-drive time",
        "loading",
        "upward_drive",
    )
    drive_gain = knee_extension_gain
    add_frame_measurement(
        "upward_drive",
        "projected_knee_extension_gain",
        "Projected knee extension gain",
        "degrees",
        drive_gain,
        drive_frame,
        leg_joints,
        "Largest increase in mean 2D knee angle from maximum loading through the overhead action.",
        None if image_keypoints is not None else 6.0,
    )
    drive_duration = (
        drive_time - loading_time
        if drive_time is not None and loading_time is not None and drive_time > loading_time
        else None
    )
    add_frame_measurement(
        "upward_drive",
        "projected_knee_extension_rate",
        "Projected knee extension rate",
        "degrees_per_second",
        drive_gain / drive_duration
        if drive_gain is not None and drive_duration is not None
        else None,
        drive_frame,
        leg_joints,
        "Projected knee-angle gain divided by loading-to-drive time; not joint angular velocity in 3D.",
        None if image_keypoints is not None else 6.0,
    )
    add_frame_measurement(
        "upward_drive",
        "visible_hip_rise_during_drive",
        "Visible hip rise during drive",
        "torso_scales",
        hip_rise,
        drive_frame,
        (LEFT_HIP, RIGHT_HIP),
        "Upward image-space movement of the hip midpoint, normalized by body scale; this is not jump height.",
        None,
    )

    overhead_frame = nearest_phase_index("overhead_extension")
    overhead_elbow = (
        float(
            _joint_angle(
                phase_keypoints[overhead_frame : overhead_frame + 1, RIGHT_SHOULDER],
                phase_keypoints[overhead_frame : overhead_frame + 1, RIGHT_ELBOW],
                phase_keypoints[overhead_frame : overhead_frame + 1, RIGHT_WRIST],
            )[0]
        )
        if overhead_frame is not None
        else None
    )
    add_frame_measurement(
        "overhead_extension",
        "hitting_elbow_angle_at_overhead",
        "Hitting-elbow angle at overhead extension",
        "degrees",
        overhead_elbow,
        overhead_frame,
        arm_joints,
        "2D angle of the right shoulder, elbow, and wrist at the overhead-extension landmark.",
        None,
    )
    add_frame_measurement(
        "overhead_extension",
        "wrist_height_above_shoulders",
        "Hitting-wrist height above shoulders",
        "shoulder_widths",
        float(dominant_wrist_height[overhead_frame])
        if overhead_frame is not None and np.isfinite(dominant_wrist_height[overhead_frame])
        else None,
        overhead_frame,
        (LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_WRIST),
        "Vertical wrist height above the shoulder midpoint, normalized by the stable pre-overhead body scale.",
        None,
        minimum_value=0.20,
        maximum_value=3.00,
    )
    add_frame_measurement(
        "overhead_extension",
        "shoulder_hip_tilt_at_overhead",
        "Shoulder-to-hip tilt at overhead extension",
        "degrees",
        abs(float(tilt_values[overhead_frame]))
        if overhead_frame is not None and np.isfinite(tilt_values[overhead_frame])
        else None,
        overhead_frame,
        torso_joints,
        "Absolute rear-view shoulder-line orientation relative to the hip line.",
        None,
    )

    stable_body_keypoints = keypoints
    if torso_scales is not None and stable_scale is not None:
        stable_body_keypoints = keypoints * (
            torso_scales / max(stable_scale, 1.0)
        )[:, None, None]
    stable_foot_midpoint_x = (
        stable_body_keypoints[:, LEFT_ANKLE, 0]
        + stable_body_keypoints[:, RIGHT_ANKLE, 0]
    ) / 2.0

    landing_frame = nearest_phase_index("landing")
    add_phase_duration(
        "landing",
        "overhead_to_landing_time",
        "Overhead-to-landing time",
        "overhead_extension",
        "landing",
    )
    add_frame_measurement(
        "landing",
        "hip_offset_from_feet_at_landing",
        "Hip offset from feet at landing",
        "shoulder_widths",
        abs(float(stable_foot_midpoint_x[landing_frame]))
        if landing_frame is not None and np.isfinite(stable_foot_midpoint_x[landing_frame])
        else None,
        landing_frame,
        (LEFT_ANKLE, RIGHT_ANKLE),
        "Rear-view lateral distance between the hip origin and visible-foot midpoint; it does not measure forward landing distance.",
        maximum_value=2.50,
    )
    add_frame_measurement(
        "landing",
        "projected_knee_angle_at_landing",
        "Projected knee angle at landing",
        "degrees",
        float(projected_knee_angle[landing_frame])
        if landing_frame is not None and np.isfinite(projected_knee_angle[landing_frame])
        else None,
        landing_frame,
        leg_joints,
        "Mean left/right 2D knee angle at the landing landmark.",
    )

    finish_frame = nearest_phase_index("finish")
    add_phase_duration(
        "finish",
        "landing_to_finish_time",
        "Landing-to-follow-through time",
        "landing",
        "finish",
    )
    add_frame_measurement(
        "finish",
        "hitting_wrist_lateral_offset_at_finish",
        "Hitting-wrist lateral offset at follow-through",
        "shoulder_widths",
        abs(float(stable_body_keypoints[finish_frame, RIGHT_WRIST, 0]))
        if finish_frame is not None
        else None,
        finish_frame,
        (RIGHT_WRIST,),
        "Absolute lateral distance between the hitting wrist and hip origin in the normalized rear view.",
        maximum_value=3.00,
    )
    add_frame_measurement(
        "finish",
        "hip_offset_from_feet_at_finish",
        "Hip offset from feet at follow-through",
        "shoulder_widths",
        abs(float(stable_foot_midpoint_x[finish_frame]))
        if finish_frame is not None and np.isfinite(stable_foot_midpoint_x[finish_frame])
        else None,
        finish_frame,
        (LEFT_ANKLE, RIGHT_ANKLE),
        "Rear-view lateral distance between the hip origin and visible-foot midpoint at follow-through completion.",
        maximum_value=2.50,
    )

    has_absolute_motion = all(value is not None for value in absolute_hips)
    return {
        "start": start,
        "end": end,
        "duration": end - start,
        "phase_analysis_end": sample_end,
        "overhead_phase_time": overhead_time,
        "loading_time": loading_time,
        "status": "ok",
        "absolute_motion_available": has_absolute_motion,
        "phases": [item.__dict__ for item in phases],
        "phase_durations": _phase_durations(phases),
        "phase_measurements": {
            key: [item.__dict__ for item in values]
            for key, values in phase_measurements.items()
        },
        "observations": [item.__dict__ for item in observations],
    }


class LiveRearServeCoach:
    """Emit rear-view feedback shortly after a body-only serve peak completes."""

    def __init__(
        self,
        *,
        history_seconds: float = 20.0,
        analysis_interval_seconds: float = 0.20,
    ) -> None:
        self.history_seconds = history_seconds
        self.analysis_interval_seconds = analysis_interval_seconds
        self.records: list[dict[str, Any]] = []
        self.processed_peaks: list[float] = []
        self.assessment_history: list[dict[str, Any]] = []
        self.last_analysis_at = float("-inf")
        self.serve_count = 0

    def observe(self, record: dict[str, Any]) -> list[dict[str, Any]]:
        current_time = float(record["time_seconds"])
        self.records.append(record)
        cutoff = current_time - self.history_seconds
        while self.records and float(self.records[0]["time_seconds"]) < cutoff:
            self.records.pop(0)
        if (
            len(self.records) < 7
            or current_time - self.last_analysis_at < self.analysis_interval_seconds
        ):
            return []
        self.last_analysis_at = current_time
        try:
            timeline = build_timeline_from_records(
                self.records,
                video="live-session",
                camera_view="rear",
            )
        except ValueError:
            return []
        proposals = propose_field_session(timeline, FIELD_SESSION_PARAMETERS)
        completed = [
            proposal
            for proposal in proposals
            if proposal.peak is not None
            and current_time >= proposal.peak + LIVE_PEAK_STABILIZATION_SECONDS
            and all(abs(proposal.peak - prior) >= 0.35 for prior in self.processed_peaks)
            and (
                not self.processed_peaks
                or proposal.peak
                >= self.processed_peaks[-1] + FIELD_SESSION_PARAMETERS.minimum_separation
            )
        ]
        assessments: list[dict[str, Any]] = []
        for proposal in completed:
            assert proposal.peak is not None
            assessment = analyze_serve_records(
                self.records,
                proposal.start,
                min(current_time, proposal.peak + FIELD_SESSION_PARAMETERS.after_peak),
                proposal.peak,
                analysis_end=current_time,
            )
            self.serve_count += 1
            assessment["serve_number"] = self.serve_count
            assessment["detector_score"] = proposal.score
            assessment["overhead_phase_source"] = "live_completed_motion_gate_v1_peak"
            assessment["coaching_feedback"] = personal_baseline_feedback(
                assessment,
                self.assessment_history[-12:],
                baseline_kind="prior_live_serves",
            )
            assessments.append(assessment)
            self.assessment_history.append(assessment)
            self.processed_peaks.append(proposal.peak)
        return assessments


def live_feedback_lines(assessment: dict[str, Any]) -> list[str]:
    """Compact text suitable for the live OpenCV overlay and terminal."""
    lines = [f"Serve {assessment['serve_number']} analyzed"]
    phases = assessment.get("phases", [])
    if phases:
        available_phases = sum(bool(item.get("available")) for item in phases)
        lines.append(f"Body phases resolved: {available_phases}/{len(phases)}")
        by_key = {item.get("key"): item for item in phases}
        loading_status = by_key.get("loading", {}).get("motion_status")
        drive_status = by_key.get("upward_drive", {}).get("motion_status")
        if loading_status and drive_status:
            readable = {
                "clear": "clear",
                "subtle": "subtle",
                "not_observed": "not observed",
                "unable_to_assess": "unable to assess",
            }
            lines.append(
                "Leg motion: "
                f"loading {readable.get(loading_status, loading_status)}, "
                f"drive {readable.get(drive_status, drive_status)}"
            )
    coaching_cues = assessment.get("coaching_feedback", {}).get("cues", [])
    if coaching_cues:
        lines.append(coaching_cues[0]["short_message"])
    else:
        coaching_status = assessment.get("coaching_feedback", {}).get("status")
        if coaching_status == "within_recent_measurable_pattern":
            lines.append("No large change in reliable measurements")
        elif coaching_status == "building_personal_baseline":
            lines.append("Learning personal baseline from reliable serves")
    preferred = (
        "visible_leg_compression",
        "loading_to_overhead_time",
        "visible_arm_extension",
        "finish_centering",
    )
    by_key = {
        item["key"]: item
        for item in assessment.get("observations", [])
        if item.get("available")
    }
    for key in preferred:
        if len(lines) >= 4:
            break
        item = by_key.get(key)
        if item is None:
            continue
        if item["unit"] == "degrees":
            value = f"{item['value']:.0f} deg"
        elif item["unit"] == "seconds":
            value = f"{item['value']:.2f} s"
        else:
            value = f"{item['value']:.2f} {item['unit']}"
        lines.append(f"{item['label']}: {value}")
    if len(lines) == 1:
        lines.append("Measurements withheld: improve full-body visibility")
    return lines


def _session_summary(assessments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values: dict[str, list[tuple[str, str, float]]] = {}
    for assessment in assessments:
        for observation in assessment.get("observations", []):
            if observation.get("available") and observation.get("value") is not None:
                values.setdefault(observation["key"], []).append(
                    (
                        observation["label"],
                        observation["unit"],
                        float(observation["value"]),
                    )
                )
    summary: list[dict[str, Any]] = []
    for key, samples in values.items():
        numbers = np.asarray([sample[2] for sample in samples], dtype=np.float64)
        if numbers.size < 2:
            continue
        median = float(np.median(numbers))
        summary.append(
            {
                "key": key,
                "label": samples[0][0],
                "unit": samples[0][1],
                "available_serves": int(numbers.size),
                "median": median,
                "minimum": float(np.min(numbers)),
                "maximum": float(np.max(numbers)),
                "median_absolute_deviation": float(np.median(np.abs(numbers - median))),
            }
        )
    return summary


def _phase_summary(assessments: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize phase availability and adjacent-phase timing for a session."""
    phase_order = (
        ("loading", "Maximum visible loading"),
        ("upward_drive", "Upward drive"),
        ("overhead_extension", "Overhead extension"),
        ("landing", "Landing"),
        ("finish", "Follow-through completion"),
    )
    total = len(assessments)
    availability = []
    for key, label in phase_order:
        count = sum(
            any(
                item.get("key") == key and item.get("available")
                for item in assessment.get("phases", [])
            )
            for assessment in assessments
        )
        status_counts: dict[str, int] = {}
        for assessment in assessments:
            phase = next(
                (
                    item
                    for item in assessment.get("phases", [])
                    if item.get("key") == key
                ),
                None,
            )
            if phase is None:
                continue
            status = str(phase.get("motion_status", "detected"))
            status_counts[status] = status_counts.get(status, 0) + 1
        availability.append(
            {
                "key": key,
                "label": label,
                "available_serves": count,
                "total_serves": total,
                "availability_rate": count / total if total else 0.0,
                "motion_status_counts": status_counts,
            }
        )

    duration_values: dict[str, list[dict[str, Any]]] = {}
    for assessment in assessments:
        for duration in assessment.get("phase_durations", []):
            duration_values.setdefault(duration["key"], []).append(duration)
    timing = []
    for key, samples in duration_values.items():
        values = np.asarray([item["seconds"] for item in samples], dtype=np.float64)
        timing.append(
            {
                "key": key,
                "label": samples[0]["label"],
                "median_seconds": float(np.median(values)),
                "minimum_seconds": float(np.min(values)),
                "maximum_seconds": float(np.max(values)),
                "available_serves": int(values.size),
            }
        )
    return {"availability": availability, "timing": timing}


def _phase_measurement_summary(
    assessments: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize each phase-bound measurement without turning it into a grade."""
    catalog: dict[str, dict[str, Any]] = {}
    for assessment in assessments:
        for phase, measurements in assessment.get("phase_measurements", {}).items():
            for measurement in measurements:
                entry = catalog.setdefault(
                    measurement["key"],
                    {
                        "phase": phase,
                        "key": measurement["key"],
                        "label": measurement["label"],
                        "unit": measurement["unit"],
                        "values": [],
                    },
                )
                if measurement.get("available") and measurement.get("value") is not None:
                    entry["values"].append(float(measurement["value"]))

    total = len(assessments)
    result: list[dict[str, Any]] = []
    for entry in catalog.values():
        values = np.asarray(entry.pop("values"), dtype=np.float64)
        item = {
            **entry,
            "available_serves": int(values.size),
            "total_serves": total,
            "availability_rate": float(values.size / total) if total else 0.0,
        }
        if values.size:
            median = float(np.median(values))
            item.update(
                {
                    "median": median,
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                    "median_absolute_deviation": float(
                        np.median(np.abs(values - median))
                    ),
                }
            )
        result.append(item)
    return result


COACHING_MEASUREMENT_PRIORITY = (
    "visible_leg_compression_at_loading",
    "projected_knee_angle_at_loading",
    "loading_to_drive_time",
    "projected_knee_extension_rate",
    "hitting_elbow_angle_at_overhead",
    "wrist_height_above_shoulders",
    "shoulder_hip_tilt_at_overhead",
    "overhead_to_landing_time",
    "hip_offset_from_feet_at_landing",
    "projected_knee_angle_at_landing",
    "landing_to_finish_time",
    "hip_offset_from_feet_at_finish",
)
COACHING_ACTIONABLE_DIRECTIONS = {
    "visible_leg_compression_at_loading": {"lower"},
    "projected_knee_angle_at_loading": {"higher"},
    "loading_to_drive_time": {"higher"},
    "projected_knee_extension_rate": {"lower"},
    "hitting_elbow_angle_at_overhead": {"lower"},
    "wrist_height_above_shoulders": {"lower"},
    "hip_offset_from_feet_at_landing": {"higher"},
    "landing_to_finish_time": {"higher"},
    "hip_offset_from_feet_at_finish": {"higher"},
}
COACHING_PLAUSIBLE_RANGES = {
    "visible_leg_compression_at_loading": (0.0, 60.0),
    "projected_knee_angle_at_loading": (70.0, 180.0),
    "loading_to_drive_time": (0.03, 1.00),
    "projected_knee_extension_rate": (0.0, 500.0),
    "hitting_elbow_angle_at_overhead": (110.0, 180.0),
    "wrist_height_above_shoulders": (0.20, 3.00),
    "shoulder_hip_tilt_at_overhead": (0.0, 60.0),
    "overhead_to_landing_time": (0.08, 2.00),
    "hip_offset_from_feet_at_landing": (0.0, 2.50),
    "projected_knee_angle_at_landing": (70.0, 180.0),
    "landing_to_finish_time": (0.0, 0.80),
    "hip_offset_from_feet_at_finish": (0.0, 2.50),
}
COACHING_PHASE_PRIORITY = (
    "loading",
    "upward_drive",
)
COACHING_PHASE_STATUS_SCORE = {
    "not_observed": 0.0,
    "subtle": 1.0,
    "clear": 2.0,
}
COACHING_PHASE_ACTIVE_REFERENCE_FRACTION = 0.70


def _coaching_measurement_is_plausible(item: dict[str, Any]) -> bool:
    bounds = COACHING_PLAUSIBLE_RANGES.get(str(item.get("key")))
    if bounds is None:
        return True
    value = float(item["value"])
    return bounds[0] <= value <= bounds[1]


def _assessable_phase_statuses(
    assessment: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        str(item["key"]): item
        for item in assessment.get("phases", [])
        if item.get("motion_status") in COACHING_PHASE_STATUS_SCORE
        and float(item.get("confidence", 0.0))
        >= COACHING_MIN_MEASUREMENT_CONFIDENCE
    }


def _phase_status_coaching_message(phase_key: str) -> tuple[str, str]:
    if phase_key == "loading":
        return (
            "This serve showed less visible loading movement than your recent "
            "reliably tracked serves. If that was unintended, settle into a "
            "clear loaded position before driving upward.",
            "Loading movement not observed versus recent pattern",
        )
    return (
        "This serve showed less visible upward-drive movement than your recent "
        "reliably tracked serves. If that was unintended, move continuously "
        "from loading into the upward reach.",
        "Upward drive not observed versus recent pattern",
    )


def _available_measurements(
    assessment: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        item["key"]: item
        for measurements in assessment.get("phase_measurements", {}).values()
        for item in measurements
        if item.get("available")
        and item.get("value") is not None
        and float(item.get("confidence", 0.0)) >= COACHING_MIN_MEASUREMENT_CONFIDENCE
        and _coaching_measurement_is_plausible(item)
    }


def _coaching_message(
    key: str,
    direction: str,
) -> tuple[str, str]:
    descriptions = {
        "visible_leg_compression_at_loading": "visible leg compression",
        "projected_knee_angle_at_loading": "projected knee angle at loading",
        "loading_to_drive_time": "loading-to-drive time",
        "projected_knee_extension_rate": "projected knee-extension rate",
        "hitting_elbow_angle_at_overhead": "hitting-arm extension",
        "wrist_height_above_shoulders": "hitting-wrist height",
        "shoulder_hip_tilt_at_overhead": "shoulder-to-hip tilt",
        "overhead_to_landing_time": "overhead-to-landing time",
        "hip_offset_from_feet_at_landing": "lateral hip-to-foot offset at landing",
        "projected_knee_angle_at_landing": "projected knee angle at landing",
        "landing_to_finish_time": "landing-to-follow-through time",
        "hip_offset_from_feet_at_finish": "lateral hip-to-foot offset at follow-through",
    }
    description = descriptions.get(key, key.replace("_", " "))
    short = f"{description.capitalize()} {direction} than recent baseline"
    if key == "visible_leg_compression_at_loading" and direction == "lower":
        message = (
            "This serve used less visible leg compression than your recent "
            "measurable pattern. If that was unintended, establish a clear "
            "loaded position before driving upward."
        )
    elif key == "projected_knee_extension_rate" and direction == "lower":
        message = (
            "Visible leg extension developed more slowly than your recent "
            "pattern. If that was unintended, look for a continuous transition "
            "from loading into the upward drive."
        )
    elif key == "hitting_elbow_angle_at_overhead" and direction == "lower":
        message = (
            "The hitting arm appeared less extended at the overhead landmark "
            "than in your recent serves. If that was unintended, use a simple "
            "reach-up cue on the next serve."
        )
    elif key == "wrist_height_above_shoulders" and direction == "lower":
        message = (
            "The hitting wrist reached lower relative to the shoulders than in "
            "your recent serves. If that was unintended, focus on reaching "
            "upward through the hitting arm."
        )
    elif key in {
        "hip_offset_from_feet_at_landing",
        "hip_offset_from_feet_at_finish",
    } and direction == "higher":
        moment = "landing" if key.endswith("landing") else "follow-through"
        message = (
            f"The body was more laterally offset over the visible feet at {moment} "
            "than in your recent serves. If that was unintended, finish with a "
            "balanced base before beginning recovery."
        )
    else:
        message = (
            f"This serve's {description} was {direction} than your recent "
            "measurable pattern. Treat this as a consistency observation; the "
            "current system does not classify the change as good or bad."
        )
    return message, short


def personal_baseline_feedback(
    assessment: dict[str, Any],
    reference_assessments: Sequence[dict[str, Any]],
    *,
    baseline_kind: str = "recent_serves",
    maximum_cues: int = 1,
) -> dict[str, Any]:
    """Compare one serve with reliable measurements from the same player."""
    current = _available_measurements(assessment)
    reference = [_available_measurements(item) for item in reference_assessments]
    current_phases = _assessable_phase_statuses(assessment)
    reference_phases = [
        _assessable_phase_statuses(item) for item in reference_assessments
    ]
    cues: list[CoachingCue] = []
    comparable_measurements = 0
    comparable_phase_patterns = 0
    for key in COACHING_MEASUREMENT_PRIORITY:
        measurement = current.get(key)
        if measurement is None:
            continue
        samples = [item[key] for item in reference if key in item]
        if len(samples) < PERSONAL_BASELINE_MIN_SAMPLES:
            continue
        comparable_measurements += 1
        values = np.asarray([float(item["value"]) for item in samples])
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        floor = PERSONAL_BASELINE_NOISE_FLOORS.get(measurement["unit"], 0.0)
        notable_difference = max(3.5 * mad, 1.5 * floor)
        difference = float(measurement["value"]) - median
        if abs(difference) <= notable_difference:
            continue
        direction = "higher" if difference > 0.0 else "lower"
        if direction not in COACHING_ACTIONABLE_DIRECTIONS.get(key, set()):
            continue
        message, short_message = _coaching_message(key, direction)
        reference_confidence = float(
            np.median([float(item["confidence"]) for item in samples])
        )
        cues.append(
            CoachingCue(
                phase=measurement["phase"],
                measurement_key=key,
                direction=direction,
                value=float(measurement["value"]),
                baseline_median=median,
                difference=difference,
                unit=measurement["unit"],
                confidence=min(
                    float(measurement["confidence"]), reference_confidence
                ),
                salience=abs(difference) / max(notable_difference, 1e-9),
                message=message,
                short_message=short_message,
            )
        )

    for phase_key in COACHING_PHASE_PRIORITY:
        current_phase = current_phases.get(phase_key)
        if current_phase is None:
            continue
        samples = [item[phase_key] for item in reference_phases if phase_key in item]
        if len(samples) < PERSONAL_BASELINE_MIN_SAMPLES:
            continue
        comparable_phase_patterns += 1
        reference_scores = np.asarray(
            [COACHING_PHASE_STATUS_SCORE[item["motion_status"]] for item in samples],
            dtype=np.float64,
        )
        active_fraction = float(np.mean(reference_scores >= 1.0))
        if (
            current_phase["motion_status"] != "not_observed"
            or active_fraction < COACHING_PHASE_ACTIVE_REFERENCE_FRACTION
        ):
            continue
        baseline_median = float(np.median(reference_scores))
        if baseline_median < 1.0:
            continue
        message, short_message = _phase_status_coaching_message(phase_key)
        cues.append(
            CoachingCue(
                phase=phase_key,
                measurement_key=f"{phase_key}_motion_status",
                direction="lower",
                value=0.0,
                baseline_median=baseline_median,
                difference=-baseline_median,
                unit="ordinal_motion_status",
                confidence=min(
                    float(current_phase["confidence"]),
                    float(np.median([float(item["confidence"]) for item in samples])),
                ),
                salience=1.0 + active_fraction,
                message=message,
                short_message=short_message,
            )
        )

    cue_priority = COACHING_MEASUREMENT_PRIORITY + tuple(
        f"{key}_motion_status" for key in COACHING_PHASE_PRIORITY
    )
    priority = {key: index for index, key in enumerate(cue_priority)}
    cues.sort(
        key=lambda item: (-item.salience, priority.get(item.measurement_key, len(priority)))
    )
    selected = cues[:maximum_cues]
    if selected:
        status = "session_relative_observations"
    elif comparable_measurements or comparable_phase_patterns:
        status = "within_recent_measurable_pattern"
    else:
        status = "building_personal_baseline"
    return {
        "status": status,
        "baseline_kind": baseline_kind,
        "reference_serves": len(reference_assessments),
        "minimum_reference_samples_per_measurement": PERSONAL_BASELINE_MIN_SAMPLES,
        "comparable_measurements": comparable_measurements,
        "comparable_phase_patterns": comparable_phase_patterns,
        "interpretation": (
            "Personal consistency feedback only; it is not a universal "
            "technique grade or injury-risk assessment."
        ),
        "cues": [item.__dict__ for item in selected],
    }


def analyze_pose_log(
    pose_log: Path,
    annotation_path: Path | None = None,
    *,
    video: str | None = None,
    camera_view: str = "rear",
) -> dict[str, Any]:
    records = [json.loads(line) for line in pose_log.open() if line.strip()]
    document = (
        json.loads(annotation_path.read_text(encoding="utf-8"))
        if annotation_path is not None
        else {
            "video": video or pose_log.stem,
            "camera_view": camera_view,
            "segments": [],
        }
    )
    timeline = build_timeline(
        pose_log,
        annotation_path,
        video=video,
        camera_view=camera_view,
    )
    # Keep annotated edited-video evaluations on the frozen version-two
    # detector. Continuous field sessions use the hitting-wrist high point,
    # which avoids counting preparation and overhead as separate serves.
    annotated_segments = [
        item for item in document.get("segments", []) if item.get("label") == "serve"
    ]
    parameters = FROZEN_V2_PARAMETERS if annotated_segments else FIELD_SESSION_PARAMETERS
    proposals = (
        propose(timeline, parameters)
        if annotated_segments
        else propose_field_session(timeline, parameters)
    )
    truth = [
        Interval(float(item["start"]), float(item["end"]), label="serve")
        for item in annotated_segments
    ]
    if truth:
        matches, _, _ = match_intervals(proposals, truth, minimum_iou=0.30)
        predicted_peak_by_truth = {
            (actual.start, actual.end): proposal.peak
            for proposal, actual, _ in matches
            if proposal.peak is not None
        }
        segments_to_analyze: list[dict[str, Any]] = annotated_segments
        detection_mode = "annotated_intervals_with_version_two_detector_peak"
    else:
        predicted_peak_by_truth = {
            (proposal.start, proposal.end): proposal.peak
            for proposal in proposals
            if proposal.peak is not None
        }
        segments_to_analyze = [
            {
                "start": proposal.start,
                "end": proposal.end,
                "label": "serve",
                "detector_score": proposal.score,
            }
            for proposal in proposals
        ]
        detection_mode = "fully_automatic_completed_motion_gate_v1"
    assessments: list[dict[str, Any]] = []
    serve_number = 0
    for segment in segments_to_analyze:
        serve_number += 1
        start = float(segment["start"])
        end = float(segment["end"])
        predicted_peak = predicted_peak_by_truth.get((start, end))
        if predicted_peak is not None:
            overhead_time = float(predicted_peak)
            overhead_source = (
                "version_two_detector_peak"
                if annotated_segments
                else "completed_motion_gate_v1_peak"
            )
        else:
            inside = (timeline.timestamps >= start) & (timeline.timestamps <= end)
            if np.any(inside):
                local_indices = np.flatnonzero(inside)
                overhead_index = int(
                    local_indices[np.argmax(timeline.activation[local_indices])]
                )
                overhead_time = float(timeline.timestamps[overhead_index])
            else:
                overhead_time = start + 0.65 * (end - start)
            overhead_source = "fallback_interval_peak"
        assessment = analyze_serve_records(
            records,
            start,
            end,
            overhead_time,
            analysis_end=overhead_time + PHASE_ANALYSIS_AFTER_OVERHEAD_SECONDS,
        )
        assessment["serve_number"] = serve_number
        assessment["overhead_phase_source"] = overhead_source
        if "detector_score" in segment:
            assessment["detector_score"] = float(segment["detector_score"])
        if "contact_start" in segment and "contact_end" in segment:
            contact_start = float(segment["contact_start"])
            contact_end = float(segment["contact_end"])
            assessment["overhead_proxy_check"] = {
                "verified_contact_start": contact_start,
                "verified_contact_end": contact_end,
                "inside_verified_range": contact_start <= overhead_time <= contact_end,
                "outside_range_error_ms": 1000.0 * (
                    0.0
                    if contact_start <= overhead_time <= contact_end
                    else min(abs(overhead_time - contact_start), abs(overhead_time - contact_end))
                ),
            }
        assessments.append(assessment)
    for index, assessment in enumerate(assessments):
        references = assessments[:index] + assessments[index + 1 :]
        assessment["coaching_feedback"] = personal_baseline_feedback(
            assessment,
            references,
            baseline_kind="leave_one_out_session",
        )
    report = {
        "video": document.get("video", pose_log.stem),
        "camera_view": document.get("camera_view", "unknown"),
        "pose_log": str(pose_log),
        "annotation": str(annotation_path) if annotation_path is not None else None,
        "detection_mode": detection_mode,
        "assessment_scope": "rear-view body-only prototype",
        "body_phase_estimator": {
            "version": "body_phase_v4",
            "phases": [
                "loading",
                "upward_drive",
                "overhead_extension",
                "landing",
                "finish",
            ],
            "ground_truth_status": (
                "development estimator using the corrected follow-through "
                "definition from all ten rf_practice serves; requires new-source validation"
            ),
        },
        "phase_measurement_layer": {
            "version": "phase_measurements_v2",
            "dominant_side": "right",
            "coordinate_basis": (
                "rear-view 2D pose with distances normalized by stable "
                "pre-overhead shoulder width when image anchors are available"
            ),
            "judgment_status": (
                "descriptive measurements only; coaching thresholds are not defined"
            ),
        },
        "coaching_layer": {
            "version": "personal_baseline_v3",
            "maximum_cues_per_serve": 1,
            "minimum_reference_samples_per_measurement": (
                PERSONAL_BASELINE_MIN_SAMPLES
            ),
            "minimum_measurement_confidence": COACHING_MIN_MEASUREMENT_CONFIDENCE,
            "plausible_measurement_ranges": {
                key: {"minimum": bounds[0], "maximum": bounds[1]}
                for key, bounds in COACHING_PLAUSIBLE_RANGES.items()
            },
            "phase_pattern_feedback": {
                "phases": list(COACHING_PHASE_PRIORITY),
                "minimum_reference_samples": PERSONAL_BASELINE_MIN_SAMPLES,
                "minimum_active_reference_fraction": (
                    COACHING_PHASE_ACTIVE_REFERENCE_FRACTION
                ),
                "trigger_status": "not_observed",
            },
            "scope": (
                "same-player consistency observations with robust session-relative "
                "thresholds; no universal ideal ranges"
            ),
        },
        "measurement_warning": (
            "Values are 2D pose observations, not validated 3D biomechanics or forces. "
            "Unavailable measurements are intentionally withheld."
        ),
        "serves": assessments,
    }
    report["session_summary"] = _session_summary(assessments)
    report["phase_summary"] = _phase_summary(assessments)
    report["phase_measurement_summary"] = _phase_measurement_summary(assessments)
    return report


def print_report(report: dict[str, Any]) -> None:
    print(f"{report['video']} [{report['camera_view']}]")
    for serve in report["serves"]:
        print(
            f"Serve {serve['serve_number']}: "
            f"{serve['start']:.2f}-{serve['end']:.2f}s, "
            f"overhead proxy {serve['overhead_phase_time']:.2f}s"
        )
        print("  Body phases:")
        for phase in serve.get("phases", []):
            if phase["available"]:
                print(
                    f"    {phase['label']}: {phase['time']:.2f}s "
                    f"(confidence {phase['confidence']:.0%})"
                )
            else:
                print(f"    {phase['label']}: withheld")
        if serve.get("phase_durations"):
            timings = ", ".join(
                f"{item['label']} {item['seconds']:.2f}s"
                for item in serve["phase_durations"]
            )
            print(f"    Timing: {timings}")
        for phase, measurements in serve.get("phase_measurements", {}).items():
            available = [item for item in measurements if item.get("available")]
            if not available:
                continue
            values = ", ".join(
                f"{item['label']} {item['value']:.2f} {item['unit']}"
                for item in available
            )
            print(f"    {phase} measurements: {values}")
        for observation in serve["observations"]:
            if observation["available"]:
                print(
                    f"  {observation['label']}: {observation['value']:.2f} "
                    f"{observation['unit']} (confidence {observation['confidence']:.0%})"
                )
            else:
                print(f"  {observation['label']}: withheld")
        coaching = serve.get("coaching_feedback", {})
        if coaching.get("cues"):
            print("  Personal-baseline feedback:")
            for cue in coaching["cues"]:
                print(f"    {cue['message']}")
        elif coaching:
            print(f"  Personal-baseline feedback: {coaching['status']}")
    phase_summary = report.get("phase_summary", {})
    if phase_summary.get("availability"):
        print("Body-phase availability:")
        for item in phase_summary["availability"]:
            print(
                f"  {item['label']}: {item['available_serves']}/"
                f"{item['total_serves']} serves"
            )
    if report.get("session_summary"):
        print("Session consistency summary:")
        for item in report["session_summary"]:
            print(
                f"  {item['label']}: median {item['median']:.2f} {item['unit']}, "
                f"range {item['minimum']:.2f}-{item['maximum']:.2f}, "
                f"MAD {item['median_absolute_deviation']:.2f} "
                f"({item['available_serves']} serves)"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Produce confidence-gated rear-view serve observations"
    )
    parser.add_argument("--pose-log", type=Path, required=True)
    parser.add_argument(
        "--annotations",
        type=Path,
        help="Optional labels for evaluation; omit for a fully automatic session",
    )
    parser.add_argument("--video-name", help="Display name used without annotations")
    parser.add_argument("--camera-view", default="rear")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = analyze_pose_log(
        args.pose_log,
        args.annotations,
        video=args.video_name,
        camera_view=args.camera_view,
    )
    print_report(report)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
