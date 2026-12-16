from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

# COCO 17 keypoint indices matching rtmpose_tennis.app.COCO_KEYPOINT_NAMES
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass(frozen=True)
class PoseMetrics:
    """Biomechanical posture metrics extracted from a single pose frame."""

    visible_keypoints: int
    torso_height_px: float
    facing: str  # "toward_camera", "away_from_camera", "side_view", "unknown"
    trunk_rotation: str  # "square", "semi_turned", "turned", "unknown"
    shoulder_width_ratio: float | None
    torso_lean_deg: float | None
    knee_flexion_deg: float | None
    knee_state: str  # "low", "athletic", "upright", "unknown"
    stance_width_ratio: float | None
    stance_state: str  # "narrow", "athletic", "wide", "unknown"
    balance_offset: float | None
    balance_state: str  # "balanced", "leaning", "off_balance", "unknown"
    balance_direction: str  # "centered", "left", "right", "unknown"
    hip_vx: float
    hip_vy: float
    dom_wrist_speed: float
    dom_wrist_side_proj: float | None
    dom_wrist_height_rel_shoulder: float | None
    wrist_separation_ratio: float | None


@dataclass(frozen=True)
class IntentionEstimate:
    """Inferred player intention / stroke phase at the current frame."""

    label: str
    confidence: float
    stroke_hint: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class CoachingEvent:
    """Actionable observation emitted on completed strokes or sustained posture states."""

    timestamp: float
    category: str  # "stroke", "posture", "readiness"
    stroke: str | None
    summary: str
    cues: tuple[str, ...]
    balance_state: str
    knee_state: str
    stance_state: str


@dataclass(frozen=True)
class FrameAnalysis:
    """Complete Phase 1 analytics output for a single frame."""

    timestamp: float
    metrics: PoseMetrics | None
    intention: IntentionEstimate
    event: CoachingEvent | None = None


@dataclass
class _PoseSnapshot:
    timestamp: float
    keypoints: np.ndarray
    scores: np.ndarray
    hip_mid: np.ndarray
    shoulder_mid: np.ndarray
    torso_height: float
    dom_wrist: np.ndarray | None
    non_dom_wrist: np.ndarray | None
    dom_side_proj: float | None
    knee_flexion_deg: float | None
    stance_width_ratio: float | None
    balance_state: str
    balance_direction: str
    trunk_rotation: str
    facing: str
    hip_vx: float = 0.0
    hip_vy: float = 0.0
    dom_wrist_vx: float = 0.0
    dom_wrist_vy: float = 0.0
    dom_wrist_speed: float = 0.0
    ref_dom_side_proj: float | None = None
    ref_dom_wrist_height: float | None = None
    dom_wrist_height_rel_shoulder: float | None = None
    non_dom_wrist_height_rel_shoulder: float | None = None
    wrist_separation_ratio: float | None = None


def _joint(
    keypoints: np.ndarray,
    scores: np.ndarray,
    index: int,
    threshold: float,
) -> np.ndarray | None:
    if index >= len(keypoints) or index >= len(scores):
        return None
    if float(scores[index]) < threshold:
        return None
    pt = keypoints[index]
    if not np.all(np.isfinite(pt)):
        return None
    return pt.astype(np.float64)


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    """Return interior angle ABC in degrees."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return None
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_theta))


def _midpoint(p1: np.ndarray | None, p2: np.ndarray | None) -> np.ndarray | None:
    if p1 is not None and p2 is not None:
        return 0.5 * (p1 + p2)
    return p1 if p1 is not None else p2


class TennisPoseAnalyzer:
    """Temporal pose & intention analyzer for single-player tennis camera feeds.

    Consumes COCO-17 keypoints and confidence scores with wall-clock or media
    timestamps and produces:
      1. Scale-invariant per-frame posture & balance metrics (`PoseMetrics`).
      2. Temporal player intention / stroke-phase classification (`IntentionEstimate`).
      3. Discrete post-stroke & readiness observations (`CoachingEvent`).
    """

    def __init__(
        self,
        *,
        handedness: str = "right",
        score_threshold: float = 0.3,
        min_keypoints: int = 8,
        window_seconds: float = 2.5,
        swing_speed_threshold: float = 2.6,
        move_speed_threshold: float = 0.65,
        posture_cue_cooldown_seconds: float = 3.0,
    ) -> None:
        if handedness not in ("right", "left"):
            raise ValueError(f"handedness must be 'right' or 'left', got {handedness!r}")
        self.handedness = handedness
        self.score_threshold = float(score_threshold)
        self.min_keypoints = int(min_keypoints)
        self.window_seconds = float(window_seconds)
        self.swing_speed_threshold = float(swing_speed_threshold)
        self.move_speed_threshold = float(move_speed_threshold)
        self.posture_cue_cooldown_seconds = float(posture_cue_cooldown_seconds)

        self._history: deque[_PoseSnapshot] = deque()
        self._baseline_shoulder_ratio: float = 0.72
        self._last_dom_axis_sign: float = 1.0 if handedness == "left" else -1.0

        # Active swing / phase tracking state
        self._active_swing_until: float = -1e9
        self._last_swing_peak_at: float = -1e9
        self._last_serve_peak_at: float = -1e9
        self._swing_stroke_type: str = "forehand"
        self._swing_peak_speed: float = 0.0
        self._swing_origin_side: str | None = None
        self._swing_event_emitted: bool = True

        # Sustained posture cue tracking
        self._poor_posture_since: float | None = None
        self._last_posture_cue_at: float = -1e9

        # Session analytics counters
        self.frames_analyzed: int = 0
        self.valid_pose_frames: int = 0
        self.intention_counts: Counter[str] = Counter()
        self.balance_counts: Counter[str] = Counter()
        self.stroke_counts: Counter[str] = Counter()
        self.events: list[CoachingEvent] = []

    def update(
        self,
        keypoints: np.ndarray | None,
        scores: np.ndarray | None,
        timestamp: float,
    ) -> FrameAnalysis:
        """Analyze a new pose observation at `timestamp` (in seconds)."""
        self.frames_analyzed += 1

        if keypoints is None or scores is None:
            return self._record_insufficient(timestamp, "no_player", 0)

        kp = np.asarray(keypoints, dtype=np.float64)
        sc = np.asarray(scores, dtype=np.float64)
        if kp.ndim != 2 or kp.shape[0] < 17 or kp.shape[1] < 2 or sc.shape[0] < 17:
            return self._record_insufficient(timestamp, "invalid_shape", 0)

        visible_count = int(np.sum(sc[:17] >= self.score_threshold))
        if visible_count < self.min_keypoints:
            return self._record_insufficient(timestamp, "low_keypoints", visible_count)

        ls = _joint(kp, sc, LEFT_SHOULDER, self.score_threshold)
        rs = _joint(kp, sc, RIGHT_SHOULDER, self.score_threshold)
        lh = _joint(kp, sc, LEFT_HIP, self.score_threshold)
        rh = _joint(kp, sc, RIGHT_HIP, self.score_threshold)

        shoulder_mid = _midpoint(ls, rs)
        hip_mid = _midpoint(lh, rh)
        if shoulder_mid is None or hip_mid is None:
            return self._record_insufficient(timestamp, "torso_not_visible", visible_count)

        torso_height = float(np.linalg.norm(shoulder_mid - hip_mid))
        if torso_height < 12.0:
            return self._record_insufficient(timestamp, "torso_too_small", visible_count)

        self.valid_pose_frames += 1

        # Determine facing and anatomical dominant-side X direction
        facing = "unknown"
        shoulder_width_ratio: float | None = None
        trunk_rotation = "unknown"
        if ls is not None and rs is not None:
            dx_shoulders = float(ls[0] - rs[0])
            shoulder_width_ratio = abs(dx_shoulders) / torso_height
            if shoulder_width_ratio > self._baseline_shoulder_ratio:
                self._baseline_shoulder_ratio = (
                    0.85 * self._baseline_shoulder_ratio + 0.15 * shoulder_width_ratio
                )
            else:
                # Slowly adapt downward only slightly so baseline stays near square-stance width
                self._baseline_shoulder_ratio = max(
                    0.50,
                    0.995 * self._baseline_shoulder_ratio + 0.005 * shoulder_width_ratio,
                )
            if dx_shoulders > 0.25 * torso_height:
                facing = "toward_camera"
            elif dx_shoulders < -0.25 * torso_height:
                facing = "away_from_camera"
            else:
                facing = "side_view"

            rot_ratio = shoulder_width_ratio / max(self._baseline_shoulder_ratio, 0.45)
            if rot_ratio < 0.62:
                trunk_rotation = "turned"
            elif rot_ratio < 0.80:
                trunk_rotation = "semi_turned"
            else:
                trunk_rotation = "square"

        dom_axis_sign = self._estimate_dom_axis_sign(ls, rs, lh, rh, torso_height)

        # Torso lean relative to vertical (image Y grows downward)
        torso_vec = shoulder_mid - hip_mid
        torso_lean_deg = math.degrees(math.atan2(float(torso_vec[0]), float(-torso_vec[1])))

        # Knee flexion angles
        lk = _joint(kp, sc, LEFT_KNEE, self.score_threshold)
        rk = _joint(kp, sc, RIGHT_KNEE, self.score_threshold)
        la = _joint(kp, sc, LEFT_ANKLE, self.score_threshold)
        ra = _joint(kp, sc, RIGHT_ANKLE, self.score_threshold)
        nose = _joint(kp, sc, NOSE, self.score_threshold)

        knee_angles: list[float] = []
        for hip, knee, ankle in ((lh, lk, la), (rh, rk, ra)):
            if hip is not None and knee is not None and ankle is not None:
                ang = _angle_deg(hip, knee, ankle)
                if ang is not None:
                    knee_angles.append(ang)
        knee_flexion_deg = float(np.mean(knee_angles)) if knee_angles else None
        if knee_flexion_deg is None:
            knee_state = "unknown"
        elif knee_flexion_deg < 130.0:
            knee_state = "low"
        elif knee_flexion_deg < 158.0:
            knee_state = "athletic"
        else:
            knee_state = "upright"

        # Stance width and lateral balance relative to ankle support base
        stance_width_ratio: float | None = None
        stance_state = "unknown"
        balance_offset: float | None = None
        balance_state = "unknown"
        balance_direction = "unknown"

        com_parts: list[tuple[float, float]] = [(float(hip_mid[0]), 0.50), (float(shoulder_mid[0]), 0.35)]
        if nose is not None:
            com_parts.append((float(nose[0]), 0.15))
        total_w = sum(w for _, w in com_parts)
        com_x = sum(x * w for x, w in com_parts) / total_w

        if la is not None and ra is not None:
            ankle_dx = abs(float(la[0] - ra[0]))
            stance_width_ratio = ankle_dx / torso_height
            if stance_width_ratio < 0.45:
                stance_state = "narrow"
            elif stance_width_ratio <= 1.35:
                stance_state = "athletic"
            else:
                stance_state = "wide"

            support_left = min(float(la[0]), float(ra[0]))
            support_right = max(float(la[0]), float(ra[0]))
            support_mid = 0.5 * (support_left + support_right)
            balance_offset = (com_x - support_mid) / torso_height

            if abs(balance_offset) <= 0.12:
                balance_direction = "centered"
            elif balance_offset < 0:
                balance_direction = "left"
            else:
                balance_direction = "right"

            outside_margin = max(support_left - com_x, com_x - support_right) / torso_height
            if outside_margin > 0.18 or (abs(torso_lean_deg) > 22.0 and abs(balance_offset) > 0.28):
                balance_state = "off_balance"
            elif outside_margin > 0.04 or abs(torso_lean_deg) > 15.0:
                balance_state = "leaning"
            else:
                balance_state = "balanced"
        elif la is not None or ra is not None:
            # Single visible ankle fallback: check lean + horizontal offset
            single_ankle = la if la is not None else ra
            assert single_ankle is not None
            balance_offset = (com_x - float(single_ankle[0])) / torso_height
            balance_direction = (
                "centered" if abs(balance_offset) <= 0.15 else ("left" if balance_offset < 0 else "right")
            )
            if abs(balance_offset) > 0.40 or abs(torso_lean_deg) > 22.0:
                balance_state = "off_balance"
            elif abs(balance_offset) > 0.22 or abs(torso_lean_deg) > 15.0:
                balance_state = "leaning"
            else:
                balance_state = "balanced"

        # Wrists (dominant vs non-dominant)
        lw = _joint(kp, sc, LEFT_WRIST, self.score_threshold)
        rw = _joint(kp, sc, RIGHT_WRIST, self.score_threshold)
        dom_wrist = rw if self.handedness == "right" else lw
        non_dom_wrist = lw if self.handedness == "right" else rw

        dom_side_proj: float | None = None
        dom_wrist_height_rel_shoulder: float | None = None
        non_dom_wrist_height_rel_shoulder: float | None = None
        if dom_wrist is not None:
            dom_side_proj = (float(dom_wrist[0] - hip_mid[0]) * dom_axis_sign) / torso_height
            # Positive means wrist is ABOVE shoulder (smaller image Y)
            dom_wrist_height_rel_shoulder = float(shoulder_mid[1] - dom_wrist[1]) / torso_height
        if non_dom_wrist is not None:
            non_dom_wrist_height_rel_shoulder = float(shoulder_mid[1] - non_dom_wrist[1]) / torso_height

        wrist_separation_ratio: float | None = None
        if dom_wrist is not None and non_dom_wrist is not None:
            wrist_separation_ratio = float(np.linalg.norm(dom_wrist - non_dom_wrist)) / torso_height

        snapshot = _PoseSnapshot(
            timestamp=timestamp,
            keypoints=kp,
            scores=sc,
            hip_mid=hip_mid,
            shoulder_mid=shoulder_mid,
            torso_height=torso_height,
            dom_wrist=dom_wrist,
            non_dom_wrist=non_dom_wrist,
            dom_side_proj=dom_side_proj,
            knee_flexion_deg=knee_flexion_deg,
            stance_width_ratio=stance_width_ratio,
            balance_state=balance_state,
            balance_direction=balance_direction,
            trunk_rotation=trunk_rotation,
            facing=facing,
            dom_wrist_height_rel_shoulder=dom_wrist_height_rel_shoulder,
            non_dom_wrist_height_rel_shoulder=non_dom_wrist_height_rel_shoulder,
            wrist_separation_ratio=wrist_separation_ratio,
        )

        # Prune expired frames and compute smoothed temporal velocities
        self._append_and_compute_kinematics(snapshot)

        metrics = PoseMetrics(
            visible_keypoints=visible_count,
            torso_height_px=torso_height,
            facing=facing,
            trunk_rotation=trunk_rotation,
            shoulder_width_ratio=shoulder_width_ratio,
            torso_lean_deg=torso_lean_deg,
            knee_flexion_deg=knee_flexion_deg,
            knee_state=knee_state,
            stance_width_ratio=stance_width_ratio,
            stance_state=stance_state,
            balance_offset=balance_offset,
            balance_state=balance_state,
            balance_direction=balance_direction,
            hip_vx=snapshot.hip_vx,
            hip_vy=snapshot.hip_vy,
            dom_wrist_speed=snapshot.dom_wrist_speed,
            dom_wrist_side_proj=dom_side_proj,
            dom_wrist_height_rel_shoulder=dom_wrist_height_rel_shoulder,
            wrist_separation_ratio=wrist_separation_ratio,
        )

        intention, event = self._infer_intention_and_event(snapshot, metrics)
        self.intention_counts[intention.label] += 1
        self.balance_counts[balance_state] += 1
        if event is not None:
            self.events.append(event)
            if event.category == "stroke" and event.stroke:
                self.stroke_counts[event.stroke] += 1

        return FrameAnalysis(
            timestamp=timestamp,
            metrics=metrics,
            intention=intention,
            event=event,
        )

    def _record_insufficient(
        self,
        timestamp: float,
        reason: str,
        visible_count: int,
    ) -> FrameAnalysis:
        intention = IntentionEstimate(
            label="insufficient_visibility",
            confidence=0.0,
            stroke_hint=None,
            reason=f"{reason} (visible={visible_count})",
        )
        self.intention_counts[intention.label] += 1
        return FrameAnalysis(timestamp=timestamp, metrics=None, intention=intention, event=None)

    def _estimate_dom_axis_sign(
        self,
        ls: np.ndarray | None,
        rs: np.ndarray | None,
        lh: np.ndarray | None,
        rh: np.ndarray | None,
        torso_height: float,
    ) -> float:
        """Return +1/-1 image-X direction corresponding to player's dominant anatomical side."""
        min_sep = 0.14 * torso_height
        if self.handedness == "right":
            # Anatomical right = right_hip - left_hip (or right_shoulder - left_shoulder)
            if rh is not None and lh is not None and abs(float(rh[0] - lh[0])) >= min_sep:
                self._last_dom_axis_sign = 1.0 if rh[0] > lh[0] else -1.0
            elif rs is not None and ls is not None and abs(float(rs[0] - ls[0])) >= min_sep:
                self._last_dom_axis_sign = 1.0 if rs[0] > ls[0] else -1.0
        else:
            if lh is not None and rh is not None and abs(float(lh[0] - rh[0])) >= min_sep:
                self._last_dom_axis_sign = 1.0 if lh[0] > rh[0] else -1.0
            elif ls is not None and rs is not None and abs(float(ls[0] - rs[0])) >= min_sep:
                self._last_dom_axis_sign = 1.0 if ls[0] > rs[0] else -1.0
        return self._last_dom_axis_sign

    def _append_and_compute_kinematics(self, current: _PoseSnapshot) -> None:
        cutoff = current.timestamp - self.window_seconds
        while self._history and self._history[0].timestamp < cutoff:
            self._history.popleft()

        # Find a reference frame ~0.06..0.18s in the past for noise-resistant finite differences
        ref: _PoseSnapshot | None = None
        for past in reversed(self._history):
            dt = current.timestamp - past.timestamp
            if dt >= 0.05:
                ref = past
                if dt >= 0.09:
                    break
        if ref is None and self._history:
            candidate = self._history[-1]
            if current.timestamp - candidate.timestamp >= 1e-3:
                ref = candidate

        if ref is not None:
            dt = current.timestamp - ref.timestamp
            scale = 0.5 * (current.torso_height + ref.torso_height)
            if dt > 1e-3 and scale > 1.0:
                current.hip_vx = float(current.hip_mid[0] - ref.hip_mid[0]) / (scale * dt)
                current.hip_vy = float(current.hip_mid[1] - ref.hip_mid[1]) / (scale * dt)

                if current.dom_wrist is not None and ref.dom_wrist is not None:
                    # Measure wrist velocity relative to hip midpoint to separate swing from running
                    cur_rel = current.dom_wrist - current.hip_mid
                    ref_rel = ref.dom_wrist - ref.hip_mid
                    dv = (cur_rel - ref_rel) / (scale * dt)
                    current.dom_wrist_vx = float(dv[0])
                    current.dom_wrist_vy = float(dv[1])
                    current.dom_wrist_speed = float(np.linalg.norm(dv))
                    current.ref_dom_side_proj = ref.dom_side_proj
                    current.ref_dom_wrist_height = ref.dom_wrist_height_rel_shoulder

        self._history.append(current)

    def _has_recent_serve_prep(self, current: _PoseSnapshot, lookback: float = 0.90) -> bool:
        """Return True if hitting arm or ball-toss arm was raised overhead recently."""
        recent = [s for s in self._history if current.timestamp - s.timestamp <= lookback]
        max_wrist_h = max(
            (s.dom_wrist_height_rel_shoulder for s in recent if s.dom_wrist_height_rel_shoulder is not None),
            default=-1.0,
        )
        max_toss_h = max(
            (s.non_dom_wrist_height_rel_shoulder for s in recent if s.non_dom_wrist_height_rel_shoulder is not None),
            default=-1.0,
        )
        return max_wrist_h > 0.35 or max_toss_h > 0.45

    def _classify_overhead_stroke(self, current: _PoseSnapshot) -> str:
        """Distinguish 'serve', 'overhead', or ambiguous 'serve_or_overhead'."""
        recent = [s for s in self._history if current.timestamp - s.timestamp <= 1.80]
        if not recent:
            return "serve_or_overhead"

        prep_start = next(
            (
                s.timestamp
                for s in recent
                if (s.dom_wrist_height_rel_shoulder is not None and s.dom_wrist_height_rel_shoulder >= 0.20)
                or (s.non_dom_wrist_height_rel_shoulder is not None and s.non_dom_wrist_height_rel_shoulder >= 0.25)
            ),
            current.timestamp,
        )
        prep_duration = max(0.0, current.timestamp - prep_start)
        pre_prep = [s for s in recent if s.timestamp < prep_start]
        pre_speeds = [abs(s.hip_vx) for s in pre_prep]
        had_pre_footwork = bool(pre_speeds) and (
            max(pre_speeds) >= 0.85 or float(np.mean(pre_speeds)) >= 0.50
        )

        non_dom_samples = [
            (s.timestamp, s.non_dom_wrist_height_rel_shoulder)
            for s in recent
            if s.non_dom_wrist_height_rel_shoulder is not None
        ]
        first_toss_peak_t = next((ts for ts, h in non_dom_samples if h >= 0.35), None)
        has_toss_peak = first_toss_peak_t is not None
        rose_from_low = (
            first_toss_peak_t is not None
            and any(h <= -0.05 for ts, h in non_dom_samples if ts < first_toss_peak_t)
        )
        full_toss_peak_t = next((ts for ts, h in non_dom_samples if h >= 0.50), None)
        full_ball_toss = (
            full_toss_peak_t is not None
            and any(h <= -0.20 for ts, h in non_dom_samples if ts < full_toss_peak_t)
        )

        if full_ball_toss:
            return "serve"
        if had_pre_footwork and not rose_from_low:
            return "overhead"
        if (rose_from_low or (has_toss_peak and prep_duration >= 0.35)) and not had_pre_footwork:
            return "serve"
        if non_dom_samples and max(h for _, h in non_dom_samples) < 0.20 and had_pre_footwork:
            return "overhead"
        return "serve_or_overhead"

    def _infer_stroke_from_recent_prep(self, current: _PoseSnapshot) -> str:
        """Determine whether an active swing looks like forehand, backhand, serve, or overhead."""
        if self._has_recent_serve_prep(current, lookback=0.90):
            return self._classify_overhead_stroke(current)

        # Look at where the swing originated (0.08..0.45s before peak)
        prep_samples = [
            s for s in self._history
            if 0.06 <= current.timestamp - s.timestamp <= 0.45 and s.dom_side_proj is not None
        ]
        if prep_samples:
            # Earliest coil / median prep side
            proj_values = [s.dom_side_proj for s in prep_samples if s.dom_side_proj is not None]
            avg_proj = float(np.mean(proj_values))
            two_hand_frames = sum(
                1 for s in prep_samples
                if s.wrist_separation_ratio is not None and s.wrist_separation_ratio < 0.45
            )
            if two_hand_frames >= max(1, len(prep_samples) // 2) and avg_proj < 0.20:
                return "backhand"
            if avg_proj >= 0.15:
                return "forehand"
            return "backhand"

        if current.dom_side_proj is not None and current.dom_side_proj < 0.0:
            return "forehand"  # Swung across from dom side to non-dom finish
        return "backhand"

    def _is_takeback_motion(self, current: _PoseSnapshot) -> bool:
        """Return True when high wrist speed reflects coiling/trophy raise rather than striking."""
        cur_proj = current.dom_side_proj
        ref_proj = current.ref_dom_side_proj
        cur_h = current.dom_wrist_height_rel_shoulder
        ref_h = current.ref_dom_wrist_height

        # Raising racket from chest/shoulder upward into overhead trophy pose
        if (
            cur_h is not None
            and ref_h is not None
            and cur_h >= -0.15
            and cur_h > ref_h + 0.16
            and current.dom_wrist_vy < -1.2
            and (cur_h >= 0.32 or current.dom_wrist_speed < 5.5)
        ):
            return True

        # Serve racquet-drop coil: dropping from high trophy behind head while staying above/near shoulder
        if (
            cur_h is not None
            and ref_h is not None
            and ref_h >= 0.30
            and cur_h >= -0.25
            and current.dom_wrist_speed < 5.5
        ):
            return True

        # Takeback from ready cradle out to forehand/backhand coil
        if cur_proj is not None and ref_proj is not None and current.dom_wrist_speed < 7.0:
            # Moving outward from near midline onto dominant side (forehand takeback)
            if -0.15 <= ref_proj <= 0.30 and cur_proj >= 0.25 and cur_proj > ref_proj + 0.15:
                return True
            # Moving from ready cradle across midline onto non-dominant side (backhand takeback)
            if -0.15 <= ref_proj <= 0.30 and cur_proj <= -0.05 and cur_proj < ref_proj - 0.15:
                return True

        return False

    def _infer_intention_and_event(
        self,
        current: _PoseSnapshot,
        metrics: PoseMetrics,
    ) -> tuple[IntentionEstimate, CoachingEvent | None]:
        t = current.timestamp
        event: CoachingEvent | None = None

        # 1. Active forward swing detection (excluding fresh takeback / trophy raise,
        # racquet drop, follow-through arm drop, and relaxed low arm swings)
        in_active_swing = t <= self._active_swing_until
        in_post_swing_refractory = (not in_active_swing) and (t - self._last_swing_peak_at < 0.75)
        wrist_h = current.dom_wrist_height_rel_shoulder
        in_post_serve_recovery = (
            (not in_active_swing)
            and (t - self._last_serve_peak_at < 1.85)
            and current.dom_wrist_speed < 5.5
        )
        serve_prep_racquet_drop = (
            (not in_active_swing)
            and self._has_recent_serve_prep(current, lookback=0.90)
            and current.dom_wrist_speed < 5.2
        )
        low_relaxed_arm = (
            (not in_active_swing)
            and wrist_h is not None
            and wrist_h < -0.68
            and current.dom_wrist_speed < 4.8
        )
        if (
            current.dom_wrist_speed >= self.swing_speed_threshold
            and not in_post_swing_refractory
            and not in_post_serve_recovery
            and not serve_prep_racquet_drop
            and not low_relaxed_arm
            and (in_active_swing or not self._is_takeback_motion(current))
        ):
            if t > self._active_swing_until:
                # Starting a fresh swing
                self._swing_peak_speed = current.dom_wrist_speed
                self._swing_stroke_type = self._infer_stroke_from_recent_prep(current)
                self._swing_event_emitted = False
            elif current.dom_wrist_speed > self._swing_peak_speed:
                self._swing_peak_speed = current.dom_wrist_speed
                # Refine overhead if wrist climbs high mid-swing
                if (
                    current.dom_wrist_height_rel_shoulder is not None
                    and current.dom_wrist_height_rel_shoulder > 0.40
                ):
                    self._swing_stroke_type = self._classify_overhead_stroke(current)
            self._active_swing_until = t + 0.16
            self._last_swing_peak_at = t
            if self._swing_stroke_type in ("serve", "overhead", "serve_or_overhead"):
                self._last_serve_peak_at = t
            self._poor_posture_since = None
            conf = min(0.95, 0.65 + 0.08 * (current.dom_wrist_speed - self.swing_speed_threshold))
            return (
                IntentionEstimate(
                    label="forward_swing",
                    confidence=round(conf, 2),
                    stroke_hint=self._swing_stroke_type,
                    reason=f"wrist_speed={current.dom_wrist_speed:.1f} torso/s",
                ),
                None,
            )

        # Short swing hold (hysteresis across 1-2 noisy frames mid-swing)
        if t <= self._active_swing_until:
            return (
                IntentionEstimate(
                    label="forward_swing",
                    confidence=0.75,
                    stroke_hint=self._swing_stroke_type,
                    reason="swing_momentum",
                ),
                None,
            )

        # 2. Follow-through phase (0.05..0.55s after swing peak) -> evaluate completed stroke
        since_peak = t - self._last_swing_peak_at
        if 0.0 <= since_peak <= 0.55:
            if not self._swing_event_emitted and since_peak >= 0.08:
                self._swing_event_emitted = True
                event = self._evaluate_completed_swing(t)
            return (
                IntentionEstimate(
                    label="follow_through",
                    confidence=0.80,
                    stroke_hint=self._swing_stroke_type,
                    reason=f"post_swing={since_peak:.2f}s",
                ),
                event,
            )

        # 3. Serve / overhead trophy & ball-toss preparation
        dom_high = (
            current.dom_wrist_height_rel_shoulder is not None
            and current.dom_wrist_height_rel_shoulder >= 0.35
        )
        toss_high = (
            current.non_dom_wrist_height_rel_shoulder is not None
            and current.non_dom_wrist_height_rel_shoulder >= 0.55
        )
        if dom_high or toss_high:
            self._poor_posture_since = None
            overhead_kind = self._classify_overhead_stroke(current)
            reason = (
                f"wrist_above_shoulder={current.dom_wrist_height_rel_shoulder:.2f}"
                if dom_high and current.dom_wrist_height_rel_shoulder is not None
                else f"toss_above_shoulder={current.non_dom_wrist_height_rel_shoulder:.2f}"
            )
            return (
                IntentionEstimate(
                    label=f"{overhead_kind}_prep",
                    confidence=0.82,
                    stroke_hint=overhead_kind,
                    reason=reason,
                ),
                None,
            )

        # 4. Split-step detection: recent upward unweight followed by downward load
        split_window = [s for s in self._history if t - s.timestamp <= 0.45]
        if len(split_window) >= 3:
            min_vy = min(s.hip_vy for s in split_window[:-1])
            if min_vy <= -0.55 and current.hip_vy >= 0.25:
                return (
                    IntentionEstimate(
                        label="split_step",
                        confidence=0.78,
                        stroke_hint=None,
                        reason=f"unweight_vy={min_vy:.2f} -> load_vy={current.hip_vy:.2f}",
                    ),
                    None,
                )

        # 5. Forehand vs Backhand unit turn / preparation
        turned = metrics.trunk_rotation in ("turned", "semi_turned")
        if current.dom_side_proj is not None:
            # Backhand prep: dominant wrist crossed across midline or two-handed coil on non-dom side
            two_handed_coil = (
                current.wrist_separation_ratio is not None
                and current.wrist_separation_ratio < 0.42
                and current.dom_side_proj < 0.12
            )
            if current.dom_side_proj <= -0.22 or two_handed_coil:
                conf = 0.80 if (turned or two_handed_coil) else 0.66
                return (
                    IntentionEstimate(
                        label="backhand_prep",
                        confidence=conf,
                        stroke_hint="backhand",
                        reason=(
                            "two_handed_coil"
                            if two_handed_coil
                            else f"cross_body_proj={current.dom_side_proj:.2f}"
                        ),
                    ),
                    None,
                )

            # Forehand prep: dominant wrist pulled out/back on dominant side with torso coil or extension
            if current.dom_side_proj >= 0.36 and (turned or current.dom_side_proj >= 0.52):
                conf = 0.82 if turned else 0.68
                return (
                    IntentionEstimate(
                        label="forehand_prep",
                        confidence=conf,
                        stroke_hint="forehand",
                        reason=f"dom_proj={current.dom_side_proj:.2f}, rot={metrics.trunk_rotation}",
                    ),
                    None,
                )

        # 6. Lateral movement / footwork recovery
        if abs(current.hip_vx) >= self.move_speed_threshold:
            move_dir = "left" if current.hip_vx < 0 else "right"
            return (
                IntentionEstimate(
                    label="moving",
                    confidence=min(0.90, 0.60 + 0.15 * abs(current.hip_vx)),
                    stroke_hint=None,
                    reason=f"moving_{move_dir} ({abs(current.hip_vx):.2f} torso/s)",
                ),
                None,
            )

        # 7. Default stationary state: ready stance vs upright idle
        if metrics.knee_state in ("athletic", "low") and metrics.stance_state in ("athletic", "wide"):
            self._poor_posture_since = None
            return (
                IntentionEstimate(
                    label="ready_stance",
                    confidence=0.84,
                    stroke_hint=None,
                    reason=f"knees={metrics.knee_state}, stance={metrics.stance_state}",
                ),
                None,
            )

        # Check sustained posture issue during waiting/idle
        event = self._check_sustained_posture(t, metrics)
        return (
            IntentionEstimate(
                label="waiting_upright" if metrics.knee_state == "upright" else "ready_stance",
                confidence=0.70,
                stroke_hint=None,
                reason=f"knees={metrics.knee_state}, balance={metrics.balance_state}",
            ),
            event,
        )

    def _evaluate_completed_swing(self, timestamp: float) -> CoachingEvent:
        """Evaluate balance, knee bend, and stance across the just-finished swing."""
        swing_window = [
            s for s in self._history if timestamp - s.timestamp <= 0.65
        ]
        off_balance_dirs = [
            s.balance_direction for s in swing_window if s.balance_state == "off_balance"
        ]
        leaning_dirs = [
            s.balance_direction for s in swing_window if s.balance_state == "leaning"
        ]
        knee_vals = [s.knee_flexion_deg for s in swing_window if s.knee_flexion_deg is not None]
        stance_vals = [s.stance_width_ratio for s in swing_window if s.stance_width_ratio is not None]

        cues: list[str] = []
        if off_balance_dirs:
            dom_dir = Counter(off_balance_dirs).most_common(1)[0][0]
            balance_state = "off_balance"
            cues.append(f"balance was off ({dom_dir})")
        elif len(leaning_dirs) >= max(2, len(swing_window) // 2):
            dom_dir = Counter(leaning_dirs).most_common(1)[0][0]
            balance_state = "leaning"
            if dom_dir in ("left", "right"):
                cues.append(f"stay centered (leaning {dom_dir})")
            else:
                cues.append("keep torso upright")
        else:
            balance_state = "balanced"

        min_knee = min(knee_vals) if knee_vals else None
        if min_knee is None:
            knee_state = "unknown"
        elif min_knee >= 158.0:
            knee_state = "upright"
            cues.append("bend knees more through contact")
        elif min_knee < 130.0:
            knee_state = "low"
        else:
            knee_state = "athletic"

        max_stance = max(stance_vals) if stance_vals else None
        if max_stance is None:
            stance_state = "unknown"
        elif max_stance < 0.45:
            stance_state = "narrow"
            cues.append("widen stance base")
        elif max_stance > 1.35:
            stance_state = "wide"
        else:
            stance_state = "athletic"

        if not cues:
            cues.append("good balanced swing")

        summary = (
            f"{self._swing_stroke_type}: " + "; ".join(cues)
        )
        return CoachingEvent(
            timestamp=timestamp,
            category="stroke",
            stroke=self._swing_stroke_type,
            summary=summary,
            cues=tuple(cues),
            balance_state=balance_state,
            knee_state=knee_state,
            stance_state=stance_state,
        )

    def _check_sustained_posture(
        self,
        timestamp: float,
        metrics: PoseMetrics,
    ) -> CoachingEvent | None:
        issues: list[str] = []
        if metrics.balance_state == "off_balance":
            issues.append(f"balance off ({metrics.balance_direction})")
        if metrics.knee_state == "upright":
            issues.append("bend knees for ready stance")
        if metrics.stance_state == "narrow":
            issues.append("widen base")

        if not issues:
            self._poor_posture_since = None
            return None

        if self._poor_posture_since is None:
            self._poor_posture_since = timestamp
            return None

        if (
            timestamp - self._poor_posture_since >= 1.2
            and timestamp - self._last_posture_cue_at >= self.posture_cue_cooldown_seconds
        ):
            self._last_posture_cue_at = timestamp
            return CoachingEvent(
                timestamp=timestamp,
                category="posture",
                stroke=None,
                summary="posture: " + "; ".join(issues),
                cues=tuple(issues),
                balance_state=metrics.balance_state,
                knee_state=metrics.knee_state,
                stance_state=metrics.stance_state,
            )
        return None

    def summary(self) -> dict[str, Any]:
        """Return aggregated session statistics for pose & intention analytics."""
        valid = max(self.valid_pose_frames, 1)
        balanced_pct = 100.0 * self.balance_counts.get("balanced", 0) / valid
        off_balance_pct = 100.0 * self.balance_counts.get("off_balance", 0) / valid
        return {
            "frames_analyzed": self.frames_analyzed,
            "valid_pose_frames": self.valid_pose_frames,
            "intentions": dict(self.intention_counts),
            "strokes": dict(self.stroke_counts),
            "balanced_pct": round(balanced_pct, 1),
            "off_balance_pct": round(off_balance_pct, 1),
            "event_count": len(self.events),
        }
