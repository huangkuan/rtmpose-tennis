from __future__ import annotations

import io
import json
import sys

import numpy as np
import pytest

from rtmpose_tennis.analytics import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    TennisPoseAnalyzer,
)
from rtmpose_tennis.app import (
    FramePacket,
    crop_stereo_half,
    draw_analysis_overlay,
    format_analysis_brief,
    parse_args,
    write_analytics_record,
)


def make_pose(
    *,
    facing: str = "toward_camera",
    hip_x: float = 400.0,
    hip_y: float = 360.0,
    torso_h: float = 120.0,
    shoulder_half_w: float = 44.0,
    hip_half_w: float = 34.0,
    stance_half_w: float = 55.0,
    knee_bend_x: float = 12.0,
    knee_bend_y: float = 75.0,
    ankle_drop_y: float = 155.0,
    torso_lean_x: float = 0.0,
    right_wrist_offset: tuple[float, float] | None = None,
    left_wrist_offset: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic COCO-17 pose centered around (hip_x, hip_y).

    In `toward_camera` view, anatomical right appears at smaller X (image left).
    In `away_from_camera` view, anatomical right appears at larger X (image right).
    """
    sign = -1.0 if facing == "toward_camera" else 1.0
    kp = np.zeros((17, 2), dtype=np.float32)
    scores = np.full((17,), 0.92, dtype=np.float32)

    shoulder_x = hip_x + torso_lean_x
    shoulder_y = hip_y - torso_h

    kp[NOSE] = [shoulder_x, shoulder_y - 32.0]
    kp[LEFT_EYE] = [shoulder_x - sign * 8.0, shoulder_y - 38.0]
    kp[RIGHT_EYE] = [shoulder_x + sign * 8.0, shoulder_y - 38.0]
    kp[LEFT_EAR] = [shoulder_x - sign * 16.0, shoulder_y - 34.0]
    kp[RIGHT_EAR] = [shoulder_x + sign * 16.0, shoulder_y - 34.0]

    kp[LEFT_SHOULDER] = [shoulder_x - sign * shoulder_half_w, shoulder_y]
    kp[RIGHT_SHOULDER] = [shoulder_x + sign * shoulder_half_w, shoulder_y]

    kp[LEFT_HIP] = [hip_x - sign * hip_half_w, hip_y]
    kp[RIGHT_HIP] = [hip_x + sign * hip_half_w, hip_y]

    kp[LEFT_KNEE] = [hip_x - sign * (stance_half_w * 0.85 + knee_bend_x), hip_y + knee_bend_y]
    kp[RIGHT_KNEE] = [hip_x + sign * (stance_half_w * 0.85 + knee_bend_x), hip_y + knee_bend_y]

    kp[LEFT_ANKLE] = [hip_x - sign * stance_half_w, hip_y + ankle_drop_y]
    kp[RIGHT_ANKLE] = [hip_x + sign * stance_half_w, hip_y + ankle_drop_y]

    if right_wrist_offset is None:
        right_wrist_offset = (sign * 20.0, -45.0)
    if left_wrist_offset is None:
        left_wrist_offset = (-sign * 20.0, -45.0)
    kp[RIGHT_WRIST] = [hip_x + right_wrist_offset[0], hip_y + right_wrist_offset[1]]
    kp[LEFT_WRIST] = [hip_x + left_wrist_offset[0], hip_y + left_wrist_offset[1]]
    kp[RIGHT_ELBOW] = 0.5 * (kp[RIGHT_SHOULDER] + kp[RIGHT_WRIST]) + np.array([sign * 10.0, 10.0])
    kp[LEFT_ELBOW] = 0.5 * (kp[LEFT_SHOULDER] + kp[LEFT_WRIST]) + np.array([-sign * 10.0, 10.0])
    return kp, scores


def test_insufficient_visibility_reports_reason() -> None:
    analyzer = TennisPoseAnalyzer(min_keypoints=8)

    res_none = analyzer.update(None, None, 0.0)
    assert res_none.intention.label == "insufficient_visibility"
    assert "no_player" in res_none.intention.reason

    kp, scores = make_pose()
    scores[:12] = 0.05  # leave only 5 keypoints confident
    res_low = analyzer.update(kp, scores, 0.03)
    assert res_low.intention.label == "insufficient_visibility"
    assert "low_keypoints" in res_low.intention.reason


def test_athletic_ready_stance_and_balance() -> None:
    analyzer = TennisPoseAnalyzer(handedness="right")
    # Bent knees (knee offset forward/outward so angle < 158 deg) & athletic stance width
    kp, scores = make_pose(
        facing="toward_camera",
        stance_half_w=55.0,
        knee_bend_x=38.0,
        knee_bend_y=70.0,
        ankle_drop_y=145.0,
    )
    res = analyzer.update(kp, scores, 1.0)
    assert res.metrics is not None
    assert res.metrics.facing == "toward_camera"
    assert res.metrics.balance_state == "balanced"
    assert res.metrics.knee_state in ("athletic", "low")
    assert res.metrics.stance_state == "athletic"
    assert res.intention.label == "ready_stance"


def test_sustained_off_balance_and_upright_posture_emits_event() -> None:
    analyzer = TennisPoseAnalyzer(handedness="right")
    events = []
    for i in range(50):
        t = i * 0.04  # 2.0 seconds total
        # Upright straight legs, narrow stance, torso leaning far right past ankles
        kp, scores = make_pose(
            facing="toward_camera",
            hip_x=470.0,
            stance_half_w=20.0,
            knee_bend_x=0.0,
            knee_bend_y=80.0,
            ankle_drop_y=160.0,
            torso_lean_x=65.0,
        )
        # Keep ankles near x=400 so COM is far outside base of support
        kp[LEFT_ANKLE, 0] = 415.0
        kp[RIGHT_ANKLE, 0] = 385.0
        res = analyzer.update(kp, scores, t)
        assert res.metrics is not None
        assert res.metrics.balance_state == "off_balance"
        assert res.metrics.balance_direction == "right"
        if res.event is not None:
            events.append(res.event)

    assert any(e.category == "posture" and "balance off" in e.summary for e in events)


@pytest.mark.parametrize("facing", ["toward_camera", "away_from_camera"])
def test_forehand_prep_swing_and_off_balance_feedback(facing: str) -> None:
    analyzer = TennisPoseAnalyzer(handedness="right")
    sign = -1.0 if facing == "toward_camera" else 1.0

    # 1. Square ready frames first to establish open shoulder baseline
    for i in range(4):
        kp, scores = make_pose(facing=facing, shoulder_half_w=44.0)
        analyzer.update(kp, scores, i * 0.033)

    # 2. Forehand unit turn / prep: smooth coil over ~0.2s then hold on dominant side
    prep_labels = []
    for step, i in enumerate(range(4, 12)):
        frac = min(1.0, (step + 1) / 4.0)
        wx = sign * (20.0 + 60.0 * frac)
        sh_w = 44.0 - 20.0 * frac
        kp, scores = make_pose(
            facing=facing,
            shoulder_half_w=sh_w,
            right_wrist_offset=(wx, -30.0),
            left_wrist_offset=(-sign * 15.0, -50.0),
        )
        res = analyzer.update(kp, scores, i * 0.033)
        prep_labels.append(res.intention.label)
    assert "forehand_prep" in prep_labels

    # 3. Fast forward swing across body + off-balance lean toward non-dom side
    swing_labels = []
    for step, i in enumerate(range(12, 17)):
        frac = step / 4.0
        wx = sign * (80.0 - 160.0 * frac)
        kp, scores = make_pose(
            facing=facing,
            hip_x=400.0 + (-sign) * 65.0,
            shoulder_half_w=34.0,
            torso_lean_x=(-sign) * 40.0,
            right_wrist_offset=(wx, -60.0),
            left_wrist_offset=(-sign * 25.0, -45.0),
        )
        # Anchor ankles behind COM so player is clearly falling off balance
        kp[LEFT_ANKLE, 0] = 420.0
        kp[RIGHT_ANKLE, 0] = 380.0
        res = analyzer.update(kp, scores, i * 0.033)
        swing_labels.append((res.intention.label, res.intention.stroke_hint))

    assert ("forward_swing", "forehand") in swing_labels

    # 4. Follow-through deceleration -> CoachingEvent reports balance was off
    events = []
    for i in range(17, 27):
        kp, scores = make_pose(
            facing=facing,
            hip_x=400.0 + (-sign) * 65.0,
            shoulder_half_w=38.0,
            torso_lean_x=(-sign) * 40.0,
            right_wrist_offset=(-sign * 85.0, -85.0),
            left_wrist_offset=(-sign * 25.0, -45.0),
        )
        kp[LEFT_ANKLE, 0] = 420.0
        kp[RIGHT_ANKLE, 0] = 380.0
        res = analyzer.update(kp, scores, i * 0.033)
        if res.event is not None:
            events.append(res.event)

    assert len(events) == 1
    ev = events[0]
    assert ev.category == "stroke"
    assert ev.stroke == "forehand"
    assert ev.balance_state == "off_balance"
    assert any("balance was off" in c for c in ev.cues)

    # Rapid arm drop back to ready position right after follow-through should not double-count
    for step, i in enumerate(range(27, 32)):
        frac = step / 4.0
        wx = (-sign) * 85.0 * (1.0 - frac)
        kp, scores = make_pose(
            facing=facing,
            right_wrist_offset=(wx, -45.0),
            left_wrist_offset=(-sign * 20.0, -45.0),
        )
        res = analyzer.update(kp, scores, i * 0.033)
        assert res.event is None
    assert analyzer.stroke_counts["forehand"] == 1


def test_left_handed_backhand_and_swing_classification() -> None:
    analyzer = TennisPoseAnalyzer(handedness="left")
    # Facing camera: anatomical left is at +X (image right), anatomical right is at -X (image left)
    for i in range(4):
        kp, scores = make_pose(facing="toward_camera", shoulder_half_w=44.0)
        analyzer.update(kp, scores, i * 0.033)

    # Two-handed backhand coil on non-dominant side (-X)
    prep_labels = []
    for step, i in enumerate(range(4, 11)):
        frac = min(1.0, (step + 1) / 3.0)
        wx = 20.0 - 85.0 * frac
        kp, scores = make_pose(
            facing="toward_camera",
            shoulder_half_w=44.0 - 20.0 * frac,
            left_wrist_offset=(wx, -25.0),
            right_wrist_offset=(wx - 7.0, -25.0),
        )
        res = analyzer.update(kp, scores, i * 0.033)
        prep_labels.append(res.intention.label)
    assert "backhand_prep" in prep_labels

    # Forward backhand swing from -X toward +X
    swing_hits = []
    for step, i in enumerate(range(11, 16)):
        wx = -65.0 + step * 42.0
        kp, scores = make_pose(
            facing="toward_camera",
            shoulder_half_w=34.0,
            left_wrist_offset=(wx, -65.0),
            right_wrist_offset=(wx - 15.0, -55.0),
        )
        res = analyzer.update(kp, scores, i * 0.033)
        swing_hits.append((res.intention.label, res.intention.stroke_hint))
    assert ("forward_swing", "backhand") in swing_hits


def test_serve_or_overhead_prep_and_swing() -> None:
    analyzer = TennisPoseAnalyzer(handedness="right")
    for i in range(4):
        kp, scores = make_pose(facing="toward_camera")
        analyzer.update(kp, scores, i * 0.033)

    # Trophy pose: right wrist high above shoulder (shoulder is at hip_y - 120; -185 is 65px above shoulder)
    res_prep = analyzer.update(
        *make_pose(facing="toward_camera", right_wrist_offset=(-35.0, -185.0)),
        timestamp=0.20,
    )
    assert res_prep.intention.label == "serve_or_overhead_prep"
    assert res_prep.intention.stroke_hint == "serve_or_overhead"

    # Rapid downward strike
    res_swing = analyzer.update(
        *make_pose(facing="toward_camera", right_wrist_offset=(25.0, -20.0)),
        timestamp=0.30,
    )
    assert res_swing.intention.label == "forward_swing"
    assert res_swing.intention.stroke_hint == "serve_or_overhead"


def test_serve_deep_racquet_drop_and_post_serve_recovery() -> None:
    """Serve with ~0.5s racquet drop and post-serve arm uncrossing should emit only 1 serve event."""
    analyzer = TennisPoseAnalyzer(handedness="right")
    events = []
    for i in range(4):
        res = analyzer.update(*make_pose(facing="away_from_camera"), timestamp=i * 0.033)
        if res.event is not None:
            events.append(res.event)

    # Trophy + high ball toss on left arm, then 0.45s deep racquet drop near shoulder height
    res = analyzer.update(
        *make_pose(
            facing="away_from_camera",
            right_wrist_offset=(45.0, -175.0),
            left_wrist_offset=(-35.0, -195.0),
        ),
        timestamp=0.20,
    )
    if res.event is not None:
        events.append(res.event)
    for step in range(1, 14):
        res = analyzer.update(
            *make_pose(
                facing="away_from_camera",
                shoulder_half_w=24.0,
                right_wrist_offset=(35.0, -110.0),
                left_wrist_offset=(-30.0, -175.0),
            ),
            timestamp=0.20 + step * 0.035,
        )
        if res.event is not None:
            events.append(res.event)

    # Downward serve pronation / follow-through across left hip
    t = 0.70
    for wx, wy in ((35.0, -120.0), (15.0, -40.0), (-45.0, 15.0), (-55.0, 20.0)):
        res = analyzer.update(
            *make_pose(facing="away_from_camera", right_wrist_offset=(wx, wy)),
            timestamp=t,
        )
        if res.event is not None:
            events.append(res.event)
        t += 0.06

    # Hold follow-through briefly to emit event
    for _ in range(4):
        res = analyzer.update(
            *make_pose(facing="away_from_camera", right_wrist_offset=(-55.0, 20.0)),
            timestamp=t,
        )
        if res.event is not None:
            events.append(res.event)
        t += 0.05

    # Post-serve recovery: bring racket back across hips at moderate speed (0.6..1.5s post-peak)
    for wx in (-40.0, -10.0, 30.0, 60.0, 25.0, 10.0):
        res = analyzer.update(
            *make_pose(facing="away_from_camera", right_wrist_offset=(wx, -30.0)),
            timestamp=t,
        )
        if res.event is not None:
            events.append(res.event)
        t += 0.08

    assert len(events) == 1
    assert events[0].stroke == "serve"
    assert analyzer.stroke_counts == {"serve": 1}


def test_overhead_smash_after_footwork_is_distinguished_from_serve() -> None:
    """Lateral movement/backpedaling followed by overhead strike should classify as overhead."""
    analyzer = TennisPoseAnalyzer(handedness="right")
    t = 0.0
    # Player shuffles laterally tracking a lob (no waist-to-overhead ball toss)
    for i in range(8):
        res = analyzer.update(
            *make_pose(facing="toward_camera", hip_x=320.0 + i * 18.0),
            timestamp=t,
        )
        t += 0.04

    # Compact overhead trophy prep (2 frames) & fast smash strike
    for _ in range(2):
        res_prep = analyzer.update(
            *make_pose(
                facing="toward_camera",
                hip_x=450.0,
                right_wrist_offset=(-30.0, -180.0),
                left_wrist_offset=(25.0, -90.0),
            ),
            timestamp=t,
        )
        t += 0.04
    assert res_prep.intention.label == "overhead_prep"
    assert res_prep.intention.stroke_hint == "overhead"
    t += 0.06

    res_swing = analyzer.update(
        *make_pose(
            facing="toward_camera",
            hip_x=450.0,
            right_wrist_offset=(30.0, -15.0),
            left_wrist_offset=(25.0, -45.0),
        ),
        timestamp=t,
    )
    assert res_swing.intention.label == "forward_swing"
    assert res_swing.intention.stroke_hint == "overhead"


def test_split_step_and_lateral_movement() -> None:
    analyzer = TennisPoseAnalyzer(handedness="right")
    # Unweight upward (negative Y velocity)
    for i, hy in enumerate((360.0, 345.0, 325.0)):
        kp, scores = make_pose(hip_y=hy)
        analyzer.update(kp, scores, i * 0.04)

    # Land downward (positive Y velocity)
    kp, scores = make_pose(hip_y=350.0, stance_half_w=65.0)
    res_split = analyzer.update(kp, scores, 0.16)
    assert res_split.intention.label == "split_step"

    # Fast lateral shuffle right across frame
    analyzer_move = TennisPoseAnalyzer(handedness="right")
    for i in range(5):
        kp, scores = make_pose(hip_x=300.0 + i * 25.0)
        res_move = analyzer_move.update(kp, scores, i * 0.05)
    assert res_move.intention.label == "moving"
    assert "moving_right" in res_move.intention.reason


def test_app_helpers_and_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rtmpose-tennis",
            "--headless",
            "--handedness",
            "left",
            "--stereo-side",
            "left",
            "--pose-backend",
            "mediapipe",
            "--analytics-log",
            "out.jsonl",
        ],
    )
    args = parse_args()
    assert args.headless is True
    assert args.no_analyze is False
    assert args.handedness == "left"
    assert args.stereo_side == "left"
    assert args.pose_backend == "mediapipe"
    assert str(args.analytics_log) == "out.jsonl"

    stereo = np.zeros((10, 20, 3), dtype=np.uint8)
    stereo[:, :10] = 1
    stereo[:, 10:] = 2
    assert crop_stereo_half(stereo, "none").shape == (10, 20, 3)
    assert np.all(crop_stereo_half(stereo, "left") == 1)
    assert np.all(crop_stereo_half(stereo, "right") == 2)

    analyzer = TennisPoseAnalyzer(handedness="right")
    kp, scores = make_pose()
    analysis = analyzer.update(kp, scores, 1.25)

    brief = format_analysis_brief(analysis)
    assert "intent=" in brief
    assert "bal=" in brief

    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_analysis_overlay(canvas, analysis, None, visual_scale=1.0)
    assert np.any(canvas > 0)

    buf = io.StringIO()
    packet = FramePacket(frame=canvas, decode_seconds=0.01, captured_at=1.25, sequence=7)
    write_analytics_record(buf, 7, packet, analysis)
    payload = json.loads(buf.getvalue().strip())
    assert payload["frame_index"] == 7
    assert payload["intention"]["label"] == analysis.intention.label
