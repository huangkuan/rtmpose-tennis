from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import cv2
import numpy as np

from rtmpose_tennis.analytics import CoachingEvent, FrameAnalysis, TennisPoseAnalyzer

if TYPE_CHECKING:
    from mmdet.apis import DetInferencer
    from mmpose.apis import MMPoseInferencer

POSE_MODEL_PRESETS = {
    "tiny": "rtmpose-t_8xb256-420e_coco-256x192",
    "small": "rtmpose-s_8xb256-420e_coco-256x192",
    "medium": "human",
}
DEFAULT_POSE_MODEL = "small"

COCO_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16),
)
COCO_KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
# Mapping from COCO-17 index -> MediaPipe 33-landmark index
MEDIAPIPE_TO_COCO_INDICES = (
    0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
)
DEFAULT_MEDIAPIPE_MODEL_CANDIDATES = (
    Path("models/pose_landmarker_full.task"),
    Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task",
    Path(__file__).resolve().parent.parent.parent / "coaching" / "prototypes" / "pose_landmarker_full.task",
)
DEFAULT_YOLO_POSE_CANDIDATES = (
    Path("models/yolo11s-pose.pt"),
    Path("yolo11s-pose.pt"),
    Path("yolo11n-pose.pt"),
    Path(__file__).resolve().parent.parent / "models" / "yolo11s-pose.pt",
)


def _central_area_rank(
    area: float,
    box_centre: np.ndarray,
    frame_shape: tuple[int, ...],
) -> float:
    height, width = frame_shape[:2]
    centre = np.array([width / 2, height / 2], dtype=np.float64)
    distance_penalty = 1.0 + float(np.linalg.norm(box_centre - centre)) / max(width, height)
    return area / distance_penalty


def crop_stereo_half(frame: np.ndarray, stereo_side: str) -> np.ndarray:
    """Crop the left or right eye from a side-by-side stereo frame."""
    if stereo_side == "none":
        return frame
    half_width = frame.shape[1] // 2
    if half_width <= 0:
        return frame
    if stereo_side == "left":
        return frame[:, :half_width]
    if stereo_side == "right":
        return frame[:, half_width:]
    raise ValueError(f"Unsupported stereo_side: {stereo_side!r}")


def find_mediapipe_model(explicit_path: Path | None) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    for candidate in DEFAULT_MEDIAPIPE_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


class MediaPipePoseEstimator:
    """Single-player COCO-17 pose estimator backed by MediaPipe PoseLandmarker."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.3,
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            PoseLandmarker,
            PoseLandmarkerOptions,
            RunningMode,
        )

        self._mp = mp
        self._score_threshold = float(score_threshold)
        self._last_timestamp_ms = -1
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.4,
            min_tracking_confidence=0.4,
            min_pose_presence_confidence=0.4,
            output_segmentation_masks=False,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)

    def infer(self, frame: np.ndarray, timestamp_seconds: float) -> PlayerPose | None:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(self._last_timestamp_ms + 1, int(round(timestamp_seconds * 1000.0)))
        self._last_timestamp_ms = ts_ms
        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks[0]
        keypoints = np.zeros((17, 2), dtype=np.float32)
        scores = np.zeros((17,), dtype=np.float32)
        for coco_idx, mp_idx in enumerate(MEDIAPIPE_TO_COCO_INDICES):
            lm = landmarks[mp_idx]
            keypoints[coco_idx] = (float(lm.x) * width, float(lm.y) * height)
            scores[coco_idx] = float(getattr(lm, "visibility", 1.0) or 0.0)
        visible = keypoints[scores >= self._score_threshold]
        bbox: np.ndarray | None = None
        if len(visible) >= 2:
            lo = visible.min(axis=0)
            hi = visible.max(axis=0)
            pad_x = max(10.0, 0.1 * float(hi[0] - lo[0]))
            pad_y = max(10.0, 0.08 * float(hi[1] - lo[1]))
            bbox = np.array(
                [
                    max(0.0, float(lo[0]) - pad_x),
                    max(0.0, float(lo[1]) - pad_y),
                    min(float(width), float(hi[0]) + pad_x),
                    min(float(height), float(hi[1]) + pad_y),
                ],
                dtype=np.float32,
            )
        return PlayerPose(keypoints=keypoints, scores=scores, bbox=bbox)

    def close(self) -> None:
        self._landmarker.close()


def find_yolo_pose_model(explicit_path: Path | None) -> Path | None:
    if explicit_path is not None:
        return explicit_path if explicit_path.exists() else None
    for candidate in DEFAULT_YOLO_POSE_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


class YOLOPoseEstimator:
    """COCO-17 pose estimator backed by Ultralytics YOLO-pose."""

    def __init__(
        self,
        model_path: Path,
        device: str | None = None,
        conf: float = 0.25,
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(str(model_path))
        self._device = device
        self._conf = float(conf)

    def infer(self, frame: np.ndarray) -> PlayerPose | None:
        kwargs: dict[str, Any] = {"conf": self._conf, "verbose": False}
        if self._device is not None:
            kwargs["device"] = self._device
        results = self._model(frame, **kwargs)
        if not results:
            return None
        result = results[0]
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            return None
        boxes = result.boxes.xyxy.cpu().numpy()
        kpts_xy = result.keypoints.xy.cpu().numpy()
        kpts_conf = (
            result.keypoints.conf.cpu().numpy()
            if result.keypoints.conf is not None
            else np.ones(kpts_xy.shape[:2], dtype=np.float32)
        )
        best_idx: int | None = None
        best_rank = -1.0
        for idx, box in enumerate(boxes):
            area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            box_centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float64)
            rank = _central_area_rank(area, box_centre, frame.shape)
            if best_idx is None or rank > best_rank:
                best_idx = idx
                best_rank = rank
        if best_idx is None:
            return None
        return PlayerPose(
            keypoints=np.asarray(kpts_xy[best_idx], dtype=np.float32),
            scores=np.asarray(kpts_conf[best_idx], dtype=np.float32),
            bbox=np.asarray(boxes[best_idx], dtype=np.float32),
        )


@dataclass
class PlayerPose:
    keypoints: np.ndarray
    scores: np.ndarray
    bbox: np.ndarray | None


@dataclass
class FramePacket:
    frame: np.ndarray
    decode_seconds: float
    captured_at: float
    sequence: int
    dropped: int = 0
    media_timestamp: float | None = None


@dataclass(frozen=True)
class CaptureStats:
    count: int
    first_captured_at: float | None
    latest_captured_at: float | None


@dataclass(frozen=True)
class DetectorRequest:
    frame: np.ndarray
    frame_shape: tuple[int, ...]
    frame_index: int
    sequence: int
    requested_at: float
    reason: str


@dataclass(frozen=True)
class DetectorResult:
    request: DetectorRequest
    prediction: Any | None
    inference_seconds: float
    completed_at: float
    error: BaseException | None = None


@dataclass(frozen=True)
class EdgeHit:
    joint: str
    edge: str
    confidence: float


@dataclass(frozen=True)
class RedetectionAssessment:
    reason: str | None
    edge_hits: tuple[EdgeHit, ...] = ()
    clamped_edges: tuple[str, ...] = ()
    clamped_only_suppressed: bool = False


@dataclass
class EdgeDiagnosticStats:
    events: int = 0
    sides: Counter[str] = field(default_factory=Counter)
    joints: Counter[str] = field(default_factory=Counter)
    landmark_counts: Counter[int] = field(default_factory=Counter)
    clamped: Counter[str] = field(default_factory=Counter)
    confidence_samples: list[float] = field(default_factory=list)
    clamped_only_suppressed: int = 0
    repeated_same_hit_events: int = 0
    max_same_hit_streak: int = 0
    _previous_hits: set[tuple[str, str]] = field(default_factory=set)
    _same_hit_streak: int = 0

    def observe(self, assessment: RedetectionAssessment) -> None:
        if not assessment.edge_hits:
            self._previous_hits.clear()
            self._same_hit_streak = 0
            return
        self.events += 1
        if assessment.clamped_only_suppressed:
            self.clamped_only_suppressed += 1
        current_hits = {(hit.joint, hit.edge) for hit in assessment.edge_hits}
        repeated = bool(current_hits & self._previous_hits)
        if repeated:
            self.repeated_same_hit_events += 1
            self._same_hit_streak += 1
        else:
            self._same_hit_streak = 1
        self.max_same_hit_streak = max(self.max_same_hit_streak, self._same_hit_streak)
        self._previous_hits = current_hits
        unique_joints = {hit.joint for hit in assessment.edge_hits}
        self.landmark_counts[len(unique_joints)] += 1
        hit_edges = {hit.edge for hit in assessment.edge_hits}
        for hit in assessment.edge_hits:
            self.sides[hit.edge] += 1
            self.joints[hit.joint] += 1
            self.confidence_samples.append(hit.confidence)
        clamped_hits = hit_edges & set(assessment.clamped_edges)
        if clamped_hits:
            self.clamped.update(clamped_hits)
        else:
            self.clamped["not_clamped"] += 1


class LatestFrameCapture:
    """Capture continuously and expose only the newest live-timeline frame."""

    def __init__(
        self,
        source: int | str,
        width: int,
        height: int,
        realtime_video: bool = False,
        stereo_side: str = "none",
    ) -> None:
        self._stereo_side = stereo_side
        self._capture = cv2.VideoCapture(source)
        if not realtime_video:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._capture.isOpened():
            kind = "video" if realtime_video else "camera"
            raise RuntimeError(f"Could not open {kind}: {source}")
        self._realtime_fps = float(self._capture.get(cv2.CAP_PROP_FPS)) if realtime_video else 0.0
        if realtime_video and self._realtime_fps <= 0:
            self._capture.release()
            raise RuntimeError("Video does not report a valid FPS for real-time playback")
        self._condition = threading.Condition()
        self._latest: FramePacket | None = None
        self._sequence = -1
        self._first_captured_at: float | None = None
        self._latest_captured_at: float | None = None
        self._stopped = False
        self._ended = False
        self._error: RuntimeError | None = None
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()

    @property
    def latest_sequence(self) -> int:
        with self._condition:
            return self._sequence

    @property
    def stats(self) -> CaptureStats:
        with self._condition:
            return CaptureStats(
                count=self._sequence + 1,
                first_captured_at=self._first_captured_at,
                latest_captured_at=self._latest_captured_at,
            )

    def _capture_loop(self) -> None:
        timeline_started = time.perf_counter()
        next_sequence = 0
        try:
            while True:
                with self._condition:
                    if self._stopped:
                        break
                decode_started = time.perf_counter()
                ok, frame = self._capture.read()
                decoded_at = time.perf_counter()
                if not ok:
                    with self._condition:
                        if self._realtime_fps > 0:
                            self._ended = True
                        elif not self._stopped:
                            self._error = RuntimeError("Camera stopped returning frames")
                        self._condition.notify_all()
                    break
                if self._realtime_fps > 0:
                    release_at = timeline_started + next_sequence / self._realtime_fps
                    with self._condition:
                        while not self._stopped:
                            remaining = release_at - time.perf_counter()
                            if remaining <= 0:
                                break
                            self._condition.wait(timeout=remaining)
                        if self._stopped:
                            break
                    captured_at = time.perf_counter()
                else:
                    captured_at = decoded_at
                with self._condition:
                    self._sequence = next_sequence
                    if self._first_captured_at is None:
                        self._first_captured_at = captured_at
                    self._latest_captured_at = captured_at
                    self._latest = FramePacket(
                        frame=crop_stereo_half(frame, self._stereo_side),
                        decode_seconds=decoded_at - decode_started,
                        captured_at=captured_at,
                        sequence=self._sequence,
                    )
                    self._condition.notify_all()
                next_sequence += 1
        finally:
            self._capture.release()

    def __iter__(self) -> Iterator[FramePacket]:
        last_sequence = -1
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: (
                        self._sequence > last_sequence
                        or self._error is not None
                        or self._ended
                        or self._stopped
                    )
                )
                if self._error is not None:
                    raise self._error
                if self._sequence <= last_sequence and (self._ended or self._stopped):
                    return
                assert self._latest is not None
                packet = self._latest
            dropped = max(0, packet.sequence - last_sequence - 1)
            last_sequence = packet.sequence
            yield FramePacket(
                frame=packet.frame,
                decode_seconds=packet.decode_seconds,
                captured_at=packet.captured_at,
                sequence=packet.sequence,
                dropped=dropped,
            )

    def close(self) -> None:
        with self._condition:
            self._stopped = True
            self._condition.notify_all()
        self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            # Some camera backends block inside read(); releasing here unblocks them.
            self._capture.release()
            self._thread.join(timeout=1.0)


class LatestDetectorWorker:
    """Run at most one detector refresh at a time on a background thread."""

    def __init__(self, inferencer: Any) -> None:
        self._inferencer = inferencer
        self._condition = threading.Condition()
        self._pending: DetectorRequest | None = None
        self._result: DetectorResult | None = None
        self._busy = False
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run,
            name="rtmdet-worker",
            daemon=True,
        )
        self._thread.start()

    def submit(self, request: DetectorRequest) -> bool:
        """Submit a request only when no older request or result is outstanding."""
        with self._condition:
            if self._stopped or self._busy or self._pending is not None or self._result is not None:
                return False
            self._pending = request
            self._condition.notify_all()
            return True

    def poll(self) -> DetectorResult | None:
        with self._condition:
            result = self._result
            self._result = None
            return result

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None or self._stopped)
                if self._stopped and self._pending is None:
                    return
                request = self._pending
                self._pending = None
                self._busy = True
            assert request is not None
            started = time.perf_counter()
            prediction: Any | None = None
            error: BaseException | None = None
            try:
                prediction = self._inferencer(request.frame, return_vis=False)
            except BaseException as exc:
                error = exc
            completed_at = time.perf_counter()
            with self._condition:
                self._busy = False
                self._result = DetectorResult(
                    request=request,
                    prediction=prediction,
                    inference_seconds=completed_at - started,
                    completed_at=completed_at,
                    error=error,
                )
                self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._stopped = True
            self._pending = None
            self._condition.notify_all()
        self._thread.join()


def _instances(result: dict[str, Any]) -> list[dict[str, Any]]:
    predictions = result.get("predictions", [])
    return predictions[0] if predictions else []


def _bbox(instance: dict[str, Any]) -> np.ndarray | None:
    raw = instance.get("bbox")
    if raw is None:
        raw = instance.get("bboxes")
    if raw is None:
        return None
    box = np.asarray(raw, dtype=float).reshape(-1, 4)[0]
    return box


def select_player(result: dict[str, Any], frame_shape: tuple[int, ...]) -> PlayerPose | None:
    """Choose the most prominent person, biased toward the frame centre.

    This keeps bystanders from displacing the athlete in typical court framing.
    A tracker can replace this function later without changing downstream code.
    """
    best: tuple[float, dict[str, Any], np.ndarray | None] | None = None
    for instance in _instances(result):
        box = _bbox(instance)
        points = np.asarray(instance.get("keypoints", []), dtype=float)
        scores = np.asarray(instance.get("keypoint_scores", []), dtype=float)
        if points.size == 0:
            continue
        if box is not None:
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            box_centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        else:
            visible = points[scores > 0.2] if scores.size else points
            if not len(visible):
                continue
            lo, hi = visible.min(axis=0), visible.max(axis=0)
            area = float(np.prod(hi - lo))
            box_centre = (lo + hi) / 2
        rank = _central_area_rank(area, box_centre, frame_shape)
        if best is None or rank > best[0]:
            best = (rank, instance, box)
    if best is None:
        return None
    instance, box = best[1], best[2]
    return PlayerPose(
        np.asarray(instance["keypoints"], dtype=np.float32),
        np.asarray(instance["keypoint_scores"], dtype=np.float32),
        box,
    )


def select_player_bbox(
    result: dict[str, Any],
    frame_shape: tuple[int, ...],
    score_threshold: float,
) -> np.ndarray | None:
    """Select the large, central COCO person box from a DetInferencer result."""
    predictions = result.get("predictions", [])
    if not predictions:
        return None
    prediction = predictions[0]
    boxes = np.asarray(prediction.get("bboxes", []), dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(prediction.get("scores", []), dtype=np.float32).reshape(-1)
    labels = np.asarray(prediction.get("labels", []), dtype=np.int64).reshape(-1)
    height, width = frame_shape[:2]
    frame_centre = np.asarray([width / 2, height / 2], dtype=np.float32)
    best: tuple[float, np.ndarray] | None = None
    for box, score, label in zip(boxes, scores, labels):
        if label != 0 or score < score_threshold:  # COCO class 0 is person
            continue
        area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
        box_centre = np.asarray([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        distance_penalty = 1.0 + np.linalg.norm(box_centre - frame_centre) / max(width, height)
        rank = area * float(score) / distance_penalty
        if best is None or rank > best[0]:
            best = (rank, box)
    return best[1].copy() if best is not None else None


def draw_player(
    frame: np.ndarray,
    player: PlayerPose | None,
    threshold: float,
    visual_scale: float = 1.0,
) -> np.ndarray:
    canvas = frame.copy()
    if player is None:
        return canvas
    visible = player.scores >= threshold
    for start, end in COCO_SKELETON:
        if start < len(visible) and end < len(visible) and visible[start] and visible[end]:
            p1 = tuple(np.rint(player.keypoints[start]).astype(int))
            p2 = tuple(np.rint(player.keypoints[end]).astype(int))
            cv2.line(canvas, p1, p2, (0, 220, 255), max(1, round(3 * visual_scale)), cv2.LINE_AA)
    for point, is_visible in zip(player.keypoints, visible):
        if is_visible:
            cv2.circle(canvas, tuple(np.rint(point).astype(int)), max(2, round(5 * visual_scale)),
                       (40, 40, 255), -1, cv2.LINE_AA)
    if player.bbox is not None:
        x1, y1, x2, y2 = np.rint(player.bbox).astype(int)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 230, 80),
                      max(1, round(2 * visual_scale)))
    return canvas


def format_analysis_brief(analysis: FrameAnalysis | None) -> str:
    """Format a compact one-line summary of current pose & intention."""
    if analysis is None:
        return "intent=n/a"
    intent = analysis.intention
    stroke = f"({intent.stroke_hint})" if intent.stroke_hint else ""
    if analysis.metrics is None:
        return f"intent={intent.label}{stroke} [{intent.reason}]"
    m = analysis.metrics
    return (
        f"intent={intent.label}{stroke} ({intent.confidence:.0%}) | "
        f"bal={m.balance_state}({m.balance_direction}) | "
        f"knees={m.knee_state} | stance={m.stance_state} | rot={m.trunk_rotation}"
    )


def draw_analysis_overlay(
    canvas: np.ndarray,
    analysis: FrameAnalysis | None,
    last_event: CoachingEvent | None,
    visual_scale: float = 1.0,
) -> None:
    """Draw Phase 1 pose & intention analytics along the bottom of the frame."""
    if analysis is None:
        return
    height = canvas.shape[0]
    text_x = max(5, round(20 * visual_scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.35, 0.55 * visual_scale)
    thickness = max(1, round(1.8 * visual_scale))
    line_gap = max(16, round(24 * visual_scale))

    intent = analysis.intention
    stroke = f" [{intent.stroke_hint}]" if intent.stroke_hint else ""
    intent_color = (
        (60, 220, 255)
        if intent.label in ("forward_swing", "follow_through")
        else (80, 235, 140)
        if intent.label != "insufficient_visibility"
        else (140, 140, 240)
    )
    intent_text = f"Intention: {intent.label}{stroke} ({intent.confidence:.0%})"
    if analysis.metrics is not None:
        m = analysis.metrics
        pose_text = (
            f"Pose: bal={m.balance_state} ({m.balance_direction}) | "
            f"knees={m.knee_state} | stance={m.stance_state} | rot={m.trunk_rotation}"
        )
    else:
        pose_text = f"Pose: {intent.reason or 'unavailable'}"

    y_bottom = height - max(14, round(20 * visual_scale))
    if last_event is not None:
        cue_text = f"Coach: {last_event.summary}"
        cv2.putText(
            canvas, cue_text, (text_x, y_bottom), font, scale,
            (80, 200, 255), thickness, cv2.LINE_AA,
        )
        y_pose = y_bottom - line_gap
    else:
        y_pose = y_bottom
    y_intent = y_pose - line_gap

    cv2.putText(
        canvas, pose_text, (text_x, y_pose), font, scale,
        (230, 230, 230), thickness, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, intent_text, (text_x, y_intent), font, scale,
        intent_color, thickness, cv2.LINE_AA,
    )


def write_analytics_record(
    handle: Any,
    frame_index: int,
    packet: FramePacket,
    analysis: FrameAnalysis,
) -> None:
    """Append a single JSONL analytics record for offline review."""
    record: dict[str, Any] = {
        "frame_index": frame_index,
        "sequence": packet.sequence,
        "timestamp": round(analysis.timestamp, 4),
        "intention": asdict(analysis.intention),
        "metrics": asdict(analysis.metrics) if analysis.metrics is not None else None,
        "event": asdict(analysis.event) if analysis.event is not None else None,
    }
    handle.write(json.dumps(record) + "\n")


def scale_player_pose(player: PlayerPose | None, scale: float) -> PlayerPose | None:
    """Create a visualization-only pose without modifying full-resolution data."""
    if player is None:
        return None
    return PlayerPose(
        keypoints=player.keypoints * scale,
        scores=player.scores.copy(),
        bbox=player.bbox * scale if player.bbox is not None else None,
    )


def crop_around_player(
    player: PlayerPose,
    frame_shape: tuple[int, ...],
    margin: float,
) -> tuple[int, int, int, int] | None:
    """Return a clamped player crop as (x1, y1, x2, y2)."""
    if player.bbox is not None:
        return crop_around_bbox(player.bbox, frame_shape, margin)
    else:
        visible = player.keypoints[player.scores >= 0.2]
        if len(visible) < 4:
            return None
        x1, y1 = visible.min(axis=0)
        x2, y2 = visible.max(axis=0)
    return crop_around_bbox(np.asarray([x1, y1, x2, y2]), frame_shape, margin)


def crop_around_bbox(
    bbox: np.ndarray,
    frame_shape: tuple[int, ...],
    margin: float,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    width = max(float(x2 - x1), 1.0)
    height = max(float(y2 - y1), 1.0)
    x1 -= width * margin
    x2 += width * margin
    y1 -= height * margin
    y2 += height * margin
    frame_height, frame_width = frame_shape[:2]
    bounds = (
        max(0, int(np.floor(x1))),
        max(0, int(np.floor(y1))),
        min(frame_width, int(np.ceil(x2))),
        min(frame_height, int(np.ceil(y2))),
    )
    return bounds if bounds[2] > bounds[0] and bounds[3] > bounds[1] else None


def move_pose_to_frame(
    player: PlayerPose | None,
    crop_bounds: tuple[int, int, int, int],
) -> PlayerPose | None:
    """Translate crop-local pose coordinates back to the source frame."""
    if player is None:
        return None
    x1, y1, x2, y2 = crop_bounds
    keypoints = player.keypoints.copy()
    keypoints[:, 0] += x1
    keypoints[:, 1] += y1
    return PlayerPose(
        keypoints=keypoints,
        scores=player.scores.copy(),
        bbox=np.asarray([x1, y1, x2, y2], dtype=np.float32),
    )


def assess_pose_redetection(
    player: PlayerPose | None,
    crop_bounds: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    score_threshold: float,
    min_keypoints: int,
    edge_fraction: float,
) -> RedetectionAssessment:
    if player is None:
        return RedetectionAssessment("missing_pose")
    visible_indices = np.flatnonzero(player.scores >= score_threshold)
    if len(visible_indices) < min_keypoints:
        return RedetectionAssessment("low_keypoints")
    x1, y1, x2, y2 = crop_bounds
    edge_x = (x2 - x1) * edge_fraction
    edge_y = (y2 - y1) * edge_fraction
    hits: list[EdgeHit] = []
    for index in visible_indices:
        point = player.keypoints[index]
        joint = COCO_KEYPOINT_NAMES[index] if index < len(COCO_KEYPOINT_NAMES) else str(index)
        confidence = float(player.scores[index])
        if point[0] <= x1 + edge_x:
            hits.append(EdgeHit(joint, "left", confidence))
        if point[0] >= x2 - edge_x:
            hits.append(EdgeHit(joint, "right", confidence))
        if point[1] <= y1 + edge_y:
            hits.append(EdgeHit(joint, "top", confidence))
        if point[1] >= y2 - edge_y:
            hits.append(EdgeHit(joint, "bottom", confidence))
    frame_height, frame_width = frame_shape[:2]
    clamped_edges: list[str] = []
    if x1 <= 0:
        clamped_edges.append("left")
    if x2 >= frame_width:
        clamped_edges.append("right")
    if y1 <= 0:
        clamped_edges.append("top")
    if y2 >= frame_height:
        clamped_edges.append("bottom")
    clamped_set = set(clamped_edges)
    actionable_hits = [hit for hit in hits if hit.edge not in clamped_set]
    return RedetectionAssessment(
        reason="crop_edge" if actionable_hits else None,
        edge_hits=tuple(hits),
        clamped_edges=tuple(clamped_edges),
        clamped_only_suppressed=bool(hits and not actionable_hits),
    )


def update_crop_from_pose(
    player: PlayerPose,
    current: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    score_threshold: float,
    margin: float,
    alpha: float,
) -> tuple[int, int, int, int]:
    """Smoothly follow confident full-frame keypoints without abrupt crop resizing."""
    visible = player.keypoints[player.scores >= score_threshold]
    if len(visible) < 4:
        return current
    lo, hi = visible.min(axis=0), visible.max(axis=0)
    target = crop_around_bbox(np.concatenate([lo, hi]), frame_shape, margin)
    if target is None:
        return current
    cx1, cy1, cx2, cy2 = map(float, current)
    tx1, ty1, tx2, ty2 = map(float, target)
    current_w, current_h = cx2 - cx1, cy2 - cy1
    target_w = np.clip(tx2 - tx1, current_w * 0.85, current_w * 1.20)
    target_h = np.clip(ty2 - ty1, current_h * 0.85, current_h * 1.20)
    current_cx, current_cy = (cx1 + cx2) / 2, (cy1 + cy2) / 2
    target_cx, target_cy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    centre_x = (1 - alpha) * current_cx + alpha * target_cx
    centre_y = (1 - alpha) * current_cy + alpha * target_cy
    width = (1 - alpha) * current_w + alpha * target_w
    height = (1 - alpha) * current_h + alpha * target_h
    smoothed = np.asarray([
        centre_x - width / 2,
        centre_y - height / 2,
        centre_x + width / 2,
        centre_y + height / 2,
    ])
    return crop_around_bbox(smoothed, frame_shape, margin=0.0) or current


def disable_flip_test(inferencer: MMPoseInferencer) -> None:
    pose_inferencer = getattr(inferencer, "inferencer", None)
    pose_model = getattr(pose_inferencer, "model", None)
    if pose_model is not None and hasattr(pose_model, "test_cfg"):
        pose_model.test_cfg["flip_test"] = False


def average_ms(timings: deque[float]) -> str:
    return f"{1000.0 * sum(timings) / len(timings):.1f}" if timings else "--"


def percentile_ms(timings: deque[float] | list[float], percentile: float) -> str:
    if not timings:
        return "--"
    return f"{1000.0 * float(np.percentile(np.asarray(timings), percentile)):.1f}"


def maximum_ms(timings: list[float]) -> str:
    return f"{1000.0 * max(timings):.1f}" if timings else "--"


def rate(count: int, duration: float) -> float:
    return count / duration if duration > 0 else 0.0


def format_counts(counts: Counter[str]) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{reason}={count}" for reason, count in counts.most_common())


def format_top_counts(counts: Counter[Any], limit: int = 8) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{name}={count}" for name, count in counts.most_common(limit))


def percentile_value(samples: list[float], percentile: float) -> str:
    if not samples:
        return "--"
    return f"{float(np.percentile(np.asarray(samples), percentile)):.2f}"


def frames(
    camera: int | None,
    video: Path | None,
    width: int,
    height: int,
    stereo_side: str = "none",
) -> Iterator[FramePacket]:
    source: int | str = str(video) if video is not None else (camera if camera is not None else 0)
    capture = cv2.VideoCapture(source)
    if video is None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not capture.isOpened():
        kind = "video" if video is not None else "camera"
        raise RuntimeError(f"Could not open {kind}: {source}")
    video_fps = float(capture.get(cv2.CAP_PROP_FPS)) if video is not None else 0.0
    try:
        sequence = 0
        while True:
            decode_started = time.perf_counter()
            ok, frame = capture.read()
            captured_at = time.perf_counter()
            decode_seconds = captured_at - decode_started
            if not ok:
                if video is not None:
                    break
                raise RuntimeError("Camera stopped returning frames")
            media_timestamp = (
                sequence / video_fps
                if video is not None and video_fps > 0.0
                else None
            )
            yield FramePacket(
                crop_stereo_half(frame, stereo_side),
                decode_seconds,
                captured_at,
                sequence,
                media_timestamp=media_timestamp,
            )
            sequence += 1
    finally:
        capture.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track a tennis player's body with RTMPose")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="Camera index (default: 0)")
    source.add_argument("--video", type=Path, help="Path to a video file")
    parser.add_argument(
        "--async-camera",
        action="store_true",
        help="Capture continuously and process only the newest live-camera frame",
    )
    parser.add_argument(
        "--realtime-video",
        action="store_true",
        help="Play a video at its recorded FPS through the asynchronous latest-frame buffer",
    )
    parser.add_argument(
        "--metrics-warmup-seconds",
        type=float,
        default=3.0,
        metavar="SECONDS",
        help="Exclude initial seconds from steady-state metrics (default: 3)",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", default=None, help="cuda:0, cpu, or mps; default: auto")
    parser.add_argument(
        "--detector-device",
        default=None,
        help="Device for periodic detection in hybrid mode (default: CPU when --device mps)",
    )
    parser.add_argument(
        "--detector-model",
        default="rtmdet_tiny_8xb32-300e_coco",
        help="MMDetection model used for hybrid refreshes (default: RTMDet-tiny)",
    )
    parser.add_argument(
        "--detector-score-threshold",
        type=float,
        default=0.3,
        help="Minimum person detection confidence in hybrid mode (default: 0.3)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_POSE_MODEL,
        help="Pose preset (tiny, small, medium) or MMPose model/config (default: small)",
    )
    parser.add_argument("--det-model", default=None, help="Optional detector alias/config")
    parser.add_argument(
        "--whole-image",
        action="store_true",
        help="Skip person detection and pose the full frame (fastest; use for one-player framing)",
    )
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        metavar="N",
        help="Run inference every Nth frame and reuse the last pose between frames",
    )
    parser.add_argument(
        "--detector-interval",
        type=int,
        default=0,
        metavar="N",
        help="Detect the player every N frames and run pose on the tracked crop between (0: disabled)",
    )
    parser.add_argument(
        "--detector-interval-seconds",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Detect periodically by elapsed time instead of processed frames (0: disabled)",
    )
    parser.add_argument(
        "--async-detector",
        action="store_true",
        help="Run periodic RTMDet refreshes in a single-flight background worker",
    )
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=0.2,
        help="Fractional padding around the detected player in hybrid mode (default: 0.2)",
    )
    parser.add_argument(
        "--tracking-alpha",
        type=float,
        default=0.35,
        help="Pose-guided crop response from 0 (fixed) to 1 (immediate; default: 0.35)",
    )
    parser.add_argument(
        "--tracking-min-keypoints",
        type=int,
        default=8,
        help="Confident keypoints required before requesting redetection (default: 8)",
    )
    parser.add_argument(
        "--redetect-edge",
        type=float,
        default=0.06,
        help="Crop-edge fraction that triggers detector recovery (default: 0.06)",
    )
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument(
        "--preview-scale",
        type=float,
        default=1.0,
        help="Display scale from 0 to 1; inference remains full resolution (default: 1.0)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the graphical preview while retaining live and final performance metrics",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help="Headless live-metrics reporting interval (default: 2)",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Disable Phase 1 pose & intention analytics",
    )
    parser.add_argument(
        "--handedness",
        choices=("right", "left"),
        default="right",
        help="Player dominant hand for stroke intention inference (default: right)",
    )
    parser.add_argument(
        "--analytics-log",
        type=Path,
        default=None,
        help="Optional path to write per-frame pose & intention analytics as JSONL",
    )
    parser.add_argument(
        "--stereo-side",
        choices=("none", "left", "right"),
        default="none",
        help="Crop one half of a side-by-side stereo camera/video feed (default: none)",
    )
    parser.add_argument(
        "--pose-backend",
        choices=("auto", "mmpose", "yolo", "mediapipe"),
        default="auto",
        help="Pose backend (auto uses MMPose, else YOLO-pose, else MediaPipe if available)",
    )
    parser.add_argument(
        "--yolo-model",
        type=Path,
        default=None,
        help="Path to YOLO pose weights (e.g. yolo11s-pose.pt) when using yolo backend",
    )
    parser.add_argument(
        "--mediapipe-model",
        type=Path,
        default=None,
        help="Path to MediaPipe pose_landmarker_*.task file when using mediapipe backend",
    )
    args = parser.parse_args()
    if args.infer_every < 1:
        parser.error("--infer-every must be at least 1")
    if args.async_camera and args.video is not None:
        parser.error("--async-camera is only available with a live camera")
    if args.realtime_video and args.video is None:
        parser.error("--realtime-video requires --video")
    if args.async_camera and args.realtime_video:
        parser.error("--async-camera and --realtime-video cannot be combined")
    if args.metrics_warmup_seconds < 0:
        parser.error("--metrics-warmup-seconds cannot be negative")
    if args.whole_image and args.det_model:
        parser.error("--whole-image cannot be combined with --det-model")
    if args.detector_interval < 0:
        parser.error("--detector-interval cannot be negative")
    if args.detector_interval_seconds < 0:
        parser.error("--detector-interval-seconds cannot be negative")
    if args.detector_interval and args.detector_interval_seconds:
        parser.error(
            "--detector-interval and --detector-interval-seconds cannot be combined"
        )
    hybrid_enabled = bool(args.detector_interval or args.detector_interval_seconds)
    if hybrid_enabled and args.whole_image:
        parser.error("detector intervals cannot be combined with --whole-image")
    if hybrid_enabled and args.det_model:
        parser.error("detector intervals cannot currently be combined with --det-model")
    if args.detector_device and not hybrid_enabled:
        parser.error("--detector-device requires a detector interval")
    if args.async_detector and not hybrid_enabled:
        parser.error("--async-detector requires a detector interval")
    if not 0 <= args.detector_score_threshold <= 1:
        parser.error("--detector-score-threshold must be between 0 and 1")
    if args.crop_margin < 0:
        parser.error("--crop-margin cannot be negative")
    if not 0 <= args.tracking_alpha <= 1:
        parser.error("--tracking-alpha must be between 0 and 1")
    if args.tracking_min_keypoints < 1:
        parser.error("--tracking-min-keypoints must be at least 1")
    if not 0 <= args.redetect_edge < 0.5:
        parser.error("--redetect-edge must be between 0 and 0.5")
    if not 0 < args.preview_scale <= 1:
        parser.error("--preview-scale must be greater than 0 and at most 1")
    if args.status_interval <= 0:
        parser.error("--status-interval must be greater than 0")
    return args


def resolve_pose_backend(
    requested: str,
    mediapipe_model: Path | None,
    yolo_model: Path | None = None,
) -> tuple[str, Path | None]:
    """Select an available pose backend ('mmpose', 'yolo', or 'mediapipe')."""
    if requested in ("auto", "mmpose"):
        try:
            import mmpose  # noqa: F401
            return "mmpose", None
        except ImportError:
            if requested == "mmpose":
                raise RuntimeError(
                    "MMPose backend requested, but mmpose is not installed. "
                    "Run ./scripts/setup_macos.sh or use --pose-backend yolo/mediapipe."
                )

    if requested in ("auto", "yolo"):
        try:
            import ultralytics  # noqa: F401
            resolved_yolo = find_yolo_pose_model(yolo_model)
            if resolved_yolo is not None:
                return "yolo", resolved_yolo
            if requested == "yolo":
                if yolo_model is not None:
                    raise RuntimeError(f"YOLO pose model not found: {yolo_model}")
                return "yolo", Path("yolo11s-pose.pt")
        except ImportError as exc:
            if requested == "yolo":
                raise RuntimeError(
                    "YOLO backend requested, but ultralytics is not installed."
                ) from exc

    try:
        import mediapipe  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "No supported pose backend found (mmpose, ultralytics+model, or mediapipe). "
            "Run ./scripts/setup_macos.sh or pass --pose-backend yolo --yolo-model PATH."
        ) from exc

    resolved_model = find_mediapipe_model(mediapipe_model)
    if resolved_model is None:
        raise RuntimeError(
            "MediaPipe backend selected, but no pose_landmarker_*.task model was found. "
            "Pass --mediapipe-model PATH."
        )
    return "mediapipe", resolved_model


def main() -> None:
    args = parse_args()
    backend, resolved_backend_model = resolve_pose_backend(
        args.pose_backend, args.mediapipe_model, args.yolo_model
    )
    hybrid_enabled = (
        backend == "mmpose" and bool(args.detector_interval or args.detector_interval_seconds)
    )
    pose_model_name = POSE_MODEL_PRESETS.get(args.model, args.model)
    base_kwargs: dict[str, Any] = {"pose2d": pose_model_name, "device": args.device}
    mediapipe_estimator: MediaPipePoseEstimator | None = None
    yolo_estimator: YOLOPoseEstimator | None = None
    if backend == "yolo":
        assert resolved_backend_model is not None
        print(
            f"Initializing YOLO pose ({resolved_backend_model.name}, "
            f"device={args.device or 'auto'}); infer every {args.infer_every} frame(s)...",
            flush=True,
        )
        yolo_estimator = YOLOPoseEstimator(
            resolved_backend_model,
            device=args.device,
            conf=args.detector_score_threshold,
        )
        detector_inferencer = None
        crop_inferencer = None
        inferencer = None
    elif backend == "mediapipe":
        assert resolved_backend_model is not None
        print(
            f"Initializing MediaPipe PoseLandmarker ({resolved_backend_model.name}); "
            f"infer every {args.infer_every} frame(s)...",
            flush=True,
        )
        mediapipe_estimator = MediaPipePoseEstimator(
            resolved_backend_model, score_threshold=args.score_threshold
        )
        detector_inferencer = None
        crop_inferencer = None
        inferencer = None
    elif hybrid_enabled:
        detector_device = args.detector_device or ("cpu" if args.device == "mps" else args.device)
        schedule = (
            f"detect every {args.detector_interval_seconds:g} seconds"
            if args.detector_interval_seconds
            else f"detect every {args.detector_interval} processed frames"
        )
        mode = (
            f"hybrid tracking (pose={args.device or 'auto'}, "
            f"detector={detector_device or 'auto'}, "
            f"{schedule}"
            f"{' asynchronously' if args.async_detector else ''})"
        )
        print(
            f"Initializing RTMPose model '{args.model}': {mode}; "
            f"infer every {args.infer_every} frame(s)...",
            flush=True,
        )
        from mmdet.apis import DetInferencer
        from mmpose.apis import MMPoseInferencer

        print(f"Loading detector-only model '{args.detector_model}'...", flush=True)
        detector_inferencer = DetInferencer(
            model=args.detector_model,
            device=detector_device,
        )
        crop_inferencer = MMPoseInferencer(**base_kwargs, det_model="whole_image")
        disable_flip_test(crop_inferencer)
        inferencer = None
    else:
        mode = "whole image (detector bypassed)" if args.whole_image else "person detector + pose"
        print(
            f"Initializing RTMPose model '{args.model}': {mode}; "
            f"infer every {args.infer_every} frame(s)...",
            flush=True,
        )
        from mmpose.apis import MMPoseInferencer

        kwargs = dict(base_kwargs)
        if args.whole_image:
            kwargs["det_model"] = "whole_image"
        elif args.det_model:
            kwargs["det_model"] = args.det_model
        inferencer = MMPoseInferencer(**kwargs)
        disable_flip_test(inferencer)
        detector_inferencer = None
        crop_inferencer = None
    print("Models ready. Opening input...", flush=True)
    inference_timings: deque[float] = deque(maxlen=30)
    decode_timings: deque[float] = deque(maxlen=60)
    detector_timings: deque[float] = deque(maxlen=20)
    pose_timings: deque[float] = deque(maxlen=60)
    session_pose_timings: list[float] = []
    display_timings: deque[float] = deque(maxlen=60)
    loop_timings: deque[float] = deque(maxlen=60)
    inference_wait_timings: deque[float] = deque(maxlen=120)
    frame_age_timings: deque[float] = deque(maxlen=120)
    sequence_lags: deque[int] = deque(maxlen=120)
    session_inference_waits: list[float] = []
    session_frame_ages: list[float] = []
    steady_inference_waits: list[float] = []
    steady_frame_ages: list[float] = []
    steady_detector_ages: list[float] = []
    steady_pose_ages: list[float] = []
    max_sequence_lag = 0
    steady_max_sequence_lag = 0
    dropped_frames = 0
    processed_frames = 0
    inferred_frames = 0
    pose_output_frames = 0
    steady_pose_output_frames = 0
    steady_processed_frames = 0
    detector_refreshes = 0
    steady_detector_refreshes = 0
    detector_reason_counts: Counter[str] = Counter()
    steady_detector_reason_counts: Counter[str] = Counter()
    detector_result_latencies: list[float] = []
    detector_result_lags: list[int] = []
    steady_detector_result_latencies: list[float] = []
    steady_detector_result_lags: list[int] = []
    detector_results_completed = 0
    steady_detector_results_completed = 0
    edge_diagnostics = EdgeDiagnosticStats()
    steady_edge_diagnostics = EdgeDiagnosticStats()
    sync_first_captured_at: float | None = None
    sync_latest_captured_at: float | None = None
    player: PlayerPose | None = None
    player_crop: tuple[int, int, int, int] | None = None
    last_detection_frame = -args.detector_interval
    last_detection_at = float("-inf")
    redetection_reason: str | None = None
    analyzer = (
        None
        if args.no_analyze
        else TennisPoseAnalyzer(
            handedness=args.handedness,
            score_threshold=args.score_threshold,
            min_keypoints=args.tracking_min_keypoints,
        )
    )
    latest_analysis: FrameAnalysis | None = None
    latest_event: CoachingEvent | None = None
    analytics_log_file = (
        args.analytics_log.open("w", encoding="utf-8")
        if args.analytics_log is not None and analyzer is not None
        else None
    )
    detector_worker = (
        LatestDetectorWorker(detector_inferencer)
        if args.async_detector and detector_inferencer is not None
        else None
    )
    if not args.headless:
        cv2.namedWindow("RTMPose Tennis", cv2.WINDOW_NORMAL)
    else:
        print(
            "Headless mode enabled: preview rendering is disabled; "
            "press Ctrl+C to stop a live session.",
            flush=True,
        )
    async_capture: LatestFrameCapture | None = None
    if args.async_camera or args.realtime_video:
        if args.realtime_video:
            assert args.video is not None
            async_capture = LatestFrameCapture(
                str(args.video),
                args.width,
                args.height,
                realtime_video=True,
                stereo_side=args.stereo_side,
            )
        else:
            async_capture = LatestFrameCapture(
                args.camera if args.camera is not None else 0,
                args.width,
                args.height,
                stereo_side=args.stereo_side,
            )
        frame_source: Iterator[FramePacket] = iter(async_capture)
        source_mode = "Real-time video simulation" if args.realtime_video else "Async camera capture"
        print(f"{source_mode} enabled: stale frames will be replaced.", flush=True)
    else:
        frame_source = frames(
            args.camera, args.video, args.width, args.height, stereo_side=args.stereo_side
        )
    session_started = time.perf_counter()
    analysis_started: float | None = None
    warmup_ends = session_started + args.metrics_warmup_seconds
    session_ended = session_started
    status_last_at = session_started
    status_last_pose_outputs = 0
    try:
        for frame_index, packet in enumerate(frame_source):
            loop_started = time.perf_counter()
            processed_frames += 1
            if sync_first_captured_at is None:
                sync_first_captured_at = packet.captured_at
            sync_latest_captured_at = packet.captured_at
            frame = packet.frame
            if detector_worker is not None:
                completed_detection = detector_worker.poll()
                if completed_detection is not None:
                    if completed_detection.error is not None:
                        raise RuntimeError("Background detector failed") from completed_detection.error
                    detector_results_completed += 1
                    detector_timings.append(completed_detection.inference_seconds)
                    result_latency = time.perf_counter() - completed_detection.request.requested_at
                    result_lag = max(0, packet.sequence - completed_detection.request.sequence)
                    detector_result_latencies.append(result_latency)
                    detector_result_lags.append(result_lag)
                    if time.perf_counter() >= warmup_ends:
                        steady_detector_results_completed += 1
                        steady_detector_result_latencies.append(result_latency)
                        steady_detector_result_lags.append(result_lag)
                    player_bbox = select_player_bbox(
                        completed_detection.prediction,
                        completed_detection.request.frame_shape,
                        args.detector_score_threshold,
                    )
                    detected_crop = (
                        crop_around_bbox(
                            player_bbox,
                            completed_detection.request.frame_shape,
                            args.crop_margin,
                        )
                        if player_bbox is not None
                        else None
                    )
                    if detected_crop is not None:
                        player_crop = detected_crop
                        redetection_reason = None
                    elif player_crop is None:
                        redetection_reason = "missing_crop"
            decode_timings.append(packet.decode_seconds)
            dropped_frames += packet.dropped
            frame_stage = "reuse"
            if frame_index % args.infer_every == 0:
                inferred_frames += 1
                inference_started = time.perf_counter()
                inference_wait = inference_started - packet.captured_at
                inference_wait_timings.append(inference_wait)
                session_inference_waits.append(inference_wait)
                if inference_started >= warmup_ends:
                    steady_inference_waits.append(inference_wait)
                if hybrid_enabled:
                    detection_now = time.perf_counter()
                    if player_crop is None:
                        detection_reason = "missing_crop"
                    elif redetection_reason is not None:
                        detection_reason = redetection_reason
                    elif (
                        args.detector_interval_seconds
                        and detection_now - last_detection_at
                        >= args.detector_interval_seconds
                    ):
                        detection_reason = "scheduled_interval"
                    elif (
                        args.detector_interval
                        and frame_index - last_detection_frame >= args.detector_interval
                    ):
                        detection_reason = "scheduled_interval"
                    else:
                        detection_reason = None
                    if detection_reason is not None:
                        assert detector_inferencer is not None
                        if detector_worker is not None:
                            accepted = detector_worker.submit(DetectorRequest(
                                frame=frame.copy(),
                                frame_shape=frame.shape,
                                frame_index=frame_index,
                                sequence=packet.sequence,
                                requested_at=time.perf_counter(),
                                reason=detection_reason,
                            ))
                            if accepted:
                                detector_refreshes += 1
                                detector_reason_counts[detection_reason] += 1
                                if inference_started >= warmup_ends:
                                    steady_detector_refreshes += 1
                                    steady_detector_reason_counts[detection_reason] += 1
                                last_detection_frame = frame_index
                                last_detection_at = detection_now
                        else:
                            frame_stage = "detector"
                            detector_refreshes += 1
                            detector_reason_counts[detection_reason] += 1
                            if inference_started >= warmup_ends:
                                steady_detector_refreshes += 1
                                steady_detector_reason_counts[detection_reason] += 1
                            detector_started = time.perf_counter()
                            detection_result = detector_inferencer(frame, return_vis=False)
                            detector_timings.append(time.perf_counter() - detector_started)
                            player_bbox = select_player_bbox(
                                detection_result,
                                frame.shape,
                                args.detector_score_threshold,
                            )
                            detected_crop = (
                                crop_around_bbox(player_bbox, frame.shape, args.crop_margin)
                                if player_bbox is not None
                                else None
                            )
                            if detected_crop is not None:
                                player_crop = detected_crop
                                redetection_reason = None
                            last_detection_frame = frame_index
                            last_detection_at = detection_now
                    if player_crop is not None:
                        if frame_stage != "detector":
                            frame_stage = "pose"
                        assert crop_inferencer is not None
                        x1, y1, x2, y2 = player_crop
                        crop = frame[y1:y2, x1:x2]
                        pose_started = time.perf_counter()
                        result = next(crop_inferencer(crop, return_vis=False))
                        pose_seconds = time.perf_counter() - pose_started
                        pose_timings.append(pose_seconds)
                        session_pose_timings.append(pose_seconds)
                        crop_player = select_player(result, crop.shape)
                        player = move_pose_to_frame(crop_player, player_crop)
                        if player is not None:
                            # Let the lightweight pose tracker correct the crop before
                            # deciding whether an expensive detector refresh is needed.
                            player_crop = update_crop_from_pose(
                                player,
                                player_crop,
                                frame.shape,
                                args.score_threshold,
                                args.crop_margin,
                                args.tracking_alpha,
                            )
                            player.bbox = np.asarray(player_crop, dtype=np.float32)
                        assessment = assess_pose_redetection(
                            player,
                            player_crop,
                            frame.shape,
                            args.score_threshold,
                            args.tracking_min_keypoints,
                            args.redetect_edge,
                        )
                        redetection_reason = assessment.reason
                        edge_diagnostics.observe(assessment)
                        if time.perf_counter() >= warmup_ends:
                            steady_edge_diagnostics.observe(assessment)
                    else:
                        player = None
                        redetection_reason = "missing_crop"
                        missing_crop_assessment = RedetectionAssessment("missing_crop")
                        edge_diagnostics.observe(missing_crop_assessment)
                        if time.perf_counter() >= warmup_ends:
                            steady_edge_diagnostics.observe(missing_crop_assessment)
                elif yolo_estimator is not None:
                    frame_stage = "pose"
                    stage_started = time.perf_counter()
                    player = yolo_estimator.infer(frame)
                    stage_seconds = time.perf_counter() - stage_started
                    pose_timings.append(stage_seconds)
                    session_pose_timings.append(stage_seconds)
                elif mediapipe_estimator is not None:
                    frame_stage = "pose"
                    stage_started = time.perf_counter()
                    analysis_ts = (
                        packet.media_timestamp
                        if packet.media_timestamp is not None
                        else packet.captured_at
                    )
                    player = mediapipe_estimator.infer(frame, analysis_ts)
                    stage_seconds = time.perf_counter() - stage_started
                    pose_timings.append(stage_seconds)
                    session_pose_timings.append(stage_seconds)
                else:
                    frame_stage = "pose" if args.whole_image else "detector"
                    if frame_stage == "detector":
                        detector_refreshes += 1
                        if inference_started >= warmup_ends:
                            steady_detector_refreshes += 1
                    assert inferencer is not None
                    stage_started = time.perf_counter()
                    result = next(inferencer(frame, return_vis=False))
                    stage_seconds = time.perf_counter() - stage_started
                    if args.whole_image:
                        pose_timings.append(stage_seconds)
                        session_pose_timings.append(stage_seconds)
                    else:
                        detector_timings.append(stage_seconds)
                    player = select_player(result, frame.shape)
                inference_timings.append(time.perf_counter() - inference_started)
                if player is not None:
                    pose_output_frames += 1
                    if time.perf_counter() >= warmup_ends:
                        steady_pose_output_frames += 1
                if analyzer is not None:
                    analysis_ts = (
                        packet.media_timestamp
                        if packet.media_timestamp is not None
                        else packet.captured_at
                    )
                    if analysis_started is None:
                        analysis_started = analysis_ts
                    latest_analysis = analyzer.update(
                        player.keypoints if player is not None else None,
                        player.scores if player is not None else None,
                        analysis_ts,
                    )
                    if latest_analysis.event is not None:
                        latest_event = latest_analysis.event
                        print(
                            f"Coach event [t={latest_event.timestamp - analysis_started:.1f}s]: "
                            f"{latest_event.summary}",
                            flush=True,
                        )
                    if analytics_log_file is not None:
                        write_analytics_record(
                            analytics_log_file, frame_index, packet, latest_analysis
                        )
            if args.headless:
                completed_at = time.perf_counter()
                frame_age = completed_at - packet.captured_at
                frame_age_timings.append(frame_age)
                session_frame_ages.append(frame_age)
                latest_sequence = (
                    async_capture.latest_sequence
                    if async_capture is not None
                    else packet.sequence
                )
                sequence_lag = max(0, latest_sequence - packet.sequence)
                sequence_lags.append(sequence_lag)
                max_sequence_lag = max(max_sequence_lag, sequence_lag)
                session_ended = completed_at
                if completed_at >= warmup_ends:
                    steady_processed_frames += 1
                    steady_frame_ages.append(frame_age)
                    steady_max_sequence_lag = max(steady_max_sequence_lag, sequence_lag)
                    if frame_stage == "detector":
                        steady_detector_ages.append(frame_age)
                    elif frame_stage == "pose":
                        steady_pose_ages.append(frame_age)
                if completed_at - status_last_at >= args.status_interval:
                    interval_duration = completed_at - status_last_at
                    interval_pose_outputs = pose_output_frames - status_last_pose_outputs
                    captured_so_far = (
                        async_capture.latest_sequence + 1
                        if async_capture is not None
                        else packet.sequence + 1
                    )
                    skipped_so_far = max(
                        dropped_frames,
                        captured_so_far - processed_frames,
                    )
                    status_line = (
                        "Headless status: "
                        f"pose output={rate(interval_pose_outputs, interval_duration):.1f} FPS, "
                        f"processed={rate(processed_frames, completed_at - session_started):.1f} FPS, "
                        f"age p50/p95={percentile_ms(frame_age_timings, 50)}/"
                        f"{percentile_ms(frame_age_timings, 95)} ms, "
                        f"pose={average_ms(pose_timings)} ms, "
                        f"dropped={100.0 * skipped_so_far / max(captured_so_far, 1):.1f}%"
                    )
                    if analyzer is not None:
                        status_line += f" | {format_analysis_brief(latest_analysis)}"
                    print(status_line, flush=True)
                    status_last_at = completed_at
                    status_last_pose_outputs = pose_output_frames
                loop_timings.append(completed_at - loop_started)
                continue
            display_started = time.perf_counter()
            if args.preview_scale < 1.0:
                preview_frame = cv2.resize(
                    frame, None, fx=args.preview_scale, fy=args.preview_scale,
                    interpolation=cv2.INTER_AREA,
                )
                preview_player = scale_player_pose(player, args.preview_scale)
            else:
                preview_frame = frame
                preview_player = player
            canvas = draw_player(
                preview_frame,
                preview_player,
                args.score_threshold,
                visual_scale=args.preview_scale,
            )
            model_fps = len(inference_timings) / max(sum(inference_timings), 1e-6)
            display_fps = len(loop_timings) / max(sum(loop_timings), 1e-6) if loop_timings else 0.0
            status = "player" if player is not None else "no player"
            text_x = max(5, round(20 * args.preview_scale))
            main_y = max(18, round(35 * args.preview_scale))
            input_y = max(main_y + 14, round(65 * args.preview_scale))
            output_y = max(input_y + 14, round(92 * args.preview_scale))
            latency_y = max(output_y + 14, round(119 * args.preview_scale))
            main_font = max(0.4, 0.8 * args.preview_scale)
            detail_font = max(0.3, 0.55 * args.preview_scale)
            text_thickness = max(1, round(2 * args.preview_scale))
            cv2.putText(
                canvas,
                f"{status} | model {model_fps:.1f} | output {display_fps:.1f} FPS | Q",
                (text_x, main_y), cv2.FONT_HERSHEY_SIMPLEX, main_font,
                (40, 240, 40), text_thickness, cv2.LINE_AA,
            )
            input_metrics = (
                f"decode {average_ms(decode_timings)} ms | "
                f"detect {average_ms(detector_timings)} ms"
            )
            output_metrics = (
                f"crop pose {average_ms(pose_timings)} ms | "
                f"draw+show {average_ms(display_timings)} ms"
            )
            captured_so_far = (
                async_capture.latest_sequence + 1
                if async_capture is not None
                else packet.sequence + 1
            )
            skipped_so_far = max(dropped_frames, captured_so_far - processed_frames)
            drop_percentage = 100.0 * skipped_so_far / max(captured_so_far, 1)
            latency_metrics = (
                f"age p50/p95 {percentile_ms(frame_age_timings, 50)}/"
                f"{percentile_ms(frame_age_timings, 95)} ms | "
                f"wait p95 {percentile_ms(inference_wait_timings, 95)} ms | "
                f"lag {max(sequence_lags, default=0)} | drop {drop_percentage:.1f}%"
            )
            cv2.putText(
                canvas, input_metrics, (text_x, input_y), cv2.FONT_HERSHEY_SIMPLEX,
                detail_font, (40, 240, 40), text_thickness, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, output_metrics, (text_x, output_y), cv2.FONT_HERSHEY_SIMPLEX,
                detail_font, (40, 240, 40), text_thickness, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, latency_metrics, (text_x, latency_y), cv2.FONT_HERSHEY_SIMPLEX,
                detail_font, (40, 240, 40), text_thickness, cv2.LINE_AA,
            )
            # `player.keypoints` and `player.scores` are the stable hand-off to the
            # temporal gesture classifier and feedback engine.
            if analyzer is not None:
                draw_analysis_overlay(canvas, latest_analysis, latest_event, args.preview_scale)
            cv2.imshow("RTMPose Tennis", canvas)
            key = cv2.waitKey(1) & 0xFF
            displayed_at = time.perf_counter()
            display_timings.append(displayed_at - display_started)
            frame_age = displayed_at - packet.captured_at
            frame_age_timings.append(frame_age)
            session_frame_ages.append(frame_age)
            latest_sequence = async_capture.latest_sequence if async_capture is not None else packet.sequence
            sequence_lag = max(0, latest_sequence - packet.sequence)
            sequence_lags.append(sequence_lag)
            max_sequence_lag = max(max_sequence_lag, sequence_lag)
            session_ended = displayed_at
            if displayed_at >= warmup_ends:
                steady_processed_frames += 1
                steady_frame_ages.append(frame_age)
                steady_max_sequence_lag = max(steady_max_sequence_lag, sequence_lag)
                if frame_stage == "detector":
                    steady_detector_ages.append(frame_age)
                elif frame_stage == "pose":
                    steady_pose_ages.append(frame_age)
            if key in (ord("q"), 27):
                break
            loop_timings.append(time.perf_counter() - loop_started)
    except KeyboardInterrupt:
        session_ended = time.perf_counter()
        print("Stopping on Ctrl+C...", flush=True)
    finally:
        capture_stats = async_capture.stats if async_capture is not None else CaptureStats(
            count=processed_frames,
            first_captured_at=sync_first_captured_at,
            latest_captured_at=sync_latest_captured_at,
        )
        if async_capture is not None:
            async_capture.close()
        if detector_worker is not None:
            detector_worker.close()
        if mediapipe_estimator is not None:
            mediapipe_estimator.close()
        if analytics_log_file is not None:
            analytics_log_file.close()
        if not args.headless:
            cv2.destroyAllWindows()
    session_duration = max(0.0, session_ended - session_started)
    capture_duration = (
        capture_stats.latest_captured_at - capture_stats.first_captured_at
        if capture_stats.first_captured_at is not None
        and capture_stats.latest_captured_at is not None
        else 0.0
    )
    capture_fps = rate(max(0, capture_stats.count - 1), capture_duration)
    output_fps = rate(processed_frames, session_duration)
    skipped_frames = max(dropped_frames, capture_stats.count - processed_frames)
    drop_percentage = 100.0 * skipped_frames / max(capture_stats.count, 1)
    steady_duration = max(0.0, session_ended - max(session_started, warmup_ends))
    print(
        "Session throughput: "
        f"duration={session_duration:.1f} s, "
        f"captured={capture_stats.count} ({capture_fps:.1f} FPS), "
        f"processed={processed_frames} ({output_fps:.1f} FPS), "
        f"inferred={inferred_frames}, detector refreshes={detector_refreshes}, "
        f"dropped={skipped_frames} ({drop_percentage:.1f}%)",
        flush=True,
    )
    if args.headless:
        print(
            "Headless pose output: "
            f"all={rate(pose_output_frames, session_duration):.1f} FPS "
            f"(n={pose_output_frames}), "
            f"steady={rate(steady_pose_output_frames, steady_duration):.1f} FPS "
            f"(n={steady_pose_output_frames}), "
            f"crop pose latency p50/p95={percentile_ms(session_pose_timings, 50)}/"
            f"{percentile_ms(session_pose_timings, 95)} ms",
            flush=True,
        )
    print(
        "Session freshness (all): "
        f"age p50={percentile_ms(session_frame_ages, 50)} ms, "
        f"p95={percentile_ms(session_frame_ages, 95)} ms, "
        f"max={maximum_ms(session_frame_ages)} ms, "
        f"wait p95={percentile_ms(session_inference_waits, 95)} ms, "
        f"max lag={max_sequence_lag} frame(s)",
        flush=True,
    )
    print(
        f"Steady state (after {args.metrics_warmup_seconds:.1f} s): "
        f"duration={steady_duration:.1f} s, "
        f"processed={steady_processed_frames} ({rate(steady_processed_frames, steady_duration):.1f} FPS), "
        f"age p50={percentile_ms(steady_frame_ages, 50)} ms, "
        f"p95={percentile_ms(steady_frame_ages, 95)} ms, "
        f"max={maximum_ms(steady_frame_ages)} ms, "
        f"wait p95={percentile_ms(steady_inference_waits, 95)} ms, "
        f"max lag={steady_max_sequence_lag} frame(s)",
        flush=True,
    )
    print(
        "Steady frame classes: "
        f"pose age p50/p95={percentile_ms(steady_pose_ages, 50)}/"
        f"{percentile_ms(steady_pose_ages, 95)} ms (n={len(steady_pose_ages)}), "
        f"detector age p50/p95={percentile_ms(steady_detector_ages, 50)}/"
        f"{percentile_ms(steady_detector_ages, 95)} ms "
        f"(n={len(steady_detector_ages)}, refreshes={steady_detector_refreshes})",
        flush=True,
    )
    if hybrid_enabled:
        if detector_worker is not None:
            print(
                "Background detector: "
                f"submitted={detector_refreshes}, completed={detector_results_completed}, "
                f"latency p50/p95={percentile_ms(detector_result_latencies, 50)}/"
                f"{percentile_ms(detector_result_latencies, 95)} ms, "
                f"result lag p50/p95={percentile_value(detector_result_lags, 50)}/"
                f"{percentile_value(detector_result_lags, 95)} frame(s)",
                flush=True,
            )
            print(
                "Background detector (steady): "
                f"completed={steady_detector_results_completed}, "
                f"latency p50/p95={percentile_ms(steady_detector_result_latencies, 50)}/"
                f"{percentile_ms(steady_detector_result_latencies, 95)} ms, "
                f"result lag p50/p95={percentile_value(steady_detector_result_lags, 50)}/"
                f"{percentile_value(steady_detector_result_lags, 95)} frame(s)",
                flush=True,
            )
        print(
            "Detector reasons (all): " + format_counts(detector_reason_counts),
            flush=True,
        )
        print(
            "Detector reasons (steady): " + format_counts(steady_detector_reason_counts),
            flush=True,
        )
        for label, diagnostics in (
            ("all", edge_diagnostics),
            ("steady", steady_edge_diagnostics),
        ):
            print(
                f"Edge diagnostics ({label}): events={diagnostics.events}, "
                f"side hits: {format_top_counts(diagnostics.sides)}; "
                f"joint hits: {format_top_counts(diagnostics.joints)}",
                flush=True,
            )
            print(
                f"Edge event shape ({label}): landmarks/event: "
                f"{format_top_counts(diagnostics.landmark_counts)}; "
                f"clamping: {format_top_counts(diagnostics.clamped)}; "
                f"confidence p50/p95={percentile_value(diagnostics.confidence_samples, 50)}/"
                f"{percentile_value(diagnostics.confidence_samples, 95)}; "
                f"clamped-only suppressed={diagnostics.clamped_only_suppressed}; "
                f"repeated same-hit={diagnostics.repeated_same_hit_events}, "
                f"max streak={diagnostics.max_same_hit_streak}",
                flush=True,
            )
    if analyzer is not None:
        coach_summary = analyzer.summary()
        print(
            "Coach analytics: "
            f"valid={coach_summary['valid_pose_frames']}/{coach_summary['frames_analyzed']}, "
            f"balanced={coach_summary['balanced_pct']:.1f}%, "
            f"off_balance={coach_summary['off_balance_pct']:.1f}%, "
            f"strokes={format_counts(Counter(coach_summary['strokes']))}, "
            f"intentions={format_top_counts(Counter(coach_summary['intentions']))}, "
            f"events={coach_summary['event_count']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
