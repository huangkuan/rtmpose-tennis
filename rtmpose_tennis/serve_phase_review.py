from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PHASES = (
    ("loading", "Maximum visible loading", "Deepest visible knee bend before the upward push."),
    ("upward_drive", "Upward drive", "First clear sustained leg extension after loading."),
    (
        "overhead_extension",
        "Overhead extension",
        "Most extended overhead hitting-arm posture; this is not ball contact.",
    ),
    (
        "landing",
        "Landing",
        "First visible return to the court after the airborne portion of the serve.",
    ),
    (
        "finish",
        "Follow-through completion",
        "First frame after landing where the hitting wrist completes its main downward follow-through at the first clear low point.",
    ),
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_phase_document(
    video: Path,
    serve_annotations: dict[str, Any],
) -> dict[str, Any]:
    serves = []
    for number, segment in enumerate(
        (
            item
            for item in serve_annotations.get("segments", [])
            if item.get("label") == "serve"
        ),
        start=1,
    ):
        serves.append(
            {
                "serve_number": number,
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "phases": {
                    key: {"status": "pending", "time": None}
                    for key, _, _ in PHASES
                },
            }
        )
    if not serves:
        raise ValueError("serve annotation file contains no serve intervals")
    return {
        "video": serve_annotations.get("video", str(video)),
        "video_path": str(video),
        "camera_view": serve_annotations.get("camera_view", "unknown"),
        "time_unit": "seconds",
        "schema_version": "serve_body_phases_v1",
        "instructions": {
            "labeled": "The phase is visible and time is the selected video timestamp.",
            "unavailable": "The phase cannot be located reliably in this view.",
            "pending": "The phase has not been reviewed yet.",
        },
        "phase_definitions": {
            key: {"label": label, "definition": definition}
            for key, label, definition in PHASES
        },
        "serves": serves,
    }


def _available_prediction_times(
    prediction_document: dict[str, Any],
) -> dict[int, dict[str, float]]:
    result: dict[int, dict[str, float]] = {}
    for fallback_number, serve in enumerate(prediction_document.get("serves", []), 1):
        number = int(serve.get("serve_number", fallback_number))
        result[number] = {
            str(phase["key"]): float(phase["time"])
            for phase in serve.get("phases", [])
            if phase.get("available") and phase.get("time") is not None
        }
    return result


def evaluate_phase_predictions(
    predictions: dict[str, Any],
    labels: dict[str, Any],
    tolerance_seconds: float = 0.10,
) -> dict[str, Any]:
    prediction_times = _available_prediction_times(predictions)
    by_phase: dict[str, list[float]] = {key: [] for key, _, _ in PHASES}
    labeled_counts = {key: 0 for key, _, _ in PHASES}
    predicted_counts = {key: 0 for key, _, _ in PHASES}
    within_counts = {key: 0 for key, _, _ in PHASES}
    pending = 0
    unavailable = 0
    comparisons = []
    order_violations = []

    for fallback_number, serve in enumerate(labels.get("serves", []), 1):
        number = int(serve.get("serve_number", fallback_number))
        ordered_labels = []
        for key, label, _ in PHASES:
            phase_label = serve.get("phases", {}).get(key, {})
            status = phase_label.get("status", "pending")
            if status == "pending":
                pending += 1
                continue
            if status == "unavailable":
                unavailable += 1
                continue
            truth_time = phase_label.get("time")
            if status != "labeled" or truth_time is None:
                raise ValueError(
                    f"serve {number} phase {key} must have a time when status is labeled"
                )
            truth_time = float(truth_time)
            ordered_labels.append((key, truth_time))
            labeled_counts[key] += 1
            prediction_time = prediction_times.get(number, {}).get(key)
            error = None
            within = False
            if prediction_time is not None:
                predicted_counts[key] += 1
                error = abs(prediction_time - truth_time)
                by_phase[key].append(error)
                within = error <= tolerance_seconds
                within_counts[key] += int(within)
            comparisons.append(
                {
                    "serve_number": number,
                    "phase": key,
                    "label": label,
                    "labeled_time": truth_time,
                    "predicted_time": prediction_time,
                    "absolute_error_seconds": error,
                    "within_tolerance": within if prediction_time is not None else None,
                }
            )
        times = [time for _, time in ordered_labels]
        if times != sorted(times):
            order_violations.append(
                {"serve_number": number, "labeled_sequence": ordered_labels}
            )

    phase_metrics = []
    for key, label, _ in PHASES:
        errors = np.asarray(by_phase[key], dtype=np.float64)
        phase_metrics.append(
            {
                "key": key,
                "label": label,
                "labeled": labeled_counts[key],
                "prediction_available": predicted_counts[key],
                "coverage": (
                    predicted_counts[key] / labeled_counts[key]
                    if labeled_counts[key]
                    else None
                ),
                "within_tolerance": within_counts[key],
                "within_tolerance_rate": (
                    within_counts[key] / labeled_counts[key]
                    if labeled_counts[key]
                    else None
                ),
                "median_absolute_error_seconds": (
                    float(np.median(errors)) if errors.size else None
                ),
                "mean_absolute_error_seconds": (
                    float(np.mean(errors)) if errors.size else None
                ),
            }
        )
    all_errors = np.asarray(
        [error for errors in by_phase.values() for error in errors], dtype=np.float64
    )
    return {
        "schema_version": "serve_body_phase_evaluation_v1",
        "tolerance_seconds": tolerance_seconds,
        "labeled_phase_count": sum(labeled_counts.values()),
        "pending_phase_count": pending,
        "unavailable_phase_count": unavailable,
        "prediction_coverage": (
            int(all_errors.size) / sum(labeled_counts.values())
            if sum(labeled_counts.values())
            else None
        ),
        "median_absolute_error_seconds": (
            float(np.median(all_errors)) if all_errors.size else None
        ),
        "phase_metrics": phase_metrics,
        "label_order_violations": order_violations,
        "comparisons": comparisons,
    }


def _seek(capture: cv2.VideoCapture, seconds: float, fps: float) -> None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(seconds * fps))))


def _format_phase(phase: dict[str, Any]) -> str:
    status = phase.get("status", "pending")
    if status == "labeled" and phase.get("time") is not None:
        return f"{float(phase['time']):.3f}s"
    return status


def review_video(
    video: Path,
    output: Path,
    document: dict[str, Any],
    prediction_document: dict[str, Any] | None = None,
) -> None:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"could not open video: {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    predicted = (
        _available_prediction_times(prediction_document)
        if prediction_document is not None
        else {}
    )
    serve_index = next(
        (
            index
            for index, serve in enumerate(document["serves"])
            if any(
                phase.get("status", "pending") == "pending"
                for phase in serve.get("phases", {}).values()
            )
        ),
        0,
    )
    phase_index = next(
        (
            index
            for index, (phase_key, _, _) in enumerate(PHASES)
            if document["serves"][serve_index]
            .get("phases", {})
            .get(phase_key, {})
            .get("status", "pending")
            == "pending"
        ),
        0,
    )
    playing = False
    current_time = float(document["serves"][0]["start"])
    _seek(capture, current_time, fps)
    window = "Serve body-phase review"

    try:
        while True:
            if not playing:
                _seek(capture, current_time, fps)
            ok, frame = capture.read()
            if not ok:
                playing = False
                _seek(capture, current_time, fps)
                continue
            current_time = max(0.0, (capture.get(cv2.CAP_PROP_POS_FRAMES) - 1) / fps)
            serve = document["serves"][serve_index]
            if current_time > float(serve["end"]):
                current_time = float(serve["end"])
                playing = False
                _seek(capture, current_time, fps)

            panel_height = 210
            canvas = np.zeros(
                (frame.shape[0] + panel_height, frame.shape[1], 3), dtype=frame.dtype
            )
            canvas[panel_height:] = frame
            cv2.putText(
                canvas,
                f"Serve {serve_index + 1}/{len(document['serves'])}  {current_time:.3f}s  "
                f"interval {serve['start']:.2f}-{serve['end']:.2f}s",
                (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )
            for index, (key, label, _) in enumerate(PHASES):
                selected = index == phase_index
                color = (0, 255, 255) if selected else (210, 210, 210)
                value = _format_phase(serve["phases"][key])
                estimate = predicted.get(int(serve["serve_number"]), {}).get(key)
                estimate_text = f"  estimate {estimate:.3f}s" if estimate is not None else ""
                cv2.putText(
                    canvas,
                    f"{index + 1} {label}: {value}{estimate_text}",
                    (20, 55 + index * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1,
                )
            cv2.putText(
                canvas,
                "1-5 select | m mark | u unavailable | x clear | ,/. frame | j/l 0.1s",
                (15, 187), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 255, 180), 1,
            )
            cv2.putText(
                canvas,
                "space play | p/n serve | s save | q save and quit",
                (15, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 255, 180), 1,
            )
            cv2.imshow(window, canvas)
            key_code = cv2.waitKey(max(1, int(round(1000 / fps))) if playing else 0) & 0xFF
            if key_code == 255 and playing:
                continue
            if key_code in (ord("q"), 27):
                _write_json(output, document)
                break
            if key_code == ord("s"):
                _write_json(output, document)
            elif ord("1") <= key_code <= ord("5"):
                phase_index = key_code - ord("1")
                playing = False
            elif key_code == ord("m"):
                phase_key = PHASES[phase_index][0]
                serve["phases"][phase_key] = {
                    "status": "labeled",
                    "time": round(current_time, 6),
                }
            elif key_code == ord("u"):
                phase_key = PHASES[phase_index][0]
                serve["phases"][phase_key] = {"status": "unavailable", "time": None}
            elif key_code == ord("x"):
                phase_key = PHASES[phase_index][0]
                serve["phases"][phase_key] = {"status": "pending", "time": None}
            elif key_code == ord(" "):
                playing = not playing
            elif key_code in (ord(","), ord("."), ord("j"), ord("l")):
                playing = False
                delta = {
                    ord(","): -1.0 / fps,
                    ord("."): 1.0 / fps,
                    ord("j"): -0.10,
                    ord("l"): 0.10,
                }[key_code]
                current_time = float(
                    np.clip(current_time + delta, serve["start"], serve["end"])
                )
                _seek(capture, current_time, fps)
            elif key_code in (ord("p"), ord("n")):
                _write_json(output, document)
                direction = -1 if key_code == ord("p") else 1
                serve_index = int(
                    np.clip(serve_index + direction, 0, len(document["serves"]) - 1)
                )
                phase_index = next(
                    (
                        index
                        for index, (phase_key, _, _) in enumerate(PHASES)
                        if document["serves"][serve_index]
                        .get("phases", {})
                        .get(phase_key, {})
                        .get("status", "pending")
                        == "pending"
                    ),
                    0,
                )
                playing = False
                current_time = float(document["serves"][serve_index]["start"])
                _seek(capture, current_time, fps)
    finally:
        capture.release()
        cv2.destroyAllWindows()


def _label_command(args: argparse.Namespace) -> None:
    if args.output.exists():
        document = _read_json(args.output)
    else:
        document = build_phase_document(args.video, _read_json(args.serve_annotations))
        _write_json(args.output, document)
    if args.prepare_only:
        print(f"Phase annotation template: {args.output}")
        return
    predictions = _read_json(args.predictions) if args.predictions else None
    review_video(args.video, args.output, document, predictions)
    print(f"Phase annotations: {args.output}")


def _evaluate_command(args: argparse.Namespace) -> None:
    report = evaluate_phase_predictions(
        _read_json(args.predictions),
        _read_json(args.labels),
        args.tolerance,
    )
    if args.report:
        _write_json(args.report, report)
        print(f"Evaluation report: {args.report}")
    print(
        f"Labeled phases: {report['labeled_phase_count']}; "
        f"pending: {report['pending_phase_count']}; "
        f"prediction coverage: {report['prediction_coverage']}"
    )
    for item in report["phase_metrics"]:
        error = item["median_absolute_error_seconds"]
        error_text = f"{error:.3f}s median error" if error is not None else "no comparison"
        print(
            f"  {item['label']}: {item['prediction_available']}/{item['labeled']} "
            f"predicted, {error_text}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Review and evaluate body-phase landmarks for tennis serves"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    label = subparsers.add_parser("label", help="Label phases frame by frame")
    label.add_argument("--video", type=Path, required=True)
    label.add_argument("--serve-annotations", type=Path, required=True)
    label.add_argument("--output", type=Path, required=True)
    label.add_argument(
        "--predictions",
        type=Path,
        help="Optional phase report to display as a non-blind review aid",
    )
    label.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create or resume the phase annotation JSON without opening a window",
    )
    label.set_defaults(function=_label_command)

    evaluate = subparsers.add_parser("evaluate", help="Score predictions against labels")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--report", type=Path)
    evaluate.add_argument("--tolerance", type=float, default=0.10)
    evaluate.set_defaults(function=_evaluate_command)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
