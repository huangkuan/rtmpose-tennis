from __future__ import annotations

import unittest
from pathlib import Path

from rtmpose_tennis.serve_phase_review import (
    build_phase_document,
    evaluate_phase_predictions,
)


class ServePhaseReviewTests(unittest.TestCase):
    def test_builds_pending_phase_template_from_serve_intervals(self) -> None:
        annotations = {
            "video": "serve/example.mp4",
            "camera_view": "rear",
            "segments": [
                {"start": 1.0, "end": 2.5, "label": "serve"},
                {"start": 3.0, "end": 3.5, "label": "unknown"},
            ],
        }

        document = build_phase_document(Path("example.mp4"), annotations)

        self.assertEqual(len(document["serves"]), 1)
        self.assertEqual(document["serves"][0]["serve_number"], 1)
        self.assertEqual(document["serves"][0]["phases"]["loading"]["status"], "pending")

    def test_evaluates_coverage_and_timestamp_error(self) -> None:
        predictions = {
            "serves": [
                {
                    "serve_number": 1,
                    "phases": [
                        {"key": "loading", "available": True, "time": 1.10},
                        {"key": "upward_drive", "available": False, "time": None},
                    ],
                }
            ]
        }
        labels = {
            "serves": [
                {
                    "serve_number": 1,
                    "phases": {
                        "loading": {"status": "labeled", "time": 1.15},
                        "upward_drive": {"status": "labeled", "time": 1.30},
                        "overhead_extension": {"status": "pending", "time": None},
                        "landing": {"status": "unavailable", "time": None},
                        "finish": {"status": "pending", "time": None},
                    },
                }
            ]
        }

        report = evaluate_phase_predictions(predictions, labels, 0.10)
        by_key = {item["key"]: item for item in report["phase_metrics"]}

        self.assertEqual(report["labeled_phase_count"], 2)
        self.assertEqual(report["pending_phase_count"], 2)
        self.assertEqual(report["unavailable_phase_count"], 1)
        self.assertAlmostEqual(report["prediction_coverage"], 0.5)
        self.assertAlmostEqual(by_key["loading"]["median_absolute_error_seconds"], 0.05)
        self.assertEqual(by_key["upward_drive"]["prediction_available"], 0)


if __name__ == "__main__":
    unittest.main()
