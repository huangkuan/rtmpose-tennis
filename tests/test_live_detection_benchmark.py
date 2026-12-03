from __future__ import annotations

import unittest

from rtmpose_tennis.intervals import Interval
from rtmpose_tennis.live_detection_benchmark import aggregate, evaluate_session


def _session() -> dict:
    return {
        "session": "test-session",
        "player_counts": {"completed_serves": 2, "toss_only_attempts": 1},
        "reviewed_proposals": [
            {
                "proposal_number": 1,
                "start": 0.5,
                "end": 2.2,
                "anchor": 1.4,
                "classification": "completed_serve",
            },
            {
                "proposal_number": 2,
                "start": 3.5,
                "end": 5.2,
                "anchor": 4.4,
                "classification": "toss_only_attempt",
            },
            {
                "proposal_number": 3,
                "start": 6.5,
                "end": 8.2,
                "anchor": 7.4,
                "classification": "completed_serve",
            },
        ],
    }


class LiveDetectionBenchmarkTests(unittest.TestCase):
    def test_scores_completed_serve_as_the_positive_class(self) -> None:
        result = evaluate_session(
            _session(),
            [
                Interval(0.5, 2.2, peak=1.5),
                Interval(3.5, 5.2, peak=4.5),
            ],
        )

        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["matched_negative_classes"]["toss_only_attempt"], 1)
        self.assertEqual(result["missed_reviewed_completed_proposals"], [3])

    def test_unmatched_candidate_is_a_false_positive(self) -> None:
        result = evaluate_session(
            _session(),
            [
                Interval(0.5, 2.2, peak=1.4),
                Interval(9.0, 10.0, peak=9.5),
            ],
        )

        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["unmatched_candidate_peaks"], [9.5])

    def test_aggregate_uses_micro_averaging(self) -> None:
        first = evaluate_session(_session(), [Interval(0.5, 2.2, peak=1.4)])
        second = evaluate_session(
            _session(),
            [
                Interval(0.5, 2.2, peak=1.4),
                Interval(6.5, 8.2, peak=7.4),
            ],
        )

        result = aggregate([first, second])

        self.assertEqual(result["completed_serve_truth"], 4)
        self.assertEqual(result["true_positives"], 3)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 0.75)


if __name__ == "__main__":
    unittest.main()
