from __future__ import annotations

import unittest

import numpy as np

from rtmpose_tennis.serve_detection import (
    ServeParameters,
    ServeTimeline,
    propose,
    propose_field_session,
)
from rtmpose_tennis.stroke_segmentation import Interval, match_intervals


class ServeDetectionTests(unittest.TestCase):
    def test_field_session_uses_overhead_height_instead_of_preparation_activation(self) -> None:
        timestamps = np.arange(0.0, 8.0, 0.1)
        activation = np.zeros_like(timestamps)
        activation[20] = 1.0
        activation[34] = 0.7
        dominant_height = np.zeros_like(timestamps)
        dominant_height[20] = 0.4
        dominant_height[34] = 1.4
        timeline = ServeTimeline(
            video="continuous-court.mp4",
            camera_view="rear",
            timestamps=timestamps,
            activation=activation,
            contact_eligible=np.ones(timestamps.size, dtype=bool),
            truth=(),
            verified_contacts=(),
            serve_sequence_valid=np.ones(timestamps.size, dtype=bool),
            dominant_height=dominant_height,
        )

        proposals = propose_field_session(
            timeline,
            ServeParameters(0.0, 3.0, 0.9, 0.6, True),
        )

        self.assertEqual(len(proposals), 1)
        self.assertAlmostEqual(proposals[0].peak or 0.0, 3.4)

    def test_propose_selects_separated_activation_peaks(self) -> None:
        timeline = ServeTimeline(
            video="synthetic.mp4",
            camera_view="rear",
            timestamps=np.arange(0.0, 6.0, 0.1),
            activation=np.asarray(
                [
                    1.0 if abs(timestamp - 1.5) < 0.05 else
                    0.9 if abs(timestamp - 4.5) < 0.05 else
                    0.1
                    for timestamp in np.arange(0.0, 6.0, 0.1)
                ]
            ),
            contact_eligible=np.ones(60, dtype=bool),
            truth=(Interval(0.5, 2.0), Interval(3.5, 5.0)),
            verified_contacts=(None, None),
        )
        parameters = ServeParameters(
            threshold_quantile=0.90,
            minimum_separation=2.0,
            before_peak=1.0,
            after_peak=0.5,
        )

        proposals = propose(timeline, parameters)

        self.assertEqual([(item.start, item.end) for item in proposals], [(0.5, 2.0), (3.5, 5.0)])
        matches, false_positives, misses = match_intervals(
            proposals, timeline.truth, minimum_iou=0.50
        )
        self.assertEqual(len(matches), 2)
        self.assertEqual(false_positives, [])
        self.assertEqual(misses, [])

    def test_propose_clamps_interval_to_observed_timeline(self) -> None:
        timestamps = np.arange(0.25, 2.25, 0.25)
        activation = np.zeros_like(timestamps)
        activation[1] = 1.0
        timeline = ServeTimeline(
            video="short.mp4",
            camera_view="side",
            timestamps=timestamps,
            activation=activation,
            contact_eligible=np.ones(timestamps.size, dtype=bool),
            truth=(),
            verified_contacts=(),
        )

        proposals = propose(
            timeline,
            ServeParameters(0.90, 1.0, 1.0, 0.5),
        )

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].start, 0.25)
        self.assertEqual(proposals[0].end, 1.0)

    def test_propose_uses_later_near_maximum_within_contact_burst(self) -> None:
        timestamps = np.arange(0.0, 5.0, 0.1)
        activation = np.zeros_like(timestamps)
        activation[20] = 1.0
        activation[24] = 0.95
        timeline = ServeTimeline(
            video="multi-peak.mp4",
            camera_view="side",
            timestamps=timestamps,
            activation=activation,
            contact_eligible=np.ones(timestamps.size, dtype=bool),
            truth=(),
            verified_contacts=(),
        )

        proposals = propose(
            timeline,
            ServeParameters(0.0, 1.0, 0.5, 0.5),
        )

        self.assertEqual(len(proposals), 1)
        self.assertAlmostEqual(proposals[0].peak or 0.0, 2.4)

    def test_propose_retains_separate_rapid_serve_bursts(self) -> None:
        timestamps = np.arange(0.0, 4.0, 0.1)
        activation = np.zeros_like(timestamps)
        activation[10] = 0.9
        activation[24] = 1.0
        timeline = ServeTimeline(
            video="rapid-edits.mp4",
            camera_view="rear",
            timestamps=timestamps,
            activation=activation,
            contact_eligible=np.ones(timestamps.size, dtype=bool),
            truth=(),
            verified_contacts=(),
        )

        proposals = propose(
            timeline,
            ServeParameters(0.0, 0.75, 0.9, 0.6),
        )

        self.assertEqual(len(proposals), 2)
        self.assertEqual([round(item.peak or 0.0, 1) for item in proposals], [1.0, 2.4])

    def test_complete_sequence_gate_rejects_non_serve_overhead_motion(self) -> None:
        timestamps = np.arange(0.0, 5.0, 0.1)
        activation = np.zeros_like(timestamps)
        activation[15] = 0.8
        # A weaker nearby peak represents another part of the same backhand.
        # It must not resurface after the strongest peak fails the gate.
        activation[30] = 0.6
        activation[38] = 1.0
        sequence_valid = np.ones(timestamps.size, dtype=bool)
        sequence_valid[38] = False
        timeline = ServeTimeline(
            video="serve-and-casual-backhand.mp4",
            camera_view="rear",
            timestamps=timestamps,
            activation=activation,
            contact_eligible=np.ones(timestamps.size, dtype=bool),
            truth=(),
            verified_contacts=(),
            serve_sequence_valid=sequence_valid,
        )

        proposals = propose(
            timeline,
            ServeParameters(0.0, 1.0, 0.9, 0.6, require_complete_sequence=True),
        )

        self.assertEqual([round(item.peak or 0.0, 1) for item in proposals], [1.5])


if __name__ == "__main__":
    unittest.main()
