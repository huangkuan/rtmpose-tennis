from __future__ import annotations

import unittest

import numpy as np

from rtmpose_tennis.serve_feedback import (
    analyze_serve_records,
    live_feedback_lines,
    personal_baseline_feedback,
)


def _pose(knee_angle_degrees: float, arm_angle_degrees: float) -> np.ndarray:
    points = np.zeros((17, 2), dtype=np.float64)
    points[5] = (-0.5, -1.5)
    points[6] = (0.5, -1.5)
    points[11] = (-0.35, 0.0)
    points[12] = (0.35, 0.0)
    knee_angle = np.radians(knee_angle_degrees)
    points[13] = (-0.35, 1.0)
    points[14] = (0.35, 1.0)
    points[15] = points[13] + (-np.sin(knee_angle), -np.cos(knee_angle))
    points[16] = points[14] + (np.sin(knee_angle), -np.cos(knee_angle))
    points[8] = (0.65, -2.2)
    arm_angle = np.radians(arm_angle_degrees)
    shoulder_vector = points[6] - points[8]
    shoulder_direction = shoulder_vector / np.linalg.norm(shoulder_vector)
    rotation = np.asarray(
        [[np.cos(arm_angle), -np.sin(arm_angle)],
         [np.sin(arm_angle), np.cos(arm_angle)]]
    )
    points[10] = points[8] + rotation @ shoulder_direction
    points[9] = (-1.0, -1.0)
    return points


class ServeFeedbackTests(unittest.TestCase):
    @staticmethod
    def _measurement_assessment(
        value: float,
        *,
        key: str = "visible_leg_compression_at_loading",
        phase: str = "loading",
        unit: str = "degrees",
    ) -> dict:
        return {
            "phase_measurements": {
                phase: [
                    {
                        "phase": phase,
                        "key": key,
                        "label": key.replace("_", " "),
                        "value": value,
                        "unit": unit,
                        "confidence": 0.9,
                        "available": True,
                        "detail": "test fixture",
                    }
                ]
            }
        }

    @staticmethod
    def _phase_status_assessment(
        status: str,
        *,
        phase: str = "loading",
        confidence: float = 0.9,
    ) -> dict:
        return {
            "phases": [
                {
                    "key": phase,
                    "motion_status": status,
                    "confidence": confidence,
                    "available": status in {"clear", "subtle"},
                }
            ],
            "phase_measurements": {},
        }

    def test_personal_baseline_flags_large_session_relative_change(self) -> None:
        current = self._measurement_assessment(14.0)
        references = [
            self._measurement_assessment(value)
            for value in (29.0, 30.0, 30.0, 31.0, 30.0)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "session_relative_observations")
        self.assertEqual(len(feedback["cues"]), 1)
        self.assertEqual(feedback["cues"][0]["direction"], "lower")
        self.assertEqual(feedback["cues"][0]["baseline_median"], 30.0)
        self.assertIn("less visible leg compression", feedback["cues"][0]["message"])

    def test_personal_baseline_waits_for_five_comparable_serves(self) -> None:
        current = self._measurement_assessment(14.0)
        references = [
            self._measurement_assessment(value)
            for value in (29.0, 30.0, 31.0, 30.0)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "building_personal_baseline")
        self.assertEqual(feedback["cues"], [])

    def test_live_lines_explain_baseline_status_without_a_cue(self) -> None:
        assessment = {
            "serve_number": 4,
            "phases": [],
            "observations": [],
            "coaching_feedback": {
                "status": "building_personal_baseline",
                "cues": [],
            },
        }

        lines = live_feedback_lines(assessment)

        self.assertIn("Learning personal baseline", lines[1])

    def test_live_lines_report_stable_pattern_without_calling_it_good(self) -> None:
        assessment = {
            "serve_number": 7,
            "phases": [],
            "observations": [],
            "coaching_feedback": {
                "status": "within_recent_measurable_pattern",
                "cues": [],
            },
        }

        lines = live_feedback_lines(assessment)

        self.assertIn("No large change", lines[1])
        self.assertNotIn("good", " ".join(lines).lower())

    def test_personal_baseline_ignores_non_actionable_direction(self) -> None:
        options = {
            "key": "hitting_elbow_angle_at_overhead",
            "phase": "overhead_extension",
        }
        current = self._measurement_assessment(179.0, **options)
        references = [
            self._measurement_assessment(value, **options)
            for value in (158.0, 159.0, 160.0, 161.0, 162.0)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "within_recent_measurable_pattern")
        self.assertEqual(feedback["cues"], [])

    def test_personal_baseline_rejects_implausible_geometry(self) -> None:
        options = {
            "key": "wrist_height_above_shoulders",
            "phase": "overhead_extension",
            "unit": "shoulder_widths",
        }
        current = self._measurement_assessment(-4.0, **options)
        references = [
            self._measurement_assessment(value, **options)
            for value in (1.4, 1.5, 1.6, 1.5, 1.4)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "building_personal_baseline")
        self.assertEqual(feedback["cues"], [])

    def test_personal_baseline_flags_missing_loading_against_visible_pattern(self) -> None:
        current = self._phase_status_assessment("not_observed")
        references = [
            self._phase_status_assessment(status)
            for status in ("subtle", "clear", "subtle", "clear", "subtle")
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "session_relative_observations")
        self.assertEqual(len(feedback["cues"]), 1)
        self.assertEqual(
            feedback["cues"][0]["measurement_key"],
            "loading_motion_status",
        )
        self.assertIn("If that was unintended", feedback["cues"][0]["message"])

    def test_personal_baseline_does_not_coach_unassessable_phase(self) -> None:
        current = self._phase_status_assessment(
            "unable_to_assess",
            confidence=0.0,
        )
        references = [
            self._phase_status_assessment("clear") for _ in range(5)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "building_personal_baseline")
        self.assertEqual(feedback["cues"], [])

    def test_personal_baseline_accepts_no_motion_as_normal_personal_pattern(self) -> None:
        current = self._phase_status_assessment("not_observed", phase="upward_drive")
        references = [
            self._phase_status_assessment("not_observed", phase="upward_drive")
            for _ in range(5)
        ]

        feedback = personal_baseline_feedback(current, references)

        self.assertEqual(feedback["status"], "within_recent_measurable_pattern")
        self.assertEqual(feedback["cues"], [])

    def test_analyzes_reliable_pose_sequence(self) -> None:
        records = []
        for index, timestamp in enumerate(np.linspace(0.0, 2.0, 41)):
            loading = max(0.0, 1.0 - abs(timestamp - 0.8) / 0.8)
            knee_angle = 170.0 - 55.0 * loading
            arm_angle = 125.0 + 45.0 * max(0.0, 1.0 - abs(timestamp - 1.35) / 0.3)
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": _pose(knee_angle, arm_angle).tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "features": {"shoulder_hip_angle_rad": 0.18},
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.35)
        by_key = {item["key"]: item for item in result["observations"]}
        phases = {item["key"]: item for item in result["phases"]}
        phase_measurements = result["phase_measurements"]

        self.assertEqual(result["status"], "ok")
        self.assertTrue(by_key["visible_leg_compression"]["available"])
        self.assertGreater(by_key["visible_leg_compression"]["value"], 5.0)
        self.assertTrue(by_key["loading_to_overhead_time"]["available"])
        self.assertTrue(by_key["visible_arm_extension"]["available"])
        self.assertTrue(by_key["finish_centering"]["available"])
        self.assertTrue(phases["loading"]["available"])
        self.assertTrue(phases["upward_drive"]["available"])
        self.assertIn(phases["loading"]["motion_status"], {"clear", "subtle"})
        self.assertEqual(phases["upward_drive"]["motion_status"], "clear")
        self.assertTrue(phases["overhead_extension"]["available"])
        self.assertFalse(phases["landing"]["available"])
        self.assertTrue(phases["finish"]["available"])
        loading_measurements = {
            item["key"]: item for item in phase_measurements["loading"]
        }
        overhead_measurements = {
            item["key"]: item for item in phase_measurements["overhead_extension"]
        }
        self.assertTrue(
            loading_measurements["projected_knee_angle_at_loading"]["available"]
        )
        self.assertTrue(
            overhead_measurements["hitting_elbow_angle_at_overhead"]["available"]
        )
        self.assertEqual(
            overhead_measurements["hitting_elbow_angle_at_overhead"]["phase"],
            "overhead_extension",
        )
        available_times = [
            item["time"] for item in result["phases"] if item["available"]
        ]
        self.assertEqual(available_times, sorted(available_times))

    def test_withholds_measurements_when_required_joints_are_unreliable(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 21):
            scores = np.full(17, 0.95)
            scores[[11, 12, 13, 14, 15, 16]] = 0.1
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": _pose(140.0, 160.0).tolist(),
                    "scores": scores.tolist(),
                    "features": {"shoulder_hip_angle_rad": 0.1},
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.3)
        by_key = {item["key"]: item for item in result["observations"]}
        phases = {item["key"]: item for item in result["phases"]}
        phase_measurements = result["phase_measurements"]

        self.assertFalse(by_key["visible_leg_compression"]["available"])
        self.assertFalse(by_key["loading_to_overhead_time"]["available"])
        self.assertFalse(by_key["finish_centering"]["available"])
        self.assertFalse(phases["loading"]["available"])
        self.assertFalse(phases["upward_drive"]["available"])
        self.assertEqual(phases["loading"]["motion_status"], "unable_to_assess")
        self.assertEqual(
            phases["upward_drive"]["motion_status"], "unable_to_assess"
        )
        self.assertFalse(phases["landing"]["available"])
        self.assertFalse(
            next(
                item
                for item in phase_measurements["loading"]
                if item["key"] == "projected_knee_angle_at_loading"
            )["available"]
        )
        self.assertFalse(
            next(
                item
                for item in phase_measurements["landing"]
                if item["key"] == "projected_knee_angle_at_landing"
            )["available"]
        )

    def test_distinguishes_no_leg_motion_from_unreliable_tracking(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 41):
            arm_angle = 125.0 + 45.0 * max(
                0.0, 1.0 - abs(timestamp - 1.35) / 0.3
            )
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": _pose(170.0, arm_angle).tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "features": {"shoulder_hip_angle_rad": 0.1},
                }
            )

        result = analyze_serve_records(records, 0.45, 2.0, 1.35)
        phases = {item["key"]: item for item in result["phases"]}

        self.assertFalse(phases["loading"]["available"])
        self.assertEqual(phases["loading"]["motion_status"], "not_observed")
        self.assertFalse(phases["upward_drive"]["available"])
        self.assertEqual(phases["upward_drive"]["motion_status"], "not_observed")

    def test_hip_rise_detects_drive_without_a_large_knee_angle_change(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 41):
            arm_angle = 125.0 + 45.0 * max(
                0.0, 1.0 - abs(timestamp - 1.35) / 0.3
            )
            rise = 18.0 * np.clip((timestamp - 0.85) / 0.35, 0.0, 1.0)
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": _pose(170.0, arm_angle).tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "hip_center_px": [100.0, 200.0 - rise],
                    "shoulder_center_px": [100.0, 50.0 - rise],
                    "features": {
                        "shoulder_hip_angle_rad": 0.1,
                        "shoulder_angle_rad": 0.0,
                        "torso_scale_px": 100.0,
                    },
                }
            )

        result = analyze_serve_records(records, 0.45, 2.0, 1.35)
        phases = {item["key"]: item for item in result["phases"]}
        measurements = {
            item["key"]: item
            for item in result["phase_measurements"]["upward_drive"]
        }

        self.assertEqual(phases["loading"]["motion_status"], "not_observed")
        self.assertTrue(phases["upward_drive"]["available"])
        self.assertEqual(phases["upward_drive"]["motion_status"], "clear")
        self.assertTrue(measurements["visible_hip_rise_during_drive"]["available"])
        self.assertGreaterEqual(
            measurements["visible_hip_rise_during_drive"]["value"],
            0.15,
        )

    def test_landing_follows_overhead_after_visible_airborne_motion(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 41):
            loading = max(0.0, 1.0 - abs(timestamp - 0.8) / 0.8)
            knee_angle = 170.0 - 55.0 * loading
            arm_angle = 125.0 + 45.0 * max(
                0.0, 1.0 - abs(timestamp - 1.35) / 0.3
            )
            hip_y = 200.0 - 18.0 * max(
                0.0, 1.0 - abs(timestamp - 1.30) / 0.30
            )
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": _pose(knee_angle, arm_angle).tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "hip_center_px": [100.0, hip_y],
                    "features": {
                        "shoulder_hip_angle_rad": 0.18,
                        "torso_scale_px": 100.0,
                    },
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.35)
        phases = {item["key"]: item for item in result["phases"]}

        self.assertTrue(phases["landing"]["available"])
        self.assertGreaterEqual(
            phases["landing"]["time"] - phases["overhead_extension"]["time"],
            0.08,
        )

    def test_overhead_uses_image_space_when_torso_scale_contracts(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 41):
            image_relative_pose = _pose(150.0, 130.0)
            image_relative_pose[8] = (0.6, -2.1)
            if abs(timestamp - 1.35) < 0.026:
                image_relative_pose[10] = (0.65, -3.5)
            elif abs(timestamp - 1.20) < 0.026:
                image_relative_pose[10] = (0.65, -2.6)
            else:
                image_relative_pose[10] = (0.8, -1.8)
            torso_scale = 20.0 if abs(timestamp - 1.35) < 0.026 else 100.0
            normalized_pose = image_relative_pose * 100.0 / torso_scale
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": normalized_pose.tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "hip_center_px": [100.0, 200.0],
                    "shoulder_center_px": [100.0, 50.0],
                    "features": {
                        "shoulder_hip_angle_rad": 0.0,
                        "shoulder_angle_rad": 0.0,
                        "torso_scale_px": torso_scale,
                    },
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.20)
        phases = {item["key"]: item for item in result["phases"]}

        self.assertTrue(phases["overhead_extension"]["available"])
        self.assertAlmostEqual(phases["overhead_extension"]["time"], 1.35)

    def test_withholds_overhead_when_wrist_never_reaches_above_shoulders(self) -> None:
        records = []
        for timestamp in np.linspace(0.0, 2.0, 41):
            pose = _pose(155.0, 160.0)
            pose[10, 1] = 0.0
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": pose.tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "features": {"shoulder_hip_angle_rad": 0.1},
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.35)
        phases = {item["key"]: item for item in result["phases"]}
        overhead_measurements = {
            item["key"]: item
            for item in result["phase_measurements"]["overhead_extension"]
        }

        self.assertFalse(phases["overhead_extension"]["available"])
        self.assertFalse(phases["landing"]["available"])
        self.assertFalse(
            overhead_measurements["wrist_height_above_shoulders"]["available"]
        )

    def test_finish_uses_hitting_wrist_low_point_after_landing(self) -> None:
        records = []
        wrist_y = {1.50: 0.10, 1.55: 0.25, 1.60: 0.40, 1.65: 0.20, 1.70: 0.00}
        for timestamp in np.linspace(0.0, 2.0, 41):
            loading = max(0.0, 1.0 - abs(timestamp - 0.8) / 0.8)
            pose = _pose(170.0 - 55.0 * loading, 160.0)
            if timestamp >= 1.50:
                pose[10, 1] = wrist_y.get(round(float(timestamp), 2), -0.10)
            hip_y = 200.0 - 18.0 * max(
                0.0, 1.0 - abs(timestamp - 1.30) / 0.30
            )
            records.append(
                {
                    "time_seconds": float(timestamp),
                    "normalized_keypoints": pose.tolist(),
                    "scores": np.full(17, 0.95).tolist(),
                    "hip_center_px": [100.0, hip_y],
                    "features": {
                        "shoulder_hip_angle_rad": 0.18,
                        "torso_scale_px": 100.0,
                    },
                }
            )

        result = analyze_serve_records(records, 0.0, 2.0, 1.35)
        phases = {item["key"]: item for item in result["phases"]}

        self.assertTrue(phases["landing"]["available"])
        self.assertTrue(phases["finish"]["available"])
        self.assertAlmostEqual(phases["finish"]["time"], 1.60)


if __name__ == "__main__":
    unittest.main()
