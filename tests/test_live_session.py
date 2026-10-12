import json
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from rtmpose_tennis.app import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    LatestFrameCapture,
    PlayerPose,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    SetupGate,
)


def setup_pose(ankle_y: float = 900.0) -> PlayerPose:
    points = np.zeros((17, 2), dtype=np.float32)
    scores = np.zeros(17, dtype=np.float32)
    coordinates = {
        LEFT_SHOULDER: (450, 400),
        RIGHT_SHOULDER: (550, 400),
        LEFT_WRIST: (450, 300),
        LEFT_HIP: (465, 600),
        RIGHT_HIP: (535, 600),
        LEFT_KNEE: (465, 750),
        RIGHT_KNEE: (535, 750),
        LEFT_ANKLE: (465, ankle_y),
        RIGHT_ANKLE: (535, ankle_y),
    }
    for index, coordinate in coordinates.items():
        points[index] = coordinate
        scores[index] = 0.95
    return PlayerPose(points, scores, None)


class SetupGateTests(unittest.TestCase):
    def test_requires_stable_full_body_and_overhead_reach(self) -> None:
        gate = SetupGate(stable_seconds=1.0)
        first = gate.observe(setup_pose(), (1000, 1000, 3), 0.3, 10.0, "left", 1)
        ready = gate.observe(setup_pose(), (1000, 1000, 3), 0.3, 11.1, "left", 1)

        self.assertFalse(first.ready)
        self.assertTrue(ready.ready)
        self.assertTrue(ready.overhead_reach_seen)
        self.assertIn("READY", ready.lines[-1])

    def test_rejects_feet_at_frame_edge(self) -> None:
        gate = SetupGate(stable_seconds=0.0)
        result = gate.observe(
            setup_pose(ankle_y=990.0),
            (1000, 1000, 3),
            0.3,
            10.0,
            "left",
            1,
        )

        self.assertFalse(result.ready)
        self.assertIn("show both feet", result.lines[0])


class RawRecordingTests(unittest.TestCase):
    def test_raw_video_has_monotonic_session_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.avi"
            output = root / "session.mp4"
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (64, 48),
            )
            self.assertTrue(writer.isOpened())
            for value in range(8):
                writer.write(np.full((48, 64, 3), value * 20, dtype=np.uint8))
            writer.release()

            capture = LatestFrameCapture(
                str(source),
                64,
                48,
                realtime_video=True,
                record_path=output,
            )
            epoch = time.perf_counter()
            capture.start_recording(epoch)
            list(capture)
            capture.close()

            stats = capture.recording_stats
            records = [
                json.loads(line)
                for line in stats.timestamp_path.read_text(encoding="utf-8").splitlines()
            ]
            times = [record["time_seconds"] for record in records]
            self.assertTrue(output.is_file())
            self.assertEqual(stats.frames, len(records))
            self.assertGreaterEqual(stats.frames, 6)
            self.assertTrue(all(value >= 0 for value in times))
            self.assertEqual(times, sorted(times))


if __name__ == "__main__":
    unittest.main()
