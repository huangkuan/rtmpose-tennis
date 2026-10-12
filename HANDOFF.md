# AI tennis coach continuation

## Current product

The first product is a body-only tennis-serve coach for one fixed,
approximately straight-rear camera and a right-handed player. Ball and racket
tracking, automatic view recognition, side-view coaching, and technique grading
remain later work.

The active runtime consists of:

- `rtmpose_tennis/app.py`: capture, RTMDet player detection, RTMPose inference,
  tracking, pose logging, and live display.
- `rtmpose_tennis/serve_detection.py`: edited-video evaluation and continuous
  field-session serve proposals.
- `rtmpose_tennis/serve_feedback.py`: body phases, measurements, personal
  baseline feedback, live stabilization, and offline reports.
- `rtmpose_tennis/serve_phase_review.py`: manual phase labeling and timing
  evaluation.
- `rtmpose_tennis/annotations.py` and `rtmpose_tennis/intervals.py`: shared data
  loading and interval matching.

## Current behavior

- Continuous field sessions use a 3.0-second minimum serve separation and
  3.0-second decision stabilization.
- The two reviewed field logs produce 16 and 12 serves at the frozen peak times,
  with feedback about 3.0–3.3 seconds after the overhead peak.
- `body_phase_v4` estimates loading, upward drive, overhead extension, landing,
  and follow-through completion.
- Loading and upward drive distinguish clear, subtle, not observed, and unable
  to assess.
- Image-space leg geometry avoids false rejection when the person crop changes.
  Upward drive combines projected knee extension with confidence-gated visible
  hip rise; hip rise is a 2D observation and not jump height.
- `phase_measurements_v2` supplies descriptive phase-bound measurements.
- `personal_baseline_v3` compares a reliable serve with the same player's recent
  reliable serves and emits at most one conservative, conditional cue.
- The field launcher now holds the coaching session behind a framing check.
  After the player shows both feet and an overhead wrist reach, `Space` starts a
  fresh baseline plus synchronized raw MP4, per-frame timestamps, pose JSONL,
  and session metadata. Optional `CAMERA_HEIGHT_M`, `CAMERA_DISTANCE_M`, and
  `PLAYER_ID` environment values preserve the physical setup.

Canonical field reports are generated from:

- `data/output/live/court-test-0.jsonl`
- `data/output/live/court-test-2.jsonl`

The matching reports are `court-test-0-feedback.json` and
`court-test-2-feedback.json`. Generated output is intentionally ignored by Git.
The manual field review is preserved in
`data/field_test_reviews/2026-10-07.json`.

## Validation and preservation

Run the unit suite with:

```bash
python3 -m unittest discover -s tests -v
```

Run a new field session with:

```bash
./scripts/run_rear_live_test.sh
```

Do not reinterpret the detector peak as exact racket-ball contact. Preserve the
frozen serve annotations, blind evaluations, corrected finish labels, and the
reports named in `README.md` and `optimizations.md`. Results derived after label
inspection are development evidence rather than held-out accuracy.

## Cleanup checkpoint

Commit `518836c` preserves the complete field-tested prototype immediately
before the retired groundstroke runtime was removed. Historical groundstroke
annotations and research notes remain, while the active package is focused on
the serve product.
