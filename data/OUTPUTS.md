# Local output layout

`data/output/` contains generated and locally recorded artifacts and is excluded
from Git. Keep the active product evidence easy to find:

- `output/live/court-test-0.mov` and `court-test-1.mov`: original field-session
  screen recordings.
- `output/live/court-test-0.jsonl` and `court-test-2.jsonl`: corresponding pose
  logs used for deterministic streaming replay.
- `output/live/court-test-0-feedback.json` and
  `court-test-2-feedback.json`: current `body_phase_v4` and
  `phase_measurements_v2` reports.
- New live runs use a common session stem: `.mp4` is the raw camera recording,
  `-frames.jsonl` maps each raw frame to session time, `.jsonl` contains pose
  samples on the same time axis, `-session.json` records the camera and run
  metadata, and `-feedback.json` is the offline audit.
- `output/serve/`: serve-development pose logs, frozen predictions, blind
  evaluations, and phase-development reports.

Historical generated artifacts are retained locally under `output/archive/`:

- `archive/groundstroke/`: outputs from the retired general stroke classifier
  and segmentation experiments.
- `archive/racket/`: deferred racket-feasibility and tracking experiments.
- `archive/field-review/`: extracted review frames and superseded field-report
  versions.

The archive is not used by the active runtime. It is retained so historical
results and deferred racket work remain recoverable. Moving an artifact into the
archive does not make it part of version control.
