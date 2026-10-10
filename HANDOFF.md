# AI tennis coach continuation

## Current product priority: quickest field prototype from one rear camera

User explicitly directs us to prioritize player motion and defer ball/racket
tracking until body-based analysis has been thoroughly optimized and validated.
Ultimate goal: feedback shortly after each serve. On 2026-09-15 the user clarified
that the overriding first-version priority is the quickest path to a prototype
they can try on court. Use one fixed rear-view camera for that prototype because
the working detector and most existing labels already cover rear-family views.
Treat automatic multi-view recognition, view-conditioned feedback, side-view
support, and custom camera hardware as later capabilities. The initial system
should use a simple setup guide, check that the full body and overhead reach fit
in frame, and withhold observations that the rear view cannot support.
Focus on pose quality, temporal consistency, body-based phase landmarks,
coordination, balance, landing/recovery, and repeatability across serves.
Start with motion initiation, loading-to-upward-drive transition, visible arm
extension near the hitting phase, and landing/recovery. Do not label a body-only
proxy as measured racket–ball impact, ball release, or racket drop. Existing
manual contact ranges remain useful evaluation references. Do not require
ball/racket tracking as a dependency for the first coaching prototype. Withhold
measurements when perspective or occlusion makes them unreliable; do not infer
forces or precise 3D joint rotations from unvalidated 2D landmarks.

The annotation manifest currently contains 50 labeled normal-speed serves. Eight
are tagged `dominant_side` (`eight_female.mp4`); the other 42 use rear,
rear-diagonal, or changing rear viewpoints. Visual inspection confirms that
`eight_female.mp4` is broadly a dominant-side view, but it is an edited vertical
broadcast compilation containing eight professional players from one venue and
camera setup. Keep it as development diversity. For the rear-view field prototype,
reuse the existing detector and labels; do not delay on a new training campaign.
The next fresh data should come from the user's intended fixed-phone rear setup
and be used for field validation. Freeze predictions before receiving labels
when reserving a new source for blind evaluation.

Recovered 2026-09-10 from local files and the latest completed turns of Codex task
“Use RTMPose framework to build an ai tennis coach”
(`019ff61c-d32b-7590-a854-e49a13a4e6af`). Older history remains available through
the task reader; this is a continuation summary, not a complete transcript.

## Workspace and preservation

- Repository: `/Users/huangkuan/Documents/Playground/rtmpose_tennis`
- Branch: `kuan`
- Latest commit at recovery: `6f6e929` — Checkpoint pose pipeline before serve detection.
- Existing uncommitted work: README.md, optimizations.md, data/serve_annotations/,
  rtmpose_tennis/serve_detection.py, and tests/. Preserve it.
- The previous task stopped with a context-window/compaction error after its last
  completed implementation. Recent failed turns exposed no new user instructions.

## Goal and existing work

Build an AI tennis coach, starting with real-time player detection and RTMPose
body keypoints from a live camera, ultimately recognizing forehand, backhand,
serve, and delivering real-time feedback.

The repository contains a camera/video pipeline, Apple MPS pose inference with
CPU detection, asynchronous capture/detection, crop tracking, handedness handling,
and timestamped normalized pose logs. Offline groundstroke recognition,
segmentation, and end-to-end evaluation modules also exist. Consult README.md
for commands and optimizations.md for the detailed history and measured results.
Serve development is currently separate and offline.

## Latest completed work: serve detector version two

The previous task reported these changes: shortened event suppression from
2.2 seconds to a 0.60–0.90-second debounce; removed the startup-history gate;
made toss evidence a score contribution rather than a hard requirement.
Do not assume the earlier proposed explicit video-cut state machine was fully
implemented: inspect serve_detection.py before describing or extending it.

Reported results (not rerun during recovery):

- r_m.mp4 development evaluation: 6/6 events at IoU 0.30; 4/6 at IoU 0.50.
- Exact impact localization: 1/6 inside the verified range; 3/6 within 50 ms.
- Two original primary sources: 14 serves detected, three extra proposals;
  82.4% precision and 100% recall.
- Four regression tests passed in the previous task.

The frozen version-one blind failure on r_m.mp4 must remain preserved. Because
its labels informed version two, r_m.mp4 is now development data, not a fresh
blind test. r_male_green.mp4 is a variable-camera stress test. Both are excluded
from default parameter selection. Some README prose still refers to the older
three-source setup; check the annotation manifest and code for current roles.

## Next step

Run the first physical rear-camera field session. The automatic version-two
detector and confidence-gated rear feedback are connected to the live camera
loop through `--rear-serve-feedback --handedness right`; a compact assessment is
printed and displayed after 0.75 seconds of peak stabilization. The annotation-free
offline command remains available for a complete JSON report and session
consistency summary. See README.md and optimizations.md section 30 for commands
and limitations.

`woman_practice.mp4` exposed a second-person failure: the detector briefly chose
the coach on the image right at about 8.63 and 22.24 seconds. Player selection now
accepts `--player-region {left,center,right}` for the opening detection and applies
crop-continuity weighting on later detector refreshes. Replaying this clip with
`--player-region left` produced 522 pose records and zero coach-side hip centers.
The field detector now uses a 1.20-second serve separation and 0.75-second live
peak stabilization; the corrected log produces eight live assessments without
the former 3.00-second recovery duplicate. Earlier checks remain intact: `r_m`
produces six and Federer produces five.

For the new normal-speed rear-view `rf_practice.mp4`, the corrected pipeline
logged 1,291 poses and froze 11 automatic proposals before labels. Visual review
after the user's count found the 28.94-second proposal is a casual-backhand false
positive; the other 10 proposals are complete foreground serves. There was
no tracker switch to the distant player. Frozen report:
`data/output/serve/rf_practice-predictions-before-labeling.json`. The user's 10
independent labels score at IoU 0.50 as 10 matches, one false positive, zero
misses, 90.9% precision, 100% recall, 95.2% F1, and 0.821 mean IoU. Contact is
not solved: zero peaks fall inside the verified ranges, only three are within
50 ms, and outside-range error averages 120 ms (maximum 223 ms). Preserve these
as overhead/body-motion proxies. Evaluation report:
`data/output/serve/rf_practice-v2-blind-evaluation.json`.

Post-label development added a permissive serve-sequence gate to field mode. It
requires a toss lead, substantial hitting-wrist rise, or a clearly overhead
wrist position and is applied after peak separation. This removes the casual
backhand without allowing a weaker peak from that motion to resurface. Replay now
returns exactly 10/10 `rf_practice` serves with no extras; regression counts stay
8 on `woman_practice`, 6 on `r_m-session`, 5 on `rf_0_25`, and 4 on `woman_r`.
Keep this distinct from the frozen blind result. Development report:
`data/output/serve/rf_practice-v3-sequence-gate-evaluation.json`.

The next product layer is now implemented as `body_phase_v1`. For every detected
serve it independently estimates maximum visible loading, sustained upward
drive, overhead extension, landing, and finish, then reports confidence-gated
phase times and adjacent-phase durations. Live feedback shows the resolved phase
count; offline reports include the complete phase timeline and session
availability. Development replay on 33 automatic serves from five existing
sources produced no phase-order violations. `rf_practice` resolves loading on
8/10 serves, upward drive on 4/10, overhead extension on 10/10, landing on 9/10,
and finish on 8/10. Older logs without absolute hip anchors correctly withhold
landing. These landmarks have no manually labeled phase ground truth yet and
therefore are not timing-accuracy claims. Artifacts:
`data/output/serve/rf_practice-v4-body-phases.json` and
`data/output/serve/body-phase-development-validation.json`.

Because the user cannot access a court for several days, phase validation now
has an offline path. `python -m rtmpose_tennis.serve_phase_review label` provides
frame-by-frame review with explicit pending/labeled/unavailable states and hides
automatic estimates by default. The 10-serve Federer template is prepared at
`data/serve_phase_annotations/rf_practice.json`. After the user reviews at least
five serves, run the `evaluate` subcommand against
`rf_practice-v4-body-phases.json`; it reports prediction coverage, per-phase
timing errors, tolerance accuracy, and label-order violations. Keep the remaining
serves unused until any first-round heuristic adjustments are complete.

The user completed independent phase labels for serves 1–5 on 2026-09-26;
serves 6–10 remain pending. Version-one median errors exposed systematic early
overhead and finish estimates. Version two reconstructs image-space overhead arm
motion using a stable pre-overhead scale, extends phase analysis to 1.05 seconds
after the detector peak, and samples a stable finish near the calibrated recovery
time after landing. On the five calibration serves it covers 21/25 landmarks;
median errors are 63 ms loading, 38 ms upward drive, 29 ms overhead, 28 ms
landing, and 54 ms finish. This is calibration, not held-out accuracy. Predictions
for serves 6–10 are frozen, with hashes, at
`data/output/serve/rf_practice-v5-phase-predictions-before-holdout-labeling.json`.
The next step is to have the user label serves 6–10 without showing predictions,
then evaluate the frozen artifact exactly once.

The user completed serves 6–10 and the frozen evaluation was run exactly once.
Holdout coverage is 19/25 landmarks and median error among available predictions
is 62 ms. Loading is within 100 ms on 4/5, overhead extension on 5/5, landing on
3/5, and upward drive on 1/5 because three drive estimates were withheld. Finish
is available on 4/5 but none are within 100 ms (272 ms median). Visual review
shows inconsistent finish semantics: calibration labels select a later settled
or walking posture, while holdout labels select an earlier follow-through pose.
Preserve this failure. Redesign finish as a recovery interval or two named events
before using it for coaching. Frozen report:
`data/output/serve/rf_practice-v5-phase-holdout-evaluation-serves-6-10.json`;
combined report: `rf_practice-v5-phase-evaluation-all-ten.json`.

The user then clarified that left-foot court contact had been used as the cue
for both Landing and Finish. Landing was correct; Finish lacked an independent
definition. The original labels were archived at
`data/serve_phase_annotations/rf_practice-before-finish-relabel.json`. Only the
ten Finish fields were reset and relabeled as follow-through completion: the
first low point of the right hitting wrist after landing. Corrected gaps are
0–167 ms after landing. Version three now detects that wrist low point rather
than applying a 480 ms delay. On all ten corrected examples it is available on
9/10, within 100 ms on 7/10, with 91 ms median error. This is development, not
held-out evidence; validate on a new source later. Reports:
`rf_practice-v6-wrist-finish-development.json` and
`rf_practice-v6-corrected-phase-development-evaluation.json`.

`rf_0_25-rear-feedback-auto.json` confirms fully automatic detection and all five
observations on five Federer serves. Sparse edited `r_m.mp4` correctly withholds
unreliable measurements on multiple serves. Streaming the frozen Federer pose
log through the live coach emits exactly five assessments at the same five peak
times, with no duplicates. New logs now include absolute
hip/shoulder image anchors for later landing translation; old logs remain readable.
These outputs are unvalidated 2D descriptions, not coaching grades, forces, 3D
biomechanics, or exact contact. Preserve frozen blind reports and do not retune
them while describing them as blind.

User-run live-path check (2026-09-16): `data/output/serve/r_m-session.jsonl`
contains 216 poses from `r_m.mp4`. Automatic mode finds six serves; all six match
the existing labels at IoU 0.50 with no extras or misses. Overhead proxies are
within 50 ms of five verified contact ranges and 71 ms from the sixth. Because
this is a rapid edited compilation with pose discontinuities, the corrected
report withholds leg compression/loading timing on all six, reports shoulder tilt
and finish centering on all six, and arm extension on five. Loading analysis now
limits itself to the final 0.80 seconds before overhead and starts after detected
image-space cuts when absolute hip anchors are available. Six tests pass. Next
evidence should come from a continuous fixed-camera court recording rather than
another edited compilation.

## New labeling source

The user supplied `data/input/serve/roger_federer_slowmo_720p.mp4` for manual
labeling: right-handed, rear view, slow motion with unknown slowdown factor.
ffprobe reports a 720×720 video, 30 fps, 326 video frames, and container duration
11.006259 seconds. Its annotation file has empty segments and role pending_labels
so the benchmark excludes it. Labels should use video-playback seconds; do not
infer capture rate or slowdown from the encoded 30 fps. Await user serve intervals
and contact ranges. This source is not yet a normal-speed blind evaluation.

## Entry points

Latest pending source (2026-09-11): `woman_r.mp4`, 12.957 seconds, 1440×2560,
30 fps. User confirms normal speed, right-handed, camera shifts from direct rear
to rear-left. Metadata uses variable_rear_to_rear_left and pending_labels;
keep its evaluation separate from fixed-camera sources. Version-two predictions
are frozen in `data/output/serve/woman_r-v2-predictions-before-labeling.json` with
unchanged parameters and input/code hashes. Raw pose, playback-aligned pose, and
frame timestamps are saved beside it. Await independent user serve/contact labels;
do not reveal predictions first or rerun/tune when scoring those labels.

Latest source: `data/input/serve/rf_0_25.mp4`, 24.98 seconds, 1920×1080,
approximately 29.97 fps. User confirmed Roger Federer, right-handed, normal
speed, rear camera view. Registered as pending_labels. Predictions are now frozen
in `data/output/serve/rf_0_25-v2-predictions-before-labeling.json`, with source/code
hashes, fixed parameters (0.0, 0.75, 0.9, 0.6), and no manual labels used.
User supplied five independent serve intervals and contact ranges on 2026-09-11.
Labels are saved and source role is now blind_test, excluded from tuning.
`data/output/serve/rf_0_25-v2-blind-evaluation.json` evaluates the saved predictions
directly (no inference or proposal generation rerun); all frozen artifact hashes
were verified. Both IoU 0.30 and 0.50 match 5/5, with no extra proposals or misses.
Contact estimates precede the user ranges by 87, 77, 33, 13, and 12 ms: none inside,
three within 50 ms, all within 100 ms. This is one source, not production accuracy.
Preserve this blind result; any future tuning using these labels is development.

Working interpreter: `/Users/huangkuan/Documents/ai-tennis/tennis-coaching/.venv311/bin/python`
(torch 2.1.2, mmpose 1.3.2, mmcv 2.1.0). Mac GPU access required execution outside
the sandbox. No dependencies were installed. Real-time inference captured 748
frames, processed 713, and logged 696 normalized poses. Initial startup and
dropped frames remain part of this evaluation. Raw log is `rf_0_25-pose.jsonl`.
`rf_0_25-playback-pose.jsonl` aligns each sample to ffprobe frame presentation time
by decoded sequence; raw inference clock was 3–34 ms later and is retained in an
extra field. Frozen detection uses the playback-aligned log. Source timestamp
JSON is saved alongside the logs. No detector implementation changes were made.

- `rtmpose_tennis/app.py`: real-time pose pipeline.
- `rtmpose_tennis/serve_detection.py`: offline serve proposals and evaluation.
- `rtmpose_tennis/stroke_analysis.py`, `stroke_segmentation.py`,
  `stroke_pipeline.py`: existing groundstroke work.
- `data/serve_annotations/`: labels, source roles, and annotation guide.
- `tests/test_serve_detection.py`: serve regression tests.
- `optimizations.md`: detailed technical history, especially sections 27–28.

Example benchmark command from the repository root:

```sh
python -m rtmpose_tennis.serve_detection \
  --pose-dir ./data/output/serve \
  --annotations ./data/serve_annotations \
  --report ./data/output/serve/serve-detection-baseline.json
```

Verify the Python environment and existing report paths before running; preserve
frozen reports instead of overwriting them. A local `.venv` exists; the documented
setup targets Python 3.11. Update this handoff after subsequent milestones.


### Woman rear-to-rear-left blind result (2026-09-11)

User provided four independent serve/contact labels for woman_r.mp4. Saved
version-two proposals were scored directly without inference or tuning; all frozen
artifact hashes verified. Both IoU 0.30 and 0.50 match 4/4 with zero misses or
extra proposals (precision/recall/F1 100% on this clip). IoUs range 0.710–0.781.
Contact estimates are 67 ms early, 23 ms early, inside, inside relative to the
user ranges; three within 50 ms, all four within 100 ms. Frame spacing is about
33 ms, limiting interpretation of fine timing. Predictions remain unchanged.

Labels and manifest now mark blind_test with evaluation_group
variable_camera_stress_test, excluded from parameter selection. Report:
`data/output/serve/woman_r-v2-blind-evaluation.json`. Keep separate from the
fixed-camera Federer result; no per-serve camera assignments were supplied.
This supports detection on this particular changing-view clip, not general
camera-motion robustness. Await next user direction; preserve blind results
if future development uses these labels.

## Phase-bound measurements (current milestone)

`serve_feedback.py` now emits `phase_measurements` grouped under loading,
upward_drive, overhead_extension, landing, and finish, plus a
`phase_measurement_summary` across the session. `phase_measurements_v1` is a
right-handed, rear-view descriptive layer with no good/bad thresholds. It gates
frame values on phase availability, an 80 ms maximum pose-frame gap, and the
required joint scores. Stable pre-overhead shoulder width is used for
image-anchored distance normalization.

Development artifact:
`data/output/serve/rf_practice-v7-phase-measurements-development.json`. On its
ten serves, overhead elbow angle and wrist height are available on 10/10;
loading angle on 8/10; upward-drive metrics on 5/10; landing timing on 8/10 and
landing posture on 7/10; frame-bound follow-through posture on 5/10. All 12
unit tests, compileall, and diff whitespace checks pass. The next step is to
turn validated measurements into a conservative rules layer, but thresholds
need either a new fixed-rear source or explicit provisional status.

## Personal-baseline coaching (current milestone)

`personal_baseline_v1` now runs in both offline reports and
`LiveRearServeCoach`. Live mode builds the baseline from prior serves; offline
development uses leave-one-out peers from the same session. A cue requires five
comparable samples, at least 55% measurement confidence, a difference beyond
3.5 MAD and 1.5 times a unit-specific noise floor, and an allowed actionable
direction. Only the most salient cue is emitted. Output explicitly identifies
the feedback as personal consistency guidance rather than a universal grade.

The conservative `rf_practice` replay emits a lower-leg-compression cue only for
serves 3 and 4; the other eight receive no cue. Artifact:
`data/output/serve/rf_practice-v8-personal-baseline-coaching-development.json`.
There are now 15 passing tests. The next field validation should check whether
one player's live baseline remains stable across framing, clothing, and fatigue,
and whether the cue appears soon enough to guide the next serve.

## Prepared live field launcher

Run `./scripts/run_rear_live_test.sh` from the repository root. It selects the
known working Python 3.11 environment, opens camera 0 with asynchronous capture,
runs small RTMPose on MPS plus asynchronous RTMDet refreshes on CPU, enables the
right-handed rear-view coach, and writes a timestamped pose log under
`data/output/live/`. After `q` or Escape, it automatically creates the matching
offline feedback JSON. `CAMERA_INDEX` and `PLAYER_REGION` can override the
defaults; `RTMPOSE_PYTHON` can override the interpreter. The intended protocol
is one continuous fixed-camera session of 10–15 serves.
