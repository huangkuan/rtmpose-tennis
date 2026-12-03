# Serve annotations

The initial dataset contains 25 manually verified complete serves: six in
`r_m_black.mp4`, eleven in `r_male_green.mp4`, and eight in the multi-player
`eight_female.mp4` compilation. A later straight-rear development clip,
`r_m.mp4`, adds six serves. All players are right-handed and all footage is
normal speed. Camera and evaluation-role metadata live in `manifest.json`.

`r_male_green.mp4` is retained as a variable-camera stress test because its
view changes within the clip. `r_m.mp4` preserves the frozen version-one blind
result, but is now marked version-two development data after its labels were
used to correct edited-serve cadence. Neither source participates in the
default parameter-selection benchmark.

`rf_practice.mp4` adds 10 fixed-rear Federer serves as a blind test. Its 11
automatic predictions were frozen before the user supplied intervals and contact
ranges. The extra 28.94-second proposal remains recorded as a casual-backhand
negative example and non-serve false positive, and this source stays excluded
from parameter selection.

Use one consistent event boundary:

- Start at the first deliberate upward movement that initiates the toss and
  serve action. Do not include ball bouncing or waiting.
- End after the immediate follow-through and landing, before the player returns
  to neutral or begins another action.

Each annotation records only complete serve intervals:

```json
{"start": 1.25, "end": 3.80, "label": "serve"}
```

The multi-player compilation also records the player shown in each segment:

```json
{"start": 1.25, "end": 3.80, "label": "serve", "player_id": "player_name"}
```

The current interval loader ignores extra fields, but retaining `player_id`
lets later evaluation keep each athlete entirely in training or testing rather
than leaking the same player across both sets. Exclude any clip that begins
after serve initiation or ends before landing by leaving that region unlabeled.

When contact has been visually verified, preserve uncertainty as a time range
rather than forcing a single frame:

```json
{"start": 1.25, "end": 3.80, "label": "serve",
 "contact_start": 2.60, "contact_end": 2.70}
```

Contact ranges are evaluated separately from full-interval overlap. Missing
contact fields mean “not yet verified,” not an incorrect or absent contact.

Timeline outside these intervals remains unlabeled in joined pose logs. The
serve-detection baseline assumes that the lists contain every complete serve
and therefore treats that remaining footage as negative background. Do not add
trophy, contact, or quality labels until their definitions have been agreed
separately.

`court_calibration_20261105_1.json` records the first synchronized outdoor
calibration attempt. Visual review confirmed five complete serves, and the
player identified all five as intended medium-loading serves. The file also
preserves three false serve proposals as explicit non-serve movements. Its
interval boundaries come from the detector and remain coarse; refine them
before using the session for interval-accuracy evaluation.

`court_normal_20261105_afternoon_detection_review.json` reviews three longer
outdoor sessions at the proposal level. It separates completed serves,
toss-only attempts, and unrelated preparation or ball-collection movements.
The review is suitable for serve-detector error analysis, but it does not
provide frame-accurate phase or serve boundaries.
