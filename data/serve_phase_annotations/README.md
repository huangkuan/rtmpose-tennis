# Serve body-phase annotations

These files contain manually reviewed body-phase timestamps inside already
labeled serve intervals. They are separate from serve detection and contact
annotations so phase development cannot alter the frozen event benchmarks.

Each phase has one of three states:

- `pending`: not reviewed yet.
- `labeled`: visible, with a video-playback timestamp in seconds.
- `unavailable`: the camera view or pose does not support a reliable label.

The five phase definitions are stored in every annotation file. Overhead
extension is a body landmark and is not racket-ball contact.
