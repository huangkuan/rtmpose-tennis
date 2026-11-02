#!/usr/bin/env bash

set -u

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

if [[ -n "${RTMPOSE_PYTHON:-}" ]]; then
  PYTHON_BIN="$RTMPOSE_PYTHON"
else
  PYTHON_BIN=""
  for candidate in \
    "/Users/huangkuan/Documents/ai-tennis/tennis-coaching/.venv311/bin/python" \
    "$PROJECT_DIR/.venv311/bin/python" \
    "$PROJECT_DIR/.venv/bin/python"; do
    if [[ -x "$candidate" ]] && "$candidate" -c "import cv2, mmcv, mmpose, torch" >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi

if [[ -z "$PYTHON_BIN" ]] || ! "$PYTHON_BIN" -c "import cv2, mmcv, mmpose, torch" >/dev/null 2>&1; then
  echo "Could not find the prepared RTMPose Python environment." >&2
  echo "Set RTMPOSE_PYTHON to the Python executable that has OpenCV, PyTorch, MMCV, and MMPose." >&2
  exit 1
fi

SESSION_NAME="${1:-rear-live-$(date +%Y%m%d-%H%M%S)}"
OUTPUT_DIR="$PROJECT_DIR/data/output/live"
POSE_LOG="$OUTPUT_DIR/$SESSION_NAME.jsonl"
REPORT="$OUTPUT_DIR/$SESSION_NAME-feedback.json"
VIDEO="$OUTPUT_DIR/$SESSION_NAME.mp4"
METADATA="$OUTPUT_DIR/$SESSION_NAME-session.json"
CAMERA_INDEX="${CAMERA_INDEX:-0}"
PLAYER_REGION="${PLAYER_REGION:-auto}"
POSE_DEVICE="${POSE_DEVICE:-mps}"
CAMERA_HEIGHT_M="${CAMERA_HEIGHT_M:-}"
CAMERA_DISTANCE_M="${CAMERA_DISTANCE_M:-}"
PLAYER_ID="${PLAYER_ID:-}"

if [[ "$POSE_DEVICE" == "mps" ]] && ! "$PYTHON_BIN" -c \
  "import torch; raise SystemExit(0 if torch.backends.mps.is_available() else 1)"; then
  echo "Apple MPS is unavailable in this process; falling back to CPU." >&2
  POSE_DEVICE="cpu"
fi

mkdir -p "$OUTPUT_DIR"

echo "Rear-view live serve test"
echo "Session: $SESSION_NAME"
echo "Camera: $CAMERA_INDEX"
echo "Initial player region: $PLAYER_REGION"
echo "Pose device: $POSE_DEVICE"
echo "Pose log: $POSE_LOG"
echo "Raw video: $VIDEO"
echo "Session metadata: $METADATA"
echo
echo "The app first checks framing. Stand at the serve position and raise your"
echo "hitting wrist overhead once; press Space only when the preview says READY."
echo "For a diagnostic recording, press O to start with the displayed warnings."
echo "Perform 10-15 serves at a natural pace. Press q or Escape to finish."
echo "The first five reliable comparable serves build the personal baseline."
echo

METADATA_ARGS=(--camera-view rear)
if [[ -n "$CAMERA_HEIGHT_M" ]]; then
  METADATA_ARGS+=(--camera-height-m "$CAMERA_HEIGHT_M")
fi
if [[ -n "$CAMERA_DISTANCE_M" ]]; then
  METADATA_ARGS+=(--camera-distance-m "$CAMERA_DISTANCE_M")
fi
if [[ -n "$PLAYER_ID" ]]; then
  METADATA_ARGS+=(--player-id "$PLAYER_ID")
fi

PYTORCH_ENABLE_MPS_FALLBACK=1 "$PYTHON_BIN" -m rtmpose_tennis.app \
  --camera "$CAMERA_INDEX" \
  --async-camera \
  --device "$POSE_DEVICE" \
  --detector-device cpu \
  --model small \
  --detector-interval 30 \
  --async-detector \
  --crop-margin 0.35 \
  --tracking-alpha 0.35 \
  --player-region "$PLAYER_REGION" \
  --handedness right \
  --rear-serve-feedback \
  --setup-check \
  --preview-scale 0.75 \
  --pose-log "$POSE_LOG" \
  --record-video "$VIDEO" \
  --session-metadata "$METADATA" \
  "${METADATA_ARGS[@]}"
APP_STATUS=$?

if [[ -s "$POSE_LOG" ]]; then
  echo
  echo "Creating the offline audit report..."
  "$PYTHON_BIN" -m rtmpose_tennis.serve_feedback \
    --pose-log "$POSE_LOG" \
    --video-name "$SESSION_NAME" \
    --camera-view rear \
    --report "$REPORT"
  REPORT_STATUS=$?
  echo
  echo "Saved pose log: $POSE_LOG"
  if [[ -s "$VIDEO" ]]; then
    echo "Saved raw video: $VIDEO"
  fi
  if [[ -s "$METADATA" ]]; then
    echo "Saved session metadata: $METADATA"
  fi
  if [[ $REPORT_STATUS -eq 0 ]]; then
    echo "Saved feedback report: $REPORT"
  else
    echo "The live pose log was saved, but offline report generation failed." >&2
  fi
else
  echo "No pose samples were saved; no offline report was created." >&2
fi

exit "$APP_STATUS"
