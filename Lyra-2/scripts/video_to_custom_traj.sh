#!/usr/bin/env bash
# Build Custom Trajectory inputs from a reference video (VIPE poses + captions + first frame).
#
# By default first_frame.png and scene_caption.txt are derived FROM the input video
# (frame 0 + auto caption). Override only when you intentionally want an external seed image.
#
# Usage:
#   ./scripts/video_to_custom_traj.sh
#
#   INPUT_VIDEO=assets/tanks/reference_videos/mixkit_22182_tank_terrain.mp4 \
#   OUTPUT_DIR=assets/tanks/custom_traj_from_video_22182 \
#   ./scripts/video_to_custom_traj.sh
#
# Optional: OpenAI vision caption (see scripts/caption_openai.env.example)
#   cp scripts/caption_openai.env.example scripts/caption_openai.env  # edit API key
#   pip install openai
#   ./scripts/video_to_custom_traj.sh
#
# Or via Gemini:
#   pip install google-generativeai
#   CAPTION_VISION_PROVIDER=gemini GEMINI_API_KEY=... ./scripts/video_to_custom_traj.sh
#
# Reuse VIPE poses from a prior GS run (skip VIPE):
#   FROM_VIPE_NPZ=outputs/.../vipe_predictions.npz ./scripts/video_to_custom_traj.sh

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-lyra2}"
INPUT_VIDEO="${INPUT_VIDEO:-assets/tanks/reference_videos/mixkit_22181_tanks_in_line.mp4}"
OUTPUT_DIR="${OUTPUT_DIR:-assets/tanks/custom_traj_from_video}"

# Leave empty to use video frame 0 and auto-generated caption
FIRST_FRAME_IMAGE="${FIRST_FRAME_IMAGE:-}"
CAPTION_TXT="${CAPTION_TXT:-}"
AUTO_CAPTION="${AUTO_CAPTION:-1}"
CAPTION_VISION_PROVIDER="${CAPTION_VISION_PROVIDER:-auto}"
CAPTION_PER_CHUNK="${CAPTION_PER_CHUNK:-0}"
SAVE_CHUNK_FRAMES="${SAVE_CHUNK_FRAMES:-0}"

NUM_FRAMES="${NUM_FRAMES:-481}"
VIPE_STRIDE="${VIPE_STRIDE:-2}"
MAX_FRAMES="${MAX_FRAMES:-500}"
FROM_VIPE_NPZ="${FROM_VIPE_NPZ:-}"
VIPE_FULL_MODE="${VIPE_FULL_MODE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -f "${SCRIPT_DIR}/caption_openai.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/caption_openai.env"
  set +a
fi

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -f "${INPUT_VIDEO}" ]] || die "Video not found: ${INPUT_VIDEO}"

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
else
  die "conda not found; create env '${CONDA_ENV}' (see INSTALL.md)"
fi

export PYTHONPATH="${PROJECT_ROOT}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  SITE="${CONDA_PREFIX}/lib/python3.10/site-packages"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${SITE}/torch/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

PY_ARGS=(
  --input_video "${INPUT_VIDEO}"
  --output_dir "${OUTPUT_DIR}"
  --num_frames "${NUM_FRAMES}"
  --vipe_stride "${VIPE_STRIDE}"
  --max_frames "${MAX_FRAMES}"
  --caption_provider "${CAPTION_VISION_PROVIDER}"
)

if [[ "${CAPTION_PER_CHUNK}" == "1" ]]; then
  PY_ARGS+=(--per_chunk_caption)
  log "Per-chunk OpenAI/Gemini captions enabled (CAPTION_PER_CHUNK=1)"
fi
if [[ "${SAVE_CHUNK_FRAMES}" == "1" ]]; then
  PY_ARGS+=(--save_chunk_frames)
fi

if [[ -n "${FIRST_FRAME_IMAGE}" ]]; then
  [[ -f "${FIRST_FRAME_IMAGE}" ]] || die "First frame image not found: ${FIRST_FRAME_IMAGE}"
  PY_ARGS+=(--first_frame_image "${FIRST_FRAME_IMAGE}")
fi

if [[ -n "${CAPTION_TXT}" ]]; then
  [[ -f "${CAPTION_TXT}" ]] || die "Caption not found: ${CAPTION_TXT}"
  PY_ARGS+=(--caption_txt "${CAPTION_TXT}")
elif [[ "${AUTO_CAPTION}" == "0" ]]; then
  PY_ARGS+=(--no_auto_caption)
  die "AUTO_CAPTION=0 requires CAPTION_TXT=path/to/caption.txt"
fi

if [[ -n "${FROM_VIPE_NPZ}" ]]; then
  [[ -f "${FROM_VIPE_NPZ}" ]] || die "VIPE npz not found: ${FROM_VIPE_NPZ}"
  PY_ARGS+=(--from_vipe_npz "${FROM_VIPE_NPZ}")
  log "Skipping VIPE run; loading ${FROM_VIPE_NPZ}"
fi

if [[ "${VIPE_FULL_MODE}" == "1" ]]; then
  PY_ARGS+=(--vipe_full_mode)
fi

log "Video:  ${INPUT_VIDEO}"
if [[ -n "${FIRST_FRAME_IMAGE}" ]]; then
  log "First frame: ${FIRST_FRAME_IMAGE} (override)"
else
  log "First frame: video frame 0 -> ${OUTPUT_DIR}/first_frame.png"
fi
if [[ -n "${CAPTION_TXT}" ]]; then
  log "Caption: ${CAPTION_TXT} (override)"
else
  log "Caption: auto from video -> ${OUTPUT_DIR}/scene_caption.txt"
fi
log "Output: ${OUTPUT_DIR}"

python "${SCRIPT_DIR}/video_to_custom_traj_inputs.py" "${PY_ARGS[@]}"

log "Finished. Outputs in ${OUTPUT_DIR}/"
