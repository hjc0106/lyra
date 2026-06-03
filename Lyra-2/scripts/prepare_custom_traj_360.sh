#!/usr/bin/env bash
# Preprocess Custom Trajectory for in-place 360° panorama rotation from a single image:
#   trajectory.npz (rotate_spot_noise), captions.json, scene_caption.txt, first_frame.png
#
# Usage:
#   ./scripts/prepare_custom_traj_360.sh
#   INPUT_IMAGE=path/to/frame.png OUTPUT_DIR=assets/tanks/custom_traj_from_360 ./scripts/prepare_custom_traj_360.sh
#
# OpenAI captions (optional per-chunk): copy scripts/caption_openai.env.example -> caption_openai.env
#   export CAPTION_PER_CHUNK=1   # 7 API calls for num_frames=481

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-lyra2}"
INPUT_IMAGE="${INPUT_IMAGE:-assets/tanks/custom_traj_from_360/first_frame.png}"
OUTPUT_DIR="${OUTPUT_DIR:-assets/tanks/custom_traj_from_360}"

NUM_FRAMES="${NUM_FRAMES:-481}"
TRAJ_FRAMES="${TRAJ_FRAMES:-}"
TRAJECTORY="${TRAJECTORY:-rotate_spot_noise}"
DIRECTION="${DIRECTION:-right}"
STRENGTH="${STRENGTH:-360}"
CENTER_DEPTH="${CENTER_DEPTH:-}"
FOCAL_SCALE="${FOCAL_SCALE:-1.1}"
USE_DA3="${USE_DA3:-1}"
CAPTION_PROVIDER="${CAPTION_PROVIDER:-openai}"
AUTO_CAPTION="${AUTO_CAPTION:-1}"
PER_CHUNK_CAPTION="${PER_CHUNK_CAPTION:-}"  # empty = respect CAPTION_PER_CHUNK in caption_openai.env

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[[ -f "${INPUT_IMAGE}" ]] || die "Input image not found: ${INPUT_IMAGE}"

if [[ -f "${SCRIPT_DIR}/caption_openai.env" ]]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/caption_openai.env"
  log "Loaded ${SCRIPT_DIR}/caption_openai.env"
fi

if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
else
  die "conda not found; create env '${CONDA_ENV}' (INSTALL.md)"
fi

export PYTHONPATH="${PROJECT_ROOT}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  SITE="${CONDA_PREFIX}/lib/python3.10/site-packages"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${SITE}/torch/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

PY_ARGS=(
  --input_image "${INPUT_IMAGE}"
  --output_dir "${OUTPUT_DIR}"
  --num_frames "${NUM_FRAMES}"
  --trajectory "${TRAJECTORY}"
  --direction "${DIRECTION}"
  --strength "${STRENGTH}"
  --focal_scale "${FOCAL_SCALE}"
  --caption_provider "${CAPTION_PROVIDER}"
)

if [[ -n "${TRAJ_FRAMES}" ]]; then
  PY_ARGS+=(--traj_frames "${TRAJ_FRAMES}")
fi
if [[ -n "${CENTER_DEPTH}" ]]; then
  PY_ARGS+=(--center_depth "${CENTER_DEPTH}")
fi
if [[ "${USE_DA3}" == "1" ]]; then
  PY_ARGS+=(--use_da3)
  log "DA3 depth estimation enabled (requires GPU)"
fi
if [[ "${AUTO_CAPTION}" == "1" ]]; then
  PY_ARGS+=(--auto_caption)
fi
if [[ "${PER_CHUNK_CAPTION}" == "1" ]]; then
  PY_ARGS+=(--per_chunk_caption)
fi

# Skip copy when input is already output_dir/first_frame.png
INPUT_ABS="$(cd "$(dirname "${INPUT_IMAGE}")" && pwd)/$(basename "${INPUT_IMAGE}")"
OUTPUT_ABS="$(cd "${OUTPUT_DIR}" 2>/dev/null && pwd || echo "${PROJECT_ROOT}/${OUTPUT_DIR}")"
if [[ "${INPUT_ABS}" == "${OUTPUT_ABS}/first_frame.png" ]] || [[ "${INPUT_ABS}" == "${OUTPUT_ABS}/$(basename "${INPUT_IMAGE}")" ]]; then
  PY_ARGS+=(--no_copy_first_frame)
fi

log "Input:      ${INPUT_IMAGE}"
log "Output:     ${OUTPUT_DIR}"
log "Trajectory: ${TRAJECTORY} ${DIRECTION} strength=${STRENGTH} (degrees for rotate_spot*)"
log "Frames:     ${NUM_FRAMES}"

python "${SCRIPT_DIR}/generate_custom_traj_data.py" "${PY_ARGS[@]}"

log "Preprocess complete."
echo ""
echo "  ${OUTPUT_DIR}/trajectory.npz"
echo "  ${OUTPUT_DIR}/captions.json"
echo "  ${OUTPUT_DIR}/scene_caption.txt"
echo "  ${OUTPUT_DIR}/first_frame.png"
echo ""
echo "Next — Custom Trajectory inference:"
echo "  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
echo "  PYTHONPATH=. python -m lyra_2._src.inference.lyra2_custom_traj_inference \\"
echo "    --input_image_path ${OUTPUT_DIR}/first_frame.png \\"
echo "    --trajectory_path ${OUTPUT_DIR}/trajectory.npz \\"
echo "    --captions_path ${OUTPUT_DIR}/captions.json \\"
echo "    --num_frames ${NUM_FRAMES} \\"
echo "    --experiment lyra2 \\"
echo "    --checkpoint_dir checkpoints/model \\"
echo "    --pose_scale 1.0 \\"
echo "    --output_path outputs/custom_traj_from_360"
echo ""
