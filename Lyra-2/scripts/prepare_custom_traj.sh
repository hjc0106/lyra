#!/usr/bin/env bash
# Preprocess inputs for Lyra 2.0 Custom Trajectory inference:
#   trajectory.npz, captions.json, first_frame.png
#
# Usage:
#   ./scripts/prepare_custom_traj.sh
#   INPUT_IMAGE=assets/tanks/tank_0000.png OUTPUT_DIR=assets/tanks/custom_traj ./scripts/prepare_custom_traj.sh
#   TRAJECTORY=horizontal_zoom DIRECTION=right STRENGTH=0.5 ./scripts/prepare_custom_traj.sh
#   USE_DA3=1 ./scripts/prepare_custom_traj.sh   # GPU: DA3 depth for better trajectory scale
#
# After this script, run inference (or use scripts/run_custom_traj_inference.sh if present).

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-lyra2}"
INPUT_IMAGE="${INPUT_IMAGE:-assets/tanks/tank_0000.png}"
CAPTION_TXT="${CAPTION_TXT:-}"   # default: <image_stem>.txt beside the image
OUTPUT_DIR="${OUTPUT_DIR:-assets/tanks/custom_traj}"

NUM_FRAMES="${NUM_FRAMES:-481}"
TRAJ_FRAMES="${TRAJ_FRAMES:-}"   # empty = auto (max(num_frames, 500))
TRAJECTORY="${TRAJECTORY:-horizontal}"
DIRECTION="${DIRECTION:-right}"
STRENGTH="${STRENGTH:-0.5}"
CENTER_DEPTH="${CENTER_DEPTH:-}"
FOCAL_SCALE="${FOCAL_SCALE:-1.1}"
USE_DA3="${USE_DA3:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

IMAGE_STEM="$(basename "${INPUT_IMAGE}" | sed 's/\.[^.]*$//')"
[[ -f "${INPUT_IMAGE}" ]] || die "Input image not found: ${INPUT_IMAGE}"

if [[ -z "${CAPTION_TXT}" ]]; then
  CAPTION_TXT="$(dirname "${INPUT_IMAGE}")/${IMAGE_STEM}.txt"
fi
[[ -f "${CAPTION_TXT}" ]] || die "Caption not found: ${CAPTION_TXT} (write a scene description or set CAPTION_TXT)"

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
  --caption_txt "${CAPTION_TXT}"
  --num_frames "${NUM_FRAMES}"
  --trajectory "${TRAJECTORY}"
  --direction "${DIRECTION}"
  --strength "${STRENGTH}"
  --focal_scale "${FOCAL_SCALE}"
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

log "Input:     ${INPUT_IMAGE}"
log "Caption:   ${CAPTION_TXT}"
log "Output:    ${OUTPUT_DIR}"
log "Trajectory: ${TRAJECTORY} ${DIRECTION} strength=${STRENGTH} num_frames=${NUM_FRAMES}"

python "${SCRIPT_DIR}/generate_custom_traj_data.py" "${PY_ARGS[@]}"

log "Preprocess complete."
echo ""
echo "  ${OUTPUT_DIR}/trajectory.npz"
echo "  ${OUTPUT_DIR}/captions.json"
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
echo "    --output_path outputs/custom_traj"
echo ""
