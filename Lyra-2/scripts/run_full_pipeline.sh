#!/usr/bin/env bash
# Lyra 2.0 full pipeline: Preset Trajectory (zoom-in/out) video + 3DGS reconstruction.
#
# Usage:
#   ./scripts/run_full_pipeline.sh
#   INPUT_IMAGE=assets/tanks/tank_0000.png ./scripts/run_full_pipeline.sh
#   USE_DMD=1 ./scripts/run_full_pipeline.sh
#
# Prerequisites:
#   - conda env "lyra2" (see INSTALL.md)
#   - checkpoints under checkpoints/model
#   - input image + paired <stem>.txt caption in PROMPT_DIR

set -euo pipefail

# ---------------------------------------------------------------------------
# Config (override via environment variables)
# ---------------------------------------------------------------------------
CONDA_ENV="${CONDA_ENV:-lyra2}"
INPUT_IMAGE="${INPUT_IMAGE:-assets/tanks/tank_0000.png}"
PROMPT_DIR="${PROMPT_DIR:-assets/tanks}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/model}"
OUTPUT_ZOOMGS="${OUTPUT_ZOOMGS:-outputs/zoomgs}"
NUM_FRAMES_ZOOM_IN="${NUM_FRAMES_ZOOM_IN:-81}"
NUM_FRAMES_ZOOM_OUT="${NUM_FRAMES_ZOOM_OUT:-241}"
ZOOM_IN_STRENGTH="${ZOOM_IN_STRENGTH:-0.5}"
ZOOM_OUT_STRENGTH="${ZOOM_OUT_STRENGTH:-1.5}"
SEED="${SEED:-1}"

# Set USE_DMD=1 for ~15x faster Step 1 (lower quality per README)
USE_DMD="${USE_DMD:-0}"

# Set SKIP_STEP1=1 or SKIP_STEP2=1 to resume when outputs already exist
SKIP_STEP1="${SKIP_STEP1:-0}"
SKIP_STEP2="${SKIP_STEP2:-0}"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

IMAGE_STEM="$(basename "${INPUT_IMAGE}" | sed 's/\.[^.]*$//')"
CAPTION_FILE="${PROMPT_DIR}/${IMAGE_STEM}.txt"
COMBINED_VIDEO="${OUTPUT_ZOOMGS}/videos/${IMAGE_STEM}.mp4"
GS_OUTPUT_DIR="${OUTPUT_ZOOMGS}/videos/${IMAGE_STEM}_gs_ours"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
if command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
else
  die "conda not found. Install conda and create env '${CONDA_ENV}' (see INSTALL.md)."
fi

export PYTHONPATH="${PROJECT_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Match INSTALL.md runtime library paths when inside conda
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  SITE="${CONDA_PREFIX}/lib/python3.10/site-packages"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${SITE}/torch/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------
log "Project root: ${PROJECT_ROOT}"
log "Input image:  ${INPUT_IMAGE}"

[[ -f "${INPUT_IMAGE}" ]] || die "Input image not found: ${INPUT_IMAGE}"
[[ -f "${CAPTION_FILE}" ]] || die "Caption file not found: ${CAPTION_FILE} (create <stem>.txt in ${PROMPT_DIR})"
[[ -d "${CHECKPOINT_DIR}" ]] || die "Checkpoint dir not found: ${CHECKPOINT_DIR} (download from HuggingFace, see README.md)"

python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" \
  || die "PyTorch CUDA unavailable. Check GPU driver and lyra2 env."

# ---------------------------------------------------------------------------
# Step 1 — Generate exploration video (Preset Trajectory)
# ---------------------------------------------------------------------------
DMD_ARGS=()
if [[ "${USE_DMD}" == "1" ]]; then
  DMD_ARGS=(--use_dmd)
  log "Step 1: DMD fast mode enabled"
fi

if [[ "${SKIP_STEP1}" == "1" ]]; then
  log "Step 1: skipped (SKIP_STEP1=1)"
elif [[ -f "${COMBINED_VIDEO}" ]]; then
  log "Step 1: skipped — combined video already exists: ${COMBINED_VIDEO}"
else
  log "Step 1: lyra2_zoomgs_inference (this may take ~30–90+ min on H100 without DMD)"
  python -m lyra_2._src.inference.lyra2_zoomgs_inference \
    --input_image_path "${INPUT_IMAGE}" \
    --experiment lyra2 \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --prompt_dir "${PROMPT_DIR}" \
    --output_path "${OUTPUT_ZOOMGS}" \
    --num_frames_zoom_in "${NUM_FRAMES_ZOOM_IN}" \
    --num_frames_zoom_out "${NUM_FRAMES_ZOOM_OUT}" \
    --zoom_in_strength "${ZOOM_IN_STRENGTH}" \
    --zoom_out_strength "${ZOOM_OUT_STRENGTH}" \
    --seed "${SEED}" \
    "${DMD_ARGS[@]}"

  [[ -f "${COMBINED_VIDEO}" ]] || die "Step 1 finished but combined video missing: ${COMBINED_VIDEO}"
  log "Step 1 done: ${COMBINED_VIDEO}"
fi

# ---------------------------------------------------------------------------
# Step 2 — 3D Gaussian Splatting reconstruction (VIPE + DA3)
# ---------------------------------------------------------------------------
if [[ "${SKIP_STEP2}" == "1" ]]; then
  log "Step 2: skipped (SKIP_STEP2=1)"
elif [[ -f "${GS_OUTPUT_DIR}/reconstructed_scene.ply" && -f "${GS_OUTPUT_DIR}/gs_trajectory.mp4" ]]; then
  log "Step 2: skipped — GS outputs already exist: ${GS_OUTPUT_DIR}"
else
  log "Step 2: vipe_da3_gs_recon (~1 min on H100)"
  python -m lyra_2._src.inference.vipe_da3_gs_recon \
    --input_video_path "${COMBINED_VIDEO}"

  [[ -f "${GS_OUTPUT_DIR}/reconstructed_scene.ply" ]] \
    || die "Step 2 finished but PLY missing: ${GS_OUTPUT_DIR}/reconstructed_scene.ply"
  log "Step 2 done: ${GS_OUTPUT_DIR}"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log "Pipeline complete."
echo ""
echo "  Step 1 video:     ${COMBINED_VIDEO}"
echo "  Per-clip folder:  ${OUTPUT_ZOOMGS}/${IMAGE_STEM}/"
echo "                    (zoom_in.mp4, zoom_out.mp4, combined.mp4)"
echo "  Step 2 GS dir:    ${GS_OUTPUT_DIR}/"
echo "    - reconstructed_scene.ply"
echo "    - gs_trajectory.mp4"
echo ""
