#!/usr/bin/env python3
"""
Extract Custom Trajectory inputs from a reference video via VIPE:
  - first_frame.png   (video frame 0 or --first_frame_image)
  - trajectory.npz    (w2c/intrinsics normalized to first pose, resampled to --num_frames)
  - captions.json     (per-chunk prompts; auto-generated from video frame 0 by default)
  - scene_caption.txt (base scene description written to output_dir)
  - vipe_raw.npz      (optional debug dump)

Example:
  PYTHONPATH=. python scripts/video_to_custom_traj_inputs.py \\
    --input_video assets/tanks/reference_videos/mixkit_22181_tanks_in_line.mp4 \\
    --output_dir assets/tanks/custom_traj_from_video
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import torch

from scripts.custom_traj_caption_utils import (
    build_chunk_captions,
    build_chunk_captions_per_chunk_vision,
    generate_scene_caption,
)

# Reuse VIPE helpers from Step-2 pipeline (no DA3 / GS required).
from lyra_2._src.inference.vipe_da3_gs_recon import (
    _collect_vipe_images,
    _import_vipe_class,
    _intrinsics_vec_to_k33,
    _vipe_default_overrides,
)


def _read_image_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write image: {path}")


def _scale_intrinsics_k33(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    k = k.copy().astype(np.float32)
    k[:, 0, 0] *= sx
    k[:, 0, 2] *= sx
    k[:, 1, 1] *= sy
    k[:, 1, 2] *= sy
    return k


def _normalize_w2c_to_first(w2c: np.ndarray) -> np.ndarray:
    """Express poses relative to the first frame (w2c[0] == I)."""
    w2c = w2c.astype(np.float32)
    w2c0_inv = np.linalg.inv(w2c[0])
    out = np.zeros_like(w2c)
    for i in range(len(w2c)):
        out[i] = w2c[i] @ w2c0_inv
    return out


def _resample_poses(
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(w2c)
    if n == 0:
        raise ValueError("Empty trajectory.")
    if n == num_frames:
        return w2c, intrinsics
    if n == 1:
        return (
            np.repeat(w2c, num_frames, axis=0),
            np.repeat(intrinsics, num_frames, axis=0),
        )

    src = np.linspace(0, n - 1, num=num_frames)
    idx = np.round(src).astype(np.int64)
    idx = np.clip(idx, 0, n - 1)
    return w2c[idx], intrinsics[idx]


def _snap_num_frames(num_frames: int) -> int:
    """Lyra AR chunks prefer 1 + 80*k."""
    if num_frames <= 1:
        return 1
    k = (num_frames - 1) // 80
    snapped = 1 + 80 * k
    if snapped != num_frames:
        print(
            f"[video_to_custom_traj] Warning: num_frames {num_frames} -> {snapped} "
            f"(recommended 1+80*k: 81, 161, 241, 321, 401, 481, ...)"
        )
    return snapped


def run_vipe_on_video(
    video_path: Path,
    *,
    vipe_stride: int,
    max_frames: int,
    vipe_full_mode: bool,
    device: str,
) -> tuple[np.ndarray, np.ndarray, float, list[int]]:
    images, indices, fps = _collect_vipe_images(
        str(video_path),
        vipe_stride=vipe_stride,
        max_frames=max_frames,
        max_views=0,
    )
    if not images:
        raise RuntimeError(f"No frames read from video: {video_path}")

    frames_np = np.stack(images, axis=0).astype(np.float32) / 255.0
    frames_thwc = torch.from_numpy(frames_np).contiguous()

    VIPE = _import_vipe_class()
    with tempfile.TemporaryDirectory(prefix="video_to_custom_traj_vipe_") as tmpdir:
        vipe_out = Path(tmpdir) / "vipe_out"
        vipe_out.mkdir(parents=True, exist_ok=True)
        overrides = _vipe_default_overrides(vipe_out)
        vipe = VIPE(overrides, fast_mode=not vipe_full_mode, device=device)
        print(f"[video_to_custom_traj] Running VIPE on {len(images)} frames (stride={vipe_stride})...")
        vipe_result = vipe.infer_frames(frames_thwc, fps=float(fps), name=video_path.stem)

    c2w = vipe_result.extrinsics_c2w.to(dtype=torch.float32)
    w2c = torch.linalg.inv(c2w).cpu().numpy().astype(np.float32)
    k33 = _intrinsics_vec_to_k33(vipe_result.intrinsics).cpu().numpy().astype(np.float32)
    return w2c, k33, float(fps), indices


def load_vipe_from_npz(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    if "w2c_vipe" in data:
        w2c = data["w2c_vipe"].astype(np.float32)
    elif "w2c" in data:
        w2c = data["w2c"].astype(np.float32)
    else:
        raise KeyError(f"No w2c in {npz_path}; keys={list(data.files)}")

    if "intrinsics_vipe" in data:
        intr = data["intrinsics_vipe"].astype(np.float32)
        if intr.ndim == 2 and intr.shape[1] >= 4:
            intr = _intrinsics_vec_to_k33(torch.from_numpy(intr)).numpy()
    elif "intrinsics" in data:
        intr = data["intrinsics"].astype(np.float32)
    else:
        raise KeyError(f"No intrinsics in {npz_path}")

    return w2c, intr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Custom Trajectory inputs (trajectory.npz, captions.json, first_frame.png) from a reference video.",
    )
    p.add_argument("--input_video", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument(
        "--first_frame_image",
        type=str,
        default=None,
        help="Lyra seed image (e.g. tank_0000.png). Default: video frame 0.",
    )
    p.add_argument(
        "--caption_txt",
        type=str,
        default=None,
        help="Use an existing caption file. Default: auto-generate from video frame 0.",
    )
    p.add_argument(
        "--no_auto_caption",
        action="store_true",
        help="Require --caption_txt; do not auto-generate scene_caption.txt.",
    )
    p.add_argument("--num_frames", type=int, default=481)
    p.add_argument("--vipe_stride", type=int, default=1, help="Sample every N-th video frame for VIPE.")
    p.add_argument("--max_frames", type=int, default=500, help="Cap frames fed to VIPE (0 = no cap).")
    p.add_argument("--vipe_full_mode", action="store_true")
    p.add_argument(
        "--from_vipe_npz",
        type=str,
        default=None,
        help="Skip VIPE; load poses from existing vipe_predictions.npz (e.g. after vipe_da3_gs_recon).",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--caption_trajectory",
        type=str,
        default="from_video",
        help="Motion hint style in captions.json (from_video or template name).",
    )
    p.add_argument("--caption_direction", type=str, default="right")
    p.add_argument(
        "--caption_provider",
        type=str,
        default=os.environ.get("CAPTION_VISION_PROVIDER", "auto"),
        choices=["auto", "openai", "gemini"],
        help="Vision caption backend: openai (gpt-4o default), gemini, or auto.",
    )
    p.add_argument(
        "--per_chunk_caption",
        action="store_true",
        help="Call vision API per AR chunk (sample frames from reference video). "
        "Default on when CAPTION_PER_CHUNK=1.",
    )
    p.add_argument(
        "--no_per_chunk_caption",
        action="store_true",
        help="Disable per-chunk vision even if CAPTION_PER_CHUNK=1.",
    )
    p.add_argument(
        "--save_chunk_frames",
        action="store_true",
        help="Save reference frames used for per-chunk captions under output_dir/chunk_frames/.",
    )
    return p.parse_args()


def _use_per_chunk_caption(args: argparse.Namespace) -> bool:
    if args.no_per_chunk_caption:
        return False
    if args.per_chunk_caption:
        return True
    return os.environ.get("CAPTION_PER_CHUNK", "").strip() in ("1", "true", "yes", "on")


def main() -> None:
    args = parse_args()

    video_path = Path(args.input_video).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        sys.exit(f"Video not found: {video_path}")

    # First frame for Lyra
    if args.first_frame_image:
        first_frame_path = Path(args.first_frame_image).expanduser().resolve()
        first_rgb = _read_image_rgb(first_frame_path)
    else:
        first_rgb = _read_video_frames_rgb_one(video_path, 0)
        first_frame_path = None

    fh, fw = first_rgb.shape[:2]
    _save_rgb_png(output_dir / "first_frame.png", first_rgb)
    print(f"[video_to_custom_traj] first_frame.png {fw}x{fh}")

    # Caption (default: from video first frame, not an external image)
    caption_txt_path = output_dir / "scene_caption.txt"
    if args.caption_txt:
        caption_src = Path(args.caption_txt).expanduser().resolve()
        if not caption_src.is_file():
            sys.exit(f"Caption file not found: {caption_src}")
        base_caption = caption_src.read_text(encoding="utf-8").strip()
        caption_source = f"file:{caption_src}"
        caption_txt_path.write_text(base_caption + "\n", encoding="utf-8")
        print(f"[video_to_custom_traj] Caption from {caption_src}")
    elif args.no_auto_caption:
        sys.exit("Pass --caption_txt or omit --no_auto_caption to auto-generate caption from video.")
    else:
        base_caption, tag = generate_scene_caption(
            first_rgb,
            video_path,
            vision_provider=args.caption_provider,
        )
        caption_source = tag
        caption_txt_path.write_text(base_caption + "\n", encoding="utf-8")
        print(f"[video_to_custom_traj] Auto caption ({tag}) -> {caption_txt_path}")
        if tag not in ("openai", "gemini"):
            print(
                "[video_to_custom_traj] Tip: for vision captions use either:\n"
                "  OpenAI: pip install openai && OPENAI_API_KEY=... CAPTION_VISION_PROVIDER=openai\n"
                "  Gemini: pip install google-generativeai && GEMINI_API_KEY=... CAPTION_VISION_PROVIDER=gemini\n"
                "Or edit scene_caption.txt before Lyra inference."
            )

    num_frames = _snap_num_frames(int(args.num_frames))

    # VIPE poses
    if args.from_vipe_npz:
        npz_path = Path(args.from_vipe_npz).expanduser().resolve()
        print(f"[video_to_custom_traj] Loading VIPE poses from {npz_path}")
        w2c, intrinsics = load_vipe_from_npz(npz_path)
    else:
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            print("[video_to_custom_traj] Warning: CUDA unavailable, VIPE on CPU will be very slow.")
        w2c, intrinsics, fps, _ = run_vipe_on_video(
            video_path,
            vipe_stride=int(args.vipe_stride),
            max_frames=int(args.max_frames),
            vipe_full_mode=bool(args.vipe_full_mode),
            device=device,
        )
        print(f"[video_to_custom_traj] VIPE done: {len(w2c)} poses, fps={fps:.3g}")

    # Scale intrinsics from video resolution to first_frame resolution if needed
    cap = cv2.VideoCapture(str(video_path))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or fw)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or fh)
    cap.release()
    if vw > 0 and vh > 0 and (vw != fw or vh != fh):
        sx, sy = fw / vw, fh / vh
        intrinsics = _scale_intrinsics_k33(intrinsics, sx, sy)
        print(f"[video_to_custom_traj] Scaled intrinsics {vw}x{vh} -> {fw}x{fh}")

    w2c = _normalize_w2c_to_first(w2c)
    w2c, intrinsics = _resample_poses(w2c, intrinsics, num_frames)

    traj_path = output_dir / "trajectory.npz"
    np.savez(
        traj_path,
        w2c=w2c.astype(np.float32),
        intrinsics=intrinsics.astype(np.float32),
        image_height=np.int64(fh),
        image_width=np.int64(fw),
        source_video=np.asarray([str(video_path)]),
    )
    print(f"[video_to_custom_traj] Saved {num_frames} poses -> {traj_path}")

    np.savez(
        output_dir / "vipe_raw.npz",
        w2c_vipe=w2c,
        intrinsics_vipe=intrinsics,
        image_height=np.int64(fh),
        image_width=np.int64(fw),
    )

    captions_path = output_dir / "captions.json"
    per_chunk = _use_per_chunk_caption(args) and not args.caption_txt
    if per_chunk:
        chunk_frames_dir = output_dir / "chunk_frames" if args.save_chunk_frames else None
        captions, chunk_cap_source = build_chunk_captions_per_chunk_vision(
            video_path,
            num_frames,
            vision_provider=args.caption_provider,
            base_caption=base_caption,
            trajectory=args.caption_trajectory,
            direction=args.caption_direction,
            save_frame_dir=chunk_frames_dir,
        )
        caption_source = f"{caption_source}+{chunk_cap_source}"
        print(f"[video_to_custom_traj] Per-chunk captions via {chunk_cap_source}")
    else:
        captions = build_chunk_captions(
            base_caption,
            num_frames,
            trajectory=args.caption_trajectory,
            direction=args.caption_direction,
        )
    with open(captions_path, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)
    print(f"[video_to_custom_traj] Saved {len(captions)} captions -> {captions_path}")

    meta = {
        "input_video": str(video_path),
        "first_frame_source": str(first_frame_path) if first_frame_path else "video_frame_0",
        "scene_caption": str(caption_txt_path),
        "caption_source": caption_source,
        "per_chunk_caption": per_chunk,
        "num_frames": num_frames,
        "note": "Trajectory is VIPE-relative to first pose. Tune --pose_scale at Lyra inference if motion is too weak/strong.",
    }
    (output_dir / "README.txt").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n[video_to_custom_traj] Done. Run Custom Trajectory inference:")
    print(
        f"  PYTHONPATH=. python -m lyra_2._src.inference.lyra2_custom_traj_inference \\\n"
        f"    --input_image_path {output_dir / 'first_frame.png'} \\\n"
        f"    --trajectory_path {traj_path} \\\n"
        f"    --captions_path {captions_path} \\\n"
        f"    --num_frames {num_frames} \\\n"
        f"    --experiment lyra2 \\\n"
        f"    --checkpoint_dir checkpoints/model \\\n"
        f"    --pose_scale 1.1 \\\n"
        f"    --output_path outputs/custom_traj"
    )


def _read_video_frames_rgb_one(video_path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        for i in range(index + 1):
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"Cannot read frame {index} from {video_path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


if __name__ == "__main__":
    main()
