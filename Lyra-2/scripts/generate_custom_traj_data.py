#!/usr/bin/env python3
"""
Prepare Custom Trajectory inputs for lyra2_custom_traj_inference:
  - trajectory.npz  (w2c, intrinsics, image_height, image_width)
  - captions.json   (per-chunk prompts keyed by frame index)
  - first_frame.png (copy of input image)

Example:
  PYTHONPATH=. python scripts/generate_custom_traj_data.py \\
    --input_image assets/tanks/tank_0000.png \\
    --caption_txt assets/tanks/tank_0000.txt \\
    --output_dir assets/tanks/custom_traj
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

# Project imports (requires PYTHONPATH=. and lyra2 env)
import functools

import lyra_2._src.inference.camera_traj_utils as _camera_traj_utils
from lyra_2._src.inference.camera_traj_utils import CAMERA_TRAJECTORY_CHOICES


def _patch_trajectory_device() -> str:
    """camera_utils defaults to device='cuda'; use CPU when GPU is unavailable."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in list(vars(_camera_traj_utils)):
        obj = getattr(_camera_traj_utils, name, None)
        if name.startswith("create_") and callable(obj):

            @functools.wraps(obj)
            def _wrapped(*args, _fn=obj, **kwargs):
                kwargs.setdefault("device", device)
                return _fn(*args, **kwargs)

            setattr(_camera_traj_utils, name, _wrapped)
    return device


build_camera_trajectory = _camera_traj_utils.build_camera_trajectory
_TRAJ_DEVICE = _patch_trajectory_device()


import sys as _sys
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[1]
if str(_REPO) not in _sys.path:
    _sys.path.insert(0, str(_REPO))

from scripts.custom_traj_caption_utils import (
    build_chunk_captions,
    build_chunk_captions_per_chunk_image_vision,
    generate_scene_caption,
)


def _use_per_chunk_caption(args: argparse.Namespace) -> bool:
    if getattr(args, "per_chunk_caption", False):
        return True
    return os.environ.get("CAPTION_PER_CHUNK", "").strip().lower() in ("1", "true", "yes")


def _total_rotation_deg(args: argparse.Namespace) -> float:
    if args.total_rotation_deg is not None:
        return float(args.total_rotation_deg)
    if args.trajectory in ("rotate_spot", "rotate_spot_noise"):
        return float(args.strength)
    return 360.0


def _read_image_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _default_intrinsics(h: int, w: int, focal_scale: float = 1.1) -> torch.Tensor:
    """Heuristic pinhole K similar to custom_trajectory_examples."""
    f = max(h, w) * focal_scale
    cx, cy = w / 2.0, h / 2.0
    return torch.tensor(
        [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )


def _estimate_depth_scale(
    input_image: Path,
    target_hw: tuple[int, int] | None,
) -> tuple[float, torch.Tensor]:
    """Optional DA3 depth for center_depth and intrinsics (matches inference)."""
    from lyra_2._src.inference.depth_utils import load_da3_model
    from lyra_2._src.inference.lyra2_zoomgs_inference import _da3_infer_depth_intrinsics_single

    bgr = cv2.imread(str(input_image))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {input_image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_t = torch.from_numpy(rgb)

    if target_hw is None:
        target_hw = (rgb.shape[0], rgb.shape[1])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    da3_model = load_da3_model(
        da3_model_name="depth-anything/DA3NESTED-GIANT-LARGE-1.1",
        device=device,
    )
    try:
        _, depth_hw, k_33, mask_hw = _da3_infer_depth_intrinsics_single(
            da3_model=da3_model,
            img_rgb_uint8=rgb_t,
            target_hw=target_hw,
        )
    finally:
        da3_model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    valid = mask_hw > 0.5
    if valid.sum() < 10:
        center_depth = 1.0
    else:
        center_depth = float(torch.quantile(depth_hw[valid], 0.25).item())

    return center_depth, k_33


def generate_trajectory_npz(
    *,
    num_frames: int,
    trajectory: str,
    direction: str,
    strength: float,
    center_depth: float,
    k_33: torch.Tensor,
    orig_h: int,
    orig_w: int,
    output_npz: Path,
    traj_frames: int | None,
) -> None:
    n_save = traj_frames if traj_frames is not None else num_frames
    initial_w2c = torch.eye(4, dtype=torch.float32, device=_TRAJ_DEVICE)
    k_33 = k_33.to(_TRAJ_DEVICE)
    w2cs, ks = build_camera_trajectory(
        initial_w2c,
        k_33,
        center_depth,
        n_save,
        trajectory,
        direction,
        strength,
    )

    np.savez(
        output_npz,
        w2c=w2cs.detach().cpu().numpy().astype(np.float32),
        intrinsics=ks.detach().cpu().numpy().astype(np.float32),
        image_height=np.int64(orig_h),
        image_width=np.int64(orig_w),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate trajectory.npz and captions.json for Custom Trajectory.")
    p.add_argument("--input_image", type=str, required=True, help="Path to first-frame image (png/jpg).")
    p.add_argument("--output_dir", type=str, required=True, help="Output folder for npz/json/first_frame.png.")
    p.add_argument(
        "--caption_txt",
        type=str,
        default=None,
        help="Base scene caption (.txt). Default: <image_stem>.txt next to the image.",
    )
    p.add_argument("--num_frames", type=int, default=481, help="Frames for inference (use 1+80*k).")
    p.add_argument(
        "--traj_frames",
        type=int,
        default=None,
        help="Frames stored in trajectory.npz (default: max(num_frames, 500) like official examples).",
    )
    p.add_argument("--trajectory", type=str, default="horizontal", choices=list(CAMERA_TRAJECTORY_CHOICES))
    p.add_argument("--direction", type=str, default="right", choices=["left", "right", "up", "down"])
    p.add_argument("--strength", type=float, default=0.5, help="Trajectory magnitude (tune with --pose_scale at inference).")
    p.add_argument("--center_depth", type=float, default=None, help="Scene scale; auto if --use_da3.")
    p.add_argument("--use_da3", action="store_true", help="Run DA3 on GPU to estimate center_depth and intrinsics.")
    p.add_argument("--focal_scale", type=float, default=1.1, help="Heuristic focal length = max(H,W)*scale when not using DA3.")
    p.add_argument("--copy_first_frame", action="store_true", default=True)
    p.add_argument("--no_copy_first_frame", action="store_false", dest="copy_first_frame")
    p.add_argument(
        "--auto_caption",
        action="store_true",
        help="Generate scene_caption.txt via vision API (OPENAI_API_KEY / GEMINI_API_KEY).",
    )
    p.add_argument(
        "--caption_provider",
        type=str,
        default=None,
        choices=["auto", "openai", "gemini"],
        help="Vision backend for --auto_caption (default: CAPTION_VISION_PROVIDER or auto).",
    )
    p.add_argument(
        "--per_chunk_caption",
        action="store_true",
        help="Per-chunk vision captions from first frame (also if CAPTION_PER_CHUNK=1).",
    )
    p.add_argument(
        "--total_rotation_deg",
        type=float,
        default=None,
        help="Total in-place rotation for per-chunk prompts (default: --strength for rotate_spot*).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_image = Path(args.input_image).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_image.is_file():
        sys.exit(f"Input image not found: {input_image}")

    scene_caption_path = output_dir / "scene_caption.txt"
    caption_source = "file"

    if args.caption_txt:
        caption_txt = Path(args.caption_txt).expanduser().resolve()
        if not caption_txt.is_file():
            sys.exit(f"Caption file not found: {caption_txt}")
        base_caption = caption_txt.read_text(encoding="utf-8").strip()
        caption_source = f"file:{caption_txt}"
        scene_caption_path.write_text(base_caption + "\n", encoding="utf-8")
        print(f"[prepare] Caption from {caption_txt}")
    elif args.auto_caption:
        first_rgb = _read_image_rgb(input_image)
        provider = (
            args.caption_provider
            or os.environ.get("CAPTION_VISION_PROVIDER", "auto").strip()
            or "auto"
        )
        base_caption, tag = generate_scene_caption(
            first_rgb,
            input_image,
            vision_provider=provider,
        )
        caption_source = tag
        scene_caption_path.write_text(base_caption + "\n", encoding="utf-8")
        print(f"[prepare] Auto caption ({tag}) -> {scene_caption_path}")
        if tag not in ("openai", "gemini"):
            print(
                "[prepare] Tip: set OPENAI_API_KEY in scripts/caption_openai.env "
                "and CAPTION_VISION_PROVIDER=openai for vision captions."
            )
    else:
        caption_txt = input_image.with_suffix(".txt")
        if not caption_txt.is_file():
            sys.exit(
                f"Caption file not found: {caption_txt}\n"
                "Create a .txt, pass --caption_txt, or use --auto_caption."
            )
        base_caption = caption_txt.read_text(encoding="utf-8").strip()
        caption_source = f"file:{caption_txt}"
        scene_caption_path.write_text(base_caption + "\n", encoding="utf-8")

    num_frames = int(args.num_frames)
    if (num_frames - 1) % 80 != 0:
        print(
            f"WARNING: num_frames={num_frames} is not 1+80*k; "
            "Lyra AR chunks work best with 81, 161, 241, 321, 401, 481, ..."
        )

    bgr = cv2.imread(str(input_image))
    if bgr is None:
        sys.exit(f"Cannot read image: {input_image}")
    orig_h, orig_w = bgr.shape[:2]

    if args.use_da3:
        print("[prepare] Estimating depth / intrinsics with DA3 (GPU)...")
        center_depth, k_33 = _estimate_depth_scale(input_image, target_hw=(orig_h, orig_w))
        print(f"[prepare] center_depth={center_depth:.4f}")
    else:
        center_depth = args.center_depth if args.center_depth is not None else 1.0
        k_33 = _default_intrinsics(orig_h, orig_w, focal_scale=args.focal_scale)
        print(f"[prepare] Using heuristic center_depth={center_depth}, focal_scale={args.focal_scale}")

    traj_frames = args.traj_frames
    if traj_frames is None:
        traj_frames = max(num_frames, 500)

    traj_path = output_dir / "trajectory.npz"
    captions_path = output_dir / "captions.json"
    first_frame_path = output_dir / "first_frame.png"

    print(f"[prepare] Building trajectory '{args.trajectory}' ({args.direction}, strength={args.strength})")
    print(f"[prepare] Saving {traj_frames} poses -> {traj_path}")
    generate_trajectory_npz(
        num_frames=num_frames,
        trajectory=args.trajectory,
        direction=args.direction,
        strength=args.strength,
        center_depth=center_depth,
        k_33=k_33,
        orig_h=orig_h,
        orig_w=orig_w,
        output_npz=traj_path,
        traj_frames=traj_frames,
    )

    per_chunk = _use_per_chunk_caption(args) and not args.caption_txt
    chunk_cap_source = ""
    if per_chunk:
        first_rgb = _read_image_rgb(input_image)
        provider = (
            args.caption_provider
            or os.environ.get("CAPTION_VISION_PROVIDER", "auto").strip()
            or "auto"
        )
        rot_deg = _total_rotation_deg(args)
        captions, chunk_cap_source = build_chunk_captions_per_chunk_image_vision(
            first_rgb,
            num_frames,
            vision_provider=provider,
            base_caption=base_caption,
            trajectory=args.trajectory,
            direction=args.direction,
            total_rotation_deg=rot_deg,
        )
        caption_source = f"{caption_source}+{chunk_cap_source}"
        print(f"[prepare] Per-chunk image captions via {chunk_cap_source}")
    else:
        captions = build_chunk_captions(
            base_caption,
            num_frames,
            trajectory=args.trajectory,
            direction=args.direction,
            total_rotation_deg=_total_rotation_deg(args),
        )

    with open(captions_path, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)
    print(f"[prepare] Wrote {len(captions)} chunk captions -> {captions_path}")
    print(f"[prepare] Caption keys: {sorted(captions.keys(), key=int)}")

    if args.copy_first_frame:
        if input_image.resolve() != first_frame_path.resolve():
            shutil.copy2(input_image, first_frame_path)
            print(f"[prepare] Copied first frame -> {first_frame_path}")
        else:
            print(f"[prepare] first_frame.png already in output dir")

    meta = {
        "input_image": str(input_image),
        "scene_caption": str(scene_caption_path),
        "caption_source": caption_source,
        "per_chunk_caption": per_chunk,
        "trajectory": args.trajectory,
        "direction": args.direction,
        "strength": args.strength,
        "total_rotation_deg": _total_rotation_deg(args),
        "num_frames": num_frames,
        "center_depth": center_depth,
        "use_da3": bool(args.use_da3),
        "note": "Synthetic trajectory from build_camera_trajectory. Tune --pose_scale at Lyra inference.",
    }
    (output_dir / "README.txt").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[prepare] Wrote README.txt")

    print("\n[prepare] Done. Run Custom Trajectory inference:")
    print(
        f"  PYTHONPATH=. python -m lyra_2._src.inference.lyra2_custom_traj_inference \\\n"
        f"    --input_image_path {first_frame_path} \\\n"
        f"    --trajectory_path {traj_path} \\\n"
        f"    --captions_path {captions_path} \\\n"
        f"    --num_frames {num_frames} \\\n"
        f"    --experiment lyra2 \\\n"
        f"    --checkpoint_dir checkpoints/model \\\n"
        f"    --output_path outputs/custom_traj"
    )
    print("\nTip: edit captions.json for richer per-chunk prompts; tune --pose_scale at inference if motion is too weak/strong.")


if __name__ == "__main__":
    main()
