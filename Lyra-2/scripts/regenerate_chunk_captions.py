#!/usr/bin/env python3
"""Regenerate captions.json for an existing Custom Trajectory folder (image + scene caption)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.custom_traj_caption_utils import (
    build_chunk_captions,
    build_chunk_captions_per_chunk_image_vision,
    chunk_frame_keys,
)


def _read_rgb(path: Path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    p = argparse.ArgumentParser(description="Regenerate captions.json with panorama-aware chunk text.")
    p.add_argument("--input_image", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--scene_caption", type=str, default=None)
    p.add_argument("--num_frames", type=int, default=481)
    p.add_argument("--trajectory", type=str, default="rotate_spot_noise")
    p.add_argument("--direction", type=str, default="right")
    p.add_argument("--strength", type=float, default=360.0)
    p.add_argument("--caption_provider", type=str, default="openai")
    p.add_argument(
        "--per_chunk_vision",
        action="store_true",
        help="Call vision API per chunk (slow; uses CAPTION_PER_CHUNK or this flag).",
    )
    args = p.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    image = Path(args.input_image).expanduser().resolve()
    scene_path = (
        Path(args.scene_caption).expanduser().resolve()
        if args.scene_caption
        else output_dir / "scene_caption.txt"
    )
    if not scene_path.is_file():
        sys.exit(f"scene caption not found: {scene_path}")
    base = scene_path.read_text(encoding="utf-8").strip()

    use_vision = args.per_chunk_vision or os.environ.get("CAPTION_PER_CHUNK", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    if use_vision and os.environ.get("OPENAI_API_KEY", "").strip():
        rgb = _read_rgb(image)
        captions, tag = build_chunk_captions_per_chunk_image_vision(
            rgb,
            args.num_frames,
            vision_provider=args.caption_provider,
            base_caption=base,
            trajectory=args.trajectory,
            direction=args.direction,
            total_rotation_deg=float(args.strength),
        )
        source = tag
    else:
        captions = build_chunk_captions(
            base,
            args.num_frames,
            trajectory=args.trajectory,
            direction=args.direction,
            total_rotation_deg=float(args.strength),
        )
        source = "panorama_template"

    out = output_dir / "captions.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)
    print(f"[regenerate] Wrote {len(captions)} captions ({source}) -> {out}")
    print(f"[regenerate] Keys: {chunk_frame_keys(args.num_frames)}")


if __name__ == "__main__":
    main()
