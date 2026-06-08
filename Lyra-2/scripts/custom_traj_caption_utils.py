"""Shared helpers for building captions.json (Custom Trajectory)."""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path
from typing import Callable

import cv2

_VISION_PROMPT = """Describe this image as a single English paragraph for a camera-controlled video generation model.
Include: (1) the main subjects and environment, (2) lighting and atmosphere,
(3) that the scene content stays consistent while only the camera moves along a predefined path.
Write in a cinematic documentary style. Output only the paragraph, no bullet points."""


def _caption_from_video_stem(stem: str) -> str | None:
    """Heuristic scene descriptions keyed on common reference-video filenames."""
    s = stem.lower().replace("-", "_")
    if "tanks_in_line" in s or "tank_in_line" in s:
        return (
            "A cinematic wide shot of several olive-green main battle tanks advancing in a "
            "staggered line across open terrain, dust trailing from their tracks. Low-profile "
            "turrets, long gun barrels, and weathered armored hulls fill the frame under bright "
            "natural daylight, with dry grass and earth beside the convoy."
        )
    if "tank_terrain" in s or "rough_terrain" in s:
        return (
            "A cinematic shot of a main battle tank driving over rough uneven ground, its tracks "
            "churning dust and dirt. The olive-green armored hull and long barrel dominate the "
            "frame under warm daylight, with open landscape stretching into the distance."
        )
    if "tank" in s and "desert" in s:
        return (
            "A cinematic view of main battle tanks on a sun-baked desert plain, with sandy terrain, "
            "dust plumes, and harsh warm sunlight across the arid landscape."
        )
    if "tank" in s:
        return (
            "A cinematic outdoor shot of military main battle tanks on open terrain, with armored "
            "hulls, gun barrels, and dust under natural daylight."
        )
    if "military" in s or "convoy" in s:
        return (
            "A cinematic shot of military vehicles moving across open terrain under natural "
            "daylight, with dust, equipment details, and a clear outdoor atmosphere."
        )
    return None


def _encode_frame_jpeg_b64(rgb: np.ndarray) -> str | None:
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _openai_model_name() -> str:
    """OPENAI_MODEL (preferred) or OPENAI_VISION_MODEL, else gpt-4o."""
    return (
        os.environ.get("OPENAI_MODEL", "").strip()
        or os.environ.get("OPENAI_VISION_MODEL", "").strip()
        or "gpt-4o"
    )


def _openai_base_url() -> str | None:
    """Normalize proxy base URL; OpenAI SDK appends /chat/completions itself."""
    url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if not url:
        return None
    url = url.rstrip("/")
    # Docs often show full path .../v1/chat/completions; SDK needs base .../v1 only.
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _try_openai_vision_caption(
    rgb: np.ndarray,
    *,
    prompt: str | None = None,
    log_config: bool = True,
) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore
    except ImportError:
        print("[caption] OPENAI_API_KEY set but openai not installed (pip install openai).")
        return None

    b64 = _encode_frame_jpeg_b64(rgb)
    if not b64:
        return None

    try:
        client_kwargs: dict = {"api_key": api_key}
        base_url = _openai_base_url()
        model = _openai_model_name()
        if base_url:
            client_kwargs["base_url"] = base_url
        if log_config:
            print(f"[caption] OpenAI vision: model={model}, base={base_url or 'default'}")
        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt or _VISION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            max_tokens=512,
        )
        text = (response.choices[0].message.content or "").strip()
        return text if text else None
    except Exception as exc:
        print(f"[caption] OpenAI vision failed ({exc}); trying fallback.")
        return None


def _try_gemini_vision_caption(
    rgb: np.ndarray,
    *,
    prompt: str | None = None,
    log_config: bool = True,
) -> str | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import google.generativeai as genai  # type: ignore
    except ImportError:
        print("[caption] GEMINI_API_KEY set but google-generativeai not installed (pip install google-generativeai).")
        return None

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(os.environ.get("GEMINI_VISION_MODEL", "gemini-2.0-flash"))
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        if not ok:
            return None
        response = model.generate_content(
            [prompt or _VISION_PROMPT, {"mime_type": "image/jpeg", "data": buf.tobytes()}]
        )
        text = (response.text or "").strip()
        return text if text else None
    except Exception as exc:
        print(f"[caption] Gemini vision failed ({exc}); using heuristic caption.")
        return None


def _vision_providers(vision_provider: str) -> list[tuple[str, Callable[..., str | None]]]:
    """Order vision backends: openai, gemini, or auto (openai then gemini)."""
    p = (vision_provider or os.environ.get("CAPTION_VISION_PROVIDER", "auto")).lower().strip()
    all_providers: list[tuple[str, Callable[..., str | None]]] = [
        ("openai", _try_openai_vision_caption),
        ("gemini", _try_gemini_vision_caption),
    ]
    if p == "openai":
        return [all_providers[0]]
    if p == "gemini":
        return [all_providers[1]]
    if p != "auto":
        print(f"[caption] Unknown vision provider '{p}', using auto (openai -> gemini).")
    return all_providers


def vision_caption(
    rgb: np.ndarray,
    prompt: str,
    vision_provider: str,
    *,
    log_config: bool = False,
) -> tuple[str | None, str | None]:
    """Return (caption_text, provider_tag) or (None, None)."""
    for tag, fn in _vision_providers(vision_provider):
        text = fn(rgb, prompt=prompt, log_config=log_config)
        if text:
            return text, tag
    return None, None


def read_video_frame_rgb(video_path: Path, frame_index: int) -> np.ndarray:
    """Read one frame from a video file (0-based index)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > 0:
            frame_index = max(0, min(int(frame_index), frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Cannot read frame {frame_index} from {video_path}")
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    try:
        return max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    finally:
        cap.release()


def _video_frame_index_for_chunk_key(key: int, video_frame_count: int, num_frames: int) -> int:
    if video_frame_count <= 1:
        return 0
    if num_frames <= 1:
        return min(int(key), video_frame_count - 1)
    t = float(key) / float(num_frames - 1)
    return int(round(t * (video_frame_count - 1)))


_CHUNK_VISION_PROMPT = """This image is frame {frame_idx} of a reference video (Lyra chunk {chunk_i}/{chunk_n}, output timeline frame {lyra_frame}).

Describe what is visible in THIS frame as ONE English paragraph for a camera-controlled generative video model.
Include: main subjects, environment, lighting, atmosphere, and how the viewpoint relates to camera motion along a predefined path.
Write in cinematic documentary style. Output only the paragraph, no bullet points."""

def panorama_rotation_view_hint(rotation_deg: float, direction: str = "right") -> str:
    """Sector guidance for in-place 360° pano (camera yaws right from the opening view)."""
    d = float(rotation_deg) % 360.0
    if d <= 30.0 or d >= 330.0:
        return (
            "VIEW SECTOR (~0°): Opening heading. The service counter and bar face the camera; "
            "espresso equipment and chalkboard menus may be prominent. Seating is secondary."
        )
    if d < 75.0:
        return (
            "VIEW SECTOR (~60°): Counter moves off-center toward the left edge; it must NOT dominate. "
            "Foreground: lounge seating, wooden tables, wicker chairs, and plants. "
            "Do NOT describe the cashier or register as the main subject."
        )
    if d < 135.0:
        return (
            "VIEW SECTOR (~120°): Seating zone and side tables fill the frame; pendant lights and plants "
            "are key. The counter should be absent or only a thin sliver at the far edge."
        )
    if d < 195.0:
        return (
            "VIEW SECTOR (~180°): Opposite side of the room — back walls, chalkboards, bottle shelves, "
            "exposed ceiling ducts. The service counter is behind the camera and must NOT appear."
        )
    if d < 255.0:
        return (
            "VIEW SECTOR (~240°): Lateral seating rows, concrete floor texture, foliage, and warm fixtures. "
            "No counter, no cash register, no barista station in view."
        )
    if d < 315.0:
        return (
            "VIEW SECTOR (~300°): Transition sector returning toward the bar; counter may enter at the "
            "right edge only, still not centered. Emphasize mid-room depth and lighting."
        )
    return (
        "VIEW SECTOR (~360°): Completing the sweep; counter area begins to align with the opening view "
        "but describe the rotation continuity, not a duplicate of chunk 0 wording."
    )


_IMAGE_CHUNK_VISION_PROMPT = """This is a fixed indoor scene (Lyra chunk {chunk_i}/{chunk_n}, timeline frame {lyra_frame}).

The camera rotates IN PLACE on a tripod, sweeping {direction} by about {rotation_deg:.0f}° from the opening heading (full {total_rotation_deg:.0f}° panoramic orbit).

{view_hint}

The attached image is ONLY the opening (0°) view — use it to infer layout, then describe what should be visible after this rotation.

RULES for a 360° interior pano:
- Do NOT repeat the same paragraph for every chunk.
- Do NOT place the service counter / cash register / bar as the main subject unless the VIEW SECTOR says so.
- Objects behind the camera are not visible; do not mention them.
- Keep lighting, materials, and atmosphere consistent with the reference image.
- Scene geometry is static; only camera yaw changes.

Write ONE English paragraph in cinematic documentary style. Output only the paragraph."""


def _panorama_chunk_body(rotation_deg: float, direction: str) -> str:
    """Natural-language chunk body for in-place 360° (no internal markers)."""
    d = float(rotation_deg) % 360.0
    if d <= 30.0 or d >= 330.0:
        return (
            "From the opening heading, the long service counter and chalkboard menus face the camera, "
            "with espresso equipment and glassware along the bar while lounge seating sits deeper in the room."
        )
    if d < 75.0:
        return (
            "The counter drifts to the left edge of frame as wicker lounge chairs, mustard cushions, "
            "and wooden cafe tables move into the center; pendant lights and potted plants frame the seating zone."
        )
    if d < 135.0:
        return (
            "The view centers on the customer seating area: woven chairs, low tables, concrete flooring, "
            "and leafy plants under warm pendants, with only a sliver of the bar visible at the far margin."
        )
    if d < 195.0:
        return (
            "Looking across the opposite side of the cafe, chalkboard walls, bottle shelves, exposed ducts, "
            "and muted industrial finishes dominate; the service counter is no longer in view."
        )
    if d < 255.0:
        return (
            "Along the lateral wall, rows of tables and chairs, soft daylight, and hanging bulbs stretch "
            "through the space without any cashier station or bar equipment in sight."
        )
    if d < 315.0:
        return (
            "Mid-room depth opens up as the camera approaches the bar side again; the counter appears "
            "only at the right periphery while tables, plants, and ceiling fixtures fill the composition."
        )
    return (
        "The composition continues the panoramic sweep with mid-room tables and pendant lights "
        "leading the frame while the bar remains off-center."
    )


def build_chunk_captions_panorama_template(
    base_caption: str,
    num_frames: int,
    *,
    direction: str = "right",
    total_rotation_deg: float = 360.0,
    trajectory: str = "rotate_spot_noise",
) -> dict[str, str]:
    """
    Template chunk captions for in-place 360° rotation without repeating the full base caption.
    """
    base = base_caption.strip()
    if not base:
        raise ValueError("Base caption is empty.")

    trimmed = base
    for cut in (
        "The scene content remains consistent",
        "while only the camera moves",
        "predefined path",
    ):
        idx = trimmed.find(cut)
        if idx > 80:
            trimmed = trimmed[:idx].strip()

    counter_words = (
        "counter",
        "cashier",
        "cash register",
        "barista",
        "espresso",
        "service bar",
        "bar area",
    )
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", trimmed) if s.strip()]
    neutral = [s for s in sentences if not any(w in s.lower() for w in counter_words)]
    if neutral:
        atmosphere = " ".join(neutral[-2:]).rstrip(".")
    elif sentences:
        atmosphere = sentences[-1].rstrip(".")
    else:
        atmosphere = trimmed.rstrip(".")

    keys = chunk_frame_keys(num_frames)
    denom = max(num_frames - 1, 1)
    out: dict[str, str] = {}
    for i, k in enumerate(keys):
        rot = total_rotation_deg * float(k) / float(denom)
        if i == len(keys) - 1 and k > 0:
            body = (
                "Completing the full panoramic orbit, the view settles back toward the opening "
                "heading with the bar area returning at the front while the room’s lighting and "
                "layout stay unchanged."
            )
        else:
            body = _panorama_chunk_body(rot, direction)
        motion = motion_phrase_template(trajectory, direction, i)
        out[str(k)] = (
            f"{atmosphere}. {body} {motion} "
            "All decor and patrons remain static; only the camera rotates in place."
        ).strip()
    return out


def build_chunk_captions_per_chunk_vision(
    video_path: Path,
    num_frames: int,
    *,
    vision_provider: str = "openai",
    base_caption: str = "",
    trajectory: str = "from_video",
    direction: str = "right",
    save_frame_dir: Path | None = None,
) -> tuple[dict[str, str], str]:
    """
    Call vision API once per AR chunk: sample reference video frames at chunk boundaries.

    Falls back to template caption (base_caption + motion phrase) if a chunk API call fails.
    """
    keys = chunk_frame_keys(num_frames)
    n_chunks = len(keys)
    video_n = _video_frame_count(video_path)
    if video_n <= 0:
        raise RuntimeError(f"Cannot read frame count from video: {video_path}")

    delay_s = float(os.environ.get("CAPTION_API_DELAY", "0.3"))
    captions: dict[str, str] = {}
    provider_used = "template"

    print(
        f"[caption] Per-chunk vision: {n_chunks} chunks, video_frames={video_n}, "
        f"provider={vision_provider}"
    )
    if os.environ.get("OPENAI_API_KEY", "").strip():
        print(f"[caption] OpenAI model={_openai_model_name()}, base={_openai_base_url() or 'default'}")
    elif os.environ.get("GEMINI_API_KEY", "").strip():
        print(f"[caption] Gemini model={os.environ.get('GEMINI_VISION_MODEL', 'gemini-2.0-flash')}")

    for i, k in enumerate(keys):
        vid_idx = _video_frame_index_for_chunk_key(k, video_n, num_frames)
        rgb = read_video_frame_rgb(video_path, vid_idx)
        if save_frame_dir is not None:
            save_frame_dir.mkdir(parents=True, exist_ok=True)
            out_png = save_frame_dir / f"chunk_{k:05d}.png"
            cv2.imwrite(str(out_png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

        prompt = _CHUNK_VISION_PROMPT.format(
            frame_idx=vid_idx,
            chunk_i=i + 1,
            chunk_n=n_chunks,
            lyra_frame=k,
        )
        text, tag = vision_caption(rgb, prompt, vision_provider, log_config=False)
        if text:
            captions[str(k)] = text.strip()
            provider_used = f"{tag}_per_chunk"
            print(f"[caption] chunk {k} (video frame {vid_idx}): {tag} OK")
        else:
            fallback = base_caption.strip() if base_caption else ""
            motion = motion_phrase_template(trajectory, direction, i)
            captions[str(k)] = f"{fallback} {motion}".strip()
            print(f"[caption] chunk {k} (video frame {vid_idx}): fallback template")

        if i + 1 < n_chunks and delay_s > 0:
            time.sleep(delay_s)

    return captions, provider_used


def build_chunk_captions_per_chunk_image_vision(
    first_frame_rgb: np.ndarray,
    num_frames: int,
    *,
    vision_provider: str = "openai",
    base_caption: str = "",
    trajectory: str = "rotate_spot_noise",
    direction: str = "right",
    total_rotation_deg: float = 360.0,
) -> tuple[dict[str, str], str]:
    """
    Call vision API once per AR chunk using a single first-frame image.

    Each chunk prompt specifies cumulative in-place rotation; falls back to
    base_caption + motion_phrase_template if an API call fails.
    """
    keys = chunk_frame_keys(num_frames)
    n_chunks = len(keys)
    delay_s = float(os.environ.get("CAPTION_API_DELAY", "0.3"))
    captions: dict[str, str] = {}
    provider_used = "template"
    denom = max(num_frames - 1, 1)

    print(
        f"[caption] Per-chunk image vision: {n_chunks} chunks, "
        f"total_rotation={total_rotation_deg:.0f}deg, provider={vision_provider}"
    )
    if os.environ.get("OPENAI_API_KEY", "").strip():
        print(f"[caption] OpenAI model={_openai_model_name()}, base={_openai_base_url() or 'default'}")
    elif os.environ.get("GEMINI_API_KEY", "").strip():
        print(f"[caption] Gemini model={os.environ.get('GEMINI_VISION_MODEL', 'gemini-2.0-flash')}")

    for i, k in enumerate(keys):
        rotation_deg = total_rotation_deg * float(k) / float(denom)
        view_hint = panorama_rotation_view_hint(rotation_deg, direction)
        prompt = _IMAGE_CHUNK_VISION_PROMPT.format(
            chunk_i=i + 1,
            chunk_n=n_chunks,
            lyra_frame=k,
            direction=direction,
            rotation_deg=rotation_deg,
            total_rotation_deg=total_rotation_deg,
            view_hint=view_hint,
        )
        text, tag = vision_caption(first_frame_rgb, prompt, vision_provider, log_config=False)
        if text:
            captions[str(k)] = text.strip()
            provider_used = f"{tag}_per_chunk_image"
            print(f"[caption] chunk {k} (~{rotation_deg:.0f}deg): {tag} OK")
        else:
            pano = build_chunk_captions_panorama_template(
                base_caption,
                num_frames,
                direction=direction,
                total_rotation_deg=total_rotation_deg,
                trajectory=trajectory,
            )
            captions[str(k)] = pano[str(k)]
            provider_used = "panorama_template"
            print(f"[caption] chunk {k} (~{rotation_deg:.0f}deg): panorama template fallback")

        if i + 1 < n_chunks and delay_s > 0:
            time.sleep(delay_s)

    return captions, provider_used


def generate_scene_caption(
    first_frame_rgb: np.ndarray,
    video_path: Path,
    *,
    allow_heuristic: bool = True,
    vision_provider: str = "auto",
) -> tuple[str, str]:
    """
    Build a scene caption from the video's first frame.

    Returns (caption_text, source_tag) where source_tag is openai|gemini|heuristic|generic.

    Vision provider (env or argument):
      - auto: try OpenAI if OPENAI_API_KEY, then Gemini if GEMINI_API_KEY
      - openai: OpenAI only (OPENAI_MODEL or OPENAI_VISION_MODEL; OPENAI_BASE_URL)
      - gemini: Gemini only (GEMINI_VISION_MODEL, default gemini-2.0-flash)
    """
    for tag, fn in _vision_providers(vision_provider):
        vision = fn(first_frame_rgb, prompt=_VISION_PROMPT, log_config=True)
        if vision:
            return vision, tag

    if allow_heuristic:
        stem_caption = _caption_from_video_stem(video_path.stem)
        if stem_caption:
            return stem_caption, "heuristic"

    slug = re.sub(r"[_\-]+", " ", video_path.stem).strip()
    return (
        f"A cinematic shot of {slug}, captured outdoors under natural daylight with "
        "consistent textures, colors, and lighting across the environment.",
        "generic",
    )


def chunk_frame_keys(num_frames: int) -> list[int]:
    """Match assets/custom_trajectory_examples/*/captions.json key pattern."""
    keys = [0]
    t = 81
    while t <= num_frames:
        keys.append(t)
        t += 80
    return keys


def motion_phrase_template(trajectory: str, direction: str, chunk_idx: int) -> str:
    if chunk_idx == 0:
        intro = {
            "horizontal": f"The camera slowly pans {direction}.",
            "horizontal_noise": f"The camera slowly pans {direction} with subtle motion.",
            "horizontal_zoom": f"The camera slowly pushes forward ({direction}).",
            "horizontal_lift": f"The camera slowly moves {direction}.",
            "orbit_horizontal": f"The camera slowly orbits {direction}.",
            "orbit_vertical": f"The camera slowly tilts {direction}.",
            "rotate_spot": f"The camera slowly rotates {direction}.",
            "rotate_spot_noise": f"The camera slowly rotates {direction}.",
            "spiral": f"The camera begins a gentle spiral move {direction}.",
            "back": "The camera slowly pulls back.",
            "dolly_zoom": "The camera performs a slow dolly zoom.",
            "from_video": "The camera motion follows the reference video from the opening viewpoint.",
        }
        return intro.get(trajectory, "The camera slowly moves through the scene.")

    cont = {
        "horizontal": f"The camera continues panning {direction}, revealing more of the scene.",
        "horizontal_noise": f"The camera keeps panning {direction}, exposing new areas.",
        "horizontal_zoom": "The camera continues pushing forward, revealing more depth and detail.",
        "horizontal_lift": f"The camera keeps moving {direction}, showing more of the environment.",
        "orbit_horizontal": f"The camera continues orbiting {direction}, revealing new perspectives.",
        "orbit_vertical": f"The camera keeps tilting {direction}, changing the vertical framing.",
        "rotate_spot": f"The camera keeps rotating {direction}, shifting the viewpoint.",
        "rotate_spot_noise": f"The camera keeps rotating {direction}, shifting the viewpoint.",
        "spiral": "The camera continues its spiral path, uncovering surrounding context.",
        "back": "The camera keeps pulling back, widening the view.",
        "dolly_zoom": "The camera continues the dolly zoom, maintaining scene consistency.",
        "from_video": "The camera continues along the reference video trajectory, revealing more of the scene.",
    }
    return cont.get(trajectory, "The camera continues moving, revealing more of the scene.")


def build_chunk_captions(
    base_caption: str,
    num_frames: int,
    *,
    trajectory: str = "from_video",
    direction: str = "right",
    total_rotation_deg: float | None = None,
) -> dict[str, str]:
    base = base_caption.strip()
    if not base:
        raise ValueError("Base caption is empty.")

    if trajectory in ("rotate_spot", "rotate_spot_noise"):
        rot = 360.0 if total_rotation_deg is None else float(total_rotation_deg)
        return build_chunk_captions_panorama_template(
            base,
            num_frames,
            direction=direction,
            total_rotation_deg=rot,
            trajectory=trajectory,
        )

    out: dict[str, str] = {}
    for i, k in enumerate(chunk_frame_keys(num_frames)):
        motion = motion_phrase_template(trajectory, direction, i)
        out[str(k)] = f"{base} {motion}".strip()
    return out
