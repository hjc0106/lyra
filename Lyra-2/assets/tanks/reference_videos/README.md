# Reference tank videos (royalty-free)

Downloaded from [Mixkit](https://mixkit.co/) under the [Mixkit Free License](https://mixkit.co/license/) (free for commercial and personal use, no watermark).

| File | Source | Description |
|------|--------|-------------|
| `mixkit_22181_tanks_in_line.mp4` | [Tanks driving in a line](https://mixkit.co/free-stock-video/tanks-driving-in-a-line-22181/) | Multiple tanks moving in formation |
| `mixkit_22182_tank_terrain.mp4` | [Tank driving over rough terrain](https://mixkit.co/free-stock-video/tank-driving-over-rough-terrain-22182/) | Single tank on rough ground |

These are **not** from YouTube. For more clips, search Mixkit/Pexels/Pixabay with keywords `tank`, `military`, `desert`.

## Use with Lyra Custom Trajectory

Extract `trajectory.npz`, `captions.json`, `first_frame.png` (video frame 0), and `scene_caption.txt` (auto) from a reference video:

```bash
./scripts/video_to_custom_traj.sh
```

Optional vision captions:
- OpenAI: `pip install openai` + `CAPTION_VISION_PROVIDER=openai OPENAI_API_KEY=...`
- Gemini: `pip install google-generativeai` + `CAPTION_VISION_PROVIDER=gemini GEMINI_API_KEY=...`

conda activate lyra2
pip install yt-dlp
yt-dlp -o "assets/tanks/reference_videos/%(title)s.%(ext)s" \
  "https://mixkit.co/free-stock-video/tank-firing-at-a-test-range-28165/"