# long-v2v-custom-node

A set of custom nodes for ComfyUI that enables long-form, memory-safe
video-to-video (V2V) processing. Instead of loading an entire video at once,
the nodes process it one batch of frames at a time and can automatically
re-queue the workflow until the full video is complete.

The video-loading layer is built on top of the conventions established by
[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite),
and the two packages are designed to coexist without conflict.

---

## Requirements

- ComfyUI (any recent version)
- Python 3.9 or newer
- FFmpeg on your PATH (or pointed to via the `VHS_FORCE_FFMPEG_PATH`
  environment variable)

Python package dependencies are listed in `requirements.txt` and
`pyproject.toml`. The quality-analysis extras (`lpips`, `matplotlib`) are
optional and only needed if you use `LPIPSAnalyzer` or `QualityVisualizer`
directly from Python.

---

## Installation

### Using ComfyUI Manager (recommended)

Search for "long-v2v-custom-node" in the Custom Nodes section of ComfyUI Manager
and click Install.

### Manual installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/long-v2v-custom-node
cd long-v2v-custom-node
pip install -r requirements.txt
```

Restart ComfyUI after installation.

### Optional extras

For quality analysis with LPIPS and visualisation charts:

```bash
pip install lpips matplotlib
```

For the memory-safe `LoadVideoSingleton` loader node:

```bash
pip install decord
```

---

## Nodes

All nodes appear in the **Long V2V** category.

### Frame-by-Frame Video Processor

Processes a video one batch of frames at a time. On each execution it loads
the next N frames and, when `auto_continue` is enabled, automatically
re-queues the workflow so the next batch runs without user intervention.

**Inputs**

| Name             | Type    | Description                                   |
| ---------------- | ------- | --------------------------------------------- |
| video_path       | STRING  | Path to the source video                      |
| frames_per_batch | INT     | Number of frames to load per run (default 16) |
| force_rate       | FLOAT   | Override the frame rate (0 = use source rate) |
| custom_width     | INT     | Output width in pixels (0 = keep original)    |
| custom_height    | INT     | Output height in pixels (0 = keep original)   |
| auto_continue    | BOOLEAN | Re-queue the workflow after each batch        |
| vae              | VAE     | (optional) Encode frames as latents           |
| reset_counter    | BOOLEAN | Reset to frame 0 on the next execution        |

**Outputs**

| Name                | Type          | Description                                      |
| ------------------- | ------------- | ------------------------------------------------ |
| frames              | IMAGE         | Current batch as (N, H, W, 3) float32            |
| latents             | LATENT        | Current batch encoded by VAE, or an empty latent |
| batch_frame_count   | INT           | Actual number of frames in this batch            |
| current_frame_index | INT           | Index of the first frame in this batch           |
| batch_count         | INT           | 1-based batch number                             |
| frames_remaining    | INT           | Frames left after this batch                     |
| is_complete         | BOOLEAN       | True when all frames have been processed         |
| video_info          | VHS_VIDEOINFO | Source and loaded video metadata                 |
| audio               | AUDIO         | Lazy-loaded audio from the source video          |

### Video Merger

Merges all MP4 files in a folder into a single video. Files are sorted
alphabetically, so name your chunk files with zero-padded indices
(e.g. `chunk_0001.mp4`, `chunk_0002.mp4`).

**Inputs**

| Name            | Type    | Description                                      |
| --------------- | ------- | ------------------------------------------------ |
| folder_path     | STRING  | Path relative to the ComfyUI output directory    |
| output_filename | STRING  | Base name for the merged video (no extension)    |
| fps             | INT     | Frame rate for trim calculations                 |
| chunk_size      | INT     | Frames per chunk                                 |
| overlap_frames  | INT     | Total overlap frames (split evenly at each seam) |
| audio_source    | STRING  | (optional) Audio file to mux into the result     |
| save_output     | BOOLEAN | True = output dir, False = temp dir              |

**Outputs**

| Name              | Type          | Description                          |
| ----------------- | ------------- | ------------------------------------ |
| merged_video_path | STRING        | Absolute path to the merged video    |
| filenames         | VHS_FILENAMES | Compatible with downstream VHS nodes |

---

## Typical Workflow

1. Connect a video path to **Frame-by-Frame Video Processor**.
2. Wire `frames` into your V2V diffusion or processing nodes.
3. Save the processed frames as a video chunk using a VHS `VideoCombine`
   node (or similar), writing to a dedicated output folder.
4. Enable `auto_continue`. The workflow will loop automatically until
   `is_complete` is True.
5. After all chunks are written, connect the folder to **Video Merger**
   and run it once to produce the final video.

---

## Overlap Trimming

When using a sliding-window V2V approach, adjacent chunks typically share
some frames to maintain temporal consistency. Set `overlap_frames` on the
Video Merger to remove that overlap cleanly:

- `overlap_frames = 20` cuts 10 frames from the end of chunk A and 10 frames
  from the start of chunk B at every seam.

The value should match the actual overlap used during the processing phase.

---

## Quality Analysis (Python API)

`LPIPSAnalyzer` and `QualityVisualizer` are utility classes that can be used
from Python scripts or Jupyter notebooks. They do not appear as ComfyUI nodes.

```python
from ComfyUI_LongV2V.lpips_analyzer import LPIPSAnalyzer
from ComfyUI_LongV2V.quality_visualizer import QualityVisualizer

analyzer = LPIPSAnalyzer(network="alex", device="cpu")

seams = analyzer.analyze_seams(
    video_files=["chunk_001.mp4", "chunk_002.mp4", "chunk_003.mp4"],
    overlap_frames=16,
)

viz = QualityVisualizer()
viz.save_report(seams, "quality_report.png", project_name="My Project")
```

LPIPS score thresholds:

| Range       | Rating                                     |
| ----------- | ------------------------------------------ |
| < 0.05      | Excellent - virtually invisible transition |
| 0.05 - 0.10 | Good - minor perceptual difference         |
| 0.10 - 0.30 | Noticeable - visible but tolerable         |
| > 0.30      | Poor - obvious discontinuity               |

---

## Environment Variables

| Variable                 | Effect                                                |
| ------------------------ | ----------------------------------------------------- |
| `VHS_FORCE_FFMPEG_PATH`  | Use this specific ffmpeg binary                       |
| `VHS_USE_IMAGEIO_FFMPEG` | Prefer the imageio-ffmpeg bundled binary              |
| `VHS_STRICT_PATHS`       | Restrict file access to the ComfyUI working directory |
| `VHS_YTDL`               | Path to yt-dlp or youtube-dl for URL downloads        |

---

## Acknowledgements

The video loading pipeline in this project is adapted from
[ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
by Kosinkadink and contributors, licensed under the MIT License.

---

## License

MIT - see `LICENSE` for full text.
