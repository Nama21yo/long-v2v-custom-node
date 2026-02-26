"""
Frame-by-Frame Video Processor node for Long-V2V.

Processes a video one batch of frames at a time, automatically advancing
the frame counter and optionally re-queuing the workflow for the next batch.
This enables processing arbitrarily long videos without loading them fully
into memory.
"""

import torch
from typing import Any, Dict, Optional, Tuple

from .utils import BIGMAX, DIMMAX, hash_path, strip_path, validate_path
from .load_video_nodes import load_video, ffmpeg_frame_generator


class FrameByFrameVideoProcessor:
    """
    Process a video one batch of frames at a time with automatic progression.

    On each execution the node:
      1. Reads metadata on the first run (or after reset) to know total_frames.
      2. Loads the next `frames_per_batch` frames starting at `current_frame`.
      3. Advances the internal counter.
      4. Optionally re-queues the workflow so the next batch runs automatically.

    Output sockets
    --------------
    frames              IMAGE  - current batch as (N, H, W, 3) float32 [0,1]
    latents             LATENT - current batch encoded by VAE, or empty latent
    batch_frame_count   INT    - actual frames delivered this batch
    current_frame_index INT    - index of the first frame in this batch
    batch_count         INT    - 1-based batch number
    frames_remaining    INT    - frames left after this batch
    is_complete         BOOL   - True when all frames have been processed
    video_info          VHS_VIDEOINFO
    audio               AUDIO
    """

    def __init__(self):
        self.current_frame: int = 0
        self.total_frames: int = 0
        self.is_complete: bool = False
        self._source_fps: float = 0.0

    # ------------------------------------------------------------------
    # ComfyUI node interface
    # ------------------------------------------------------------------

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": (
                    "STRING",
                    {
                        "placeholder": "X://path/to/video.mp4",
                        "vhs_path_extensions": ["webm", "mp4", "mkv", "gif", "mov"],
                    },
                ),
                "frames_per_batch": (
                    "INT",
                    {
                        "default": 16,
                        "min": 1,
                        "max": 500,
                        "step": 1,
                        "tooltip": "Number of frames to process in each execution",
                    },
                ),
                "force_rate": (
                    "FLOAT",
                    {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0},
                ),
                "custom_width": (
                    "INT",
                    {"default": 0, "min": 0, "max": DIMMAX, "disable": 0},
                ),
                "custom_height": (
                    "INT",
                    {"default": 0, "min": 0, "max": DIMMAX, "disable": 0},
                ),
                "auto_continue": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically queue next batch when current completes",
                    },
                ),
            },
            "optional": {
                "vae": ("VAE",),
                "reset_counter": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Reset frame counter to start from beginning",
                    },
                ),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = (
        "IMAGE", "LATENT", "INT", "INT", "INT", "INT", "BOOLEAN",
        "VHS_VIDEOINFO", "AUDIO",
    )
    RETURN_NAMES = (
        "frames", "latents", "batch_frame_count", "current_frame_index",
        "batch_count", "frames_remaining", "is_complete", "video_info", "audio",
    )
    FUNCTION = "process_frame_batch"
    CATEGORY = "Long V2V"
    OUTPUT_NODE = True

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------

    def process_frame_batch(
        self,
        video_path: str,
        frames_per_batch: int = 16,
        force_rate: float = 0,
        custom_width: int = 0,
        custom_height: int = 0,
        auto_continue: bool = True,
        vae=None,
        reset_counter: bool = False,
        unique_id: Optional[str] = None,
        prompt: Optional[Dict] = None,
        extra_pnginfo: Optional[Dict] = None,
    ) -> Tuple[Any, ...]:

        video_path = strip_path(video_path)
        if not validate_path(video_path):
            raise ValueError(f"Invalid video path: {video_path}")

        if reset_counter:
            self.current_frame = 0
            self.is_complete = False
            print("[FrameProcessor] Counter reset to frame 0")

        # Load metadata on first run or after reset
        if self.total_frames == 0 or reset_counter:
            self._load_video_metadata(video_path, force_rate, custom_width, custom_height, vae)

        start_frame = self.current_frame
        end_frame = min(start_frame + frames_per_batch, self.total_frames)
        frames_to_load = max(0, end_frame - start_frame)

        print(
            f"[FrameProcessor] Processing frames {start_frame}–{end_frame - 1} "
            f"({frames_to_load} requested)"
        )

        if frames_to_load <= 0 or start_frame >= self.total_frames:
            self.is_complete = True
            print("[FrameProcessor] No frames remaining.")
            return self._empty_result()

        frames, frame_count_hint, audio, video_info = self._load_frame_batch(
            video_path, start_frame, frames_to_load, force_rate,
            custom_width, custom_height, vae,
        )

        actual_count = self._determine_frame_count(frames, frame_count_hint)

        self.current_frame = start_frame + actual_count
        batch_count = (start_frame // frames_per_batch) + 1
        frames_remaining = max(0, self.total_frames - self.current_frame)
        self.is_complete = self.current_frame >= self.total_frames

        if vae is not None and isinstance(frames, dict):
            latents = frames
            images = torch.zeros((actual_count, 64, 64, 3))
        else:
            images = frames
            latents = {"samples": torch.zeros((1, 4, 64, 64))}

        pct = (self.current_frame / self.total_frames * 100) if self.total_frames else 100.0
        print(
            f"[FrameProcessor] Progress: {pct:.1f}% "
            f"({self.current_frame}/{self.total_frames})"
        )

        if not self.is_complete and auto_continue:
            self._requeue(unique_id, prompt)

        return (
            images,
            latents,
            int(actual_count),
            int(start_frame),
            int(batch_count),
            int(frames_remaining),
            bool(self.is_complete),
            video_info,
            audio,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_video_metadata(
        self,
        video_path: str,
        force_rate: float,
        custom_width: int,
        custom_height: int,
        vae,
    ) -> None:
        _, _, _, video_info = load_video(
            video=video_path,
            force_rate=force_rate,
            custom_width=custom_width,
            custom_height=custom_height,
            frame_load_cap=1,
            start_time=0.0,
            vae=vae,
            generator=ffmpeg_frame_generator,
        )
        self._source_fps = float(video_info.get("source_fps") or 0)
        if force_rate and force_rate > 0:
            self.total_frames = int(video_info.get("source_duration", 0) * force_rate)
        else:
            self.total_frames = int(video_info.get("source_frame_count") or 0)
        print(
            f"[FrameProcessor] Video metadata: {self.total_frames} frames "
            f"@ {self._source_fps} fps"
        )

    def _load_frame_batch(
        self,
        video_path: str,
        skip_frames: int,
        frame_count: int,
        force_rate: float,
        custom_width: int,
        custom_height: int,
        vae,
    ) -> Tuple[Any, int, Any, Dict]:
        if force_rate and force_rate > 0:
            start_time = skip_frames / force_rate
        elif self._source_fps and self._source_fps > 0:
            start_time = skip_frames / self._source_fps
        else:
            start_time = 0.0

        return load_video(
            video=video_path,
            force_rate=force_rate,
            custom_width=custom_width,
            custom_height=custom_height,
            frame_load_cap=frame_count,
            start_time=start_time,
            vae=vae,
            generator=ffmpeg_frame_generator,
        )

    @staticmethod
    def _determine_frame_count(frames: Any, hint: int) -> int:
        try:
            if isinstance(frames, dict):
                s = frames.get("samples")
                if s is not None and hasattr(s, "shape"):
                    return int(s.shape[0])
                return int(hint or 0)
            if hasattr(frames, "shape"):
                return int(frames.shape[0])
            if isinstance(frames, (list, tuple)):
                return len(frames)
        except Exception:
            pass
        return int(hint or 0)

    def _empty_result(self) -> Tuple[Any, ...]:
        empty_video_info = {
            "source_fps": 0, "source_frame_count": 0, "source_duration": 0,
            "source_width": 0, "source_height": 0,
            "loaded_fps": 0, "loaded_frame_count": 0, "loaded_duration": 0,
            "loaded_width": 0, "loaded_height": 0,
        }
        return (
            torch.zeros((1, 64, 64, 3)),
            {"samples": torch.zeros((1, 4, 64, 64))},
            0,
            int(self.current_frame),
            0,
            0,
            True,
            empty_video_info,
            {"waveform": torch.zeros((1, 2, 1)), "sample_rate": 44100},
        )

    def _requeue(self, unique_id: Optional[str], prompt: Optional[Dict]) -> None:
        if unique_id is None or prompt is None:
            return
        try:
            from .utils import requeue_workflow_unchecked
            print("[FrameProcessor] Auto-requeueing for next batch …")
            requeue_workflow_unchecked()
        except Exception as exc:
            print(f"[FrameProcessor] Requeue failed: {exc}")

    # ------------------------------------------------------------------
    # ComfyUI class-method hooks
    # ------------------------------------------------------------------

    @classmethod
    def IS_CHANGED(cls, video_path: str, **kwargs) -> str:
        return hash_path(video_path)

    @classmethod
    def VALIDATE_INPUTS(cls, video_path: str, **kwargs):
        return validate_path(video_path, allow_none=False)
