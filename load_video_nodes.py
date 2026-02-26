"""
Video loading utilities for Long-V2V.

The core video-loading pipeline (ffmpeg_frame_generator, load_video,
cv_frame_generator) is adapted from ComfyUI-VideoHelperSuite
(MIT licence, Kosinkadink et al.).  The Long-V2V additions are:
  - ffmpeg_frame_generator is the primary / preferred generator
  - LoadVideoSingleton uses decord for single-file memory-safe loading
"""

import gc
import itertools
import os
import re
import subprocess
import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageOps

import folder_paths
import comfy.model_management
from comfy.utils import ProgressBar, common_upscale
from comfy.k_diffusion.utils import FolderOfImages

from .logger import logger
from .utils import (
    BIGMAX,
    DIMMAX,
    ENCODE_ARGS,
    calculate_file_hash,
    ffmpeg_path,
    floatOrInt,
    get_sorted_dir_files_from_directory,
    hash_path,
    imageOrLatent,
    is_url,
    lazy_get_audio,
    strip_path,
    try_download_video,
    validate_path,
)

# ---------------------------------------------------------------------------
# Supported extensions
# ---------------------------------------------------------------------------

video_extensions = ["webm", "mp4", "mkv", "gif", "mov"]

# ---------------------------------------------------------------------------
# Load-format presets (mirrors VHS VHSLoadFormats)
# ---------------------------------------------------------------------------

try:
    import nodes as _nodes_mod
except ImportError:
    import types
    _nodes_mod = types.ModuleType("nodes")
    _nodes_mod.VHSLoadFormats = {}  # type: ignore[attr-defined]
    import sys
    sys.modules["nodes"] = _nodes_mod

if not hasattr(_nodes_mod, "VHSLoadFormats"):
    _nodes_mod.VHSLoadFormats = {}

_BUILTIN_FORMATS: Dict[str, dict] = {
    "None": {},
    "AnimateDiff": {"target_rate": 8, "dim": (8, 0, 512, 512)},
    "Mochi":       {"target_rate": 24, "dim": (16, 0, 848, 480),  "frames": (6, 1)},
    "LTXV":        {"target_rate": 24, "dim": (32, 0, 768, 512),   "frames": (8, 1)},
    "Hunyuan":     {"target_rate": 24, "dim": (16, 0, 848, 480),   "frames": (4, 1)},
    "Cosmos":      {"target_rate": 24, "dim": (16, 0, 1280, 704),  "frames": (8, 1)},
    "Wan":         {"target_rate": 16, "dim": (8, 0, 832, 480),    "frames": (4, 1)},
}


def get_load_formats():
    formats: Dict[str, dict] = {}
    formats.update(getattr(_nodes_mod, "VHSLoadFormats", {}))
    formats.update(_BUILTIN_FORMATS)
    return (list(formats.keys()), {"default": "AnimateDiff", "formats": formats})


def get_format(fmt: str) -> dict:
    if fmt in _BUILTIN_FORMATS:
        return _BUILTIN_FORMATS[fmt]
    return getattr(_nodes_mod, "VHSLoadFormats", {}).get(fmt, {})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_gif(filename: str) -> bool:
    parts = filename.split(".")
    return len(parts) > 1 and parts[-1].lower() == "gif"


def target_size(
    width: int,
    height: int,
    custom_width: int,
    custom_height: int,
    downscale_ratio: int = 8,
) -> Tuple[int, int]:
    if downscale_ratio is None:
        downscale_ratio = 8
    if custom_width == 0 and custom_height == 0:
        pass
    elif custom_height == 0:
        height = height * custom_width / width
        width = custom_width
    elif custom_width == 0:
        width = width * custom_height / height
        height = custom_height
    else:
        width, height = custom_width, custom_height
    width  = int(width  / downscale_ratio + 0.5) * downscale_ratio
    height = int(height / downscale_ratio + 0.5) * downscale_ratio
    return width, height


# ---------------------------------------------------------------------------
# cv2-based frame generator (fallback)
# ---------------------------------------------------------------------------

def cv_frame_generator(
    video: str,
    force_rate: float,
    frame_load_cap: int,
    skip_first_frames: int,
    select_every_nth: int = 1,
    meta_batch=None,
    unique_id=None,
    **_kwargs,
):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened() or not cap.grab():
        raise ValueError(f"{video} could not be loaded with cv2.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0

    if width <= 0 or height <= 0:
        _, frame = cap.retrieve()
        height, width = frame.shape[:2]

    base_frame_time = 1 / fps if fps > 0 else 1 / 30
    target_frame_time = 1 / force_rate if force_rate > 0 else base_frame_time

    if total_frames > 0:
        yieldable = int(total_frames / fps * force_rate) if force_rate else total_frames
        if select_every_nth:
            yieldable //= select_every_nth
        if frame_load_cap:
            yieldable = min(frame_load_cap, yieldable)
    else:
        yieldable = 0

    yield (width, height, fps, duration, total_frames, target_frame_time, yieldable,
           width, height, False)

    pbar = ProgressBar(yieldable)
    time_offset = target_frame_time
    total_count = 0
    total_evaluated = -1
    frames_added = 0
    prev_frame = None

    while cap.isOpened():
        if time_offset < target_frame_time:
            if not cap.grab():
                break
            time_offset += base_frame_time
        if time_offset < target_frame_time:
            continue
        time_offset -= target_frame_time
        total_count += 1
        if total_count <= skip_first_frames:
            continue
        total_evaluated += 1
        if total_evaluated % select_every_nth != 0:
            continue

        _, frame = cap.retrieve()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if prev_frame is not None:
            inp = yield prev_frame
            if inp is not None:
                return
        prev_frame = frame
        frames_added += 1
        pbar.update_absolute(frames_added, yieldable)
        if frame_load_cap > 0 and frames_added >= frame_load_cap:
            break

    if meta_batch is not None:
        meta_batch.inputs.pop(unique_id, None)
        meta_batch.has_closed_inputs = True
    if prev_frame is not None:
        yield prev_frame


# ---------------------------------------------------------------------------
# ffmpeg-based frame generator (preferred)
# ---------------------------------------------------------------------------

def ffmpeg_frame_generator(
    video: str,
    force_rate: float,
    frame_load_cap: int,
    start_time: float,
    custom_width: int,
    custom_height: int,
    downscale_ratio: int = 8,
    meta_batch=None,
    unique_id=None,
    **_kwargs,
):
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg not found.  Please install ffmpeg.")

    args_input = ["-i", video]
    args_probe = [ffmpeg_path] + args_input + ["-c", "copy", "-frames:v", "1", "-f", "null", "-"]

    try:
        probe = subprocess.run(args_probe, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "ffmpeg probe failed:\n" + exc.stderr.decode(*ENCODE_ARGS)
        ) from exc

    lines = probe.stderr.decode(*ENCODE_ARGS)

    # VP9 quirk: needs explicit decoder
    if "Video: vp9 " in lines:
        args_input = ["-c:v", "libvpx-vp9"] + args_input
        try:
            probe = subprocess.run(
                [ffmpeg_path] + args_input + ["-c", "copy", "-frames:v", "1", "-f", "null", "-"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "ffmpeg vp9 probe failed:\n" + exc.stderr.decode(*ENCODE_ARGS)
            ) from exc
        lines = probe.stderr.decode(*ENCODE_ARGS)

    size_base = None
    fps_base = 1.0
    alpha = False

    for line in lines.splitlines():
        m = re.search(r"^ *Stream .* Video.*, ([1-9]|\d{2,})x(\d+)", line)
        if m:
            size_base = [int(m.group(1)), int(m.group(2))]
            fps_m = re.search(r", ([\d.]+) fps", line)
            fps_base = float(fps_m.group(1)) if fps_m else 1.0
            alpha = bool(re.search(r"(yuva|rgba|bgra|gbra)", line))
            break

    if size_base is None:
        raise RuntimeError(
            "Failed to parse video info from ffmpeg output:\n" + lines
        )

    dur_m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+),", lines)
    duration = 0.0
    if dur_m:
        h, mn, s = map(float, dur_m.groups())
        duration = h * 3600 + mn * 60 + s

    # Seek args
    post_seek = []
    if start_time > 0:
        if start_time > 4:
            args_input = ["-ss", str(start_time - 4)] + args_input
            post_seek = ["-ss", "4"]
        else:
            post_seek = ["-ss", str(start_time)]

    args_all = [ffmpeg_path, "-v", "error", "-an"] + args_input + ["-pix_fmt", "rgba64le"] + post_seek

    vfilters = []
    if force_rate:
        vfilters.append(f"fps=fps={force_rate}")
    if custom_width or custom_height:
        size = target_size(size_base[0], size_base[1], custom_width, custom_height, downscale_ratio)
        ar = size[0] / size[1]
        if abs(size_base[0] * ar - size_base[1]) >= 1:
            vfilters.append(
                f"crop=if(gt({ar}\\,a)\\,iw\\,ih*{ar}):if(gt({ar}\\,a)\\,iw/{ar}\\,ih)"
            )
        vfilters.append(f"scale={size[0]}:{size[1]}")
    else:
        size = size_base

    if vfilters:
        args_all += ["-vf", ",".join(vfilters)]

    effective_fps = force_rate if force_rate else fps_base
    yieldable = effective_fps * duration
    if frame_load_cap > 0:
        args_all += ["-frames:v", str(frame_load_cap)]
        yieldable = min(yieldable, frame_load_cap)

    yield (
        size_base[0], size_base[1],
        fps_base, duration, fps_base * duration,
        1 / effective_fps,
        yieldable,
        size[0], size[1],
        alpha,
    )

    args_all += ["-f", "rawvideo", "-"]
    pbar = ProgressBar(yieldable)

    try:
        with subprocess.Popen(args_all, stdout=subprocess.PIPE) as proc:
            bpi = size[0] * size[1] * 8
            buf = bytearray(bpi)
            offset = 0
            prev_frame = None

            while True:
                chunk = proc.stdout.read(bpi - offset)  # type: ignore[union-attr]
                if chunk is None:
                    time.sleep(0.05)
                    continue
                if not chunk:
                    break
                buf[offset: offset + len(chunk)] = chunk
                offset += len(chunk)
                if offset == bpi:
                    if prev_frame is not None:
                        yield prev_frame
                        pbar.update(1)
                    frame_np = (
                        np.frombuffer(buf, dtype=np.dtype(np.uint16).newbyteorder("<"))
                        .reshape(size[1], size[0], 4)
                        .astype(np.float32) / (2 ** 16 - 1)
                    )
                    prev_frame = frame_np if alpha else frame_np[:, :, :3]
                    offset = 0
    except BrokenPipeError:
        stderr = proc.stderr.read().decode(*ENCODE_ARGS) if proc.stderr else ""  # type: ignore[union-attr]
        raise RuntimeError("ffmpeg pipe error:\n" + stderr)

    if meta_batch is not None:
        meta_batch.inputs.pop(unique_id, None)
        meta_batch.has_closed_inputs = True
    if prev_frame is not None:
        yield prev_frame


# ---------------------------------------------------------------------------
# cv2 generator with optional resize (default generator for load_video)
# ---------------------------------------------------------------------------

def resized_cv_frame_gen(custom_width: int, custom_height: int,
                         downscale_ratio: int, **kwargs):
    gen = cv_frame_generator(**kwargs)
    info = next(gen)
    width, height = info[0], info[1]
    frames_per_batch = (1920 * 1080 * 16) // (width * height) or 1
    if kwargs.get("meta_batch") is not None:
        frames_per_batch = min(frames_per_batch, kwargs["meta_batch"].frames_per_batch)

    if custom_width or custom_height or downscale_ratio is not None:
        new_size = target_size(width, height, custom_width, custom_height, downscale_ratio)
        yield (*info, new_size[0], new_size[1], False)
        if new_size != (width, height):
            def rescale(batch):
                s = torch.from_numpy(
                    np.fromiter(batch, np.dtype((np.float32, (height, width, 3))))
                ).movedim(-1, 1)
                s = common_upscale(s, new_size[0], new_size[1], "lanczos", "center")
                return s.movedim(1, -1).numpy()
            yield from itertools.chain.from_iterable(
                map(rescale, _batched(gen, frames_per_batch))
            )
            return
    else:
        yield (*info, info[0], info[1], False)
    yield from gen


def _batched(iterable, n: int):
    it = iter(iterable)
    while chunk := tuple(itertools.islice(it, n)):
        yield chunk


# ---------------------------------------------------------------------------
# VAE encode helper
# ---------------------------------------------------------------------------

def _batched_vae_encode(images, vae, frames_per_batch: int):
    for batch in _batched(images, frames_per_batch):
        image_batch = torch.from_numpy(np.array(batch))
        yield from vae.encode(image_batch).numpy()


# ---------------------------------------------------------------------------
# Core load_video function
# ---------------------------------------------------------------------------

def load_video(
    meta_batch=None,
    unique_id=None,
    memory_limit_mb: Optional[int] = None,
    vae=None,
    generator: Callable = resized_cv_frame_gen,
    format: str = "None",
    **kwargs,
) -> Tuple[Any, int, Any, Dict]:
    if "force_size" in kwargs:
        kwargs.pop("force_size")
        logger.warning("force_size has been removed; please reload the workflow.")

    fmt = get_format(format)
    kwargs["video"] = strip_path(kwargs["video"])

    downscale_ratio = (
        getattr(vae, "downscale_ratio", 8) if vae is not None
        else fmt.get("dim", (1,))[0]
    )

    if meta_batch is None or unique_id not in meta_batch.inputs:
        gen = generator(
            meta_batch=meta_batch,
            unique_id=unique_id,
            downscale_ratio=downscale_ratio,
            **kwargs,
        )
        (width, height, fps, duration,
         total_frames, target_frame_time,
         yieldable_frames, new_width, new_height, alpha) = next(gen)

        if meta_batch is not None:
            meta_batch.inputs[unique_id] = (
                gen, width, height, fps, duration,
                total_frames, target_frame_time,
                yieldable_frames, new_width, new_height, alpha,
            )
            if yieldable_frames:
                meta_batch.total_frames = min(meta_batch.total_frames, yieldable_frames)
    else:
        (gen, width, height, fps, duration,
         total_frames, target_frame_time,
         yieldable_frames, new_width, new_height, alpha) = meta_batch.inputs[unique_id]

    # Memory budget
    if memory_limit_mb is not None:
        memory_limit = memory_limit_mb * 2 ** 20
    else:
        try:
            memory_limit = (
                psutil.virtual_memory().available + psutil.swap_memory().free
            ) - 2 ** 27
        except Exception:
            logger.warning("Could not determine available memory; limit disabled.")
            memory_limit = BIGMAX

    if vae is not None:
        max_loadable = int(memory_limit // (width * height * 3 * (4 + 4 + 0.1)))
    else:
        max_loadable = int(memory_limit // (width * height * 3 * 0.1))

    if meta_batch is not None:
        if "frames" in fmt:
            div, mod = fmt["frames"][:2]
            if meta_batch.frames_per_batch % div != mod:
                err = (meta_batch.frames_per_batch - mod) % div
                suggested = meta_batch.frames_per_batch - err
                if err > div / 2:
                    suggested += div
                raise RuntimeError(
                    f"Frames per batch is incompatible with the selected format. Try {suggested}."
                )
        if meta_batch.frames_per_batch > max_loadable:
            raise RuntimeError(
                f"Meta batch is {meta_batch.frames_per_batch} frames "
                f"but only {max_loadable} fit in memory."
            )
        gen = itertools.islice(gen, meta_batch.frames_per_batch)
    else:
        original_gen = gen
        gen = itertools.islice(gen, max_loadable)

    frames_per_batch_vae = (1920 * 1080 * 16) // (width * height) or 1

    if vae is not None:
        gen = _batched_vae_encode(gen, vae, frames_per_batch_vae)
        vw = new_width // downscale_ratio
        vh = new_height // downscale_ratio
        channels = getattr(vae, "latent_channels", 4)
        images = torch.from_numpy(
            np.fromiter(gen, np.dtype((np.float32, (channels, vh, vw))))
        )
    else:
        images = torch.from_numpy(
            np.fromiter(gen, np.dtype((np.float32, (new_height, new_width, 4 if alpha else 3))))
        )

    if meta_batch is None:
        try:
            next(original_gen)
            raise RuntimeError(
                f"Memory limit hit after loading {len(images)} frames. Stopping execution."
            )
        except StopIteration:
            pass

    if len(images) == 0:
        raise RuntimeError("No frames were generated from the video.")

    if "frames" in fmt:
        div, mod = fmt["frames"][:2]
        if len(images) % div != mod:
            msg = f"Loaded {len(images)} frames, which is incompatible with the selected format."
            if len(fmt["frames"]) > 2 and fmt["frames"][2]:
                raise RuntimeError(msg)
            frames = (len(images) - mod) // div * div + mod
            images = images[:frames]

    start_time = kwargs.get(
        "start_time",
        kwargs.get("skip_first_frames", 0) * target_frame_time,
    )
    target_frame_time *= kwargs.get("select_every_nth", 1)

    audio = lazy_get_audio(
        kwargs["video"],
        start_time,
        kwargs.get("frame_load_cap", 0) * target_frame_time,
    )
    video_info = {
        "source_fps": fps,
        "source_frame_count": total_frames,
        "source_duration": duration,
        "source_width": width,
        "source_height": height,
        "loaded_fps": 1 / target_frame_time,
        "loaded_frame_count": len(images),
        "loaded_duration": len(images) * target_frame_time,
        "loaded_width": new_width,
        "loaded_height": new_height,
    }

    if vae is None:
        return images, len(images), audio, video_info
    return {"samples": images}, len(images), audio, video_info


# ---------------------------------------------------------------------------
# ComfyUI nodes
# ---------------------------------------------------------------------------

class LoadVideoUpload:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [
            f for f in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, f))
            and f.rsplit(".", 1)[-1].lower() in video_extensions
        ]
        return {
            "required": {
                "video": (sorted(files),),
                "force_rate": (floatOrInt, {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1, "disable": 0}),
                "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1}),
                "select_every_nth": ("INT", {"default": 1, "min": 1, "max": BIGMAX, "step": 1}),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "format": get_load_formats(),
            },
            "hidden": {"force_size": "STRING", "unique_id": "UNIQUE_ID"},
        }

    CATEGORY = "Long V2V"
    RETURN_TYPES = (imageOrLatent, "INT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("IMAGE", "frame_count", "audio", "video_info")
    FUNCTION = "load_video"

    def load_video(self, **kwargs):
        kwargs["video"] = folder_paths.get_annotated_filepath(strip_path(kwargs["video"]))
        return load_video(**kwargs)

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        return calculate_file_hash(folder_paths.get_annotated_filepath(video))

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        if not folder_paths.exists_annotated_filepath(video):
            return f"Invalid video file: {video}"
        return True


class LoadVideoPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("STRING", {"placeholder": "X://path/to/video.mp4",
                                     "vhs_path_extensions": video_extensions}),
                "force_rate": (floatOrInt, {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1, "disable": 0}),
                "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1}),
                "select_every_nth": ("INT", {"default": 1, "min": 1, "max": BIGMAX, "step": 1}),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "format": get_load_formats(),
            },
            "hidden": {"force_size": "STRING", "unique_id": "UNIQUE_ID"},
        }

    CATEGORY = "Long V2V"
    RETURN_TYPES = (imageOrLatent, "INT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("IMAGE", "frame_count", "audio", "video_info")
    FUNCTION = "load_video"

    def load_video(self, **kwargs):
        if not kwargs.get("video") or validate_path(kwargs["video"]) is not True:
            raise ValueError(f"Not a valid video path: {kwargs.get('video')}")
        if is_url(kwargs["video"]):
            kwargs["video"] = try_download_video(kwargs["video"]) or kwargs["video"]
        return load_video(**kwargs)

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        return hash_path(video)

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        return validate_path(video, allow_none=True)


class LoadVideoFFmpegUpload:
    @classmethod
    def INPUT_TYPES(cls):
        input_dir = folder_paths.get_input_directory()
        files = [
            f for f in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, f))
            and f.rsplit(".", 1)[-1].lower() in video_extensions
        ]
        return {
            "required": {
                "video": (sorted(files),),
                "force_rate": (floatOrInt, {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1, "disable": 0}),
                "start_time": ("FLOAT", {"default": 0, "min": 0, "max": BIGMAX, "step": 0.001,
                                         "widgetType": "VHSTIMESTAMP"}),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "format": get_load_formats(),
            },
            "hidden": {"force_size": "STRING", "unique_id": "UNIQUE_ID"},
        }

    CATEGORY = "Long V2V"
    RETURN_TYPES = (imageOrLatent, "MASK", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("IMAGE", "mask", "audio", "video_info")
    FUNCTION = "load_video"

    def load_video(self, **kwargs):
        kwargs["video"] = folder_paths.get_annotated_filepath(strip_path(kwargs["video"]))
        image, _, audio, video_info = load_video(**kwargs, generator=ffmpeg_frame_generator)
        if isinstance(image, dict):
            return image, None, audio, video_info
        if image.size(3) == 4:
            return image[:, :, :, :3], 1 - image[:, :, :, 3], audio, video_info
        return image, torch.zeros(image.size(0), 64, 64), audio, video_info

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        return calculate_file_hash(folder_paths.get_annotated_filepath(video))

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        if not folder_paths.exists_annotated_filepath(video):
            return f"Invalid video file: {video}"
        return True


class LoadVideoFFmpegPath:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("STRING", {"placeholder": "X://path/to/video.mp4",
                                     "vhs_path_extensions": video_extensions}),
                "force_rate": (floatOrInt, {"default": 0, "min": 0, "max": 60, "step": 1, "disable": 0}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "disable": 0}),
                "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": BIGMAX, "step": 1, "disable": 0}),
                "start_time": ("FLOAT", {"default": 0, "min": 0, "max": BIGMAX, "step": 0.001,
                                         "widgetType": "VHSTIMESTAMP"}),
            },
            "optional": {
                "meta_batch": ("VHS_BatchManager",),
                "vae": ("VAE",),
                "format": get_load_formats(),
            },
            "hidden": {"force_size": "STRING", "unique_id": "UNIQUE_ID"},
        }

    CATEGORY = "Long V2V"
    RETURN_TYPES = (imageOrLatent, "MASK", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("IMAGE", "mask", "audio", "video_info")
    FUNCTION = "load_video"

    def load_video(self, **kwargs):
        if not kwargs.get("video") or validate_path(kwargs["video"]) is not True:
            raise ValueError(f"Not a valid video path: {kwargs.get('video')}")
        if is_url(kwargs["video"]):
            kwargs["video"] = try_download_video(kwargs["video"]) or kwargs["video"]
        image, _, audio, video_info = load_video(**kwargs, generator=ffmpeg_frame_generator)
        if isinstance(image, dict):
            return image, None, audio, video_info
        if image.size(3) == 4:
            return image[:, :, :, :3], 1 - image[:, :, :, 3], audio, video_info
        return image, torch.zeros(image.size(0), 64, 64), audio, video_info

    @classmethod
    def IS_CHANGED(cls, video, **kwargs):
        return hash_path(video)

    @classmethod
    def VALIDATE_INPUTS(cls, video):
        return validate_path(video, allow_none=True)


class LoadImagePath:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("STRING", {"placeholder": "X://path/to/image.png",
                                     "vhs_path_extensions": list(FolderOfImages.IMG_EXTENSIONS)}),
                "custom_width": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "step": 8, "disable": 0}),
                "custom_height": ("INT", {"default": 0, "min": 0, "max": DIMMAX, "step": 8, "disable": 0}),
            },
            "optional": {"vae": ("VAE",)},
            "hidden": {"force_size": "STRING"},
        }

    CATEGORY = "Long V2V"
    RETURN_TYPES = (imageOrLatent, "MASK")
    RETURN_NAMES = ("IMAGE", "mask")
    FUNCTION = "load_image"

    def load_image(self, **kwargs):
        if not kwargs.get("image") or validate_path(kwargs["image"]) is not True:
            raise ValueError(f"Not a valid image path: {kwargs.get('image')}")
        kwargs.update({"video": kwargs.pop("image"), "force_rate": 0,
                       "frame_load_cap": 0, "start_time": 0})
        image, _, _, _ = load_video(**kwargs, generator=ffmpeg_frame_generator)
        if isinstance(image, dict):
            return image, None
        if image.size(3) == 4:
            return image[:, :, :, :3], 1 - image[:, :, :, 3]
        return image, torch.zeros(image.size(0), 64, 64)

    @classmethod
    def IS_CHANGED(cls, image, **kwargs):
        return hash_path(image)

    @classmethod
    def VALIDATE_INPUTS(cls, image):
        return validate_path(image, allow_none=True)


class LoadVideoSingleton:
    """
    Loads a single video file into a tensor using Decord.
    Includes aggressive GC between executions to prevent VRAM/RAM leaks.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"forceInput": True}),
                "frame_limit": ("INT", {"default": 0, "min": 0}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("images", "frame_count", "fps")
    FUNCTION = "load_video_safe"
    CATEGORY = "Long V2V/Loaders"

    def load_video_safe(self, video_path: str, frame_limit: int):
        comfy.model_management.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        try:
            import decord
            decord.bridge.set_bridge("torch")
            vr = decord.VideoReader(video_path)

            total = len(vr)
            if frame_limit > 0:
                total = min(total, frame_limit)

            sample = vr[0]
            if sample.ndim != 3:
                raise RuntimeError(f"Unexpected frame shape: {sample.shape}")

            est_gb = (sample.shape[1] * sample.shape[2] * 3 * 4 * total) / (1024 ** 3)
            logger.info(f"[LoadVideoSingleton] ~{est_gb:.2f} GB for {total} frames")

            tensor_batch = vr.get_batch(list(range(total)))
            images = tensor_batch.float().div_(255.0)
            fps = int(round(vr.get_avg_fps()))

            del sample, tensor_batch, vr
            gc.collect()

        except ImportError:
            raise RuntimeError(
                "decord is required for LoadVideoSingleton.  "
                "Install it with: pip install decord"
            )

        return images, total, fps


