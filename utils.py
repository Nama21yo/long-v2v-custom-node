"""
Utility helpers shared across Long-V2V nodes.

Most of the video path, hashing, and ffmpeg-detection logic here is adapted
from ComfyUI-VideoHelperSuite (MIT licence, Kosinkadink et al.).
"""

import hashlib
import os
import re
import shutil
import subprocess
import time
import functools
from collections.abc import Mapping
from typing import Iterable, Optional, Any, Union

import torch
from torch import Tensor

from .logger import logger
import folder_paths

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BIGMIN = -(2 ** 53 - 1)
BIGMAX = 2 ** 53 - 1
DIMMAX = 8192

ENCODE_ARGS = ("utf-8", "backslashreplace")


# ---------------------------------------------------------------------------
# Multi-input type helpers (mirrors VHS pattern)
# ---------------------------------------------------------------------------

class MultiInput(str):
    """String subclass that allows ComfyUI to accept multiple socket types."""

    allowed_types: Any

    def __new__(cls, string, allowed_types: Any = "*"):
        res = super().__new__(cls, string)
        res.allowed_types = allowed_types
        return res

    def __ne__(self, other):
        if self.allowed_types == "*" or other == "*":
            return False
        return other not in self.allowed_types


imageOrLatent = MultiInput("IMAGE", ["IMAGE", "LATENT"])
floatOrInt = MultiInput("FLOAT", ["FLOAT", "INT"])


# ---------------------------------------------------------------------------
# ContainsAll dict – used as a permissive INPUT_TYPES fallback
# ---------------------------------------------------------------------------

class ContainsAll(dict):
    def __contains__(self, other):
        return True

    def __getitem__(self, key):
        return super().get(key, (None, {}))


# ---------------------------------------------------------------------------
# FFmpeg path detection
# ---------------------------------------------------------------------------

def _ffmpeg_suitability(path: str) -> int:
    """Score an ffmpeg binary by the codecs it supports."""
    try:
        version = subprocess.run(
            [path, "-version"], check=True, capture_output=True
        ).stdout.decode(*ENCODE_ARGS)
    except Exception:
        return 0

    score = 0
    for criterion, points in [
        ("libvpx", 20), ("264", 10), ("265", 3),
        ("svtav1", 5), ("libopus", 1),
    ]:
        if criterion in version:
            score += points

    idx = version.find("2000-2")
    if idx >= 0:
        year_str = version[idx + 6: idx + 9]
        if year_str.isnumeric():
            score += int(year_str)

    return score


def _find_ffmpeg() -> Optional[str]:
    if "VHS_FORCE_FFMPEG_PATH" in os.environ:
        return os.environ["VHS_FORCE_FFMPEG_PATH"]

    candidates: list[str] = []

    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        candidates.append(get_ffmpeg_exe())
        if "VHS_USE_IMAGEIO_FFMPEG" in os.environ:
            return candidates[0]
    except Exception:
        if "VHS_USE_IMAGEIO_FFMPEG" in os.environ:
            raise
        logger.warning("imageio_ffmpeg not available; falling back to system ffmpeg")

    system = shutil.which("ffmpeg")
    if system:
        candidates.append(system)
    for name in ("ffmpeg", "ffmpeg.exe"):
        if os.path.isfile(name):
            candidates.append(os.path.abspath(name))

    if not candidates:
        logger.error("No ffmpeg binary found. Video nodes will not work.")
        return None
    if len(candidates) == 1:
        return candidates[0]
    return max(candidates, key=_ffmpeg_suitability)


ffmpeg_path: Optional[str] = _find_ffmpeg()

# gifski / yt-dlp (optional)
gifski_path = (
    os.environ.get("VHS_GIFSKI")
    or os.environ.get("JOV_GIFSKI")
    or shutil.which("gifski")
)
ytdl_path = (
    os.environ.get("VHS_YTDL")
    or shutil.which("yt-dlp")
    or shutil.which("youtube-dl")
)


# ---------------------------------------------------------------------------
# URL / download helpers
# ---------------------------------------------------------------------------

def is_url(url: str) -> bool:
    return url.split("://")[0] in ("http", "https")


_download_history: dict[str, str] = {}


def try_download_video(url: str) -> Optional[str]:
    if ytdl_path is None:
        return None
    if url in _download_history:
        return _download_history[url]
    os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
    try:
        res = subprocess.run(
            [ytdl_path, "--print", "after_move:filepath",
             "-P", folder_paths.get_temp_directory(), url],
            capture_output=True, check=True,
        )
        file_path = res.stdout.decode(*ENCODE_ARGS).strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "yt-dlp download failed:\n" + exc.stderr.decode(*ENCODE_ARGS)
        ) from exc
    _download_history[url] = file_path
    return file_path


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def strip_path(path: str) -> str:
    path = path.strip()
    if path.startswith('"'):
        path = path[1:]
    if path.endswith('"'):
        path = path[:-1]
    return path


def is_safe_path(path: str, strict: bool = False) -> bool:
    if "VHS_STRICT_PATHS" not in os.environ and not strict:
        return True
    basedir = os.path.abspath(".")
    try:
        common = os.path.commonpath([basedir, path])
    except Exception:
        return False
    return common == basedir


def validate_path(
    path: Optional[str],
    allow_none: bool = False,
    allow_url: bool = True,
) -> Union[bool, str]:
    if path is None:
        return allow_none
    if is_url(path):
        if not allow_url:
            return "URLs are not supported for this path"
        return is_safe_path(path)
    if not os.path.isfile(strip_path(path)):
        return f"Invalid file path: {path}"
    return is_safe_path(path)


def validate_sequence(path: str) -> bool:
    directory, filename = os.path.split(path)
    if not os.path.isdir(directory):
        return False
    match = re.search(r"%0?\d+d", filename)
    if not match:
        return False
    seq = match.group()
    pattern = r"\d+" if seq == "%d" else r"\d{%s}" % seq[1:-1]
    matcher = re.compile(re.sub(r"%0?\d+d", pattern, filename))
    return any(matcher.fullmatch(f) for f in os.listdir(directory))


# ---------------------------------------------------------------------------
# File hashing
# ---------------------------------------------------------------------------

def calculate_file_hash(filename: str, hash_every_n: int = 1) -> str:
    h = hashlib.sha256()
    h.update(filename.encode())
    h.update(str(os.path.getmtime(filename)).encode())
    return h.hexdigest()


def hash_path(path: Optional[str]) -> str:
    if path is None:
        return "input"
    if is_url(path):
        return "url"
    if not os.path.isfile(strip_path(path)):
        return "DNE"
    return calculate_file_hash(strip_path(path))


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def get_sorted_dir_files_from_directory(
    directory: str,
    skip_first_images: int = 0,
    select_every_nth: int = 1,
    extensions: Optional[Iterable[str]] = None,
) -> list[str]:
    directory = strip_path(directory)
    files = sorted(
        f for f in (
            os.path.join(directory, x) for x in os.listdir(directory)
        )
        if os.path.isfile(f)
    )
    if extensions is not None:
        ext_set = {e.lower() for e in extensions}
        files = [f for f in files if ("." + f.rsplit(".", 1)[-1]).lower() in ext_set]
    return files[skip_first_images::select_every_nth]


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------

def get_audio(
    file: str,
    start_time: float = 0,
    duration: float = 0,
) -> dict:
    if ffmpeg_path is None:
        raise RuntimeError("ffmpeg is required to extract audio")
    args = [ffmpeg_path, "-i", file]
    if start_time > 0:
        args += ["-ss", str(start_time)]
    if duration > 0:
        args += ["-t", str(duration)]
    try:
        res = subprocess.run(
            args + ["-f", "f32le", "-"],
            capture_output=True, check=True,
        )
        audio = torch.frombuffer(bytearray(res.stdout), dtype=torch.float32)
        match = re.search(r", (\d+) Hz, (\w+), ", res.stderr.decode(*ENCODE_ARGS))
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Failed to extract audio from {file}:\n"
            + exc.stderr.decode(*ENCODE_ARGS)
        ) from exc

    if match:
        ar = int(match.group(1))
        ac = {"mono": 1, "stereo": 2}.get(match.group(2), 2)
    else:
        ar, ac = 44100, 2

    audio = audio.reshape((-1, ac)).transpose(0, 1).unsqueeze(0)
    return {"waveform": audio, "sample_rate": ar}


class LazyAudioMap(Mapping):
    """Defers ffmpeg audio extraction until the dict is actually accessed."""

    def __init__(self, file: str, start_time: float, duration: float):
        self.file = file
        self.start_time = start_time
        self.duration = duration
        self._dict: Optional[dict] = None

    def _load(self):
        if self._dict is None:
            self._dict = get_audio(self.file, self.start_time, self.duration)

    def __getitem__(self, key):
        self._load()
        return self._dict[key]  # type: ignore[index]

    def __iter__(self):
        self._load()
        return iter(self._dict)  # type: ignore[arg-type]

    def __len__(self):
        self._load()
        return len(self._dict)  # type: ignore[arg-type]


def lazy_get_audio(
    file: str,
    start_time: float = 0,
    duration: float = 0,
    **_kwargs,
) -> LazyAudioMap:
    return LazyAudioMap(file, start_time, duration)


# ---------------------------------------------------------------------------
# Workflow re-queue helpers
# ---------------------------------------------------------------------------

def requeue_workflow_unchecked() -> None:
    """
    Re-queue the currently running workflow prompt so the next batch executes
    automatically.  Requires ComfyUI's server module to be importable.
    """
    try:
        import server as _server
        import uuid as _uuid

        prompt_queue = _server.PromptServer.instance.prompt_queue
        currently_running = prompt_queue.currently_running
        value = next(iter(currently_running.values()))

        if len(value) == 6:
            _, prompt_id, prompt, extra_data, outputs_to_execute, sensitive = value
        else:
            _, prompt_id, prompt, extra_data, outputs_to_execute = value
            sensitive = {}

        prompt = prompt.copy()
        for uid in prompt:
            if prompt[uid].get("class_type") == "VHS_BatchManager":
                prompt[uid]["inputs"]["requeue"] = (
                    prompt[uid]["inputs"].get("requeue", 0) + 1
                )

        number = -_server.PromptServer.instance.number
        _server.PromptServer.instance.number += 1
        new_id = str(_uuid.uuid4())
        prompt_queue.put((number, new_id, prompt, extra_data, outputs_to_execute, sensitive))

    except Exception as exc:
        logger.warning(f"requeue_workflow_unchecked failed: {exc}")


# ---------------------------------------------------------------------------
# Miscellaneous index / tensor helpers
# ---------------------------------------------------------------------------

def validate_index(
    index: int,
    length: int = 0,
    is_range: bool = False,
    allow_negative: bool = False,
    allow_missing: bool = False,
) -> int:
    if is_range:
        return index
    if length > 0 and index > length - 1 and not allow_missing:
        raise IndexError(f"Index {index!r} out of range for {length} item(s).")
    if index < 0:
        if not allow_negative:
            raise IndexError(f"Negative index not allowed: {index!r}")
        conv = length + index
        if conv < 0 and not allow_missing:
            raise IndexError(f"Converted index {conv!r} out of range.")
        index = conv
    return index


def select_indexes(
    input_obj: Union[Tensor, list],
    idxs: list,
) -> Union[Tensor, list]:
    if isinstance(input_obj, Tensor):
        return input_obj[idxs]
    return [input_obj[i] for i in idxs]


def merge_filter_args(args: list, ftype: str = "-vf") -> None:
    """Collapse multiple -vf / -af arguments into one comma-joined filter."""
    try:
        start = args.index(ftype) + 1
        idx = start
        while True:
            idx = args.index(ftype, idx)
            args[start] += "," + args[idx + 1]
            args.pop(idx)
            args.pop(idx)
    except ValueError:
        pass


def cached(duration: float):
    """Simple time-based cache decorator."""
    def dec(f):
        cached_ret = None
        cache_time = 0.0

        def cached_func():
            nonlocal cache_time, cached_ret
            if time.time() > cache_time + duration or cached_ret is None:
                cache_time = time.time()
                cached_ret = f()
            return cached_ret

        return functools.update_wrapper(cached_func, f)

    return dec

