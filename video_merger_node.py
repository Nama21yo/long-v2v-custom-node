"""
Video Merger node for Long-V2V.

Merges a directory of video chunks produced by FrameByFrameVideoProcessor
into a single video file, with optional overlap trimming and audio muxing.
"""

import glob
import os
import subprocess
from typing import Optional, Tuple

import folder_paths
from .utils import ENCODE_ARGS, ffmpeg_path, strip_path, validate_path


class VideoMerger:
    """
    Combine multiple MP4 chunks from a folder into one video.

    Overlap trimming
    ----------------
    When overlap_frames > 0 the overlap is split evenly:
      - half cut from the END of chunk A
      - half cut from the START of chunk B
    This removes duplicate / blended frames that arise from sliding-window
    V2V workflows.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": (
                    "STRING",
                    {
                        "default": "longform_cache_processed/my_project",
                        "placeholder": "output/my_project",
                        "tooltip": (
                            "Relative path to folder containing MP4 files "
                            "(relative to the ComfyUI output directory)"
                        ),
                    },
                ),
                "output_filename": (
                    "STRING",
                    {
                        "default": "merged_video",
                        "tooltip": "Name for the merged video (without .mp4 extension)",
                    },
                ),
                "fps": (
                    "INT",
                    {
                        "default": 30,
                        "min": 1,
                        "max": 120,
                        "step": 1,
                        "tooltip": "Frame rate used for trimming timestamp calculations",
                    },
                ),
                "chunk_size": (
                    "INT",
                    {
                        "default": 60,
                        "min": 1,
                        "max": 1000,
                        "step": 1,
                        "tooltip": "Number of frames in each processed chunk",
                    },
                ),
                "overlap_frames": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "tooltip": (
                            "Total overlapping frames between adjacent chunks. "
                            "Split evenly: half cut from end of clip A, "
                            "half cut from start of clip B."
                        ),
                    },
                ),
            },
            "optional": {
                "audio_source": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "input/original_audio.mp4",
                        "tooltip": "Path to audio file to add (leave empty for silent output)",
                    },
                ),
                "save_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "True = save to output dir, False = save to temp dir",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "VHS_FILENAMES")
    RETURN_NAMES = ("merged_video_path", "filenames")
    FUNCTION = "merge_videos"
    CATEGORY = "Long V2V"
    OUTPUT_NODE = True

    # ------------------------------------------------------------------
    # Main execution
    # ------------------------------------------------------------------

    def merge_videos(
        self,
        folder_path: str,
        output_filename: str,
        fps: int = 30,
        chunk_size: int = 60,
        overlap_frames: int = 0,
        audio_source: str = "",
        save_output: bool = True,
    ) -> Tuple[str, Tuple]:

        if ffmpeg_path is None:
            raise RuntimeError(
                "FFmpeg is required by Video Merger. "
                "Please install FFmpeg and make sure it is on your PATH."
            )

        output_dir = (
            folder_paths.get_output_directory()
            if save_output
            else folder_paths.get_temp_directory()
        )

        folder_path = strip_path(folder_path)
        input_dir = os.path.join(output_dir, folder_path)

        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"Folder not found: {input_dir}")

        files = sorted(glob.glob(os.path.join(input_dir, "*.mp4")))
        if not files:
            raise FileNotFoundError(f"No MP4 files found in: {input_dir}")

        print(f"[VideoMerger] Found {len(files)} chunk(s) to merge")

        temp_video  = os.path.join(output_dir, f"{output_filename}_temp.mp4")
        final_video = os.path.join(output_dir, f"{output_filename}.mp4")
        list_file   = os.path.join(input_dir, "_concat_list.txt")

        self._write_concat_list(files, list_file, fps, chunk_size, overlap_frames)
        self._run_concat(list_file, temp_video)

        resolved_audio = self._resolve_audio(audio_source)
        if resolved_audio:
            print(f"[VideoMerger] Muxing audio from: {resolved_audio}")
            self._mux_audio(temp_video, resolved_audio, final_video)
        else:
            if audio_source.strip():
                print("[VideoMerger] Audio file not found; saving without audio")
            if os.path.exists(final_video):
                os.remove(final_video)
            os.rename(temp_video, final_video)

        # Clean up temporary files
        for path in (list_file, temp_video):
            if os.path.exists(path) and path != final_video:
                try:
                    os.remove(path)
                except OSError:
                    pass

        print(f"[VideoMerger] Done: {final_video}")
        return final_video, (save_output, [final_video])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_concat_list(
        self,
        files: list,
        list_file: str,
        fps: int,
        chunk_size: int,
        overlap_frames: int,
    ) -> None:
        """
        Generate an FFmpeg concat-demuxer file.

        For N chunks with overlap O the plan is:
          chunk 0  : play from frame 0      to frame (chunk_size - O/2)
          chunk 1+ : play from frame O/2    to frame (chunk_size - O/2)
          last     : play from frame O/2    to end
        """
        half = int(overlap_frames / 2)
        if overlap_frames:
            print(
                f"[VideoMerger] Overlap trimming: removing {half} frames "
                f"from each side of every seam"
            )

        with open(list_file, "w", encoding="utf-8") as f:
            for i, fpath in enumerate(files):
                abs_path = os.path.abspath(fpath).replace("\\", "/")
                # Escape single quotes for the concat demuxer
                abs_path = abs_path.replace("'", "'\\''")

                f.write(f"file '{abs_path}'\n")

                start_cut = half if i > 0 else 0

                if start_cut > 0:
                    f.write(f"inpoint {start_cut / fps:.3f}\n")

                if i < len(files) - 1:
                    play_frames = chunk_size - start_cut - half
                    f.write(f"duration {play_frames / fps:.3f}\n")

    def _run_concat(self, list_file: str, output_path: str) -> None:
        cmd = [
            ffmpeg_path, "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            output_path,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.decode(*ENCODE_ARGS) if exc.stderr else "Unknown error"
            raise RuntimeError(f"FFmpeg concat failed:\n{err}") from exc

    def _mux_audio(self, video: str, audio: str, output: str) -> None:
        cmd = [
            ffmpeg_path, "-y", "-v", "error",
            "-i", video,
            "-i", audio,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            output,
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            err = exc.stderr.decode(*ENCODE_ARGS) if exc.stderr else "Unknown error"
            raise RuntimeError(f"FFmpeg audio mux failed:\n{err}") from exc

    def _resolve_audio(self, audio_source: str) -> Optional[str]:
        if not audio_source or not audio_source.strip():
            return None
        path = strip_path(audio_source)
        if os.path.exists(path):
            return path
        for base_dir in (
            folder_paths.get_input_directory(),
            folder_paths.get_output_directory(),
        ):
            candidate = os.path.join(base_dir, os.path.basename(path))
            if os.path.exists(candidate):
                return candidate
            candidate2 = os.path.join(base_dir, path)
            if os.path.exists(candidate2):
                return candidate2
        return None
