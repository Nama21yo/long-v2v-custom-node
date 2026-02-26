"""
Node description strings for Long-V2V nodes.
Descriptions are attached to node classes at import time.
"""

from .logger import logger


DESCRIPTIONS = {
    "VHS_FrameByFrameProcessor": [
        "Frame-by-Frame Video Processor",
        "Process videos frame-by-frame with automatic batch progression",
        {
            "Inputs": {
                "video_path": "Path to the video file to process",
                "frames_per_batch": "Number of frames to process in each execution",
                "force_rate": "Force a specific frame rate (0 = use source rate)",
                "custom_width": "Custom width for output frames (0 = keep original)",
                "custom_height": "Custom height for output frames (0 = keep original)",
                "auto_continue": "Automatically queue next batch when current completes",
                "vae": "(optional) VAE to encode frames as latents",
                "reset_counter": "Reset frame counter to start from beginning",
            },
            "Outputs": {
                "frames": "Current batch of frames as IMAGE (N, H, W, 3)",
                "latents": "Current batch encoded as LATENT when VAE is connected",
                "batch_frame_count": "Actual number of frames in this batch",
                "current_frame_index": "Index of the first frame in the batch",
                "batch_count": "1-based batch number",
                "frames_remaining": "Frames left after this batch",
                "is_complete": "True when all frames have been processed",
                "video_info": "VHS_VIDEOINFO dict with fps, dimensions, duration",
                "audio": "Lazy-loaded AUDIO from the source video",
            },
        },
    ],
    "VHS_VideoMerger": [
        "Video Merger",
        "Merge multiple video chunks from a directory into a single video",
        {
            "Description": [
                "Concatenates MP4 chunks found in a folder (sorted alphabetically).",
                "Supports overlap trimming to remove duplicate frames from adjacent chunks.",
                "Optionally muxes an external audio track onto the result.",
            ],
            "Inputs": {
                "folder_path": (
                    "Relative path to the chunk folder "
                    "(relative to the ComfyUI output directory)"
                ),
                "output_filename": "Base name for the merged video (no extension)",
                "fps": "Frame rate for timestamp calculations",
                "chunk_size": "Frames per chunk (used for trim math)",
                "overlap_frames": (
                    "Total overlapping frames between chunks. "
                    "Half removed from each adjacent clip end/start."
                ),
                "audio_source": "(optional) Path to an audio file to mux in",
                "save_output": "True = output dir, False = temp dir",
            },
            "Outputs": {
                "merged_video_path": "Absolute path to the merged video",
                "filenames": "VHS_FILENAMES tuple for downstream nodes",
            },
        },
    ],
}


def format_descriptions(node_class_mappings: dict) -> None:
    """Attach DESCRIPTION attribute to each registered node class."""
    for node_name, node_cls in node_class_mappings.items():
        desc = DESCRIPTIONS.get(node_name)
        if desc is not None:
            try:
                node_cls.DESCRIPTION = desc
            except Exception as exc:
                logger.warning(f"Could not set description for {node_name}: {exc}")
