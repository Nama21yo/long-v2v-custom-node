from .logger import logger


def short_desc(desc: str) -> str:
    return desc


DESCRIPTIONS = {
    "VHS_FrameByFrameProcessor": [
        "Frame-by-Frame Video Processor",
        short_desc("Process videos frame-by-frame with automatic batch progression"),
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
                "frames": "The current batch of frames as images",
                "latents": "The current batch of frames as latents (if VAE provided)",
                "batch_frame_count": "Actual number of frames delivered in this batch",
                "current_frame_index": "Index of the first frame in current batch",
                "batch_count": "Current batch number (starts at 1)",
                "frames_remaining": "Number of frames left to process",
                "is_complete": "Boolean indicating if all frames processed",
                "video_info": "Information about the video",
                "audio": "Audio from the video",
            },
        },
    ],
    "VHS_VideoMerger": [
        "Video Merger",
        short_desc("Merge multiple video files from a directory with intelligent trimming"),
        {
            "Description": [
                "Combines multiple video chunks into a single video file",
                "Supports trimming to remove overlap between chunks",
                "Can add an audio track from an external source",
            ],
            "Inputs": {
                "folder_path": "Relative path to folder containing MP4 files (relative to output directory)",
                "output_filename": "Name for the merged video (without .mp4 extension)",
                "fps": "Frame rate used for trimming calculations",
                "chunk_size": "Original size of each video chunk in frames",
                "overlap_frames": "Total overlapping frames between chunks",
                "audio_source": "(optional) Path to audio file to add to merged video",
                "save_output": "(optional) Save to output directory (False = temp directory)",
            },
            "Outputs": {
                "merged_video_path": "Full path to the merged video file",
                "filenames": "VHS_FILENAMES object for compatibility with other nodes",
            },
        },
    ],
}


def format_descriptions(node_class_mappings):
    for node_name, node_cls in node_class_mappings.items():
        description = DESCRIPTIONS.get(node_name)
        if description is not None:
            try:
                node_cls.DESCRIPTION = description
            except Exception as exc:
                logger.warning(f"Failed to set description for {node_name}: {exc}")
