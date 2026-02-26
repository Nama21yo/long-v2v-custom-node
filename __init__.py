"""
ComfyUI-LongV2V
===============
Long-form video-to-video processing custom nodes for ComfyUI.

Provides frame-by-frame video processing with automatic batch progression,
video merging with intelligent overlap trimming, and optional LPIPS-based
quality analysis tooling.

Built on top of ComfyUI-VideoHelperSuite's video loading utilities.
"""

from .frame_processor_node import FrameByFrameVideoProcessor
from .video_merger_node import VideoMerger
from .lpips_analyzer import LPIPSAnalyzer
from .quality_visualizer import QualityVisualizer
from . import documentation

NODE_CLASS_MAPPINGS = {
    "VHS_FrameByFrameProcessor": FrameByFrameVideoProcessor,
    "VHS_VideoMerger": VideoMerger,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VHS_FrameByFrameProcessor": "Frame-by-Frame Video Processor",
    "VHS_VideoMerger": "Video Merger",
}

documentation.format_descriptions(NODE_CLASS_MAPPINGS)

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "LPIPSAnalyzer",
    "QualityVisualizer",
]
