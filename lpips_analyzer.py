"""
LPIPS Video Quality Analyzer
=============================
Measures perceptual similarity between video frames using the LPIPS deep-
learning metric.  Used for detecting visual discontinuities, temporal drift,
and transition quality in long-form V2V outputs.

This module is a standalone utility; it does not register ComfyUI nodes.
Import LPIPSAnalyzer directly from Python or use it via QualityVisualizer.
"""

import io
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from .logger import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SeamAnalysis:
    """Results from analysing a single transition between two video chunks."""

    seam_index: int
    lpips_score: Optional[float]
    file_a: str
    file_b: str
    frame_a_timestamp: float
    frame_b_timestamp: float
    quality_rating: str  # 'excellent' | 'good' | 'noticeable' | 'poor' | 'unknown'

    def __post_init__(self) -> None:
        if self.quality_rating not in ("", "unknown") or self.lpips_score is None:
            return
        s = self.lpips_score
        if s < 0.05:
            self.quality_rating = "excellent"
        elif s < 0.1:
            self.quality_rating = "good"
        elif s < 0.3:
            self.quality_rating = "noticeable"
        else:
            self.quality_rating = "poor"


@dataclass
class DriftAnalysis:
    """Results from measuring temporal drift in a single video."""

    frame_numbers: List[int]
    lpips_scores: List[float]
    reference_frame_index: int
    max_drift: float
    mean_drift: float
    drift_trend: str  # 'stable' | 'gradual' | 'sudden'

    def __post_init__(self) -> None:
        if self.drift_trend:
            return
        self.drift_trend = _classify_drift(self.lpips_scores)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classify_drift(scores: List[float]) -> str:
    if len(scores) < 3:
        return "stable"
    diffs = [abs(scores[i + 1] - scores[i]) for i in range(len(scores) - 1)]
    if max(diffs) > 0.2:
        return "sudden"
    if float(np.mean(diffs)) > 0.05:
        return "gradual"
    return "stable"


# ---------------------------------------------------------------------------
# Main analyser class
# ---------------------------------------------------------------------------

class LPIPSAnalyzer:
    """
    Perceptual video quality analyser using the LPIPS metric.

    Parameters
    ----------
    network : str
        Neural network backbone.  'alex' is fastest, 'vgg' is most precise.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(self, network: str = "alex", device: str = "cpu") -> None:
        try:
            import lpips as _lpips
            self.loss_fn = _lpips.LPIPS(net=network).to(device)
            self.loss_fn.eval()
        except ImportError:
            raise ImportError(
                "lpips is required for LPIPSAnalyzer.  "
                "Install it with: pip install lpips"
            )
        self.device = device

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_seams(
        self,
        video_files: List[str],
        overlap_frames: int = 30,
        ffmpeg_path: str = "ffmpeg",
    ) -> List[SeamAnalysis]:
        """
        Analyse transition quality for every consecutive pair of video files.

        Parameters
        ----------
        video_files : list of str
            Ordered list of video chunk paths.
        overlap_frames : int
            Number of overlapping frames used to locate the seam timestamps.
        ffmpeg_path : str
            Path to the ffmpeg binary.

        Returns
        -------
        list of SeamAnalysis
        """
        if len(video_files) < 2:
            return []

        results: List[SeamAnalysis] = []

        for i in range(len(video_files) - 1):
            fa, fb = video_files[i], video_files[i + 1]

            dur_a = self._duration(fa, ffmpeg_path)
            fps_a = self._framerate(fa, ffmpeg_path)
            fps_b = self._framerate(fb, ffmpeg_path)

            if dur_a <= 0.05:
                logger.warning(
                    f"[LPIPSAnalyzer] Very short video ({dur_a:.4f}s) for seam: {fa}"
                )
                ts_a = 0.0
            else:
                overlap_s = overlap_frames / fps_a if fps_a else 0.0
                ts_a = max(0.0, dur_a - max(0.05, overlap_s))

            overlap_s_b = overlap_frames / fps_b if fps_b else 0.0
            ts_b = min(overlap_s_b, 0.05) if overlap_s_b else 0.0

            frame_a = self._extract_frame(fa, ts_a, ffmpeg_path)
            frame_b = self._extract_frame(fb, ts_b, ffmpeg_path)

            if frame_a is None or frame_b is None:
                results.append(SeamAnalysis(i, None, fa, fb, ts_a, ts_b, "unknown"))
                continue

            score = self._lpips(frame_a, frame_b)
            results.append(SeamAnalysis(i, score, fa, fb, ts_a, ts_b, ""))

        return results

    def analyze_temporal_drift(
        self,
        video_file: str,
        reference_timestamp: float,
        sample_timestamps: List[float],
        ffmpeg_path: str = "ffmpeg",
    ) -> DriftAnalysis:
        """
        Measure how much content drifts from a reference frame over time.
        """
        ref = self._extract_frame(video_file, reference_timestamp, ffmpeg_path)
        if ref is None:
            raise ValueError(f"Could not extract reference frame at {reference_timestamp}s")

        scores: List[float] = []
        valid_ts: List[float] = []

        for ts in sample_timestamps:
            frame = self._extract_frame(video_file, ts, ffmpeg_path)
            if frame is not None:
                scores.append(self._lpips(ref, frame))
                valid_ts.append(ts)

        if not scores:
            raise ValueError("No valid frames could be extracted for drift analysis.")

        fps = self._framerate(video_file, ffmpeg_path)
        return DriftAnalysis(
            frame_numbers=[int(ts * fps) for ts in valid_ts],
            lpips_scores=scores,
            reference_frame_index=int(reference_timestamp * fps),
            max_drift=max(scores),
            mean_drift=float(np.mean(scores)),
            drift_trend="",
        )

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------

    def _lpips(self, a: Image.Image, b: Image.Image) -> float:
        ta = self._to_tensor(a)
        tb = self._to_tensor(b)
        with torch.no_grad():
            return float(self.loss_fn(ta, tb).item())

    def _to_tensor(self, img: Image.Image) -> torch.Tensor:
        if img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return (t * 2.0 - 1.0).to(self.device)

    def _extract_frame(
        self,
        path: str,
        timestamp: float,
        ffmpeg_exe: str,
    ) -> Optional[Image.Image]:
        cmd = [ffmpeg_exe, "-ss", str(timestamp), "-i", path,
               "-frames:v", "1", "-f", "image2", "-c:v", "png", "pipe:1"]
        try:
            result = subprocess.run(cmd, capture_output=True, check=False, timeout=10)
            if result.returncode != 0:
                logger.error(
                    f"[LPIPSAnalyzer] Frame extraction failed (code {result.returncode}) "
                    f"at {timestamp}s for {path}: "
                    + (result.stderr.decode("utf-8", errors="ignore") or "").strip()
                )
                return None
            if result.stdout:
                return Image.open(io.BytesIO(result.stdout))
            logger.error(f"[LPIPSAnalyzer] No output at {timestamp}s for {path}")
        except Exception as exc:
            logger.error(f"[LPIPSAnalyzer] Frame extraction exception: {exc}")
        return None

    def _duration(self, path: str, ffmpeg_exe: str) -> float:
        r = subprocess.run([ffmpeg_exe, "-i", path],
                           capture_output=True, text=True, check=False)
        m = re.search(r"Duration: (\d{2}):(\d{2}):(\d{2}\.\d+)", r.stderr or "")
        if m:
            h, mn, s = map(float, m.groups())
            return h * 3600 + mn * 60 + s
        return 0.0

    def _framerate(self, path: str, ffmpeg_exe: str) -> float:
        r = subprocess.run([ffmpeg_exe, "-i", path],
                           capture_output=True, text=True, check=False)
        m = re.search(r"(\d+(?:\.\d+)?)\s*fps", r.stderr or "")
        if m:
            fps = float(m.group(1))
            if fps > 0:
                return fps
        logger.warning(f"[LPIPSAnalyzer] Could not parse FPS for {path}; defaulting to 30")
        return 30.0


# ---------------------------------------------------------------------------
# Summary statistics helper
# ---------------------------------------------------------------------------

def get_summary_statistics(seam_analyses: List[SeamAnalysis]) -> Dict:
    if not seam_analyses:
        return {
            "total_seams": 0,
            "mean_score": 0.0,
            "max_score": 0.0,
            "min_score": 0.0,
            "std_score": 0.0,
            "quality_distribution": {},
            "worst_seam_index": -1,
            "best_seam_index": -1,
        }

    scored = [s for s in seam_analyses if s.lpips_score is not None and s.lpips_score >= 0]
    scores = [float(s.lpips_score) for s in scored]  # type: ignore[arg-type]

    quality_counts: Dict[str, int] = {}
    for s in seam_analyses:
        quality_counts[s.quality_rating] = quality_counts.get(s.quality_rating, 0) + 1

    if not scores:
        return {
            "total_seams": len(seam_analyses),
            "mean_score": 0.0,
            "max_score": 0.0,
            "min_score": 0.0,
            "std_score": 0.0,
            "quality_distribution": quality_counts,
            "worst_seam_index": -1,
            "best_seam_index": -1,
        }

    return {
        "total_seams": len(seam_analyses),
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "std_score": float(np.std(scores)),
        "quality_distribution": quality_counts,
        "worst_seam_index": int(np.argmax(scores)),
        "best_seam_index": int(np.argmin(scores)),
    }
