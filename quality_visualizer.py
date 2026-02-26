"""
Video Quality Visualization
============================
Generates matplotlib-based visual reports from LPIPSAnalyzer results.
Returns charts as torch.Tensor (IMAGE format) compatible with ComfyUI
image sockets, and can also save PNG reports to disk.
"""

import io
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image

from .lpips_analyzer import DriftAnalysis, SeamAnalysis, get_summary_statistics


class QualityVisualizer:
    """
    Creates publication-quality visualisations for Long-V2V quality metrics.
    """

    COLOR_EXCELLENT  = "#2ecc71"
    COLOR_GOOD       = "#3498db"
    COLOR_NOTICEABLE = "#f39c12"
    COLOR_POOR       = "#e74c3c"
    COLOR_UNKNOWN    = "#95a5a6"

    def __init__(self, style: str = "seaborn-v0_8-darkgrid") -> None:
        try:
            plt.style.use(style)
        except Exception:
            plt.style.use("default")

    # ------------------------------------------------------------------
    # Public chart generators
    # ------------------------------------------------------------------

    def create_seam_quality_chart(
        self,
        seam_analyses: List[SeamAnalysis],
        title: str = "Video Merge Quality Analysis",
    ) -> torch.Tensor:
        if not seam_analyses:
            return self._empty_chart("No seams to analyse")

        scored = [s for s in seam_analyses if s.lpips_score is not None]
        if not scored:
            return self._empty_chart("No scored seams available")

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        indices = [s.seam_index for s in scored]
        scores  = [s.lpips_score for s in scored]
        colors  = [self._quality_color(s.quality_rating) for s in scored]

        ax1.plot(indices, scores, color="#34495e", linewidth=2, alpha=0.7)
        ax1.scatter(indices, scores, c=colors, s=100,
                    edgecolors="black", linewidths=1.5, zorder=5)
        for threshold, color, label in (
            (0.05, self.COLOR_EXCELLENT,  "Excellent (< 0.05)"),
            (0.10, self.COLOR_GOOD,       "Good (< 0.10)"),
            (0.30, self.COLOR_NOTICEABLE, "Noticeable (< 0.30)"),
        ):
            ax1.axhline(y=threshold, color=color, linestyle="--", alpha=0.6, label=label)
        ax1.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax1.set_xlabel("Seam Number (Batch Transition)", fontsize=11)
        ax1.set_ylabel("LPIPS Distance (lower = better)", fontsize=11)
        ax1.legend(loc="upper right", framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle=":")
        ax1.set_ylim(bottom=0)

        bars = ax2.bar(indices, scores, color=colors, edgecolor="black",
                       linewidth=1, alpha=0.8)
        for bar, score in zip(bars, scores):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{score:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )
        ax2.set_xlabel("Seam Number", fontsize=11)
        ax2.set_ylabel("LPIPS Score", fontsize=11)
        ax2.set_title("Individual Seam Scores", fontsize=12, pad=10)
        ax2.grid(True, alpha=0.3, axis="y", linestyle=":")
        ax2.set_ylim(bottom=0)

        plt.tight_layout()
        return self._fig_to_tensor(fig)

    def create_drift_analysis_chart(
        self,
        drift: DriftAnalysis,
        title: str = "Temporal Drift Analysis",
    ) -> torch.Tensor:
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(drift.frame_numbers, drift.lpips_scores,
                color="#e74c3c", linewidth=2.5, alpha=0.8, label="Drift from Reference")
        ax.fill_between(drift.frame_numbers, 0, drift.lpips_scores, alpha=0.2, color="#e74c3c")
        ax.axvline(x=drift.reference_frame_index, color="#2ecc71", linestyle="--",
                   linewidth=2, label=f"Reference Frame ({drift.reference_frame_index})")
        ax.axhline(y=drift.mean_drift, color="#3498db", linestyle=":", linewidth=2,
                   label=f"Mean Drift ({drift.mean_drift:.3f})")

        max_idx = int(np.argmax(drift.lpips_scores))
        ax.annotate(
            f"Max Drift\n{drift.lpips_scores[max_idx]:.3f}",
            xy=(drift.frame_numbers[max_idx], drift.lpips_scores[max_idx]),
            xytext=(drift.frame_numbers[max_idx], drift.lpips_scores[max_idx] + 0.05),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
            fontsize=10, ha="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
        )

        ax.set_title(
            f"{title}  -  Trend: {drift.drift_trend.upper()}",
            fontsize=14, fontweight="bold",
        )
        ax.set_xlabel("Frame Number", fontsize=11)
        ax.set_ylabel("LPIPS Distance from Reference", fontsize=11)
        ax.legend(loc="best", framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.set_ylim(bottom=0)

        plt.tight_layout()
        return self._fig_to_tensor(fig)

    def create_summary_dashboard(
        self,
        seam_analyses: List[SeamAnalysis],
        project_name: str = "Video Project",
    ) -> torch.Tensor:
        if not seam_analyses:
            return self._empty_chart("No data for dashboard")

        stats  = get_summary_statistics(seam_analyses)
        scored = [s for s in seam_analyses if s.lpips_score is not None]
        scores = [s.lpips_score for s in scored]  # type: ignore[misc]
        indices = [s.seam_index for s in scored]
        colors  = [self._quality_color(s.quality_rating) for s in scored]

        fig = plt.figure(figsize=(16, 10))
        gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

        # Timeline
        ax_tl = fig.add_subplot(gs[0, :])
        ax_tl.plot(indices, scores, color="#2c3e50", linewidth=2.5, alpha=0.8)
        ax_tl.scatter(indices, scores, c=colors, s=120,
                      edgecolors="black", linewidths=2, zorder=5)
        ax_tl.axhline(y=0.1, color="gray", linestyle="--", alpha=0.5)
        ax_tl.set_title(f"{project_name} - Quality Timeline",
                        fontsize=16, fontweight="bold")
        ax_tl.set_xlabel("Seam Index")
        ax_tl.set_ylabel("LPIPS Score")
        ax_tl.grid(True, alpha=0.3)

        # Histogram
        ax_hist = fig.add_subplot(gs[1, 0])
        ax_hist.hist(scores, bins=15, color="#3498db", alpha=0.7, edgecolor="black")
        ax_hist.axvline(x=stats["mean_score"], color="red", linestyle="--",
                        linewidth=2, label=f"Mean: {stats['mean_score']:.3f}")
        ax_hist.set_title("Score Distribution", fontweight="bold")
        ax_hist.set_xlabel("LPIPS Score")
        ax_hist.set_ylabel("Frequency")
        ax_hist.legend()
        ax_hist.grid(True, alpha=0.3, axis="y")

        # Pie chart
        ax_pie = fig.add_subplot(gs[1, 1])
        qdist  = stats["quality_distribution"]
        labels = list(qdist.keys())
        sizes  = list(qdist.values())
        pie_colors = [self._quality_color(lbl) for lbl in labels]
        ax_pie.pie(sizes, labels=labels, colors=pie_colors,
                   autopct="%1.1f%%", startangle=90,
                   textprops={"fontweight": "bold"})
        ax_pie.set_title("Quality Distribution", fontweight="bold")

        # Stats text box
        ax_st = fig.add_subplot(gs[1, 2])
        ax_st.axis("off")
        text = (
            "  SUMMARY STATISTICS\n"
            f"  {'='*28}\n"
            f"  Total Seams : {stats['total_seams']}\n\n"
            f"  Mean Score  : {stats['mean_score']:.4f}\n"
            f"  Std Dev     : {stats['std_score']:.4f}\n\n"
            f"  Best  Seam  : #{stats['best_seam_index']}\n"
            f"    Score     : {stats['min_score']:.4f}\n\n"
            f"  Worst Seam  : #{stats['worst_seam_index']}\n"
            f"    Score     : {stats['max_score']:.4f}\n\n"
            f"  Range       : {stats['max_score'] - stats['min_score']:.4f}"
        )
        ax_st.text(0.05, 0.5, text, fontsize=9.5, va="center", family="monospace",
                   bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

        # Problematic seams
        ax_pb = fig.add_subplot(gs[2, :])
        problems = [(s.seam_index, s.lpips_score, s.quality_rating)
                    for s in seam_analyses if s.lpips_score and s.lpips_score > 0.2]
        if problems:
            pi, ps, pr = zip(*problems)
            bars = ax_pb.bar(pi, ps, color=[self._quality_color(r) for r in pr],
                             alpha=0.8, edgecolor="black", linewidth=2)
            for bar, score in zip(bars, ps):
                ax_pb.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                           f"{score:.3f}", ha="center", va="bottom",
                           fontsize=10, fontweight="bold")
            ax_pb.set_title("Problematic Seams (Score > 0.2)",
                            fontsize=14, fontweight="bold", color=self.COLOR_POOR)
            ax_pb.set_xlabel("Seam Index")
            ax_pb.set_ylabel("LPIPS Score")
            ax_pb.grid(True, alpha=0.3, axis="y")
        else:
            ax_pb.text(0.5, 0.5, "All Seams Look Good!",
                       transform=ax_pb.transAxes,
                       fontsize=20, ha="center", va="center",
                       color=self.COLOR_EXCELLENT, fontweight="bold")
            ax_pb.axis("off")

        plt.suptitle(f"Video Quality Dashboard - {project_name}",
                     fontsize=18, fontweight="bold", y=0.98)
        return self._fig_to_tensor(fig)

    def save_report(
        self,
        seam_analyses: List[SeamAnalysis],
        output_path: str,
        project_name: str = "Video Project",
    ) -> None:
        tensor = self.create_summary_dashboard(seam_analyses, project_name)
        img_np = (tensor.squeeze(0).numpy() * 255).astype(np.uint8)
        Image.fromarray(img_np).save(output_path, "PNG", optimize=True)
        print(f"[QualityVisualizer] Report saved to: {output_path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _quality_color(self, rating: str) -> str:
        return {
            "excellent":  self.COLOR_EXCELLENT,
            "good":       self.COLOR_GOOD,
            "noticeable": self.COLOR_NOTICEABLE,
            "poor":       self.COLOR_POOR,
        }.get(rating, self.COLOR_UNKNOWN)

    @staticmethod
    def _fig_to_tensor(fig: Figure) -> torch.Tensor:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)
        img = Image.open(buf).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    def _empty_chart(self, message: str) -> torch.Tensor:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, message, ha="center", va="center",
                fontsize=16, fontweight="bold", transform=ax.transAxes)
        ax.axis("off")
        return self._fig_to_tensor(fig)


# ---------------------------------------------------------------------------
# Stand-alone multi-project comparison utility
# ---------------------------------------------------------------------------

def create_comparison_chart(
    analyses_dict: dict,
    title: str = "Multi-Project Comparison",
) -> torch.Tensor:
    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = plt.get_cmap("Set3")
    colors = cmap(np.linspace(0, 1, max(len(analyses_dict), 1)))

    for x_off, ((project_name, analyses), color) in enumerate(
        zip(analyses_dict.items(), colors)
    ):
        if not analyses:
            continue
        scores = [s.lpips_score for s in analyses if s.lpips_score is not None]
        ax.boxplot(
            [scores],
            positions=[x_off],
            widths=0.6,
            patch_artist=True,
            boxprops=dict(facecolor=color, alpha=0.7),
            medianprops=dict(color="red", linewidth=2),
            whiskerprops=dict(linewidth=1.5),
            capprops=dict(linewidth=1.5),
        )
        ax.text(x_off, -0.05, project_name, ha="center",
                fontsize=10, fontweight="bold", rotation=45)

    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.set_ylabel("LPIPS Score Distribution", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticks([])
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    img = Image.open(buf).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)
