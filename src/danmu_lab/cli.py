"""Command line entry point for the DanmuRenderLab pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from danmu_lab.ass_exporter import write_ass
from danmu_lab.features import extract_features
from danmu_lab.ingest import (
    IngestError,
    load_comments,
    load_frames,
    load_profile,
)
from danmu_lab.layout import layout_comments
from danmu_lab.style_mapper import map_styles

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _span(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return min(values), max(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="danmu-render-lab",
        description=(
            "Run the danmaku feature extraction, adaptive layout and "
            "ASS export pipeline."
        ),
    )
    parser.add_argument(
        "--comments",
        type=Path,
        default=PROJECT_ROOT / "samples" / "sample_comments.json",
        help="path to standard danmaku JSON",
    )
    parser.add_argument(
        "--frames",
        type=Path,
        default=PROJECT_ROOT / "samples" / "frame_saliency.json",
        help="path to frame brightness/saliency JSON",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=PROJECT_ROOT / "config" / "default_profile.json",
        help="path to render profile JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out") / "preview.ass",
        help="output ASS file path",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("out") / "report.json",
        help="output JSON report path",
    )
    return parser


def run_pipeline(
    comments_path: str | Path,
    frames_path: str | Path,
    profile_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
) -> dict:
    """Execute the full pipeline and return a serializable report."""
    started = time.perf_counter()

    profile = load_profile(profile_path)
    comments, comment_warnings = load_comments(comments_path)
    frames, frame_warnings = load_frames(frames_path)

    feature_result = extract_features(comments, frames, profile)
    styles = map_styles(comments, feature_result.vectors, profile)
    layout_result = layout_comments(
        comments,
        feature_result.vectors,
        styles,
        frames,
        profile,
    )
    write_ass(output_path, layout_result.placements, profile)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hot_scores = [vector.hot_score for vector in feature_result.vectors]
    densities = [vector.density for vector in feature_result.vectors]
    font_sizes = [style.font_size for style in styles]
    alphas = [style.alpha for style in styles]
    outlines = [style.outline_width for style in styles]

    min_font, max_font = _span(font_sizes)
    min_alpha, max_alpha = _span(alphas)
    min_outline, max_outline = _span(outlines)
    timeline_end = max(
        (placement.end_time for placement in layout_result.placements),
        default=0.0,
    )

    report = {
        "profile": profile.name,
        "inputs": {
            "comments": len(comments),
            "frames": len(frames),
            "warnings": comment_warnings + frame_warnings,
        },
        "features": {
            "density_peak": round(feature_result.peak_density, 6),
            "density_peak_time": (
                None
                if feature_result.peak_time is None
                else round(feature_result.peak_time, 6)
            ),
            "mean_density": (
                round(sum(densities) / len(densities), 6)
                if densities
                else 0.0
            ),
            "mean_hot_score": (
                round(sum(hot_scores) / len(hot_scores), 6)
                if hot_scores
                else 0.0
            ),
        },
        "styles": {
            "min_font_size": min_font,
            "max_font_size": max_font,
            "min_alpha": min_alpha,
            "max_alpha": max_alpha,
            "min_outline_width": min_outline,
            "max_outline_width": max_outline,
        },
        "layout": {
            "lane_count": layout_result.lane_count,
            "collision_count": layout_result.collision_count,
            "conflicting_placements": layout_result.conflicting_placements,
            "saliency_avoided": layout_result.saliency_avoided,
            "mean_saliency_cost": round(
                layout_result.mean_saliency_cost,
                6,
            ),
            "lane_usage": layout_result.lane_usage,
            "timeline_end": round(timeline_end, 3),
        },
        "output": {
            "ass": str(output_path),
            "events": len(layout_result.placements),
        },
        "elapsed_ms": round(elapsed_ms, 3),
    }

    if report_path is not None:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_pipeline(
            args.comments,
            args.frames,
            args.profile,
            args.output,
            args.report,
        )
    except (IngestError, OSError, ValueError) as exc:
        print(f"[DanmuRenderLab] error: {exc}", file=sys.stderr)
        return 1

    inputs = report["inputs"]
    features = report["features"]
    layout = report["layout"]
    print(
        f"[DanmuRenderLab] profile={report['profile']} "
        f"comments={inputs['comments']} frames={inputs['frames']}"
    )
    print(
        f"[DanmuRenderLab] density_peak={features['density_peak']} "
        f"at={features['density_peak_time']}s "
        f"mean_hot={features['mean_hot_score']}"
    )
    print(
        f"[DanmuRenderLab] lanes={layout['lane_count']} "
        f"collisions={layout['collision_count']} "
        f"conflicting_placements={layout['conflicting_placements']} "
        f"saliency_avoided={layout['saliency_avoided']} "
        f"mean_saliency_cost={layout['mean_saliency_cost']}"
    )
    print(
        f"[DanmuRenderLab] ass={report['output']['ass']} "
        f"events={report['output']['events']} "
        f"elapsed_ms={report['elapsed_ms']}"
    )
    if inputs["warnings"]:
        print(
            f"[DanmuRenderLab] warnings={len(inputs['warnings'])} "
            "(see report JSON for details)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
