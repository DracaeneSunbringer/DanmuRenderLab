"""Collision-aware track allocation with saliency-region avoidance."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Sequence

from .features import FrameProvider
from .schema import (
    KIND_BOTTOM,
    KIND_SCROLL,
    KIND_TOP,
    DanmakuComment,
    FeatureVector,
    FrameFeature,
    LayoutPlacement,
    LayoutResult,
    RenderProfile,
    SaliencyRegion,
    StyleSpec,
    mode_kind,
)


@dataclass
class _ScrollOccupant:
    start: float
    width: float


@dataclass
class _FixedOccupant:
    start: float
    end: float


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def estimate_text_width(text: str, font_size: int) -> float:
    """Estimate rendered text width using East Asian and Latin glyph ratios."""
    units = 0.0
    for character in text:
        if unicodedata.combining(character):
            continue
        if character.isspace():
            units += 0.35
        elif unicodedata.east_asian_width(character) in ("W", "F"):
            units += 1.0
        else:
            units += 0.56
    return max(1.0, units) * font_size


def lane_geometry(profile: RenderProfile) -> tuple[int, float]:
    """Return (lane_count, lane_height) for the configured screen."""
    lane_height = profile.max_font_size * profile.line_height_ratio
    available = profile.screen_height - 2 * profile.margin_y
    lane_count = max(1, int(available // lane_height))
    return lane_count, lane_height


def _band_pixels(
    kind: str,
    lane: int,
    profile: RenderProfile,
    lane_height: float,
) -> tuple[float, float]:
    if kind == KIND_BOTTOM:
        bottom = profile.screen_height - profile.margin_y - lane * lane_height
        top = bottom - lane_height
    else:
        top = profile.margin_y + lane * lane_height
        bottom = top + lane_height
    return top, bottom


def _saliency_cost(
    regions: Sequence[SaliencyRegion],
    band_top: float,
    band_bottom: float,
) -> float:
    if not regions:
        return 0.0
    weighted_overlap = 0.0
    total_score = 0.0
    for region in regions:
        weighted_overlap += region.score * region.vertical_overlap(
            band_top,
            band_bottom,
        )
        total_score += region.score
    if total_score <= 0.0:
        return 0.0
    return _clamp01(weighted_overlap / total_score)


def layout_comments(
    comments: Sequence[DanmakuComment],
    features: Sequence[FeatureVector],
    styles: Sequence[StyleSpec],
    frames: Sequence[FrameFeature],
    profile: RenderProfile,
) -> LayoutResult:
    """Assign each comment to a collision-aware, saliency-aware lane."""
    if not (len(comments) == len(features) == len(styles)):
        raise ValueError("comments, features and styles must have equal length")

    lane_count, lane_height = lane_geometry(profile)
    provider = FrameProvider(frames)

    occupancy: dict[str, list[list]] = {
        KIND_SCROLL: [[] for _ in range(lane_count)],
        KIND_TOP: [[] for _ in range(lane_count)],
        KIND_BOTTOM: [[] for _ in range(lane_count)],
    }
    lane_usage = {
        KIND_SCROLL: [0] * lane_count,
        KIND_TOP: [0] * lane_count,
        KIND_BOTTOM: [0] * lane_count,
    }

    placements: list[LayoutPlacement] = []
    order = sorted(
        range(len(comments)),
        key=lambda index: (comments[index].time, index),
    )

    for source_index in order:
        comment = comments[source_index]
        style = styles[source_index]
        kind = mode_kind(comment.mode)
        if kind is None:
            continue

        frame = provider.at(comment.time)
        text_width = estimate_text_width(comment.text, style.font_size)
        start = comment.time

        if kind == KIND_SCROLL:
            x1 = float(profile.screen_width + profile.scroll_padding)
            x2 = -text_width - profile.scroll_padding
            travel = x1 - x2
            end = start + travel / profile.scroll_speed
        else:
            x1 = profile.screen_width / 2.0
            x2 = x1
            end = start + profile.fixed_duration

        lane_costs: list[float] = []
        lane_conflicts: list[int] = []

        for lane in range(lane_count):
            band_top_px, band_bottom_px = _band_pixels(
                kind,
                lane,
                profile,
                lane_height,
            )
            cost = _saliency_cost(
                frame.regions,
                band_top_px / profile.screen_height,
                band_bottom_px / profile.screen_height,
            )
            lane_costs.append(cost)

            occupants = occupancy[kind][lane]
            if kind == KIND_SCROLL:
                kept: list[_ScrollOccupant] = []
                for occupant in occupants:
                    elapsed = start - occupant.start
                    threshold = (
                        occupant.width + profile.scroll_gap_px
                    ) / profile.scroll_speed
                    if elapsed < threshold:
                        kept.append(occupant)
                occupancy[kind][lane] = kept
                lane_conflicts.append(len(kept))
            else:
                kept_fixed: list[_FixedOccupant] = []
                conflicts = 0
                for occupant in occupants:
                    if (
                        start < occupant.end + profile.fixed_gap_seconds
                        and occupant.start < end + profile.fixed_gap_seconds
                    ):
                        conflicts += 1
                    if occupant.end + profile.fixed_gap_seconds > start:
                        kept_fixed.append(occupant)
                occupancy[kind][lane] = kept_fixed
                lane_conflicts.append(conflicts)

        free_lanes = [
            lane for lane in range(lane_count) if lane_conflicts[lane] == 0
        ]
        if free_lanes:
            chosen = min(free_lanes, key=lambda lane: (lane_costs[lane], lane))
        else:
            chosen = min(
                range(lane_count),
                key=lambda lane: (
                    lane_conflicts[lane]
                    + lane_costs[lane] * profile.saliency_penalty,
                    lane_costs[lane],
                    lane,
                ),
            )

        if kind == KIND_SCROLL:
            occupancy[kind][chosen].append(
                _ScrollOccupant(start=start, width=text_width)
            )
        else:
            occupancy[kind][chosen].append(
                _FixedOccupant(start=start, end=end)
            )
        lane_usage[kind][chosen] += 1

        band_top_px, band_bottom_px = _band_pixels(
            kind,
            chosen,
            profile,
            lane_height,
        )
        offset = max(0.0, (lane_height - style.font_size) / 2.0)
        if kind == KIND_BOTTOM:
            y = band_bottom_px - offset
        else:
            y = band_top_px + offset

        saliency_cost = lane_costs[chosen]
        placements.append(
            LayoutPlacement(
                comment=comment,
                style=style,
                kind=kind,
                lane=chosen,
                x1=x1,
                y1=y,
                x2=x2,
                y2=y,
                start_time=start,
                end_time=end,
                text_width=text_width,
                conflicts=lane_conflicts[chosen],
                saliency_cost=saliency_cost,
                avoids_saliency=(
                    saliency_cost <= profile.saliency_avoid_threshold
                ),
            )
        )

    collision_count = sum(item.conflicts for item in placements)
    conflicting_placements = sum(
        1 for item in placements if item.conflicts > 0
    )
    saliency_avoided = sum(
        1 for item in placements if item.avoids_saliency
    )
    mean_saliency_cost = (
        sum(item.saliency_cost for item in placements) / len(placements)
        if placements
        else 0.0
    )

    return LayoutResult(
        placements=tuple(placements),
        lane_count=lane_count,
        collision_count=collision_count,
        conflicting_placements=conflicting_placements,
        saliency_avoided=saliency_avoided,
        mean_saliency_cost=mean_saliency_cost,
        lane_usage=lane_usage,
    )
