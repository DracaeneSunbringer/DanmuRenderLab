"""Collision-aware track allocation with saliency-region avoidance."""

from __future__ import annotations

from collections import deque
import heapq
import math
import unicodedata
from typing import Sequence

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

_FrameLaneCacheEntry = tuple[
    tuple[tuple[float, float], ...],  # active region (rx1, rx2) bounds
    tuple[tuple[tuple[int, float], ...], ...],  # region_idx -> ((lane, score*v_overlap), ...)
    tuple[float, ...],  # full_x_costs per lane
    float,  # min_x across active regions
    float,  # max_x across active regions
]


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
    band_left: float = 0.0,
    band_right: float = 1.0,
) -> float:
    if not regions or band_bottom <= band_top or band_right <= band_left:
        return 0.0
    complement = 1.0
    for region in regions:
        if region.score <= 0.0:
            continue
        v_overlap = region.vertical_overlap(band_top, band_bottom)
        if v_overlap <= 0.0:
            continue
        h_overlap = region.horizontal_overlap(band_left, band_right)
        if h_overlap <= 0.0:
            continue
        complement *= 1.0 - _clamp01(region.score) * v_overlap * h_overlap
    return _clamp01(1.0 - complement)


def _is_sorted_frames(frames: Sequence[FrameFeature]) -> bool:
    for index in range(1, len(frames)):
        if frames[index].time < frames[index - 1].time:
            return False
    return True


def _advance_frame_cursor(
    frame_times: Sequence[float],
    cursor: int,
    time_value: float,
) -> int:
    """Advance cursor monotonically to match FrameProvider.at tie-breaking."""
    last_index = len(frame_times) - 1
    while cursor < last_index:
        current_time = frame_times[cursor]
        next_time = frame_times[cursor + 1]
        if current_time == next_time:
            if time_value > current_time:
                cursor += 1
                continue
            break
        if time_value - current_time > next_time - time_value:
            cursor += 1
        else:
            break
    return cursor


def _build_frame_lane_cache(
    regions: Sequence[SaliencyRegion],
    norm_bands: Sequence[tuple[float, float]],
) -> _FrameLaneCacheEntry:
    lane_count = len(norm_bands)
    active_bounds: list[tuple[float, float]] = []
    region_to_lanes: list[tuple[tuple[int, float], ...]] = []
    full_complements = [1.0] * lane_count
    lane_has_entry = [False] * lane_count
    min_x = math.inf
    max_x = -math.inf

    for region in regions:
        if region.score <= 0.0 or region.width <= 0.0 or region.height <= 0.0:
            continue
        score = _clamp01(region.score)
        lanes_for_region: list[tuple[int, float]] = []
        for lane, (band_top, band_bottom) in enumerate(norm_bands):
            v_overlap = region.vertical_overlap(band_top, band_bottom)
            if v_overlap <= 0.0:
                continue
            weighted = score * v_overlap
            lanes_for_region.append((lane, weighted))
            full_complements[lane] *= 1.0 - weighted
            lane_has_entry[lane] = True
        if lanes_for_region:
            rx1 = region.x
            rx2 = region.x + region.width
            if rx1 < min_x:
                min_x = rx1
            if rx2 > max_x:
                max_x = rx2
            active_bounds.append((rx1, rx2))
            region_to_lanes.append(tuple(lanes_for_region))

    full_x_costs = tuple(
        _clamp01(1.0 - full_complements[lane]) if lane_has_entry[lane] else 0.0
        for lane in range(lane_count)
    )
    return (
        tuple(active_bounds),
        tuple(region_to_lanes),
        full_x_costs,
        min_x,
        max_x,
    )


def _single_frame_lane_costs(
    entry: _FrameLaneCacheEntry,
    is_scroll: bool,
    fixed_left: float,
    fixed_right: float,
    inv_fixed_width: float,
    left_min: float,
    left_max: float,
    norm_width: float,
    inv_scroll_denom: float,
    lane_count: int,
    zero_costs: tuple[float, ...],
) -> Sequence[float]:
    active_bounds, region_to_lanes, full_x_costs, min_x, max_x = entry
    if not active_bounds:
        return zero_costs

    if is_scroll:
        if left_max + norm_width <= min_x or left_min >= max_x:
            return zero_costs
    else:
        if fixed_right <= min_x or fixed_left >= max_x:
            return zero_costs

    complements: list[float] | None = None
    all_one = True
    any_hit = False

    if is_scroll:
        for region_index, (rx1, rx2) in enumerate(active_bounds):
            if left_max + norm_width <= rx1 or left_min >= rx2:
                all_one = False
                continue
            peak_low = rx2 - norm_width
            if rx1 < peak_low:
                peak_low = rx1
            best_left = peak_low
            if best_left > left_max:
                best_left = left_max
            if best_left < left_min:
                best_left = left_min
            right_edge = best_left + norm_width
            overlap = (right_edge if right_edge < rx2 else rx2) - (
                best_left if best_left > rx1 else rx1
            )
            if overlap <= 0.0:
                all_one = False
                continue
            h = overlap * inv_scroll_denom
            if h >= 1.0:
                h = 1.0
            else:
                all_one = False
            any_hit = True
            if complements is None:
                complements = [1.0] * lane_count
            for lane, weighted in region_to_lanes[region_index]:
                complements[lane] *= 1.0 - weighted * h
    else:
        for region_index, (rx1, rx2) in enumerate(active_bounds):
            if fixed_right <= rx1 or fixed_left >= rx2:
                all_one = False
                continue
            overlap = (fixed_right if fixed_right < rx2 else rx2) - (
                fixed_left if fixed_left > rx1 else rx1
            )
            if overlap <= 0.0:
                all_one = False
                continue
            h = overlap * inv_fixed_width
            if h >= 1.0:
                h = 1.0
            else:
                all_one = False
            any_hit = True
            if complements is None:
                complements = [1.0] * lane_count
            for lane, weighted in region_to_lanes[region_index]:
                complements[lane] *= 1.0 - weighted * h

    if not any_hit:
        return zero_costs
    if all_one:
        return full_x_costs
    assert complements is not None
    return [
        _clamp01(1.0 - comp) if comp < 1.0 else 0.0 for comp in complements
    ]


def _accumulate_frame_segment(
    entry: _FrameLaneCacheEntry,
    is_scroll: bool,
    fixed_left: float,
    fixed_right: float,
    inv_fixed_width: float,
    left_min: float,
    left_max: float,
    norm_width: float,
    inv_scroll_denom: float,
    seg_duration: float,
    complements: list[float],
    touched_lanes: list[int],
    max_costs: list[float],
    weighted_sums: list[float],
) -> bool:
    active_bounds, region_to_lanes, _, min_x, max_x = entry
    if not active_bounds:
        return False

    if is_scroll:
        if left_max + norm_width <= min_x or left_min >= max_x:
            return False
    else:
        if fixed_right <= min_x or fixed_left >= max_x:
            return False

    touched_lanes.clear()
    if is_scroll:
        for region_index, (rx1, rx2) in enumerate(active_bounds):
            if left_max + norm_width <= rx1 or left_min >= rx2:
                continue
            peak_low = rx2 - norm_width
            if rx1 < peak_low:
                peak_low = rx1
            best_left = peak_low
            if best_left > left_max:
                best_left = left_max
            if best_left < left_min:
                best_left = left_min
            right_edge = best_left + norm_width
            overlap = (right_edge if right_edge < rx2 else rx2) - (
                best_left if best_left > rx1 else rx1
            )
            if overlap <= 0.0:
                continue
            h = overlap * inv_scroll_denom
            if h > 1.0:
                h = 1.0
            for lane, weighted in region_to_lanes[region_index]:
                if complements[lane] == 1.0:
                    touched_lanes.append(lane)
                complements[lane] *= 1.0 - weighted * h
    else:
        for region_index, (rx1, rx2) in enumerate(active_bounds):
            if fixed_right <= rx1 or fixed_left >= rx2:
                continue
            overlap = (fixed_right if fixed_right < rx2 else rx2) - (
                fixed_left if fixed_left > rx1 else rx1
            )
            if overlap <= 0.0:
                continue
            h = overlap * inv_fixed_width
            if h > 1.0:
                h = 1.0
            for lane, weighted in region_to_lanes[region_index]:
                if complements[lane] == 1.0:
                    touched_lanes.append(lane)
                complements[lane] *= 1.0 - weighted * h

    if not touched_lanes:
        return False

    for lane in touched_lanes:
        cost = 1.0 - complements[lane]
        complements[lane] = 1.0
        if cost > 1.0:
            cost = 1.0
        if cost > max_costs[lane]:
            max_costs[lane] = cost
        if seg_duration > 0.0:
            weighted_sums[lane] += cost * seg_duration
    return True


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
    inv_screen_height = 1.0 / profile.screen_height
    inv_screen_width = 1.0 / profile.screen_width
    scroll_speed = profile.scroll_speed

    top_pixel_bands = tuple(
        _band_pixels(KIND_TOP, lane, profile, lane_height)
        for lane in range(lane_count)
    )
    bottom_pixel_bands = tuple(
        _band_pixels(KIND_BOTTOM, lane, profile, lane_height)
        for lane in range(lane_count)
    )
    top_norm_bands = tuple(
        (top * inv_screen_height, bottom * inv_screen_height)
        for top, bottom in top_pixel_bands
    )
    bottom_norm_bands = tuple(
        (top * inv_screen_height, bottom * inv_screen_height)
        for top, bottom in bottom_pixel_bands
    )
    zero_costs = (0.0,) * lane_count

    use_frames = False
    use_feature_regions = False
    sorted_frames: Sequence[FrameFeature] = ()
    frame_times: list[float] = []
    midpoints: list[float] = []
    frame_cache_top: list[_FrameLaneCacheEntry | None] = []
    frame_cache_bottom: list[_FrameLaneCacheEntry | None] = []
    feature_region_cache: dict[
        tuple[tuple[SaliencyRegion, ...], bool], _FrameLaneCacheEntry
    ] = {}

    if frames:
        if any(frame.regions for frame in frames):
            use_frames = True
            sorted_frames = (
                frames
                if _is_sorted_frames(frames)
                else sorted(frames, key=lambda frame: frame.time)
            )
            frame_count = len(sorted_frames)
            frame_times = [frame.time for frame in sorted_frames]
            if frame_count > 1:
                midpoints = [
                    (frame_times[index] + frame_times[index + 1]) * 0.5
                    for index in range(frame_count - 1)
                ]
            frame_cache_top = [None] * frame_count
            frame_cache_bottom = [None] * frame_count
    elif any(feature.regions for feature in features):
        use_feature_regions = True

    scroll_occupancy: list[list[float]] = [[] for _ in range(lane_count)]
    fixed_occupancy: dict[str, list[deque[float]]] = {
        KIND_TOP: [deque() for _ in range(lane_count)],
        KIND_BOTTOM: [deque() for _ in range(lane_count)],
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

    frame_cursor = 0
    frame_count = len(sorted_frames)
    work_complements = [1.0] * lane_count
    work_touched: list[int] = []

    for source_index in order:
        comment = comments[source_index]
        style = styles[source_index]
        kind = mode_kind(comment.mode)
        if kind is None:
            continue

        text_width = estimate_text_width(comment.text, style.font_size)
        norm_width = text_width * inv_screen_width
        start = comment.time
        is_bottom = kind == KIND_BOTTOM
        is_scroll = kind == KIND_SCROLL

        if is_scroll:
            x1 = float(profile.screen_width + profile.scroll_padding)
            x2 = -text_width - profile.scroll_padding
            travel = x1 - x2
            end = start + travel / scroll_speed
            fixed_left = 0.0
            fixed_right = 0.0
            inv_fixed_width = 0.0
            scroll_denom = norm_width if norm_width < 1.0 else 1.0
            inv_scroll_denom = 1.0 / scroll_denom if scroll_denom > 0.0 else 0.0
        else:
            x1 = profile.screen_width / 2.0
            x2 = x1
            end = start + profile.fixed_duration
            half_norm_width = norm_width * 0.5
            fixed_left = max(0.0, 0.5 - half_norm_width)
            fixed_right = min(1.0, 0.5 + half_norm_width)
            fixed_span = fixed_right - fixed_left
            inv_fixed_width = 1.0 / fixed_span if fixed_span > 0.0 else 0.0
            inv_scroll_denom = 0.0

        norm_bands = bottom_norm_bands if is_bottom else top_norm_bands
        pixel_bands = bottom_pixel_bands if is_bottom else top_pixel_bands

        if use_frames:
            cache_list = frame_cache_bottom if is_bottom else frame_cache_top
            if frame_count == 1:
                regions = sorted_frames[0].regions
                if regions:
                    entry = cache_list[0]
                    if entry is None:
                        entry = _build_frame_lane_cache(regions, norm_bands)
                        cache_list[0] = entry
                    lane_costs = _single_frame_lane_costs(
                        entry,
                        is_scroll,
                        fixed_left,
                        fixed_right,
                        inv_fixed_width,
                        x2 * inv_screen_width,
                        x1 * inv_screen_width,
                        norm_width,
                        inv_scroll_denom,
                        lane_count,
                        zero_costs,
                    )
                else:
                    lane_costs = zero_costs
            else:
                frame_cursor = _advance_frame_cursor(
                    frame_times,
                    frame_cursor,
                    start,
                )
                start_idx = frame_cursor
                if start_idx == frame_count - 1 or end <= midpoints[start_idx]:
                    regions = sorted_frames[start_idx].regions
                    if regions:
                        entry = cache_list[start_idx]
                        if entry is None:
                            entry = _build_frame_lane_cache(regions, norm_bands)
                            cache_list[start_idx] = entry
                        lane_costs = _single_frame_lane_costs(
                            entry,
                            is_scroll,
                            fixed_left,
                            fixed_right,
                            inv_fixed_width,
                            x2 * inv_screen_width,
                            x1 * inv_screen_width,
                            norm_width,
                            inv_scroll_denom,
                            lane_count,
                            zero_costs,
                        )
                    else:
                        lane_costs = zero_costs
                else:
                    max_costs = [0.0] * lane_count
                    weighted_sums = [0.0] * lane_count
                    total_duration = end - start
                    any_cost = False

                    frame_idx = start_idx
                    while frame_idx < frame_count:
                        cell_start = (
                            -math.inf
                            if frame_idx == 0
                            else midpoints[frame_idx - 1]
                        )
                        cell_end = (
                            math.inf
                            if frame_idx == frame_count - 1
                            else midpoints[frame_idx]
                        )
                        if frame_idx > start_idx and cell_start >= end:
                            break
                        seg_start = start if start > cell_start else cell_start
                        seg_end = end if end < cell_end else cell_end
                        if frame_idx == start_idx or seg_end > seg_start:
                            regions = sorted_frames[frame_idx].regions
                            if regions:
                                entry = cache_list[frame_idx]
                                if entry is None:
                                    entry = _build_frame_lane_cache(
                                        regions,
                                        norm_bands,
                                    )
                                    cache_list[frame_idx] = entry
                                if is_scroll:
                                    seg_l_max = (
                                        x1 - (seg_start - start) * scroll_speed
                                    ) * inv_screen_width
                                    seg_l_min = (
                                        x1 - (seg_end - start) * scroll_speed
                                    ) * inv_screen_width
                                else:
                                    seg_l_min = 0.0
                                    seg_l_max = 0.0
                                if _accumulate_frame_segment(
                                    entry,
                                    is_scroll,
                                    fixed_left,
                                    fixed_right,
                                    inv_fixed_width,
                                    seg_l_min,
                                    seg_l_max,
                                    norm_width,
                                    inv_scroll_denom,
                                    seg_end - seg_start,
                                    work_complements,
                                    work_touched,
                                    max_costs,
                                    weighted_sums,
                                ):
                                    any_cost = True
                        frame_idx += 1

                    if not any_cost:
                        lane_costs = zero_costs
                    elif total_duration > 0.0:
                        inv_duration = 1.0 / total_duration
                        lane_costs = [
                            _clamp01(
                                0.7 * max_costs[lane]
                                + 0.3 * (weighted_sums[lane] * inv_duration)
                            )
                            if max_costs[lane] > 0.0
                            else 0.0
                            for lane in range(lane_count)
                        ]
                    else:
                        lane_costs = max_costs
        elif use_feature_regions:
            regions = features[source_index].regions
            if regions:
                cache_key = (regions, is_bottom)
                entry = feature_region_cache.get(cache_key)
                if entry is None:
                    entry = _build_frame_lane_cache(regions, norm_bands)
                    feature_region_cache[cache_key] = entry
                lane_costs = _single_frame_lane_costs(
                    entry,
                    is_scroll,
                    fixed_left,
                    fixed_right,
                    inv_fixed_width,
                    x2 * inv_screen_width,
                    x1 * inv_screen_width,
                    norm_width,
                    inv_scroll_denom,
                    lane_count,
                    zero_costs,
                )
            else:
                lane_costs = zero_costs
        else:
            lane_costs = zero_costs

        lane_conflicts: list[int] = [0] * lane_count
        if kind == KIND_SCROLL:
            for lane in range(lane_count):
                lane_heap = scroll_occupancy[lane]
                while lane_heap and lane_heap[0] <= start:
                    heapq.heappop(lane_heap)
                lane_conflicts[lane] = len(lane_heap)
        else:
            kind_deques = fixed_occupancy[kind]
            for lane in range(lane_count):
                lane_deque = kind_deques[lane]
                while lane_deque and lane_deque[0] <= start:
                    lane_deque.popleft()
                lane_conflicts[lane] = len(lane_deque)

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
            release_time = (
                start + (text_width + profile.scroll_gap_px) / scroll_speed
            )
            heapq.heappush(scroll_occupancy[chosen], release_time)
        else:
            release_time = end + profile.fixed_gap_seconds
            fixed_occupancy[kind][chosen].append(release_time)
        lane_usage[kind][chosen] += 1

        band_top_px, band_bottom_px = pixel_bands[chosen]
        offset = max(0.0, (lane_height - style.font_size) / 2.0)
        if is_bottom:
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
