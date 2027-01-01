"""Multi-dimensional feature extraction for danmaku comments."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence

from .schema import (
    DanmakuComment,
    DensityPoint,
    FeatureResult,
    FeatureVector,
    FrameFeature,
    RenderProfile,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def density_at(times: Sequence[float], time_value: float, window: float) -> float:
    """Return comments per second inside a centered window around a time."""
    if window <= 0.0:
        raise ValueError("density window must be > 0")
    if not times:
        return 0.0
    half = window / 2.0
    left = bisect_left(times, time_value - half)
    right = bisect_right(times, time_value + half)
    return (right - left) / window


def compute_density_curve(
    comments: Sequence[DanmakuComment],
    window: float,
    step: float,
) -> list[DensityPoint]:
    """Sample a temporal density curve across the comment time span."""
    if window <= 0.0:
        raise ValueError("density window must be > 0")
    if step <= 0.0:
        raise ValueError("density step must be > 0")
    if not comments:
        return []

    times = sorted(comment.time for comment in comments)
    start = times[0]
    end = times[-1]
    span = end - start
    steps = math.floor(span / step + 1e-9)

    sample_times = [start + index * step for index in range(steps + 1)]
    if end - sample_times[-1] > 1e-9:
        sample_times.append(end)

    return [
        DensityPoint(
            time=sample_time,
            density=density_at(times, sample_time, window),
        )
        for sample_time in sample_times
    ]


def keyword_weight(
    text: str,
    keyword_map: Mapping[str, float],
) -> tuple[float, tuple[str, ...]]:
    """Score matched keyword weights, capped to the [0, 1] range."""
    folded = text.casefold()
    total = 0.0
    matched: list[str] = []
    for keyword, weight in keyword_map.items():
        if not keyword:
            continue
        if keyword.casefold() in folded:
            total += max(0.0, weight)
            matched.append(keyword)
    return _clamp01(total), tuple(matched)


class FrameProvider:
    """Nearest-sample lookup for frame brightness and saliency data."""

    def __init__(self, frames: Iterable[FrameFeature]) -> None:
        self._frames = tuple(sorted(frames, key=lambda frame: frame.time))
        self._times = [frame.time for frame in self._frames]

    def __len__(self) -> int:
        return len(self._frames)

    def at(self, time_value: float) -> FrameFeature:
        if not self._frames:
            return FrameFeature(
                time=time_value,
                brightness=0.5,
                saliency=0.0,
                regions=(),
            )
        position = bisect_left(self._times, time_value)
        if position <= 0:
            return self._frames[0]
        if position >= len(self._frames):
            return self._frames[-1]
        before = self._frames[position - 1]
        after = self._frames[position]
        if time_value - before.time <= after.time - time_value:
            return before
        return after


def extract_features(
    comments: Sequence[DanmakuComment],
    frames: Sequence[FrameFeature],
    profile: RenderProfile,
) -> FeatureResult:
    """Extract density, keyword, brightness and saliency features."""
    times = sorted(comment.time for comment in comments)
    curve = compute_density_curve(
        comments,
        profile.density_window,
        profile.density_step,
    )

    peak_density = 0.0
    peak_time: float | None = None
    for point in curve:
        if point.density > peak_density:
            peak_density = point.density
            peak_time = point.time

    provider = FrameProvider(frames)
    keyword_map = profile.keyword_map()
    weight_sum = profile.hot_weight_density + profile.hot_weight_keyword

    vectors: list[FeatureVector] = []
    for comment in comments:
        density = density_at(times, comment.time, profile.density_window)
        density_ratio = _clamp01(density / profile.density_saturation)
        matched_weight, matched_keywords = keyword_weight(
            comment.text,
            keyword_map,
        )
        hot_score = _clamp01(
            (
                profile.hot_weight_density * density_ratio
                + profile.hot_weight_keyword * matched_weight
            )
            / weight_sum
        )
        frame = provider.at(comment.time)
        vectors.append(
            FeatureVector(
                comment_index=comment.index,
                time=comment.time,
                density=density,
                density_ratio=density_ratio,
                keyword_weight=matched_weight,
                hot_score=hot_score,
                brightness=frame.brightness,
                saliency=frame.saliency,
                regions=frame.regions,
                matched_keywords=matched_keywords,
            )
        )

    return FeatureResult(
        vectors=tuple(vectors),
        density_curve=tuple(curve),
        peak_density=peak_density,
        peak_time=peak_time,
    )
