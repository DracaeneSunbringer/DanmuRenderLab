"""Shared data structures for the DanmuRenderLab pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

SCROLL_MODES = frozenset({1, 2, 3})
TOP_MODE = 5
BOTTOM_MODE = 4

KIND_SCROLL = "scroll"
KIND_TOP = "top"
KIND_BOTTOM = "bottom"


def mode_kind(mode: int) -> str | None:
    """Map a standard danmaku mode number to a layout category."""
    if mode in SCROLL_MODES:
        return KIND_SCROLL
    if mode == TOP_MODE:
        return KIND_TOP
    if mode == BOTTOM_MODE:
        return KIND_BOTTOM
    return None


@dataclass(frozen=True)
class DanmakuComment:
    """A single danmaku item in standard JSON field terms."""

    index: int
    time: float
    text: str
    mode: int = 1
    color: int = 0xFFFFFF
    user: str = ""


@dataclass(frozen=True)
class SaliencyRegion:
    """A normalized rectangular region of visual saliency."""

    x: float
    y: float
    width: float
    height: float
    score: float

    def vertical_overlap(self, top: float, bottom: float) -> float:
        """Return the fraction of [top, bottom] covered by this region."""
        band_height = bottom - top
        if self.height <= 0.0 or band_height <= 0.0:
            return 0.0
        region_top = self.y
        region_bottom = self.y + self.height
        overlap = max(0.0, min(bottom, region_bottom) - max(top, region_top))
        return min(1.0, overlap / band_height)

    def horizontal_overlap(self, left: float, right: float) -> float:
        """Return the fraction of [left, right] covered by this region."""
        band_width = right - left
        if self.width <= 0.0 or band_width <= 0.0:
            return 0.0
        region_left = self.x
        region_right = self.x + self.width
        overlap = max(0.0, min(right, region_right) - max(left, region_left))
        return min(1.0, overlap / band_width)


@dataclass(frozen=True)
class FrameFeature:
    """Frame-level brightness and saliency data at a sample time."""

    time: float
    brightness: float
    saliency: float
    regions: tuple[SaliencyRegion, ...] = ()


@dataclass(frozen=True)
class FeatureVector:
    """Extracted multi-dimensional features for one comment."""

    comment_index: int
    time: float
    density: float
    density_ratio: float
    keyword_weight: float
    hot_score: float
    brightness: float
    saliency: float
    regions: tuple[SaliencyRegion, ...] = ()
    matched_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class DensityPoint:
    """One sample on the temporal density curve."""

    time: float
    density: float


@dataclass(frozen=True)
class FeatureResult:
    """Feature extraction output aligned with the input comment order."""

    vectors: tuple[FeatureVector, ...]
    density_curve: tuple[DensityPoint, ...]
    peak_density: float
    peak_time: float | None


@dataclass(frozen=True)
class StyleSpec:
    """Dynamic ASS style values computed for one comment."""

    font_name: str
    font_size: int
    primary_color: int
    alpha: int
    outline_width: float
    outline_color: int
    shadow: float


@dataclass(frozen=True)
class RenderProfile:
    """Tunable rendering strategy loaded from a JSON profile."""

    name: str
    screen_width: int
    screen_height: int
    font_name: str
    base_font_size: int
    min_font_size: int
    max_font_size: int
    line_height_ratio: float
    margin_x: int
    margin_y: int
    scroll_speed: float
    scroll_padding: int
    scroll_gap_px: float
    fixed_duration: float
    fixed_gap_seconds: float
    saliency_penalty: float
    saliency_avoid_threshold: float
    density_window: float
    density_step: float
    density_saturation: float
    hot_weight_density: float
    hot_weight_keyword: float
    keywords: tuple[tuple[str, float], ...]
    alpha_base: int
    alpha_density_decay: int
    alpha_max: int
    outline_min: float
    outline_max: float
    outline_brightness_gain: float
    outline_contrast_gain: float
    outline_saliency_gain: float
    shadow: float

    def keyword_map(self) -> Mapping[str, float]:
        return dict(self.keywords)


@dataclass(frozen=True)
class LayoutPlacement:
    """Final screen placement for one comment."""

    comment: DanmakuComment
    style: StyleSpec
    kind: str
    lane: int
    x1: float
    y1: float
    x2: float
    y2: float
    start_time: float
    end_time: float
    text_width: float
    conflicts: int
    saliency_cost: float
    avoids_saliency: bool


@dataclass
class LayoutResult:
    """Layout output and collision/saliency statistics."""

    placements: tuple[LayoutPlacement, ...]
    lane_count: int
    collision_count: int
    conflicting_placements: int
    saliency_avoided: int
    mean_saliency_cost: float
    lane_usage: dict[str, list[int]] = field(default_factory=dict)
