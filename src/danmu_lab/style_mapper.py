"""Map extracted features to dynamic ASS style values."""

from __future__ import annotations

import math
from typing import Sequence

from .schema import (
    DanmakuComment,
    FeatureVector,
    RenderProfile,
    StyleSpec,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _linearize_channel(value: int) -> float:
    channel = value / 255.0
    if channel <= 0.04045:
        return channel / 12.92
    return math.pow((channel + 0.055) / 1.055, 2.4)


def relative_luminance(color: int) -> float:
    """Compute relative luminance of a 0xRRGGBB color in [0, 1]."""
    red = _linearize_channel((color >> 16) & 0xFF)
    green = _linearize_channel((color >> 8) & 0xFF)
    blue = _linearize_channel(color & 0xFF)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def map_style(
    feature: FeatureVector,
    comment: DanmakuComment,
    profile: RenderProfile,
) -> StyleSpec:
    """Derive font size, alpha decay and contrast-compensated outline."""
    prominence = _clamp(feature.keyword_weight, 0.0, 1.0)
    density_ratio = _clamp(feature.density_ratio, 0.0, 1.0)
    brightness = _clamp(feature.brightness, 0.0, 1.0)
    saliency = _clamp(feature.saliency, 0.0, 1.0)

    scaled_size = (
        profile.base_font_size
        + (profile.max_font_size - profile.base_font_size) * prominence
        - (profile.base_font_size - profile.min_font_size)
        * density_ratio
        * (1.0 - prominence)
    )
    font_size = int(
        round(
            _clamp(
                scaled_size,
                float(profile.min_font_size),
                float(profile.max_font_size),
            )
        )
    )

    # ASS alpha: 0 is opaque and 255 is fully transparent. Ordinary comments
    # fade more strongly during dense periods while prominent comments stay clear.
    alpha_value = profile.alpha_base + (
        profile.alpha_density_decay * density_ratio * (1.0 - prominence)
    )
    alpha = int(round(_clamp(alpha_value, 0.0, float(profile.alpha_max))))

    text_luminance = relative_luminance(comment.color)
    # Pick black or white outline by combined distance from background and text.
    black_score = brightness + text_luminance
    white_score = (1.0 - brightness) + (1.0 - text_luminance)
    outline_color = 0x000000 if black_score >= white_score else 0xFFFFFF

    contrast_gap = abs(text_luminance - brightness)
    demand = _clamp(
        profile.outline_brightness_gain * brightness
        + profile.outline_contrast_gain * (1.0 - contrast_gap)
        + profile.outline_saliency_gain * saliency,
        0.0,
        1.0,
    )
    outline_width = profile.outline_min + (
        profile.outline_max - profile.outline_min
    ) * demand

    return StyleSpec(
        font_name=profile.font_name,
        font_size=font_size,
        primary_color=comment.color,
        alpha=alpha,
        outline_width=round(outline_width, 2),
        outline_color=outline_color,
        shadow=profile.shadow,
    )


def map_styles(
    comments: Sequence[DanmakuComment],
    features: Sequence[FeatureVector],
    profile: RenderProfile,
) -> tuple[StyleSpec, ...]:
    """Map aligned comment/feature sequences to style specifications."""
    if len(comments) != len(features):
        raise ValueError("comments and features must have the same length")
    return tuple(
        map_style(feature, comment, profile)
        for comment, feature in zip(comments, features)
    )
