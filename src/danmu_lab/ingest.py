"""JSON loading and validation for comments, frame data and profiles."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from .schema import (
    DanmakuComment,
    FrameFeature,
    RenderProfile,
    SaliencyRegion,
    mode_kind,
)


class IngestError(ValueError):
    """Raised when a JSON document cannot be parsed into pipeline inputs."""


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise IngestError(f"{name} must be a JSON object")
    return value


def _require_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise IngestError(f"{name} must be a JSON array")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise IngestError(f"{name} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise IngestError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise IngestError(f"{name} must be finite")
    return result


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise IngestError(f"{name} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 10)
        except ValueError as exc:
            raise IngestError(f"{name} must be an integer") from exc
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise IngestError(f"{name} must be an integer")


def _parse_color(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise IngestError(f"{name} must be an RGB color")
    if isinstance(value, int):
        color = value
    elif isinstance(value, float) and value.is_integer():
        color = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("#"):
            hex_part = text[1:]
            if len(hex_part) not in (3, 6) or any(
                ch not in "0123456789abcdefABCDEF" for ch in hex_part
            ):
                raise IngestError(f"{name} must be a 3- or 6-digit hex color")
            if len(hex_part) == 3:
                hex_part = "".join(ch * 2 for ch in hex_part)
            color = int(hex_part, 16)
        else:
            try:
                color = int(text, 0)
            except ValueError as exc:
                raise IngestError(f"{name} must be an RGB color") from exc
    else:
        raise IngestError(f"{name} must be an RGB color")
    if not 0 <= color <= 0xFFFFFF:
        raise IngestError(f"{name} must be in range 0..0xFFFFFF")
    return color


def _normalize_text(text: str) -> str:
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()


def parse_comments(data: Any) -> tuple[list[DanmakuComment], list[str]]:
    """Parse standard danmaku JSON fields: time, mode, color, user, text.

    The document may be a top-level array or an object with a ``comments``
    array. Malformed items are skipped with a warning so one bad entry does
    not discard a whole batch.
    """
    if isinstance(data, dict):
        raw_items = _require_list(data.get("comments"), "comments")
    else:
        raw_items = _require_list(data, "comments")

    parsed: list[tuple[float, int, DanmakuComment]] = []
    warnings: list[str] = []

    for position, item in enumerate(raw_items):
        if not isinstance(item, dict):
            warnings.append(f"comment[{position}]: skipped, item is not an object")
            continue

        raw_text = item.get("text")
        if not isinstance(raw_text, str):
            warnings.append(f"comment[{position}]: skipped, text must be a string")
            continue
        text = _normalize_text(raw_text)
        if not text:
            warnings.append(f"comment[{position}]: skipped, text is empty")
            continue

        if "time" not in item:
            warnings.append(f"comment[{position}]: skipped, missing time")
            continue
        try:
            time_value = _as_float(item["time"], "time")
        except IngestError as exc:
            warnings.append(f"comment[{position}]: skipped, {exc}")
            continue
        if time_value < 0.0:
            warnings.append(f"comment[{position}]: skipped, time must be >= 0")
            continue

        raw_mode = item.get("mode")
        try:
            mode = 1 if raw_mode is None else _as_int(raw_mode, "mode")
        except IngestError as exc:
            warnings.append(f"comment[{position}]: skipped, {exc}")
            continue
        if mode_kind(mode) is None:
            warnings.append(f"comment[{position}]: skipped, unsupported mode {mode}")
            continue

        raw_color = item.get("color")
        try:
            color = 0xFFFFFF if raw_color is None else _parse_color(raw_color, "color")
        except IngestError as exc:
            warnings.append(f"comment[{position}]: skipped, {exc}")
            continue

        raw_user = item.get("user")
        if raw_user is None:
            user = ""
        elif isinstance(raw_user, str):
            user = raw_user
        else:
            user = str(raw_user)

        comment = DanmakuComment(
            index=0,
            time=time_value,
            text=text,
            mode=mode,
            color=color,
            user=user,
        )
        parsed.append((time_value, position, comment))

    parsed.sort(key=lambda entry: (entry[0], entry[1]))
    comments = [
        replace(comment, index=index)
        for index, (_, _, comment) in enumerate(parsed)
    ]
    return comments, warnings


def parse_frames(data: Any) -> tuple[list[FrameFeature], list[str]]:
    """Parse frame-level brightness and normalized saliency regions."""
    if isinstance(data, dict):
        raw_items = _require_list(data.get("frames"), "frames")
    else:
        raw_items = _require_list(data, "frames")

    frames: list[FrameFeature] = []
    warnings: list[str] = []

    for position, item in enumerate(raw_items):
        if not isinstance(item, dict):
            warnings.append(f"frame[{position}]: skipped, item is not an object")
            continue

        try:
            if "time" not in item:
                raise IngestError("missing time")
            time_value = _as_float(item["time"], "time")
            if time_value < 0.0:
                raise IngestError("time must be >= 0")
            if "brightness" not in item:
                raise IngestError("missing brightness")
            brightness = _as_float(item["brightness"], "brightness")
            if not 0.0 <= brightness <= 1.0:
                raise IngestError("brightness must be in range 0..1")

            raw_regions = item.get("regions", [])
            raw_regions = _require_list(raw_regions, "regions")
            regions: list[SaliencyRegion] = []
            for region_index, raw_region in enumerate(raw_regions):
                if not isinstance(raw_region, dict):
                    raise IngestError(f"region[{region_index}] is not an object")
                x = _as_float(raw_region.get("x"), f"region[{region_index}].x")
                y = _as_float(raw_region.get("y"), f"region[{region_index}].y")
                width = _as_float(
                    raw_region.get("width"), f"region[{region_index}].width"
                )
                height = _as_float(
                    raw_region.get("height"), f"region[{region_index}].height"
                )
                score = _as_float(
                    raw_region.get("score"), f"region[{region_index}].score"
                )
                if width <= 0.0 or height <= 0.0:
                    raise IngestError(
                        f"region[{region_index}] width/height must be > 0"
                    )
                if x < 0.0 or y < 0.0 or x + width > 1.000001 or y + height > 1.000001:
                    raise IngestError(
                        f"region[{region_index}] must stay inside normalized bounds"
                    )
                if not 0.0 <= score <= 1.0:
                    raise IngestError(
                        f"region[{region_index}] score must be in range 0..1"
                    )
                regions.append(
                    SaliencyRegion(
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        score=score,
                    )
                )

            if "saliency" in item:
                saliency = _as_float(item["saliency"], "saliency")
                if not 0.0 <= saliency <= 1.0:
                    raise IngestError("saliency must be in range 0..1")
            else:
                saliency = max((region.score for region in regions), default=0.0)
        except IngestError as exc:
            warnings.append(f"frame[{position}]: skipped, {exc}")
            continue

        frames.append(
            FrameFeature(
                time=time_value,
                brightness=brightness,
                saliency=saliency,
                regions=tuple(regions),
            )
        )

    frames.sort(key=lambda frame: frame.time)
    return frames, warnings


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in data:
        raise IngestError(f"profile missing section: {key}")
    return _require_mapping(data[key], key)


def _field_float(section: dict[str, Any], key: str, label: str) -> float:
    if key not in section:
        raise IngestError(f"profile missing field: {label}.{key}")
    return _as_float(section[key], f"{label}.{key}")


def _field_int(section: dict[str, Any], key: str, label: str) -> int:
    if key not in section:
        raise IngestError(f"profile missing field: {label}.{key}")
    return _as_int(section[key], f"{label}.{key}")


def _field_str(section: dict[str, Any], key: str, label: str) -> str:
    if key not in section:
        raise IngestError(f"profile missing field: {label}.{key}")
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise IngestError(f"profile field {label}.{key} must be a non-empty string")
    return value.strip()


_DISALLOWED_FONT_CHARS = {",", "\r", "\n", "\u2028", "\u2029"}


def _field_font_name(section: dict[str, Any], key: str, label: str) -> str:
    if key not in section:
        raise IngestError(f"profile missing field: {label}.{key}")
    raw_value = section[key]
    if not isinstance(raw_value, str):
        raise IngestError(f"profile field {label}.{key} must be a non-empty string")
    for ch in raw_value:
        if ch in _DISALLOWED_FONT_CHARS or ord(ch) < 32 or ord(ch) == 127:
            raise IngestError(
                f"profile field {label}.{key} must not contain commas, newlines, or control characters"
            )
    value = raw_value.strip()
    if not value:
        raise IngestError(f"profile field {label}.{key} must be a non-empty string")
    return value


def parse_profile(data: Any) -> RenderProfile:
    """Parse and validate a render profile JSON object."""
    root = _require_mapping(data, "profile")

    profile_name = root.get("profile_name", "default")
    if not isinstance(profile_name, str) or not profile_name.strip():
        raise IngestError("profile_name must be a non-empty string")

    screen = _section(root, "screen")
    font = _section(root, "font")
    margins = _section(root, "margins")
    layout = _section(root, "layout")
    features = _section(root, "features")
    style = _section(root, "style")

    screen_width = _field_int(screen, "width", "screen")
    screen_height = _field_int(screen, "height", "screen")
    if screen_width <= 0 or screen_height <= 0:
        raise IngestError("screen width/height must be > 0")

    font_name = _field_font_name(font, "name", "font")
    base_font_size = _field_int(font, "base_size", "font")
    min_font_size = _field_int(font, "min_size", "font")
    max_font_size = _field_int(font, "max_size", "font")
    line_height_ratio = _field_float(font, "line_height_ratio", "font")
    if min_font_size <= 0:
        raise IngestError("font.min_size must be > 0")
    if not min_font_size <= base_font_size <= max_font_size:
        raise IngestError("font sizes must satisfy min_size <= base_size <= max_size")
    if line_height_ratio < 1.0:
        raise IngestError("font.line_height_ratio must be >= 1.0")

    margin_x = _field_int(margins, "x", "margins")
    margin_y = _field_int(margins, "y", "margins")
    if margin_x < 0 or margin_y < 0:
        raise IngestError("margins must be >= 0")
    if 2 * margin_x >= screen_width:
        raise IngestError("horizontal margins leave no space for comments")
    if 2 * margin_y >= screen_height:
        raise IngestError("vertical margins leave no space for tracks")

    scroll_speed = _field_float(layout, "scroll_speed_px_per_sec", "layout")
    scroll_padding = _field_int(layout, "scroll_padding", "layout")
    scroll_gap_px = _field_float(layout, "scroll_gap_px", "layout")
    fixed_duration = _field_float(layout, "fixed_duration", "layout")
    fixed_gap_seconds = _field_float(layout, "fixed_gap_seconds", "layout")
    saliency_penalty = _field_float(layout, "saliency_penalty", "layout")
    saliency_avoid_threshold = _field_float(
        layout, "saliency_avoid_threshold", "layout"
    )
    if scroll_speed <= 0.0:
        raise IngestError("layout.scroll_speed_px_per_sec must be > 0")
    if scroll_padding < 0 or scroll_gap_px < 0.0:
        raise IngestError("layout scroll padding/gap must be >= 0")
    if fixed_duration <= 0.0 or fixed_gap_seconds < 0.0:
        raise IngestError("layout fixed duration/gap is invalid")
    if saliency_penalty < 0.0:
        raise IngestError("layout.saliency_penalty must be >= 0")
    if not 0.0 <= saliency_avoid_threshold <= 1.0:
        raise IngestError("layout.saliency_avoid_threshold must be in range 0..1")

    density_window = _field_float(features, "density_window", "features")
    density_step = _field_float(features, "density_step", "features")
    density_saturation = _field_float(features, "density_saturation", "features")
    hot_weight_density = _field_float(features, "hot_weight_density", "features")
    hot_weight_keyword = _field_float(features, "hot_weight_keyword", "features")
    if density_window <= 0.0 or density_step <= 0.0 or density_saturation <= 0.0:
        raise IngestError("features density parameters must be > 0")
    if hot_weight_density < 0.0 or hot_weight_keyword < 0.0:
        raise IngestError("features hot weights must be >= 0")
    if hot_weight_density + hot_weight_keyword <= 0.0:
        raise IngestError("features hot weights cannot both be zero")

    raw_keywords = features.get("keywords", {})
    raw_keywords = _require_mapping(raw_keywords, "features.keywords")
    keywords: list[tuple[str, float]] = []
    for keyword, weight in raw_keywords.items():
        if not isinstance(keyword, str) or not keyword.strip():
            raise IngestError("features.keywords keys must be non-empty strings")
        weight_value = _as_float(weight, f"features.keywords[{keyword}]")
        if weight_value < 0.0:
            raise IngestError("features.keywords weights must be >= 0")
        keywords.append((keyword, weight_value))

    alpha_base = _field_int(style, "alpha_base", "style")
    alpha_density_decay = _field_int(style, "alpha_density_decay", "style")
    alpha_max = _field_int(style, "alpha_max", "style")
    outline_min = _field_float(style, "outline_min", "style")
    outline_max = _field_float(style, "outline_max", "style")
    outline_brightness_gain = _field_float(
        style, "outline_brightness_gain", "style"
    )
    outline_contrast_gain = _field_float(style, "outline_contrast_gain", "style")
    outline_saliency_gain = _field_float(style, "outline_saliency_gain", "style")
    shadow = _field_float(style, "shadow", "style")
    if not 0 <= alpha_base <= alpha_max <= 255:
        raise IngestError("style alpha values must satisfy 0 <= base <= max <= 255")
    if alpha_density_decay < 0:
        raise IngestError("style.alpha_density_decay must be >= 0")
    if outline_min < 0.0 or outline_min > outline_max:
        raise IngestError("style outline range is invalid")
    if (
        outline_brightness_gain < 0.0
        or outline_contrast_gain < 0.0
        or outline_saliency_gain < 0.0
    ):
        raise IngestError("style outline gains must be >= 0")
    if shadow < 0.0:
        raise IngestError("style.shadow must be >= 0")

    return RenderProfile(
        name=profile_name.strip(),
        screen_width=screen_width,
        screen_height=screen_height,
        font_name=font_name,
        base_font_size=base_font_size,
        min_font_size=min_font_size,
        max_font_size=max_font_size,
        line_height_ratio=line_height_ratio,
        margin_x=margin_x,
        margin_y=margin_y,
        scroll_speed=scroll_speed,
        scroll_padding=scroll_padding,
        scroll_gap_px=scroll_gap_px,
        fixed_duration=fixed_duration,
        fixed_gap_seconds=fixed_gap_seconds,
        saliency_penalty=saliency_penalty,
        saliency_avoid_threshold=saliency_avoid_threshold,
        density_window=density_window,
        density_step=density_step,
        density_saturation=density_saturation,
        hot_weight_density=hot_weight_density,
        hot_weight_keyword=hot_weight_keyword,
        keywords=tuple(keywords),
        alpha_base=alpha_base,
        alpha_density_decay=alpha_density_decay,
        alpha_max=alpha_max,
        outline_min=outline_min,
        outline_max=outline_max,
        outline_brightness_gain=outline_brightness_gain,
        outline_contrast_gain=outline_contrast_gain,
        outline_saliency_gain=outline_saliency_gain,
        shadow=shadow,
    )


def _load_json(path: str | Path) -> Any:
    target = Path(path)
    try:
        with target.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise IngestError(f"cannot read {target}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise IngestError(f"invalid JSON in {target}: {exc}") from exc


def load_comments(path: str | Path) -> tuple[list[DanmakuComment], list[str]]:
    return parse_comments(_load_json(path))


def load_frames(path: str | Path) -> tuple[list[FrameFeature], list[str]]:
    return parse_frames(_load_json(path))


def load_profile(path: str | Path) -> RenderProfile:
    return parse_profile(_load_json(path))
