"""Unit and integration tests for the DanmuRenderLab pipeline."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from danmu_lab.ass_exporter import (
    escape_ass_text,
    format_ass_override_color,
    format_ass_style_color,
    format_ass_time,
    render_ass,
    write_ass,
)
from danmu_lab.cli import main, run_pipeline
from danmu_lab.features import (
    FrameProvider,
    compute_density_curve,
    density_at,
    extract_features,
    keyword_weight,
)
from danmu_lab.ingest import (
    IngestError,
    load_comments,
    load_frames,
    load_profile,
    parse_comments,
    parse_frames,
    parse_profile,
)
from danmu_lab.layout import estimate_text_width, lane_geometry, layout_comments
from danmu_lab.schema import (
    DanmakuComment,
    FeatureVector,
    FrameFeature,
    SaliencyRegion,
)
from danmu_lab.style_mapper import map_style, map_styles, relative_luminance


def default_profile():
    return load_profile(ROOT / "config" / "default_profile.json")


def make_comment(
    index: int,
    time_value: float,
    text: str = "测试弹幕",
    mode: int = 1,
    color: int = 0xFFFFFF,
) -> DanmakuComment:
    return DanmakuComment(
        index=index,
        time=time_value,
        text=text,
        mode=mode,
        color=color,
        user=f"viewer_{index}",
    )


def run_layout(comments, frames=None, profile=None):
    profile = profile or default_profile()
    frames = frames or []
    features = extract_features(comments, frames, profile)
    styles = map_styles(comments, features.vectors, profile)
    return layout_comments(
        comments,
        features.vectors,
        styles,
        frames,
        profile,
    )


class IngestTests(unittest.TestCase):
    def test_parse_standard_comment_fields(self):
        data = [
            {
                "time": 2.0,
                "mode": 1,
                "color": 16711680,
                "user": "u1",
                "text": " 第一条\n弹幕 ",
            },
            {"time": 0.5, "text": "默认字段"},
            {
                "time": "1.5",
                "mode": "5",
                "color": "#00FF00",
                "user": 7,
                "text": "顶部",
            },
            {"time": 3.0, "text": ""},
            {"time": -1.0, "text": "负时间"},
            {"time": 4.0, "mode": 7, "text": "特殊模式"},
            {"time": 5.0, "color": "not-a-color", "text": "坏颜色"},
            {"mode": 1, "text": "缺少时间"},
            "not-an-object",
        ]
        comments, warnings = parse_comments(data)

        self.assertEqual(len(comments), 3)
        self.assertEqual(len(warnings), 6)
        self.assertEqual([item.time for item in comments], [0.5, 1.5, 2.0])
        self.assertEqual([item.index for item in comments], [0, 1, 2])
        self.assertEqual(comments[0].text, "默认字段")
        self.assertEqual(comments[0].mode, 1)
        self.assertEqual(comments[0].color, 0xFFFFFF)
        self.assertEqual(comments[0].user, "")
        self.assertEqual(comments[1].mode, 5)
        self.assertEqual(comments[1].color, 0x00FF00)
        self.assertEqual(comments[1].user, "7")
        self.assertEqual(comments[2].text, "第一条 弹幕")
        self.assertEqual(comments[2].color, 0xFF0000)

    def test_object_wrapper_and_sample_files(self):
        comments, warnings = parse_comments(
            {"comments": [{"time": 1.0, "text": "对象包装"}]}
        )
        self.assertEqual(len(comments), 1)
        self.assertEqual(warnings, [])

        sample_comments, comment_warnings = load_comments(
            ROOT / "samples" / "sample_comments.json"
        )
        self.assertGreater(len(sample_comments), 20)
        self.assertEqual(comment_warnings, [])
        self.assertIn(4, {item.mode for item in sample_comments})
        self.assertIn(5, {item.mode for item in sample_comments})
        self.assertEqual(
            [item.time for item in sample_comments],
            sorted(item.time for item in sample_comments),
        )

        frames, frame_warnings = load_frames(
            ROOT / "samples" / "frame_saliency.json"
        )
        self.assertGreater(len(frames), 5)
        self.assertEqual(frame_warnings, [])
        self.assertTrue(all(0.0 <= frame.brightness <= 1.0 for frame in frames))

    def test_parse_frames_validation_and_defaults(self):
        data = {
            "frames": [
                {
                    "time": 1.0,
                    "brightness": 0.5,
                    "regions": [
                        {
                            "x": 0.1,
                            "y": 0.2,
                            "width": 0.3,
                            "height": 0.4,
                            "score": 0.8,
                        }
                    ],
                },
                {
                    "time": 2.0,
                    "brightness": 0.4,
                    "regions": [
                        {
                            "x": 0.9,
                            "y": 0.0,
                            "width": 0.2,
                            "height": 0.2,
                            "score": 0.5,
                        }
                    ],
                },
            ]
        }
        frames, warnings = parse_frames(data)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(frames[0].saliency, 0.8)
        self.assertEqual(len(frames[0].regions), 1)

    def test_profile_loading_and_validation(self):
        profile = default_profile()
        self.assertEqual(profile.name, "default")
        self.assertEqual(profile.screen_width, 1920)
        self.assertIn("高能", dict(profile.keywords))
        self.assertGreater(profile.density_saturation, 0.0)

        raw = json.loads(
            (ROOT / "config" / "default_profile.json").read_text(
                encoding="utf-8"
            )
        )
        broken = json.loads(json.dumps(raw))
        del broken["screen"]
        with self.assertRaises(IngestError):
            parse_profile(broken)

        broken = json.loads(json.dumps(raw))
        broken["font"]["min_size"] = 100
        with self.assertRaises(IngestError):
            parse_profile(broken)

    def test_invalid_comment_document_raises(self):
        with self.assertRaises(IngestError):
            parse_comments({"not_comments": []})
        with self.assertRaises(IngestError):
            parse_frames({"frames": "bad"})

    def test_parse_color_shorthand_float_and_invalid_hex(self):
        data = [
            {"time": 1.0, "color": "#FFF", "text": "三位白色"},
            {"time": 2.0, "color": "#0fA", "text": "三位青色"},
            {"time": 3.0, "color": 16777215.0, "text": "整数浮点"},
            {"time": 4.0, "color": 0.0, "text": "零浮点"},
            {"time": 5.0, "color": "#1234", "text": "四位非法"},
            {"time": 6.0, "color": "#12", "text": "两位非法"},
            {"time": 7.0, "color": "#+FF", "text": "带符号非法"},
            {"time": 8.0, "color": "#1_2345", "text": "带下划线非法"},
            {"time": 9.0, "color": 16777215.5, "text": "非整数浮点"},
            {"time": 10.0, "color": float("nan"), "text": "NaN颜色"},
            {"time": 11.0, "color": float("inf"), "text": "Inf颜色"},
        ]
        comments, warnings = parse_comments(data)

        self.assertEqual(len(comments), 4)
        self.assertEqual(len(warnings), 7)
        self.assertEqual(comments[0].color, 0xFFFFFF)
        self.assertEqual(comments[1].color, 0x00FFAA)
        self.assertEqual(comments[2].color, 0xFFFFFF)
        self.assertEqual(comments[3].color, 0x000000)

    def test_parse_comments_explicit_null_optional_fields(self):
        data = [
            {
                "time": 1.0,
                "mode": None,
                "color": None,
                "user": None,
                "text": "显式空值",
            },
            {
                "time": 2.0,
                "mode": 1,
                "color": 0,
                "user": "",
                "text": "纯黑颜色",
            },
        ]
        comments, warnings = parse_comments(data)

        self.assertEqual(warnings, [])
        self.assertEqual(len(comments), 2)
        self.assertEqual(comments[0].mode, 1)
        self.assertEqual(comments[0].color, 0xFFFFFF)
        self.assertEqual(comments[0].user, "")
        self.assertEqual(comments[1].color, 0x000000)

    def test_profile_validation_rejects_unsafe_values(self):
        raw = json.loads(
            (ROOT / "config" / "default_profile.json").read_text(
                encoding="utf-8"
            )
        )

        # Boundary: line_height_ratio == 1.0 is allowed, < 1.0 is rejected.
        valid_ratio = json.loads(json.dumps(raw))
        valid_ratio["font"]["line_height_ratio"] = 1.0
        self.assertEqual(parse_profile(valid_ratio).line_height_ratio, 1.0)

        bad_ratio = json.loads(json.dumps(raw))
        bad_ratio["font"]["line_height_ratio"] = 0.5
        with self.assertRaises(IngestError):
            parse_profile(bad_ratio)

        # Horizontal margins must leave positive width (2 * margin_x < screen_width).
        for margin_x in (960, 1000):
            bad_margin = json.loads(json.dumps(raw))
            bad_margin["margins"]["x"] = margin_x
            with self.assertRaises(IngestError):
                parse_profile(bad_margin)

        # ASS-breaking characters in font.name must be rejected.
        for bad_name in ("Arial,Bold\nEvil", "Arial,Bold", "Arial\n", "Arial\r"):
            bad_font = json.loads(json.dumps(raw))
            bad_font["font"]["name"] = bad_name
            with self.assertRaises(IngestError):
                parse_profile(bad_font)


class FeatureTests(unittest.TestCase):
    def test_density_curve_detects_cluster_peak(self):
        comments = [
            make_comment(0, 0.0),
            make_comment(1, 10.0),
            make_comment(2, 10.2),
            make_comment(3, 10.4),
            make_comment(4, 20.0),
        ]
        profile = replace(
            default_profile(),
            density_window=1.0,
            density_step=0.5,
            density_saturation=3.0,
        )
        curve = compute_density_curve(comments, 1.0, 0.5)
        self.assertTrue(curve)
        self.assertEqual(len(curve), 41)
        peak = max(curve, key=lambda point: point.density)
        self.assertEqual(peak.density, 3.0)
        self.assertAlmostEqual(peak.time, 10.0)

        result = extract_features(comments, [], profile)
        self.assertEqual(result.peak_density, 3.0)
        self.assertAlmostEqual(result.peak_time, 10.0)
        times = sorted(item.time for item in comments)
        self.assertEqual(density_at(times, 10.0, 1.0), 3.0)
        self.assertEqual(compute_density_curve([], 1.0, 0.5), [])

    def test_keyword_weight_and_hot_score(self):
        keyword_map = {"高能": 0.9, "名场面": 1.0, "BGM": 0.6}
        weight, matched = keyword_weight("前方高能名场面", keyword_map)
        self.assertEqual(weight, 1.0)
        self.assertEqual(set(matched), {"高能", "名场面"})
        self.assertEqual(keyword_weight("普通弹幕", keyword_map), (0.0, ()))

        profile = default_profile()
        comments = [
            make_comment(0, 1.0, "高能名场面", color=0xFFFFFF),
            make_comment(1, 1.0, "普通弹幕", color=0xFFFFFF),
        ]
        result = extract_features(comments, [], profile)
        self.assertGreater(
            result.vectors[0].keyword_weight,
            result.vectors[1].keyword_weight,
        )
        self.assertGreater(
            result.vectors[0].hot_score,
            result.vectors[1].hot_score,
        )
        self.assertGreaterEqual(result.vectors[0].hot_score, 0.0)
        self.assertLessEqual(result.vectors[0].hot_score, 1.0)

    def test_frame_lookup_and_feature_alignment(self):
        frames = [
            FrameFeature(
                time=0.0,
                brightness=0.2,
                saliency=0.3,
                regions=(SaliencyRegion(0.1, 0.1, 0.2, 0.2, 0.3),),
            ),
            FrameFeature(
                time=10.0,
                brightness=0.9,
                saliency=0.8,
                regions=(SaliencyRegion(0.2, 0.2, 0.3, 0.3, 0.8),),
            ),
        ]
        provider = FrameProvider(frames)
        self.assertEqual(provider.at(1.0).brightness, 0.2)
        self.assertEqual(provider.at(9.0).brightness, 0.9)
        self.assertEqual(FrameProvider([]).at(3.0).brightness, 0.5)

        profile = default_profile()
        comments = [
            make_comment(0, 1.0, "高能"),
            make_comment(1, 9.0, "普通"),
        ]
        result = extract_features(comments, frames, profile)
        self.assertEqual(len(result.vectors), 2)
        self.assertEqual(result.vectors[0].comment_index, 0)
        self.assertEqual(result.vectors[1].comment_index, 1)
        self.assertEqual(result.vectors[0].brightness, 0.2)
        self.assertEqual(result.vectors[1].brightness, 0.9)
        self.assertEqual(result.vectors[0].matched_keywords, ("高能",))

    def test_style_mapping_scales_and_contrast(self):
        profile = default_profile()
        comment = make_comment(0, 0.0, "测试", color=0xFFFFFF)
        low = FeatureVector(
            comment_index=0,
            time=0.0,
            density=0.0,
            density_ratio=0.0,
            keyword_weight=0.0,
            hot_score=0.0,
            brightness=0.2,
            saliency=0.2,
        )
        hot = FeatureVector(
            comment_index=0,
            time=0.0,
            density=3.0,
            density_ratio=1.0,
            keyword_weight=1.0,
            hot_score=1.0,
            brightness=0.2,
            saliency=0.2,
        )
        dense = replace(low, density=3.0, density_ratio=1.0)

        low_style = map_style(low, comment, profile)
        hot_style = map_style(hot, comment, profile)
        dense_style = map_style(dense, comment, profile)

        self.assertGreater(hot_style.font_size, low_style.font_size)
        self.assertGreaterEqual(dense_style.alpha, low_style.alpha)
        self.assertLessEqual(dense_style.alpha, profile.alpha_max)
        self.assertEqual(low_style.primary_color, comment.color)
        self.assertEqual(low_style.font_name, profile.font_name)

        bright_feature = replace(low, brightness=0.9, saliency=0.8)
        dark_comment = make_comment(1, 0.0, "深色", color=0x000000)
        dark_feature = replace(low, brightness=0.1, saliency=0.2)
        bright_style = map_style(bright_feature, comment, profile)
        dark_style = map_style(dark_feature, dark_comment, profile)
        self.assertEqual(bright_style.outline_color, 0x000000)
        self.assertEqual(dark_style.outline_color, 0xFFFFFF)
        self.assertGreater(
            bright_style.outline_width,
            map_style(low, comment, profile).outline_width,
        )
        self.assertAlmostEqual(relative_luminance(0xFFFFFF), 1.0, places=5)
        self.assertAlmostEqual(relative_luminance(0x000000), 0.0, places=5)

    def test_map_styles_length_check(self):
        profile = default_profile()
        with self.assertRaises(ValueError):
            map_styles([make_comment(0, 0.0)], [], profile)

    def test_style_mapping_density_sweep_monotonicity(self):
        default = default_profile()
        high_density_weight = replace(
            default,
            hot_weight_density=0.85,
            hot_weight_keyword=0.15,
        )
        comment = make_comment(0, 0.0, "普通弹幕", color=0xFFFFFF)
        ratios = [step / 10.0 for step in range(11)]

        for profile in (default, high_density_weight):
            weight_sum = (
                profile.hot_weight_density + profile.hot_weight_keyword
            )
            for kw_weight in (0.0, 0.4, 0.8, 1.0):
                font_sizes: list[int] = []
                alphas: list[int] = []
                for ratio in ratios:
                    hot_score = (
                        profile.hot_weight_density * ratio
                        + profile.hot_weight_keyword * kw_weight
                    ) / weight_sum
                    feature = FeatureVector(
                        comment_index=0,
                        time=0.0,
                        density=ratio * profile.density_saturation,
                        density_ratio=ratio,
                        keyword_weight=kw_weight,
                        hot_score=hot_score,
                        brightness=0.4,
                        saliency=0.2,
                    )
                    style = map_style(feature, comment, profile)
                    self.assertGreaterEqual(
                        style.font_size,
                        profile.min_font_size,
                    )
                    self.assertLessEqual(
                        style.font_size,
                        profile.max_font_size,
                    )
                    self.assertGreaterEqual(style.alpha, 0)
                    self.assertLessEqual(style.alpha, profile.alpha_max)
                    font_sizes.append(style.font_size)
                    alphas.append(style.alpha)

                for prev, curr in zip(font_sizes, font_sizes[1:]):
                    self.assertLessEqual(curr, prev)
                for prev, curr in zip(alphas, alphas[1:]):
                    self.assertGreaterEqual(curr, prev)

                if kw_weight == 0.0:
                    self.assertEqual(font_sizes[0], profile.base_font_size)
                    self.assertEqual(font_sizes[-1], profile.min_font_size)
                    self.assertEqual(alphas[0], profile.alpha_base)
                    self.assertGreater(alphas[-1], alphas[0])

    def test_style_mapping_boundaries_and_alpha_cap(self):
        profile = default_profile()
        comment = make_comment(0, 0.0, "边界测试", color=0xFFFFFF)

        ordinary_peak = FeatureVector(
            comment_index=0,
            time=0.0,
            density=profile.density_saturation,
            density_ratio=1.0,
            keyword_weight=0.0,
            hot_score=0.55,
            brightness=0.5,
            saliency=0.0,
        )
        ordinary_style = map_style(ordinary_peak, comment, profile)
        self.assertEqual(ordinary_style.font_size, profile.min_font_size)
        self.assertEqual(
            ordinary_style.alpha,
            profile.alpha_base + profile.alpha_density_decay,
        )

        prominent_peak = FeatureVector(
            comment_index=0,
            time=0.0,
            density=profile.density_saturation,
            density_ratio=1.0,
            keyword_weight=1.0,
            hot_score=1.0,
            brightness=0.5,
            saliency=0.0,
        )
        prominent_style = map_style(prominent_peak, comment, profile)
        self.assertEqual(prominent_style.font_size, profile.max_font_size)
        self.assertEqual(prominent_style.alpha, profile.alpha_base)

        high_decay_profile = replace(
            profile,
            alpha_base=40,
            alpha_density_decay=200,
            alpha_max=190,
        )
        capped_style = map_style(ordinary_peak, comment, high_decay_profile)
        self.assertEqual(capped_style.alpha, high_decay_profile.alpha_max)

    def test_style_mapping_low_vs_high_density_scenarios(self):
        profile = default_profile()
        low_density_comments = [
            make_comment(0, 1.0, "普通路过"),
            make_comment(1, 20.0, "名场面来了"),
        ]
        low_features = extract_features(low_density_comments, [], profile)
        low_styles = map_styles(
            low_density_comments,
            low_features.vectors,
            profile,
        )

        burst_comments = [
            make_comment(index, 5.0 + index * 0.05, "普通弹幕")
            for index in range(12)
        ] + [make_comment(12, 5.3, "高能名场面")]
        burst_features = extract_features(burst_comments, [], profile)
        burst_styles = map_styles(
            burst_comments,
            burst_features.vectors,
            profile,
        )

        # Low density: ordinary comment stays near base size and stays opaque.
        self.assertLess(low_styles[0].font_size, profile.base_font_size)
        self.assertGreater(low_styles[0].font_size, profile.min_font_size)
        self.assertEqual(low_styles[1].font_size, profile.max_font_size)
        self.assertEqual(low_styles[1].alpha, profile.alpha_base)

        # High density: ordinary burst comments shrink to min_font_size and fade
        # strongly, while prominent burst comment stays enlarged and opaque.
        ordinary_burst_style = burst_styles[6]
        prominent_burst_style = burst_styles[-1]
        self.assertEqual(ordinary_burst_style.font_size, profile.min_font_size)
        self.assertLess(ordinary_burst_style.font_size, low_styles[0].font_size)
        self.assertGreater(ordinary_burst_style.alpha, low_styles[0].alpha)
        self.assertEqual(
            prominent_burst_style.font_size,
            profile.max_font_size,
        )
        self.assertEqual(prominent_burst_style.alpha, profile.alpha_base)
        self.assertGreater(
            prominent_burst_style.font_size,
            ordinary_burst_style.font_size,
        )
        self.assertLess(
            prominent_burst_style.alpha,
            ordinary_burst_style.alpha,
        )


class LayoutTests(unittest.TestCase):
    def test_lane_geometry_and_text_width(self):
        profile = default_profile()
        lane_count, lane_height = lane_geometry(profile)
        self.assertEqual(lane_count, 11)
        self.assertGreater(lane_height, profile.max_font_size)
        wide = estimate_text_width("中文测试", 48)
        narrow = estimate_text_width("abcd", 48)
        self.assertGreater(wide, narrow)

    def test_scroll_collision_avoidance_and_high_density(self):
        profile = default_profile()
        comments = [
            make_comment(index, 1.0, "测试弹幕") for index in range(3)
        ]
        result = run_layout(comments, profile=profile)
        self.assertEqual(result.collision_count, 0)
        self.assertEqual(result.conflicting_placements, 0)
        self.assertEqual(len({item.lane for item in result.placements}), 3)

        dense_comments = [
            make_comment(index, 1.0, "高密度弹幕") for index in range(15)
        ]
        dense_result = run_layout(dense_comments, profile=profile)
        self.assertEqual(len(dense_result.placements), 15)
        self.assertGreater(dense_result.collision_count, 0)
        self.assertGreater(dense_result.conflicting_placements, 0)
        self.assertGreaterEqual(
            dense_result.collision_count,
            dense_result.conflicting_placements,
        )

    def test_fixed_modes_use_top_and_bottom_bands(self):
        profile = default_profile()
        comments = [
            make_comment(0, 1.0, "顶部固定", mode=5),
            make_comment(1, 1.0, "底部固定", mode=4),
            make_comment(2, 1.0, "顶部固定二", mode=5),
        ]
        result = run_layout(comments, profile=profile)
        self.assertEqual(result.collision_count, 0)
        top_items = [item for item in result.placements if item.kind == "top"]
        bottom_items = [
            item for item in result.placements if item.kind == "bottom"
        ]
        self.assertEqual(len(top_items), 2)
        self.assertEqual(len(bottom_items), 1)
        self.assertNotEqual(top_items[0].lane, top_items[1].lane)
        self.assertLess(top_items[0].y1, profile.screen_height / 2.0)
        self.assertGreater(bottom_items[0].y1, profile.screen_height / 2.0)

    def test_saliency_region_avoids_top_and_bottom_lanes(self):
        profile = default_profile()
        top_region = FrameFeature(
            time=1.0,
            brightness=0.5,
            saliency=0.9,
            regions=(SaliencyRegion(0.0, 0.0, 1.0, 0.25, 0.9),),
        )
        top_result = run_layout(
            [make_comment(0, 1.0, "避开顶部显著区")],
            frames=[top_region],
            profile=profile,
        )
        top_placement = top_result.placements[0]
        self.assertGreaterEqual(top_placement.lane, 3)
        self.assertEqual(top_placement.saliency_cost, 0.0)
        self.assertTrue(top_placement.avoids_saliency)

        bottom_region = FrameFeature(
            time=1.0,
            brightness=0.5,
            saliency=0.9,
            regions=(SaliencyRegion(0.0, 0.75, 1.0, 0.25, 0.9),),
        )
        bottom_result = run_layout(
            [make_comment(0, 1.0, "避开底部显著区", mode=4)],
            frames=[bottom_region],
            profile=profile,
        )
        bottom_placement = bottom_result.placements[0]
        self.assertGreaterEqual(bottom_placement.lane, 3)
        self.assertEqual(bottom_placement.saliency_cost, 0.0)
        self.assertTrue(bottom_placement.avoids_saliency)

    def test_layout_skips_unsupported_mode(self):
        profile = default_profile()
        comments = [make_comment(0, 1.0, "特殊", mode=7)]
        result = run_layout(comments, profile=profile)
        self.assertEqual(result.placements, ())
        self.assertEqual(result.collision_count, 0)


class AssExporterTests(unittest.TestCase):
    def test_time_and_color_formatting(self):
        self.assertEqual(format_ass_time(0.0), "0:00:00.00")
        self.assertEqual(format_ass_time(3661.239), "1:01:01.24")
        self.assertEqual(format_ass_time(-5.0), "0:00:00.00")
        self.assertEqual(
            format_ass_style_color(0x112233, 0x80),
            "&H80332211",
        )
        self.assertEqual(
            format_ass_override_color(0x112233),
            "&H332211&",
        )

    def test_text_escaping(self):
        escaped = escape_ass_text("测试{tag}\n下一行\\N")
        self.assertIn("\\{tag\\}", escaped)
        self.assertIn("下一行", escaped)
        self.assertNotIn("\n", escaped)
        self.assertIn("\\\\N", escaped)

    def test_render_ass_structure_and_events(self):
        profile = default_profile()
        comments, _ = load_comments(ROOT / "samples" / "sample_comments.json")
        frames, _ = load_frames(ROOT / "samples" / "frame_saliency.json")
        features = extract_features(comments, frames, profile)
        styles = map_styles(comments, features.vectors, profile)
        layout = layout_comments(
            comments,
            features.vectors,
            styles,
            frames,
            profile,
        )
        content = render_ass(layout.placements, profile)

        self.assertTrue(content.startswith("[Script Info]\n"))
        self.assertIn("[V4+ Styles]", content)
        self.assertIn("[Events]", content)
        self.assertIn("PlayResX: 1920", content)
        self.assertIn("PlayResY: 1080", content)
        self.assertIn("\\move(", content)
        self.assertIn("\\pos(", content)
        self.assertIn("\\fs", content)
        self.assertIn("\\alpha&H", content)
        self.assertIn("\\3c&H", content)
        dialogue_lines = [
            line
            for line in content.splitlines()
            if line.startswith("Dialogue:")
        ]
        self.assertEqual(len(dialogue_lines), len(layout.placements))
        self.assertTrue(all("Default,,0,0,0,," in line for line in dialogue_lines))

    def test_escaping_in_exported_dialogue_and_write(self):
        profile = default_profile()
        comments = [make_comment(0, 1.0, "文本{override}")]
        features = extract_features(comments, [], profile)
        styles = map_styles(comments, features.vectors, profile)
        layout = layout_comments(
            comments,
            features.vectors,
            styles,
            [],
            profile,
        )
        content = render_ass(layout.placements, profile)
        self.assertIn("文本\\{override\\}", content)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "preview.ass"
            returned = write_ass(target, layout.placements, profile)
            self.assertEqual(returned, target)
            self.assertEqual(target.read_text(encoding="utf-8"), content)


class PipelineTests(unittest.TestCase):
    def test_sample_pipeline_end_to_end(self):
        profile = default_profile()
        sample_comments, _ = load_comments(
            ROOT / "samples" / "sample_comments.json"
        )
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "preview.ass"
            report_path = Path(tmp) / "report.json"
            report = run_pipeline(
                ROOT / "samples" / "sample_comments.json",
                ROOT / "samples" / "frame_saliency.json",
                ROOT / "config" / "default_profile.json",
                output_path,
                report_path,
            )

            self.assertEqual(report["profile"], profile.name)
            self.assertEqual(report["inputs"]["comments"], len(sample_comments))
            self.assertEqual(report["inputs"]["warnings"], [])
            self.assertGreater(report["features"]["density_peak"], 0.0)
            self.assertIsNotNone(report["features"]["density_peak_time"])
            self.assertGreaterEqual(report["styles"]["min_font_size"], profile.min_font_size)
            self.assertLessEqual(report["styles"]["max_font_size"], profile.max_font_size)
            self.assertGreaterEqual(report["layout"]["saliency_avoided"], 1)
            self.assertEqual(
                sum(sum(counts) for counts in report["layout"]["lane_usage"].values()),
                len(sample_comments),
            )
            self.assertEqual(report["output"]["events"], len(sample_comments))
            self.assertGreaterEqual(report["elapsed_ms"], 0.0)
            self.assertTrue(output_path.exists())
            self.assertTrue(report_path.exists())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["output"]["events"], len(sample_comments))
            content = output_path.read_text(encoding="utf-8")
            self.assertEqual(
                content.count("Dialogue:"),
                len(sample_comments),
            )

    def test_cli_main_success_and_error_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "preview.ass"
            report_path = Path(tmp) / "report.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--comments",
                        str(ROOT / "samples" / "sample_comments.json"),
                        "--frames",
                        str(ROOT / "samples" / "frame_saliency.json"),
                        "--profile",
                        str(ROOT / "config" / "default_profile.json"),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("[DanmuRenderLab]", stdout.getvalue())
            self.assertTrue(output_path.exists())
            self.assertTrue(report_path.exists())

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(Path(tmp) / "missing.json"),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("error", stderr.getvalue())

    def test_cli_custom_comments_defaults_to_frameless(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            comments_path = tmp_path / "custom.json"
            output_path = tmp_path / "preview.ass"
            report_path = tmp_path / "report.json"
            comments_path.write_text(
                json.dumps(
                    [
                        {
                            "time": 8.0,
                            "mode": None,
                            "color": "#FFF",
                            "user": None,
                            "text": "自定义弹幕",
                        },
                        {
                            "time": 9.0,
                            "color": 16777215.0,
                            "text": "第二条",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(comments_path),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("frames=0", stdout.getvalue())
            self.assertEqual(stderr.getvalue(), "")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["inputs"]["comments"], 2)
            self.assertEqual(report["inputs"]["frames"], 0)
            self.assertEqual(report["inputs"]["warnings"], [])
            self.assertEqual(report["layout"]["mean_saliency_cost"], 0.0)
            self.assertGreaterEqual(report["layout"]["lane_usage"]["scroll"][0], 1)
            self.assertEqual(report["output"]["events"], 2)
            ass_content = output_path.read_text(encoding="utf-8")
            self.assertIn("\\c&HFFFFFF&", ass_content)
            self.assertNotIn("\\c&HFF0F00&", ass_content)

            # run_pipeline also supports frames_path=None directly.
            direct_report = run_pipeline(
                comments_path,
                output_path=tmp_path / "direct.ass",
                report_path=tmp_path / "direct_report.json",
            )
            self.assertEqual(direct_report["inputs"]["frames"], 0)
            self.assertEqual(direct_report["output"]["events"], 2)

    def test_cli_zero_args_loads_demo_frames_and_no_frames_disables_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            original_cwd = Path.cwd()
            try:
                os.chdir(tmp_path)
                stdout = io.StringIO()
                stderr = io.StringIO()
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    code = main([])
            finally:
                os.chdir(original_cwd)

            self.assertEqual(code, 0)
            self.assertEqual(stderr.getvalue(), "")
            report = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
            self.assertGreater(report["inputs"]["comments"], 20)
            self.assertGreater(report["inputs"]["frames"], 5)
            self.assertIn(f"frames={report['inputs']['frames']}", stdout.getvalue())

            # --no-frames disables bundled demo frames even when --comments is omitted.
            no_frames_out = tmp_path / "no_frames.ass"
            no_frames_report = tmp_path / "no_frames_report.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--no-frames",
                        "--output",
                        str(no_frames_out),
                        "--report",
                        str(no_frames_report),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("frames=0", stdout.getvalue())
            saved = json.loads(no_frames_report.read_text(encoding="utf-8"))
            self.assertGreater(saved["inputs"]["comments"], 20)
            self.assertEqual(saved["inputs"]["frames"], 0)

    def test_cli_all_skipped_comments_warnings_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_comments_path = tmp_path / "all_bad.json"
            bad_comments_path.write_text(
                json.dumps(
                    [
                        {"time": -1.0, "text": "负时间"},
                        {"time": 1.0, "text": ""},
                        {"time": 2.0, "mode": 9, "text": "非法模式"},
                        {"time": 3.0, "color": "#1234", "text": "非法颜色"},
                        {"mode": 1, "text": "缺时间"},
                        "not-an-object",
                        {"time": 4.0, "color": 12.5, "text": "非整数浮点"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            output_path = tmp_path / "bad.ass"
            report_path = tmp_path / "bad_report.json"

            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(bad_comments_path),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                    ]
                )
            self.assertEqual(code, 2)
            err_text = stderr.getvalue()
            self.assertIn("warnings=7", err_text)
            self.assertIn("comment[0]:", err_text)
            self.assertIn("comment[4]:", err_text)
            self.assertNotIn("comment[5]:", err_text)
            self.assertIn("2 more warning(s)", err_text)
            self.assertIn("all input comments were skipped", err_text)

            # With --allow-empty, warnings are still shown on stderr but exit code is 0.
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(bad_comments_path),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                        "--allow-empty",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("warnings=7", stderr.getvalue())

            # A genuinely empty comment list exits 0 without --allow-empty.
            empty_path = tmp_path / "empty.json"
            empty_path.write_text("[]", encoding="utf-8")
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(empty_path),
                        "--output",
                        str(tmp_path / "empty.ass"),
                        "--report",
                        str(tmp_path / "empty_report.json"),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(stderr.getvalue(), "")

    def test_sample_burst_shrinks_ordinary_comments_and_reduces_collisions(self):
        profile = default_profile()
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "preview.ass"
            report_path = Path(tmp) / "report.json"
            report = run_pipeline(
                ROOT / "samples" / "sample_comments.json",
                ROOT / "samples" / "frame_saliency.json",
                ROOT / "config" / "default_profile.json",
                output_path,
                report_path,
            )

        self.assertEqual(report["styles"]["min_font_size"], profile.min_font_size)
        self.assertLess(report["styles"]["min_font_size"], profile.base_font_size)
        self.assertEqual(report["styles"]["max_font_size"], profile.max_font_size)
        self.assertGreater(report["styles"]["max_alpha"], 76)
        self.assertLessEqual(report["styles"]["max_alpha"], profile.alpha_max)
        self.assertLess(report["layout"]["collision_count"], 11)


if __name__ == "__main__":
    unittest.main()
