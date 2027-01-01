"""Unit and integration tests for the DanmuRenderLab pipeline."""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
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

    def test_profile_font_name_validation(self):
        raw = json.loads(
            (ROOT / "config" / "default_profile.json").read_text(
                encoding="utf-8"
            )
        )
        for valid_name in ("Noto Sans CJK SC", "思源黑体-Regular 2", "  Arial  "):
            candidate = json.loads(json.dumps(raw))
            candidate["font"]["name"] = valid_name
            parsed = parse_profile(candidate)
            self.assertEqual(parsed.font_name, valid_name.strip())

        for invalid_name in (
            "",
            "   ",
            "Arial,999",
            "Arial\nDialogue: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,INJECT",
            "Arial\r\n; comment",
            "Arial\r",
            "Arial\n",
            "Arial\u2028LineSep",
            "Arial\u2029ParaSep",
            "Arial\x00Null",
            "Arial\tTab",
            "Arial\x7fDel",
        ):
            candidate = json.loads(json.dumps(raw))
            candidate["font"]["name"] = invalid_name
            with self.subTest(font_name=invalid_name):
                with self.assertRaises(IngestError):
                    parse_profile(candidate)

    def test_invalid_comment_document_raises(self):
        with self.assertRaises(IngestError):
            parse_comments({"not_comments": []})
        with self.assertRaises(IngestError):
            parse_frames({"frames": "bad"})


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
        self.assertEqual(escape_ass_text(r"A\B"), "A\\\u200bB")
        self.assertNotIn("\\\\", escape_ass_text(r"A\B"))

        escaped = escape_ass_text("测试{tag}\n下一行\\N")
        self.assertIn("\uff5btag\uff5d", escaped)
        self.assertIn("下一行", escaped)
        self.assertNotIn("\n", escaped)
        self.assertNotIn("{", escaped)
        self.assertNotIn("}", escaped)
        self.assertNotIn("\\N", escaped)
        self.assertNotIn("\\\\", escaped)
        self.assertIn("\\\u200bN", escaped)

        for sample in (
            "line1\r\nline2\rline3\nline4",
            r"Hello\NWorld",
            r"Hello\nWorld",
            r"Hello\hWorld",
            r"\\N",
            "{",
            "}",
            r"{a{\fs200}}",
        ):
            with self.subTest(sample=sample):
                result = escape_ass_text(sample)
                self.assertNotIn("\r", result)
                self.assertNotIn("\n", result)
                self.assertNotIn("{", result)
                self.assertNotIn("}", result)
                self.assertNotIn("\\N", result)
                self.assertNotIn("\\n", result)
                self.assertNotIn("\\h", result)
                self.assertNotIn("\\\\", result)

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
        comments = [make_comment(0, 1.0, r"文本{override}\N换行\h空格")]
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
        dialogue_lines = [
            line for line in content.splitlines() if line.startswith("Dialogue:")
        ]
        self.assertEqual(len(dialogue_lines), 1)
        text_field = dialogue_lines[0].split(",", 9)[9]
        user_payload = text_field.split("}", 1)[1]
        self.assertIn("文本\uff5boverride\uff5d", user_payload)
        self.assertNotIn("{", user_payload)
        self.assertNotIn("}", user_payload)
        self.assertNotIn("\\N", user_payload)
        self.assertNotIn("\\n", user_payload)
        self.assertNotIn("\\h", user_payload)
        self.assertNotIn("\\\\", user_payload)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "preview.ass"
            returned = write_ass(target, layout.placements, profile)
            self.assertEqual(returned, target)
            self.assertEqual(target.read_text(encoding="utf-8"), content)

    def test_render_ass_rejects_unsafe_font_name(self):
        base_profile = default_profile()
        for valid_name in ("Noto Sans CJK SC", "思源黑体-Regular 2"):
            valid_profile = replace(base_profile, font_name=valid_name)
            content = render_ass([], valid_profile)
            self.assertIn(f"Style: Default,{valid_name},", content)

        for invalid_name in (
            "",
            "   ",
            "Arial,999",
            "Arial\nDialogue: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,INJECT",
            "Arial\r\n; comment",
            "Arial\r",
            "Arial\u2028LineSep",
            "Arial\u2029ParaSep",
            "Arial\x00Null",
            "Arial\x07Bell",
            "Arial\x7fDel",
        ):
            bad_profile = replace(base_profile, font_name=invalid_name)
            with self.subTest(font_name=invalid_name):
                with self.assertRaises(ValueError):
                    render_ass([], bad_profile)
                with tempfile.TemporaryDirectory() as tmp:
                    target = Path(tmp) / "blocked.ass"
                    with self.assertRaises(ValueError):
                        write_ass(target, [], bad_profile)
                    self.assertFalse(target.exists())

    def test_libass_rendering_regression(self):
        try:
            lib = ctypes.CDLL("libass.so.9")
        except OSError:
            self.skipTest("libass.so.9 is not available")

        class _AssImage(ctypes.Structure):
            pass

        _AssImage._fields_ = [
            ("w", ctypes.c_int),
            ("h", ctypes.c_int),
            ("stride", ctypes.c_int),
            ("bitmap", ctypes.c_void_p),
            ("color", ctypes.c_uint32),
            ("dst_x", ctypes.c_int),
            ("dst_y", ctypes.c_int),
            ("next", ctypes.POINTER(_AssImage)),
            ("type", ctypes.c_int),
        ]

        msg_cb_type = ctypes.CFUNCTYPE(
            None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p
        )
        lib.ass_library_init.restype = ctypes.c_void_p
        lib.ass_library_done.argtypes = [ctypes.c_void_p]
        lib.ass_set_message_cb.argtypes = [
            ctypes.c_void_p,
            msg_cb_type,
            ctypes.c_void_p,
        ]
        lib.ass_renderer_init.argtypes = [ctypes.c_void_p]
        lib.ass_renderer_init.restype = ctypes.c_void_p
        lib.ass_renderer_done.argtypes = [ctypes.c_void_p]
        lib.ass_set_frame_size.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.ass_set_fonts.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.ass_read_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
        ]
        lib.ass_read_memory.restype = ctypes.c_void_p
        lib.ass_free_track.argtypes = [ctypes.c_void_p]
        lib.ass_render_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_longlong,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.ass_render_frame.restype = ctypes.POINTER(_AssImage)

        def measure_bbox(ass_doc: str, timestamp_ms: int = 1500) -> tuple[int, int]:
            library = lib.ass_library_init()
            cb = msg_cb_type(lambda level, fmt, args, data: None)
            lib.ass_set_message_cb(library, cb, None)
            renderer = lib.ass_renderer_init(library)
            try:
                lib.ass_set_frame_size(renderer, 1920, 1080)
                lib.ass_set_fonts(renderer, None, b"sans-serif", 1, None, 1)
                raw_bytes = ass_doc.encode("utf-8")
                track = lib.ass_read_memory(library, raw_bytes, len(raw_bytes), None)
                try:
                    changed = ctypes.c_int(0)
                    img = lib.ass_render_frame(
                        renderer, track, timestamp_ms, ctypes.byref(changed)
                    )
                    min_x = min_y = 10**9
                    max_x = max_y = -1
                    cur = img
                    while cur:
                        node = cur.contents
                        if node.w > 0 and node.h > 0:
                            min_x = min(min_x, node.dst_x)
                            min_y = min(min_y, node.dst_y)
                            max_x = max(max_x, node.dst_x + node.w)
                            max_y = max(max_y, node.dst_y + node.h)
                        cur = node.next
                    return (max_x - min_x, max_y - min_y) if max_x >= 0 else (0, 0)
                finally:
                    lib.ass_free_track(track)
            finally:
                lib.ass_renderer_done(renderer)
                lib.ass_library_done(library)

        profile = default_profile()

        def render_single(text: str) -> str:
            comments = [make_comment(0, 1.0, text, mode=5)]
            layout = run_layout(comments, profile=profile)
            return render_ass(layout.placements, profile)

        base_ass = render_single("PLACEHOLDER")
        raw_single_bs_w, _ = measure_bbox(base_ass.replace("PLACEHOLDER", r"A\B"))
        raw_double_bs_w, _ = measure_bbox(base_ass.replace("PLACEHOLDER", r"A\\B"))
        escaped_bs_w, _ = measure_bbox(render_single(r"A\B"))
        self.assertGreater(raw_double_bs_w, raw_single_bs_w)
        self.assertEqual(escaped_bs_w, raw_single_bs_w)

        _, raw_wrapped_h = measure_bbox(
            base_ass.replace("PLACEHOLDER", r"Hello\NWorld")
        )
        _, plain_h = measure_bbox(render_single("HelloWorld"))
        self.assertGreater(raw_wrapped_h, plain_h * 1.5)
        for seq_text in (r"Hello\NWorld", r"Hello\nWorld", r"Hello\hWorld"):
            with self.subTest(text=seq_text):
                _, escaped_h = measure_bbox(render_single(seq_text))
                self.assertLess(escaped_h, raw_wrapped_h)

        _, raw_override_h = measure_bbox(
            base_ass.replace("PLACEHOLDER", r"{\fs200}Hello")
        )
        _, escaped_override_h = measure_bbox(render_single(r"{\fs200}Hello"))
        self.assertGreater(raw_override_h, plain_h * 2)
        self.assertLess(escaped_override_h, raw_override_h)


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

    def test_cli_neutralizes_override_and_backslash_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            comments_path = Path(tmp) / "comments.json"
            output_path = Path(tmp) / "preview.ass"
            report_path = Path(tmp) / "report.json"
            comments_path.write_text(
                json.dumps(
                    [
                        {"time": 1.0, "text": r"{\fs200}MARKER_OVERRIDE"},
                        {"time": 2.0, "text": r"MARKER_LINE1\NMARKER_LINE2"},
                        {"time": 3.0, "text": r"MARKER_SOFT\nAND\hSPACE"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "--comments",
                        str(comments_path),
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
            content = output_path.read_text(encoding="utf-8")
            dialogue_lines = [
                line
                for line in content.splitlines()
                if line.startswith("Dialogue:")
            ]
            self.assertEqual(len(dialogue_lines), 3)
            for line in dialogue_lines:
                text_field = line.split(",", 9)[9]
                user_payload = text_field.split("}", 1)[1]
                self.assertNotIn("{", user_payload)
                self.assertNotIn("}", user_payload)
                self.assertNotIn("\\N", user_payload)
                self.assertNotIn("\\n", user_payload)
                self.assertNotIn("\\h", user_payload)
                self.assertNotIn("\\\\", user_payload)

    def test_cli_rejects_malicious_font_name(self):
        raw_profile = json.loads(
            (ROOT / "config" / "default_profile.json").read_text(
                encoding="utf-8"
            )
        )
        raw_profile["font"]["name"] = (
            "Arial,999\n"
            "; INJECTED_ASS_COMMENT_MARKER\n"
            "Dialogue: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,INJECTED_DIALOGUE_MARKER"
        )
        with tempfile.TemporaryDirectory() as tmp:
            profile_path = Path(tmp) / "malicious_profile.json"
            output_path = Path(tmp) / "preview.ass"
            report_path = Path(tmp) / "report.json"
            profile_path.write_text(
                json.dumps(raw_profile, ensure_ascii=False),
                encoding="utf-8",
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = main(
                    [
                        "--comments",
                        str(ROOT / "samples" / "sample_comments.json"),
                        "--frames",
                        str(ROOT / "samples" / "frame_saliency.json"),
                        "--profile",
                        str(profile_path),
                        "--output",
                        str(output_path),
                        "--report",
                        str(report_path),
                    ]
                )
            self.assertEqual(code, 1)
            self.assertIn("font.name", stderr.getvalue())
            self.assertFalse(output_path.exists())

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
