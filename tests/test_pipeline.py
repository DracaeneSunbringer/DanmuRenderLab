"""Unit and integration tests for the DanmuRenderLab pipeline."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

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
from danmu_lab.layout import (
    _saliency_cost,
    estimate_text_width,
    lane_geometry,
    layout_comments,
)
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

    def test_saliency_single_region_score_scaling(self):
        low = SaliencyRegion(0.0, 0.0, 1.0, 0.25, 0.01)
        high = SaliencyRegion(0.0, 0.0, 1.0, 0.25, 1.00)
        low_cost = _saliency_cost([low], 0.05, 0.15)
        high_cost = _saliency_cost([high], 0.05, 0.15)
        self.assertAlmostEqual(low_cost, 0.01, places=6)
        self.assertAlmostEqual(high_cost, 1.00, places=6)
        self.assertLess(low_cost, high_cost)

    def test_saliency_multi_region_monotonicity(self):
        first = SaliencyRegion(0.2, 0.0, 0.6, 0.25, 0.5)
        second = SaliencyRegion(0.2, 0.0, 0.6, 0.25, 0.4)
        unrelated = SaliencyRegion(0.0, 0.8, 0.1, 0.1, 1.0)

        base_cost = _saliency_cost([first], 0.05, 0.15, 0.2, 0.8)
        with_unrelated = _saliency_cost([first, unrelated], 0.05, 0.15, 0.2, 0.8)
        with_overlap = _saliency_cost([first, second], 0.05, 0.15, 0.2, 0.8)

        self.assertAlmostEqual(with_unrelated, base_cost, places=6)
        self.assertGreater(with_overlap, base_cost)
        self.assertAlmostEqual(with_overlap, 1.0 - (1.0 - 0.5) * (1.0 - 0.4), places=6)

    def test_tall_subject_coverage_vs_thin_grazing(self):
        profile = default_profile()
        tall_frame = FrameFeature(
            time=1.0,
            brightness=0.5,
            saliency=1.0,
            regions=(SaliencyRegion(0.2, 0.075, 0.6, 0.85, 1.0),),
        )
        # Fill all 11 fixed-top lanes so middle lanes must be placed inside the 0.85-tall subject.
        comments = [make_comment(i, 1.0, "高能测试", mode=5) for i in range(11)]
        result = run_layout(comments, frames=[tall_frame], profile=profile)
        by_lane = {item.lane: item for item in result.placements}
        self.assertAlmostEqual(by_lane[3].saliency_cost, 1.0, places=5)
        self.assertFalse(by_lane[3].avoids_saliency)

        # Thin grazing region touching only a small slice of lane 0.
        lane_count, lane_height = lane_geometry(profile)
        self.assertGreater(lane_count, 3)
        band_top = profile.margin_y / profile.screen_height
        thin_height = (lane_height * 0.1) / profile.screen_height
        grazing = SaliencyRegion(0.0, band_top, 1.0, thin_height, 1.0)
        grazing_cost = _saliency_cost(
            [grazing],
            band_top,
            band_top + lane_height / profile.screen_height,
        )
        self.assertAlmostEqual(grazing_cost, 0.1, places=5)

    def test_horizontal_disjointness_for_centered_fixed_comments(self):
        profile = default_profile()
        edge_frame = FrameFeature(
            time=1.0,
            brightness=0.5,
            saliency=0.95,
            regions=(SaliencyRegion(0.0, 0.0, 0.1, 1.0, 0.95),),
        )
        comments = [
            make_comment(0, 1.0, "顶部居中", mode=5),
            make_comment(1, 1.0, "底部居中", mode=4),
        ]
        result = run_layout(comments, frames=[edge_frame], profile=profile)
        for placement in result.placements:
            self.assertEqual(placement.lane, 0)
            self.assertEqual(placement.saliency_cost, 0.0)
            self.assertTrue(placement.avoids_saliency)

    def test_temporal_lifespan_sampling_for_moving_subject(self):
        profile = default_profile()
        # Clear at t=0.0, salient top region appears at t=2.0 (midway through lifespan).
        frames = [
            FrameFeature(time=0.0, brightness=0.5, saliency=0.0, regions=()),
            FrameFeature(
                time=2.0,
                brightness=0.5,
                saliency=0.95,
                regions=(SaliencyRegion(0.2, 0.0, 0.6, 0.25, 0.95),),
            ),
        ]
        fixed_result = run_layout(
            [make_comment(0, 0.0, "顶部固定", mode=5)],
            frames=frames,
            profile=profile,
        )
        self.assertGreaterEqual(fixed_result.placements[0].lane, 3)
        self.assertEqual(fixed_result.placements[0].saliency_cost, 0.0)

        scroll_result = run_layout(
            [make_comment(0, 0.0, "滚动弹幕", mode=1)],
            frames=frames,
            profile=profile,
        )
        self.assertGreaterEqual(scroll_result.placements[0].lane, 3)
        self.assertEqual(scroll_result.placements[0].saliency_cost, 0.0)

        # Far-left region disappears before scrolling comment reaches left side.
        early_left_frames = [
            FrameFeature(
                time=0.0,
                brightness=0.5,
                saliency=0.95,
                regions=(SaliencyRegion(0.0, 0.0, 0.1, 0.25, 0.95),),
            ),
            FrameFeature(time=3.0, brightness=0.5, saliency=0.0, regions=()),
        ]
        disjoint_scroll = run_layout(
            [make_comment(0, 0.0, "右侧出发", mode=1)],
            frames=early_left_frames,
            profile=profile,
        )
        self.assertEqual(disjoint_scroll.placements[0].lane, 0)
        self.assertEqual(disjoint_scroll.placements[0].saliency_cost, 0.0)

    def test_heap_deque_occupancy_equivalence_and_boundaries(self):
        profile = default_profile()
        comments = [
            make_comment(
                i,
                (i % 25) * 0.15,
                ("短" if i % 3 == 0 else ("中等长度弹幕" if i % 3 == 1 else "非常长的测试弹幕内容ABC")),
                mode=(1 if i % 4 else (5 if i % 2 else 4)),
            )
            for i in range(120)
        ]
        frames = [
            FrameFeature(
                time=0.0,
                brightness=0.5,
                saliency=0.8,
                regions=(SaliencyRegion(0.25, 0.0, 0.5, 0.25, 0.8),),
            ),
            FrameFeature(
                time=2.0,
                brightness=0.5,
                saliency=0.7,
                regions=(SaliencyRegion(0.25, 0.7, 0.5, 0.25, 0.7),),
            ),
        ]
        features = extract_features(comments, frames, profile)
        styles = map_styles(comments, features.vectors, profile)
        actual = layout_comments(
            comments,
            features.vectors,
            styles,
            frames,
            profile,
        )

        # Reference linear-scan occupancy verification on exact same placements order.
        lane_count, _ = lane_geometry(profile)
        scroll_occ: list[list[float]] = [[] for _ in range(lane_count)]
        fixed_occ: dict[str, list[list[float]]] = {
            "top": [[] for _ in range(lane_count)],
            "bottom": [[] for _ in range(lane_count)],
        }
        ref_conflicts = 0
        ref_conflicting = 0
        ref_usage = {
            "scroll": [0] * lane_count,
            "top": [0] * lane_count,
            "bottom": [0] * lane_count,
        }
        for placement in actual.placements:
            start = placement.start_time
            lane = placement.lane
            kind = placement.kind
            if kind == "scroll":
                kept = [rel for rel in scroll_occ[lane] if rel > start]
                scroll_occ[lane] = kept
                expected_conflicts = len(kept)
                scroll_occ[lane].append(
                    start
                    + (placement.text_width + profile.scroll_gap_px)
                    / profile.scroll_speed
                )
            else:
                kept = [rel for rel in fixed_occ[kind][lane] if rel > start]
                fixed_occ[kind][lane] = kept
                expected_conflicts = len(kept)
                fixed_occ[kind][lane].append(
                    placement.end_time + profile.fixed_gap_seconds
                )
            self.assertEqual(placement.conflicts, expected_conflicts)
            ref_conflicts += expected_conflicts
            if expected_conflicts > 0:
                ref_conflicting += 1
            ref_usage[kind][lane] += 1

        self.assertEqual(actual.collision_count, ref_conflicts)
        self.assertEqual(actual.conflicting_placements, ref_conflicting)
        self.assertEqual(actual.lane_usage, ref_usage)

        # Exact boundary release test for fixed and scrolling comments.
        fixed_release = 1.0 + profile.fixed_duration + profile.fixed_gap_seconds
        boundary_fixed = run_layout(
            [
                make_comment(0, 1.0, "第一条", mode=5),
                make_comment(1, fixed_release, "刚好释放", mode=5),
            ],
            profile=profile,
        )
        self.assertEqual(boundary_fixed.collision_count, 0)
        self.assertEqual(boundary_fixed.placements[0].lane, 0)
        self.assertEqual(boundary_fixed.placements[1].lane, 0)

    def test_feature_regions_reuse_unsorted_frames_and_validation(self):
        profile = default_profile()
        # Length mismatch raises ValueError.
        with self.assertRaises(ValueError):
            layout_comments([make_comment(0, 1.0)], [], [], [], profile)

        # When frames is empty, layout_comments reads precomputed FeatureVector.regions.
        comments = [
            make_comment(0, 5.0, "后发", mode=5),
            make_comment(1, 1.0, "先发", mode=5),
        ]
        top_regions = (SaliencyRegion(0.0, 0.0, 1.0, 0.25, 0.9),)
        features = [
            FeatureVector(0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, regions=()),
            FeatureVector(1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.9, regions=top_regions),
        ]
        styles = map_styles(comments, features, profile)
        result = layout_comments(comments, features, styles, [], profile)
        by_index = {p.comment.index: p for p in result.placements}
        self.assertGreaterEqual(by_index[1].lane, 3)
        self.assertEqual(by_index[0].lane, 0)

        # Unsorted frames, duplicate timestamps, and midpoint ties match sorted order.
        unsorted_frames = [
            FrameFeature(10.0, 0.5, 0.9, (SaliencyRegion(0.0, 0.0, 1.0, 0.25, 0.9),)),
            FrameFeature(0.0, 0.5, 0.0, ()),
            FrameFeature(10.0, 0.5, 0.0, ()),
        ]
        sorted_frames = sorted(unsorted_frames, key=lambda item: item.time)
        test_comments = [
            make_comment(0, 5.0, "中点", mode=5),
            make_comment(1, 10.0, "重复时间戳", mode=5),
            make_comment(2, 12.0, "之后", mode=5),
        ]
        r_unsorted = run_layout(test_comments, frames=unsorted_frames, profile=profile)
        r_sorted = run_layout(test_comments, frames=sorted_frames, profile=profile)
        self.assertEqual(
            [(p.lane, p.saliency_cost) for p in r_unsorted.placements],
            [(p.lane, p.saliency_cost) for p in r_sorted.placements],
        )

    def test_saliency_vertical_overlap_cached_per_frame(self):
        profile = default_profile()
        frame = FrameFeature(
            time=1.0,
            brightness=0.5,
            saliency=0.8,
            regions=(
                SaliencyRegion(0.1, 0.0, 0.4, 0.2, 0.8),
                SaliencyRegion(0.5, 0.7, 0.4, 0.2, 0.7),
            ),
        )
        comments = [
            make_comment(i, 1.0 + i * 0.05, f"缓存测试{i}", mode=(1 if i % 3 == 0 else (5 if i % 3 == 1 else 4)))
            for i in range(200)
        ]
        features = extract_features(comments, [frame], profile)
        styles = map_styles(comments, features.vectors, profile)

        lane_count, _ = lane_geometry(profile)
        orig_vertical = SaliencyRegion.vertical_overlap
        call_count = 0

        def counted_vertical(self, top, bottom):
            nonlocal call_count
            call_count += 1
            return orig_vertical(self, top, bottom)

        with patch.object(SaliencyRegion, "vertical_overlap", counted_vertical):
            layout_comments(comments, features.vectors, styles, [frame], profile)

        # At most 2 orientations (top/scroll + bottom) * lane_count * num_regions.
        self.assertLessEqual(call_count, 2 * lane_count * len(frame.regions))

    def test_burst_scaling_performance_regression(self):
        profile = default_profile()
        burst = [
            make_comment(
                i,
                (i % 500) * 0.01,
                f"弹幕内容{i % 17}" * ((i % 3) + 1),
                mode=(1 if i % 5 else (5 if i % 2 else 4)),
            )
            for i in range(4000)
        ]
        features = extract_features(burst, [], profile)
        styles = map_styles(burst, features.vectors, profile)

        started = time.perf_counter()
        result = layout_comments(burst, features.vectors, styles, [], profile)
        elapsed = time.perf_counter() - started

        self.assertEqual(len(result.placements), 4000)
        self.assertLess(elapsed, 0.6)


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


if __name__ == "__main__":
    unittest.main()
