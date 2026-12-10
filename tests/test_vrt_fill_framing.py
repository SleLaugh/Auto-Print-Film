"""正数 VRT 的连续旋转投影、兼容画框和射线采样。"""

from itertools import product

import numpy as np
import pytest
import SimpleITK as sitk

from src.reconstruction import vrt


def image_with_blocks():
    voxels = np.full((11, 61, 81), -1000, np.int16)
    voxels[3:8, 20:41, 10:71] = 800
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-40, -30, -5))
    return image


def plan(**changes):
    return {"center_lps": [0, 0, 0], "axis_lps": [0, 0, 1],
            "initial_direction_lps": [0, 1, 0], "angles_deg": [0.0],
            "field_mm": 110.0, **changes}


def test_continuous_orbit_even_with_one_view_and_native_matrix():
    image = image_with_blocks()
    raw = plan()
    full, eighty, half = [vrt.prepare_vrt_framing(image, {**raw, "fill_percent": p}) for p in (100, 80, 50)]
    diameter = np.hypot(62, 22)
    assert full["target_extent_mm"] == pytest.approx(diameter)
    assert full["field_mm"] == pytest.approx(diameter + 10)
    assert eighty["field_mm"] == pytest.approx(diameter / 0.8)
    assert half["field_mm"] == pytest.approx(2 * diameter)
    assert eighty["base_field_mm"] == half["localizer_field_mm"] == raw["field_mm"]
    assert full["depth_mm"] == eighty["depth_mm"] == half["depth_mm"]
    assert full["actual_fill_percent"] == pytest.approx(100 * diameter / (diameter + 10))
    projections = [next(vrt.render_views(image, p)) for p in (raw, full, eighty, half)]
    assert all(view.shape == (111, 111) for view in projections)
    full_pixels, eighty_pixels, half_pixels = [np.count_nonzero(view) for view in projections[1:]]
    assert full_pixels > eighty_pixels > half_pixels > 0
    for p in (full, eighty, half):
        np.testing.assert_array_equal(vrt.render_localizer(image, p), vrt.render_localizer(image, raw))


def test_oblique_off_center_voxel_including_implant_support_and_boundary():
    voxels = np.full((5, 9, 10), 170, dtype=np.int16)
    voxels[0, 2, 9] = 3000
    image = sitk.GetImageFromArray(voxels)
    image.SetSpacing((2, 3, 4))
    image.SetOrigin((8, 11, -3))
    image.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    up = np.array([0, 0.6, 0.8])
    center = [2, 10, -1]
    raw = plan(field_mm=20, axis_lps=up, initial_direction_lps=[1, 0, 0], center_lps=center, fill_percent=100)
    new = vrt.prepare_vrt_framing(image, raw)
    points = np.array([image.TransformContinuousIndexToPhysicalPoint(p)
                       for p in product((8., 9.5), (1., 3.), (-0.5, 1.))]) - center
    height = points @ up
    planar = points - height[:, None] * up
    diameter = max(np.linalg.norm(a - b) for a in planar for b in planar)
    reach = np.max(np.linalg.norm(planar, axis=1))
    assert new["target_extent_mm"] == pytest.approx(max(diameter, np.ptp(height)))
    assert new["field_mm"] == pytest.approx(2 * max(reach, np.ptp(height) / 2) + 10)
    np.testing.assert_allclose(new["axial_bounds_mm"], [min(height), max(height)])
    np.testing.assert_allclose(new["view_center_lps"], center + up * ((min(height) + max(height)) / 2))
    assert new["depth_mm"] >= 2 * reach
    assert raw["field_mm"] == 20 and new["localizer_field_mm"] > raw["field_mm"]


@pytest.mark.parametrize("percent", [None, 0])
def test_default_pixel_compatibility(percent):
    raw = plan()
    image = image_with_blocks()
    result = vrt.prepare_vrt_framing(image, {**raw, "fill_percent": percent})
    np.testing.assert_array_equal(next(vrt.render_views(image, result)), next(vrt.render_views(image, raw)))
    np.testing.assert_array_equal(vrt.render_localizer(image, result), vrt.render_localizer(image, raw))


def test_empty_target_and_extreme_percent():
    raw = plan(fill_percent=0.01)
    image = image_with_blocks()
    tiny = vrt.prepare_vrt_framing(image, raw)
    assert tiny["field_mm"] > 100000
    assert tiny["depth_mm"] < raw["field_mm"]
    assert next(vrt.render_views(image, tiny)).shape == (111, 111)
    for unusable in (5e-324, 1e-15):
        with pytest.raises(ValueError, match="FillPercent"):
            vrt.prepare_vrt_framing(image, plan(fill_percent=unusable))
    empty = vrt.prepare_vrt_framing(image * 0, raw)
    assert empty["field_mm"] == raw["field_mm"]
    assert empty["actual_fill_percent"] == 0
    assert empty["view_center_lps"] == raw["center_lps"]
    assert empty["axial_bounds_mm"] == [0, 0]


def test_outlying_bone_is_visible_at_every_angle_and_expanded_localizers_match():
    voxels = np.full((11, 91, 31), -1000, np.int16)
    voxels[2:9, 72:82, 11:20] = 1800
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-15, -45, -5))
    old = plan(field_mm=30.0, angles_deg=list(np.arange(0, 360, 45)))
    assert not next(vrt.render_views(image, old)).any()
    full = vrt.prepare_vrt_framing(image, {**old, "fill_percent": 100})
    assert full["depth_mm"] > 72
    for pixels in vrt.render_views(image, full):
        yy, xx = np.nonzero(pixels)
        assert len(xx) > 0
        assert 0 < min(yy.min(), xx.min()) and max(yy.max(), xx.max()) < len(pixels) - 1
    reference = vrt.render_localizer(image, full)
    for setting in ({}, {"fill_percent": None}, {"fill_percent": 0}, {"fill_percent": 50}, {"fill_percent": 100}):
        other = vrt.prepare_vrt_framing(image, {**old, **setting})
        assert other["localizer_field_mm"] == 84
        np.testing.assert_array_equal(vrt.render_localizer(image, other), reference)


def test_axial_height_can_control_orbit_width_without_enlarging_ray_depth():
    voxels = np.full((81, 7, 7), 170, np.int16)
    voxels[2:79, 3, 3] = 1800
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-3, -3, -40))
    fit = vrt.prepare_vrt_framing(image, plan(field_mm=95, fill_percent=80))
    assert fit["target_extent_mm"] == 78
    assert fit["field_mm"] == 97.5
    assert fit["depth_mm"] == pytest.approx(10 + 2 * np.sqrt(2))


@pytest.mark.parametrize("setting", [{}, {"fill_percent": None}, {"fill_percent": 0},
                                      {"fill_percent": 50}, {"fill_percent": 100}])
@pytest.mark.parametrize("entry", ["from_positive_axis", "from_negative_axis"])
def test_shift_each_formal_view_only_along_orbit_axis(setting, entry):
    voxels = np.full((50, 35, 35), -1000, np.int16)
    voxels[30:41, 11:22, 16:25] = 1000
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-17, -17, -10))
    # 斜置图像/旋转轴，在实际 LPS 中变换后仍应识别相同的上下端。
    rotation = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    image.SetDirection(rotation.ravel().tolist())
    image.SetOrigin((rotation @ image.GetOrigin()).tolist())
    joint = [0., 0., 0.]
    raw = plan(center_lps=joint, field_mm=40, axis_lps=rotation[:, 2].tolist(),
               localizer_entry=entry, angles_deg=[0, 90, 180, 270], **setting)
    fit = vrt.prepare_vrt_framing(image, raw)
    assert fit["center_lps"] == joint
    assert fit["axial_bounds_mm"] == pytest.approx([19, 31])
    np.testing.assert_allclose(fit["view_center_lps"], rotation[:, 2] * 25)
    assert fit["base_field_mm"] == 40
    assert fit["safety_field_mm"] < 40
    for pixels in vrt.render_views(image, fit):
        rows, _ = np.nonzero(pixels)
        assert (rows.min() + rows.max()) / 2 == pytest.approx((len(pixels) - 1) / 2, abs=0.5)
    if not setting.get("fill_percent"):
        assert fit["field_mm"] == fit["depth_mm"] == 40
    assert fit["localizer_field_mm"] == 40
    assert fit["localizer_depth_mm"] == pytest.approx(72)


def test_zero_expands_only_if_original_field_cannot_cover_structure_after_recentering():
    voxels = np.full((35, 30, 30), -1000, np.int16)
    voxels[20:24, 3:6, 20:25] = 1800
    image = sitk.GetImageFromArray(voxels)
    fit = vrt.prepare_vrt_framing(image, plan(field_mm=21, fill_percent=0))
    assert fit["field_mm"] == pytest.approx(2 * np.hypot(25, 6) + 10)
    assert fit["view_center_lps"] == pytest.approx([0, 0, 21.5])
    assert fit["localizer_field_mm"] == 60
    assert fit["localizer_depth_mm"] == 58
    assert next(vrt.render_views(image, fit)).shape == (32, 32)


@pytest.mark.parametrize("fill", [0, 80])
def test_part_resolution_controls_formal_views_only(fill):
    image = image_with_blocks()
    auto = vrt.prepare_vrt_framing(image, plan(fill_percent=fill))
    fixed = vrt.prepare_vrt_framing(image, plan(fill_percent=fill, vrt_resolution=128))
    native = next(vrt.render_views(image, auto))
    pixels = next(vrt.render_views(image, fixed))
    assert native.shape == (111, 111)
    assert pixels.shape == (128, 128)
    assert pixels.max() > 100
    assert fixed["field_mm"] == auto["field_mm"]
    np.testing.assert_array_equal(vrt.render_localizer(image, fixed), vrt.render_localizer(image, auto))


def test_fixed_native_resolution_preserves_auto_pixels_at_default_fill():
    image = image_with_blocks()
    image.SetSpacing((1.0, 0.45, 1.0))
    auto = vrt.prepare_vrt_framing(image, plan())
    native = next(vrt.render_views(image, auto))
    fixed = dict(auto, vrt_resolution=native.shape[0])
    np.testing.assert_array_equal(next(vrt.render_views(image, fixed)), native)
