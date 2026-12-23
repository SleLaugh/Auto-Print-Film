"""合成肋骨沿患者后方升高，原始图像可按相反层序存储。"""

from itertools import product
import json

import numpy as np
import pytest
import SimpleITK as sitk

from src.anatomy.ribs import _select_pitch_degrees, estimate_rib_frame


def _ribs(pitch=21.0, yaw=12.0, reverse=False):
    image = sitk.Image([240, 140, 192], sitk.sitkUInt8)
    image.SetSpacing((0.9, 1.2, 1.6))
    image.SetOrigin((-100.0, -80.0, -165.0))
    angle = np.radians(yaw)
    lr = np.array([np.cos(angle), np.sin(angle), 0.0])
    ap = np.array([-np.sin(angle), np.cos(angle), 0.0])
    labels = {}
    depth = np.arange(-56, 57, dtype=float)[:, None]
    for number in range(1, 13):
        for side, sign in (("left", 1), ("right", -1)):
            # 左右对称弧，头脚方向每根相隔 14 mm。上下肋故意与中段倾角不同。
            slope = np.tan(np.radians(pitch if 3 <= number <= 9 else 5))
            xyz = sign * (65 - 0.009 * depth**2) * lr + depth * ap
            xyz[:, 2] = (6 - number) * 14 + slope * depth[:, 0]
            points = np.vstack([xyz + [0, 0, dz] for dz in (-2, 0, 2)])
            indices = np.rint((points - image.GetOrigin()) / image.GetSpacing()).astype(int)
            labels[f"rib_{side}_{number}"] = np.unique(indices[:, ::-1], axis=0)
    if reverse:
        image.SetOrigin(image.TransformIndexToPhysicalPoint((0, 0, image.GetSize()[2] - 1)))
        image.SetDirection((1., 0., 0., 0., 1., 0., 0., 0., -1.))
        for indices in labels.values():
            indices[:, 0] = image.GetSize()[2] - 1 - indices[:, 0]
    return image, labels, lr


def _axes(frame):
    return np.array([
        (axis.x, axis.y, axis.z) for axis in (
            frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis
        )
    ])


@pytest.mark.parametrize("reverse,pitch", [(False, 21), (True, 36)])
def test_physical_pitch_and_bounds_include_every_voxel_corner(reverse, pitch):
    image, labels, lr = _ribs(pitch=pitch, reverse=reverse)
    # 偏远的单个体素不应丢失。单根中肋的俯仰与左右质心均故意异常。
    labels["rib_left_12"] = np.vstack([labels["rib_left_12"], [1, 1, 1]])
    labels["rib_right_5"][:, 0] = 185 - labels["rib_right_5"][:, 0]
    geometry, diagnostics = estimate_rib_frame(image, labels)
    json.dumps(diagnostics, allow_nan=False)
    frame = geometry.local_frames["axial_mpr"]
    base = _axes(geometry.global_frame)
    np.testing.assert_allclose(base[2], [0, 0, 1], atol=0.01)
    assert frame.applied
    assert diagnostics["pitch"]["angle_degrees"] == pytest.approx(pitch, abs=1.0)
    axes = _axes(frame)
    np.testing.assert_allclose(axes[0], lr, atol=0.01)
    assert axes[1, 2] > 0 and axes[2, 2] > 0
    np.testing.assert_allclose(np.cross(*axes[:2]), axes[2], atol=1e-8)
    corners = np.vstack(list(labels.values()))[:, None, ::-1] + np.array(
        list(product((-0.5, 0.5), repeat=3))
    )
    matrix = np.array(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    projected = (corners.reshape(-1, 3) @ matrix.T + image.GetOrigin()) @ axes.T
    bounds = list(frame.bounds.to_dict().values())
    np.testing.assert_allclose([b["minimum"] for b in bounds], projected.min(axis=0))
    np.testing.assert_allclose([b["maximum"] for b in bounds], projected.max(axis=0))


def test_unpaired_ribs_retain_pitch_and_warn_about_lr():
    image, labels, _ = _ribs(yaw=0)
    single_side = {k: v for k, v in labels.items() if k.startswith("rib_right")}
    geometry, diagnostics = estimate_rib_frame(image, single_side)
    assert geometry.global_frame.warnings
    assert diagnostics["pitch"]["angle_degrees"] == pytest.approx(21, abs=1.0)
    np.testing.assert_allclose(_axes(geometry.global_frame)[0], [1, 0, 0])


def test_absent_middle_ribs_keep_reliable_lr_without_forcing_pitch():
    image, labels, lr = _ribs()
    outer = {k: v for k, v in labels.items() if int(k.split("_")[-1]) >= 10}
    geometry, diagnostics = estimate_rib_frame(image, outer)
    assert geometry.local_frames["axial_mpr"].warnings
    assert diagnostics["pitch"]["angle_degrees"] == 0
    np.testing.assert_allclose(_axes(geometry.global_frame)[0], lr, atol=0.01)


def test_missing_all_ribs_is_not_an_empty_success():
    with pytest.raises(ValueError, match="肋骨"):
        estimate_rib_frame(sitk.Image((3, 3, 3), sitk.sitkUInt8), {})


def test_oblique_scan_applies_pitch_relative_to_storage_in_patient_space():
    image, labels, _ = _ribs(yaw=0)
    theta = np.radians(9.0)
    image.SetDirection((
        1., 0., 0.,
        0., np.cos(theta), -np.sin(theta),
        0., np.sin(theta), np.cos(theta),
    ))
    geometry, diagnostics = estimate_rib_frame(image, labels)
    # 患者坐标中的斜率同时包含采集时的 9° 和相对基础前后轴的 21°。
    assert diagnostics["pitch"]["angle_degrees"] == pytest.approx(21.0, abs=1.0)
    base_ap = _axes(geometry.global_frame)[1]
    assert np.degrees(np.arctan2(base_ap[2], base_ap[1])) == pytest.approx(9, abs=1.0)
    ap = _axes(geometry.local_frames["axial_mpr"])[1]
    assert np.degrees(np.arctan2(ap[2], ap[1])) == pytest.approx(30, abs=1.0)


def test_reversed_rib_slope_warns_instead_of_cutting_posterior_low():
    image, labels, _ = _ribs(yaw=0, pitch=-20)
    geometry, diagnostics = estimate_rib_frame(image, labels)
    assert not diagnostics["pitch"]["accepted"]
    assert diagnostics["pitch"]["angle_degrees"] == 0.0
    assert any("后高前低" in warning for warning in geometry.local_frames["axial_mpr"].warnings)


def test_local_angle_search_balances_continuity_and_gaps():
    depth = np.linspace(0, 100, 16)
    line = np.column_stack((depth, depth * np.tan(np.radians(20))))
    # 只有一根时可整根对齐。有平行的第二根时，允许小幅让步，缩短两根之间的空隙。
    assert _select_pitch_degrees(18, [line], [line]) == pytest.approx(20.0)
    other = line + [0, 8]
    angle = _select_pitch_degrees(18, [line, other], [line, other])
    assert abs(angle - 18) <= 3

    def gap(degrees):
        theta = np.radians(degrees)
        normal = np.array([-np.sin(theta), np.cos(theta)])
        return min(other @ normal) - max(line @ normal)

    assert gap(angle) < gap(20)
