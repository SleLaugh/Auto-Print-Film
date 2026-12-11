"""单骨定轴使用患者物理空间，定向取骨干，覆盖保留全部可见骨端。"""

from dataclasses import astuple
from itertools import product

import numpy as np
import pytest
import SimpleITK as sitk


def _estimate(image, label):
    from src.anatomy.long_bone_frame import estimate_long_bone_frame

    target = sitk.GetArrayFromImage(image) != 0
    geometry, diagnostics = estimate_long_bone_frame(target, image, {label: np.argwhere(target)})
    frame = geometry.global_frame
    axes = np.array(
        [
            astuple(axis)
            for axis in (
                frame.left_right_axis,
                frame.anterior_posterior_axis,
                frame.superior_inferior_axis,
            )
        ]
    )
    return frame, axes, diagnostics


@pytest.mark.parametrize("label", ["humerus_left", "humerus_right", "femur_left", "femur_right"])
def test_oblique_shaft_avoids_bulky_offset_end_but_bounds_include_every_voxel(label):
    z, y, x = np.ogrid[:85, :54, :54]
    shaft = (x - 20) ** 2 + (y - 20) ** 2 <= 5**2
    end = (x - 30) ** 2 + (y - 29) ** 2 + (z - 75) ** 2 <= 13**2
    target = (shaft & (z > 3) & (z < 78)) | end
    image = sitk.GetImageFromArray(target.astype(np.uint8))
    image.SetSpacing((0.8, 1.1, 2.0))
    image.SetOrigin((-172, 68, -254))
    # 绕患者左右轴旋转约 53°，并置换及反向存储。期望轴仍以头侧为正。
    image.SetDirection((1, 0, 0, 0, 0.6, -0.8, 0, 0.8, 0.6))
    frame, axes, diagnostics = _estimate(sitk.DICOMOrient(image, "PIR"), label)
    np.testing.assert_allclose(axes, [[1, 0, 0], [0, 0.6, 0.8], [0, -0.8, 0.6]], atol=0.01)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-8)
    assert np.linalg.det(axes) == pytest.approx(1)
    assert diagnostics["side"] == label.split("_")[1]
    assert diagnostics["in_plane_reference"] == "patient_posterior"
    assert frame.warnings and frame.confidence < 1.0
    center = image.TransformPhysicalPointToContinuousIndex(astuple(frame.origin))
    np.testing.assert_allclose(center[:2], [20, 20], atol=0.5)

    # 独立投影原网格每个体素的八个角，防止拿参与拟合的中段或体素中心代替真实外缘。
    indices = np.argwhere(target)[:, ::-1]
    matrix = np.array(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    corners = indices[:, None, :] + np.array(list(product([-0.5, 0.5], repeat=3)))
    projected = (corners.reshape(-1, 3) @ matrix.T + image.GetOrigin()) @ axes.T
    bounds = np.array(astuple(frame.bounds))
    np.testing.assert_allclose(bounds[:, 0], projected.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(bounds[:, 1], projected.max(axis=0), atol=1e-6)
    assert astuple(frame.origin) @ axes[2] == pytest.approx(bounds[2].mean())


def test_truncated_sloping_shaft_uses_spacing_and_is_stable_across_storage_orders():
    z, y, x = np.ogrid[:42, :24, :78]
    target = (x - 10 - 1.25 * z) ** 2 + (y - 12) ** 2 <= 5**2
    image = sitk.GetImageFromArray(target.astype(np.uint8))
    image.SetSpacing((0.8, 1.0, 2.0))
    frame, axes, _ = _estimate(image, "humerus_left")
    np.testing.assert_allclose(axes[2], np.array([1.0, 0.0, 2.0]) / np.sqrt(5), atol=0.005)
    other, rotated, _ = _estimate(sitk.DICOMOrient(image, "RIP"), "humerus_left")
    np.testing.assert_allclose(rotated, axes, atol=1e-6)
    np.testing.assert_allclose(astuple(other.origin), astuple(frame.origin), atol=1e-6)


@pytest.mark.parametrize("shape", [(13, 3, 3), (36, 36, 36), (62, 5, 1), (5, 5, 60)])
def test_short_isotropic_flat_or_horizontal_target_has_no_reliable_signed_axis(shape):
    with pytest.raises(ValueError, match="长轴|骨干"):
        _estimate(sitk.GetImageFromArray(np.ones(shape, np.uint8)), "femur_right")


def test_two_separated_blobs_do_not_define_a_shaft():
    mask = np.zeros((88, 20, 20), np.uint8)
    mask[:12] = mask[-12:] = 1
    with pytest.raises(ValueError, match="骨干"):
        _estimate(sitk.GetImageFromArray(mask), "femur_left")


def test_frame_requires_a_single_supported_bone_matching_the_mask():
    from src.anatomy.long_bone_frame import estimate_long_bone_frame

    mask = np.ones((80, 6, 6), bool)
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    indices = np.argwhere(mask)
    for labels in (
        {},
        {"tibia": indices},
        {"femur_left": indices, "femur_right": indices},
        {"femur_left": indices[:-1]},
    ):
        with pytest.raises(ValueError):
            estimate_long_bone_frame(mask, image, labels)
