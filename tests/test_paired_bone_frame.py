"""双骨坐标按近远端、同侧骨关系定向，覆盖两骨边缘。"""

from dataclasses import astuple
from itertools import product

import numpy as np
import pytest
import SimpleITK as sitk


def _estimate(image, labels, part):
    from src.anatomy.paired_bone_frame import estimate_paired_bone_frame

    array = sitk.GetArrayFromImage(image)
    indices = {label: np.argwhere(array == value) for label, value in labels.items()}
    target = np.isin(array, [1, 2])
    geometry, diagnostics = estimate_paired_bone_frame(target, image, indices, part)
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


def _forearm(shape=True):
    # 索引 z=8 为肘端，z=100 为腕端。可加真实患者方向验证上举和平举。
    z, y, x = np.ogrid[:112, :40, :70]
    ulna = (x - 20) ** 2 + (y - 20) ** 2 <= np.where((z < 28) & shape, 9, 4) ** 2
    radius = (x - 45) ** 2 + (y - 20) ** 2 <= np.where((z > 80) & shape, 9, 4) ** 2
    arr = np.where(ulna, 1, np.where(radius, 2, 0)).astype(np.uint8)
    arr[(z[:, 0, 0] < 8) | (z[:, 0, 0] > 100)] = 0
    return arr


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize("horizontal", [False, True])
def test_raised_and_horizontal_forearm_aligns_to_elbow_and_radial_side(side, horizontal):
    arr = _forearm()
    if side == "右":
        arr = arr[:, :, ::-1]
    image = sitk.GetImageFromArray(arr)
    rotation = (
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]) if horizontal else np.eye(3)
    )
    image.SetDirection(rotation.ravel())
    image.SetSpacing((0.8, 1.2, 1.5))
    image.SetOrigin((-89.0, 42.0, -105.0))
    frame, axes, diagnostics = _estimate(
        sitk.DICOMOrient(image, "ASR"), {"ulna": 1, "radius": 2}, side + "尺桡骨"
    )
    np.testing.assert_allclose(axes[2], -rotation[:, 2], atol=0.002)
    np.testing.assert_allclose(axes[0], [1.0, 0.0, 0.0], atol=0.002)
    np.testing.assert_allclose(np.cross(axes[0], axes[1]), axes[2], atol=1e-7)
    assert diagnostics["long_axis_reference"] == "forearm_end_shape"
    assert diagnostics["side"] == ("left" if side == "左" else "right")
    # 两端全部纳入含半体素的可见范围。
    edges = np.argwhere(arr)[:, None, ::-1] + np.array(list(product([-0.5, 0.5], repeat=3)))
    physical = (edges.reshape(-1, 3) * image.GetSpacing()) @ rotation.T + image.GetOrigin()
    projected = physical @ axes.T
    np.testing.assert_allclose(
        np.array(astuple(frame.bounds)), [*zip(projected.min(0), projected.max(0))]
    )


def test_forearm_with_no_end_shape_requires_anatomical_evidence_even_when_upright():
    arr = _forearm(shape=False)
    with pytest.raises(ValueError, match="肘|腕|近端"):
        _estimate(sitk.GetImageFromArray(arr), {"ulna": 1, "radius": 2}, "左尺桡骨")
    arr[1:8, 18:22, 22:38] = 4
    arr[101:108, 20:30, 33:48] = 5
    image = sitk.GetImageFromArray(arr)
    frame, axes, diagnostics = _estimate(
        image,
        {"ulna": 1, "radius": 2, "humerus_left": 4, "carpal": 5},
        "左尺桡骨",
    )
    np.testing.assert_allclose(axes[2], [0, 0, -1], atol=0.001)
    assert "landmark" in diagnostics["long_axis_reference"]
    assert frame.bounds.superior_inferior.minimum == pytest.approx(-100.5)


def test_foreign_wrist_far_outside_forearm_cannot_sign_axis():
    arr = _forearm(shape=False)
    arr[103:110, 2:8, 64:70] = 5
    with pytest.raises(ValueError, match="肘|腕|近端"):
        _estimate(sitk.GetImageFromArray(arr), {"ulna": 1, "radius": 2, "carpal": 5}, "左尺桡骨")


@pytest.mark.parametrize("side", ["左", "右"])
def test_oblique_tibia_fibula_define_rotated_lateral_axis_and_cover_truncated_leg(side):
    z, y, x = np.ogrid[:82, :64, :80]
    tibia = (x - 31) ** 2 + (y - 27) ** 2 <= 9**2
    fibula = (x - 47) ** 2 + (y - 39) ** 2 <= 4**2
    arr = np.where(tibia, 1, np.where(fibula, 2, 0)) + np.zeros_like(z)
    if side == "右":
        arr = arr[:, :, ::-1]
    image = sitk.GetImageFromArray(arr.astype(np.uint8))
    image.SetDirection((1, 0, 0, 0, 0.8, -0.6, 0, 0.6, 0.8))
    _, axes, diagnostics = _estimate(image, {"tibia": 1, "fibula": 2}, side + "胫腓骨")
    np.testing.assert_allclose(axes[2], [0, -0.6, 0.8], atol=0.001)
    sign = 1 if side == "左" else -1
    np.testing.assert_allclose(axes[0], [0.8, sign * 0.48, sign * 0.36], atol=0.001)
    assert np.linalg.det(axes) == pytest.approx(1)
    assert diagnostics["long_axis_reference"] == "patient_superior"


@pytest.mark.parametrize("fault", ["missing", "crosswise", "apart", "blob"])
def test_two_bones_need_common_longitudinal_support(fault):
    a = _forearm()
    a[a == 2] = 0
    if fault == "crosswise":
        a[49:57, 19:27, 28:67] = 2
    elif fault == "apart":
        a[:82] = 0
        a[1:39, 15:23, 43:51] = 2
    elif fault == "blob":
        a[52:61, 17:26, 43:52] = 2
    with pytest.raises(ValueError):
        _estimate(sitk.GetImageFromArray(a), {"ulna": 1, "radius": 2}, "左尺桡骨")


def test_tiny_optional_humerus_is_ignored_when_both_bone_ends_agree():
    arr = _forearm()
    arr[108, 20, 37] = 4
    _, axes, _ = _estimate(
        sitk.GetImageFromArray(arr), {"ulna": 1, "radius": 2, "humerus_left": 4}, "左尺桡骨"
    )
    assert axes[2, 2] < -0.999


def test_nearby_wrist_at_shape_defined_elbow_rejects_conflicting_evidence():
    arr = _forearm()
    arr[2:8, 15:24, 19:25] = 5
    with pytest.raises(ValueError, match="冲突"):
        _estimate(sitk.GetImageFromArray(arr), {"ulna": 1, "radius": 2, "carpal": 5}, "左尺桡骨")


def test_mixed_labels_spanning_both_shafts_cannot_define_a_radial_side():
    # 两根骨的体素总数充足，质心仍相差近 8 mm，但两类标记均散布在两条骨干。
    z, y, x = np.ogrid[:160, :40, :70]
    medial = (x - 20) ** 2 + (y - 20) ** 2 <= 5**2
    lateral = (x - 48) ** 2 + (y - 20) ** 2 <= 5**2
    medial_label = np.where((x + y + z) % 3 == 0, 2, 1)
    lateral_label = np.where((x + y + z) % 3 == 0, 1, 2)
    arr = np.where(medial, medial_label, np.where(lateral, lateral_label, 0))
    with pytest.raises(ValueError, match="横向|混合"):
        _estimate(
            sitk.GetImageFromArray(arr.astype(np.uint8)), {"tibia": 1, "fibula": 2}, "左胫腓骨"
        )


@pytest.mark.parametrize(
    "direction,source,success",
    [
        ([0.0, 0.0, -1.0], "ct_wrist", True),
        ([0.0, 0.0, 1.0], "ct_wrist", False),
        ([1.0, 0.0, 0.0], "ct_wrist", False),
        ([0.0, 0.0, 0.0], "ct_wrist", False),
        ([0.0, 0.0, -1.0], "", False),
    ],
)
def test_independent_proximal_reference_agrees_with_observed_shaft_and_end_shape(
    direction, source, success
):
    from src.anatomy.paired_bone_frame import estimate_paired_bone_frame

    array = _forearm()
    labels = {n: np.argwhere(array == i) for n, i in (("ulna", 1), ("radius", 2))}
    args = (array > 0, sitk.GetImageFromArray(array), labels, "左尺桡骨")
    reference = {"source": source, "axis_lps": direction}
    if not success:
        with pytest.raises(ValueError):
            estimate_paired_bone_frame(*args, proximal_reference=reference)
        return
    _, details = estimate_paired_bone_frame(*args, proximal_reference=reference)
    assert details["proximal_reference_source"] == source
    assert details["shaft_axis_lps"][2] < -0.999


def test_independent_joint_evidence_signs_truncated_cylindrical_shafts_without_changing_the_cut():
    from src.anatomy.paired_bone_frame import estimate_paired_bone_frame

    array = _forearm(shape=False)
    labels = {n: np.argwhere(array == i) for n, i in (("ulna", 1), ("radius", 2))}
    geometry, _ = estimate_paired_bone_frame(
        array > 0,
        sitk.GetImageFromArray(array),
        labels,
        "右尺桡骨",
        proximal_reference={"source": "ct_wrist", "axis_lps": [0.15, 0, -0.98]},
    )
    np.testing.assert_allclose(
        astuple(geometry.global_frame.superior_inferior_axis), [0, 0, -1], atol=0.001
    )
