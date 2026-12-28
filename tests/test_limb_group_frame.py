"""腕肘踝和整肢的物理方向、退化保护及骨群完整覆盖。"""

from itertools import product

import numpy as np
import pytest
import SimpleITK as sitk
from scipy.spatial.transform import Rotation

from src.models.enums import LIMB_GROUP_LABELS


def _box_points(shape):
    return np.indices(shape).reshape(3, -1).T - (np.asarray(shape) - 1) / 2


@pytest.mark.parametrize("angle", [90, 157])
def test_joint_proximal_axis_ignores_offset_distal_bones_and_patient_head(angle):
    from src.anatomy.limb_group_frame import joint_proximal_axis

    # 斜举或平举手臂，腕骨偏心。近端应沿双骨方向，不能被腕骨带歪或按患者头向翻转。
    rotation = Rotation.from_euler("xyz", [angle, 0, 32], degrees=True).as_matrix()
    first = _box_points((9, 8, 48)) + [-10, 0, 24]
    second = _box_points((12, 14, 40)) + [10, 0, 26]
    distal = _box_points((24, 10, 16)) + [2, -16, -12]
    axis = joint_proximal_axis(*(p @ rotation.T for p in (first, second, distal)), "左腕关节")
    np.testing.assert_allclose(axis, rotation[:, 2], atol=1e-9)


@pytest.mark.parametrize("issue", ["round", "ambiguous", "diverging"])
def test_joint_requires_identifiable_shaft_and_distal_end(issue):
    from src.anatomy.limb_group_frame import joint_proximal_axis

    first = _box_points((8, 8, 40))
    second = first + [16, 0, 0]
    distal = _box_points((18, 8, 8)) + [6, 0, -28]
    if issue == "round":
        first = _box_points((10, 10, 10))
        second = first + [16, 0, 0]
    elif issue == "ambiguous":
        distal[:, 2] += 28
    else:
        second = second[:, [0, 2, 1]]
    with pytest.raises(ValueError, match="右踝关节"):
        joint_proximal_axis(first, second, distal, "右踝关节")


def _image(part):
    # 合成局部 +Z 朝近端，+X 朝左。整肢指趾、跗骨及髌骨均相对于骨干明显偏心。
    seg = np.zeros((166, 65, 52), dtype=np.uint8)
    names = LIMB_GROUP_LABELS[part]
    if part.endswith("肘关节"):
        # 958 的肘关节由同侧肱骨、尺骨、桡骨三类标签组成。
        seg[38:115, 33:49, 11:21] = 1
        seg[38:115, 33:49, 21:31] = 2
        seg[38:115, 33:49, 31:41] = 3
    else:
        left = part.startswith("左")
        hand = part.endswith(("腕关节", "全手"))
        whole = "全" in part
        index = names.index("ulna" if hand else "tibia") + 1
        x1, x2 = (15, 35) if left else (35, 15)
        seg[45:97, 39:48, x1-5:x1+6] = index
        seg[41:94, 40:47, x2-3:x2+4] = index + 1
        seg[25:40, 27:47, 10:41] = index + 2
        if whole:
            seg[102:163, 36:51, 19:32] = 1
            if not hand:
                seg[93:111, 16:24, 21:30] = 2
            seg[17:24, 12:29, 14:37] = index + 3
            seg[8:17, 5:15, 16:36] = index + 4
            seg[2, 1, 40] = index + 4  # 分散的末节也必须完整取景。
    image = sitk.GetImageFromArray(seg)
    image.SetOrigin((23.0, -74.0, 4.0))
    image.SetSpacing((0.75, 0.95, 1.2))
    image.SetDirection(Rotation.from_euler("xyz", [138, 17, -31], degrees=True).as_matrix().ravel())
    return image


def _estimate(image, part):
    from src.anatomy.limb_group_frame import estimate_limb_group_frame

    array = sitk.GetArrayViewFromImage(image)
    indices = {n: np.argwhere(array == i) for i, n in enumerate(LIMB_GROUP_LABELS[part], 1)}
    geometry, details = estimate_limb_group_frame(array > 0, image, indices, part)
    frame = geometry.global_frame
    axes = np.array([list(axis.to_dict().values()) for axis in (
        frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis
    )])
    return frame, axes, details


@pytest.mark.parametrize("part", [
    "左腕关节", "右腕关节", "左踝关节", "右踝关节", "左肘关节", "右肘关节",
    "左全手", "右全手", "左全腿", "右全腿",
])
def test_local_axes_and_coverage_survive_reordered_oblique_storage(part):
    image = _image(part)
    frame, axes, details = _estimate(image, part)
    assert frame.method == "limb_group_frame" and frame.applied and frame.warnings
    assert details["side"] == ("left" if part.startswith("左") else "right")
    rotation = np.asarray(image.GetDirection()).reshape(3, 3)
    if part.endswith("肘关节"):
        np.testing.assert_allclose(axes, np.eye(3))
        assert "近远端" in "".join(frame.warnings)
        assert details["long_axis_reference"] == "patient_superior"
    else:
        np.testing.assert_allclose(axes @ rotation, np.eye(3), atol=1e-8)
        assert details["in_plane_reference"] == (
            "ulna_to_radius" if part.endswith(("腕关节", "全手")) else "tibia_to_fibula"
        )
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(axes) == pytest.approx(1)
    # 在源体素八角点独立枚举投影，检查全部骨群、半体素和非零物理原点。
    indices = np.argwhere(sitk.GetArrayViewFromImage(image))[:, ::-1]
    corners = (indices[:, None] + list(product([-.5, .5], repeat=3))).reshape(-1, 3)
    proj = (corners * image.GetSpacing() @ rotation.T + image.GetOrigin()) @ axes.T
    bounds = np.array([[b["minimum"], b["maximum"]] for b in frame.bounds.to_dict().values()])
    np.testing.assert_allclose(bounds, np.column_stack([proj.min(0), proj.max(0)]), atol=1e-8)
    np.testing.assert_allclose(axes @ list(frame.origin.to_dict().values()), bounds.mean(1))
    other, changed, _ = _estimate(sitk.DICOMOrient(image, "AIR"), part)
    np.testing.assert_allclose(changed, axes, atol=1e-8)
    np.testing.assert_allclose(list(other.origin.to_dict().values()),
                               list(frame.origin.to_dict().values()), atol=1e-8)


@pytest.mark.parametrize("part", ["左腕关节", "右踝关节", "右肘关节", "左全手", "右全腿"])
def test_required_bone_group_cannot_be_missing_or_flat(part):
    seg = sitk.GetArrayFromImage(_image(part))
    for value, name in enumerate(LIMB_GROUP_LABELS[part], 1):
        broken = seg.copy()
        broken[broken == value] = 0
        with pytest.raises(ValueError, match=name):
            _estimate(sitk.GetImageFromArray(broken), part)
    seg[seg == 1] = 0
    seg[140, 30:45, 20:30] = 1
    with pytest.raises(ValueError, match=part):
        _estimate(sitk.GetImageFromArray(seg), part)


@pytest.mark.parametrize("issue", ["no_overlap", "no_lateral", "wrong_proximal"])
def test_invalid_pair_or_inverted_whole_limb_is_rejected(issue):
    part = "右全手"
    seg = sitk.GetArrayFromImage(_image(part))
    if issue == "wrong_proximal":
        seg[seg == 1] = 0
        seg[2:25, 36:51, 19:32] = 1
    else:
        seg[seg == 3] = 0
        if issue == "no_overlap":
            seg[100:143, 40:47, 12:19] = 3
        else:
            # 同轴嵌套标签无法指出外侧。
            seg[48:93, 42:45, 34:37] = 3
    with pytest.raises(ValueError, match=part):
        _estimate(sitk.GetImageFromArray(seg), part)


def test_mixed_shaft_labels_with_displaced_centroids_cannot_define_the_lateral_side():
    # 两根平行长骨每三层有一层调换标签，平均中心仍分开，横向归属却无法稳定确认。
    seg = np.zeros((110, 32, 56), dtype=np.uint8)
    for z in range(24, 104):
        seg[z, 12:21, 12:21] = 1 if z % 3 else 2
        seg[z, 12:21, 32:41] = 2 if z % 3 else 1
    seg[6:21, 9:23, 10:42] = 3
    with pytest.raises(ValueError, match="左腕关节.*横向"):
        _estimate(sitk.GetImageFromArray(seg), "左腕关节")


def test_boundary_slice_inclusion_is_independent_of_storage_order():
    """共同范围的 20% 和 80% 边界恰穿过体素中心，换轴不能删去半个截面。"""
    seg = np.zeros((29, 40, 60), dtype=np.uint8)
    seg[10:21, 10:20, 10:20] = 1
    seg[10:21, 8:22, 28:42] = 2
    seg[1:9, 10:20, 10:40] = 3
    image = sitk.GetImageFromArray(seg)
    image.SetOrigin((23.0, -74.0, 4.0))
    image.SetSpacing((0.75, 0.95, 4.5))
    image.SetDirection(Rotation.from_euler("xyz", [149, 17, -31], degrees=True).as_matrix().ravel())
    _, axes, _ = _estimate(image, "左腕关节")
    _, reordered, _ = _estimate(sitk.DICOMOrient(image, "AIR"), "左腕关节")
    np.testing.assert_allclose(axes, reordered, atol=1e-9)
