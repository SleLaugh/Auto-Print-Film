"""手足局部坐标、屈指与分散小骨物理覆盖。"""

from itertools import product

import numpy as np
import pytest
import SimpleITK as sitk
from scipy.spatial.transform import Rotation

from src.models.enums import HAND_FOOT_LABELS


def _bones(part):
    # 合成局部系的 +z 朝腕/跟，+y 朝手背/足底，+x 朝左。掌心内屈，足弓上抬。
    seg = np.zeros((122, 56, 92), np.uint8)
    hand = part.endswith("手")
    if hand:
        seg[93:111, 24:35, 29:62] = 1
    else:
        seg[77:103, 11:32, 28:63] = 1
        seg[96:118, 27:40, 34:57] = 1
    for j in range(-2, 3):
        x = 45 + j * 14
        thumb = hand and j == (2 if part.startswith("左") else -2)
        end = 64 if thumb else 46
        y = 15 if thumb else 29
        seg[end:86, y-3:y+4, x-3:x+4] = 2
        seg[end-23:end-2, y-3:y+4, x-3:x+4] = 3
        # 拇指较短，其他手指末节朝掌面屈曲。
        if not thumb:
            for z in range(9, 20):
                cy = y - (20-z if hand else 0)
                seg[z, cy-2:cy+3, x-2:x+3] = 3
    seg[1, 7, 39] = 3  # 独立小末节必须计入边界。
    image = sitk.GetImageFromArray(seg)
    image.SetDirection(Rotation.from_euler("xyz", [57, -23, 134], degrees=True).as_matrix().ravel())
    image.SetSpacing((0.9, 0.8, 1.3))
    image.SetOrigin((-40, 80, -90))
    return image


def _estimate(image, part):
    from src.anatomy.hand_foot_frame import estimate_hand_foot_frame

    arr = sitk.GetArrayViewFromImage(image)
    indices = {n: np.argwhere(arr == v) for v, n in enumerate(HAND_FOOT_LABELS[part], 1)}
    geometry, details = estimate_hand_foot_frame(arr > 0, image, indices, part)
    frame = geometry.global_frame
    axes = np.array([list(p.to_dict().values()) for p in (
        frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis
    )])
    return frame, axes, details


@pytest.mark.parametrize("part", ["左手", "右手", "左足", "右足"])
def test_oblique_axes_order_handedness_and_all_voxel_corners(part):
    image = _bones(part)
    frame, axes, details = _estimate(image, part)
    assert frame.method == "hand_foot_frame" and frame.applied and frame.warnings
    assert details["side"] == ("left" if part.startswith("左") else "right")
    rotation = np.asarray(image.GetDirection()).reshape(3, 3)
    assert np.all(np.diag(axes @ rotation) > 0.96)
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(axes) == pytest.approx(1)
    # 用全部体素的八角点独立验证范围，漏掉分离小骨或半体素均会失败。
    indices = np.argwhere(sitk.GetArrayViewFromImage(image))[:, ::-1]
    corners = (indices[:, None] + list(product([-.5, .5], repeat=3))).reshape(-1, 3)
    proj = (corners * image.GetSpacing() @ rotation.T + image.GetOrigin()) @ axes.T
    bounds = np.array([[b["minimum"], b["maximum"]] for b in frame.bounds.to_dict().values()])
    np.testing.assert_allclose(bounds, np.column_stack([proj.min(0), proj.max(0)]), atol=1e-8)
    np.testing.assert_allclose(axes @ list(frame.origin.to_dict().values()), bounds.mean(1))
    for code in ("AIR", "PSL"):
        other, changed, _ = _estimate(sitk.DICOMOrient(image, code), part)
        np.testing.assert_allclose(changed, axes, atol=1e-8)
        np.testing.assert_allclose(list(other.origin.to_dict().values()),
                                   list(frame.origin.to_dict().values()), atol=1e-8)


@pytest.mark.parametrize("part", ["左手", "右足"])
@pytest.mark.parametrize("issue", ["missing", "ambiguous", "no_width", "reversed_middle"])
def test_missing_or_degenerate_landmarks_are_rejected(part, issue):
    seg = np.zeros((84, 43, 43), np.uint8)
    for v, z in enumerate((60, 34, 8), 1):
        seg[z:z+12, 18:25, 4:39] = v
    if issue == "missing":
        seg[seg == 3] = 0
    elif issue == "no_width":
        seg[:, :, :18] = seg[:, :, 25:] = 0
    elif issue == "reversed_middle":
        seg[seg == 2] = 0
        seg[72:80, 18:25, 4:39] = 2
        seg[8:16, 18:25, 4:12] = 0
    with pytest.raises(ValueError, match=part):
        _estimate(sitk.GetImageFromArray(seg), part)


def _opposed_thumb(angle):
    """小指略短，拇指连同第一掌骨向掌心内收，保留全部骨群。"""
    seg = sitk.GetArrayFromImage(_bones("左手"))
    z, y, x = np.nonzero(seg == 3)
    small = x < 22
    seg[z[small], y[small], x[small]] = 0
    seg[46:56, :, :22] = 0
    seg[z[small] + 10, y[small], x[small]] = 3
    z, y, x = np.nonzero(seg >= 2)
    thumb = (x > 68) & (y < 20) & (z > 40)
    z, y, x = z[thumb], y[thumb], x[thumb]
    values = seg[z, y, x]
    seg[z, y, x] = 0
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    xx = 73 + np.rint((x - 73) * cos + (z - 85) * sin).astype(int)
    zz = 85 + np.rint((z - 85) * cos - (x - 73) * sin).astype(int)
    seg[zz, y, xx] = values
    return seg


@pytest.mark.parametrize("part", ["左手", "右手"])
@pytest.mark.parametrize("angle", [0, 30, 40, 65])
def test_thumb_opposition_does_not_flip_palm(part, angle):
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = _opposed_thumb(angle)
    image = sitk.GetImageFromArray(seg if part == "左手" else seg[:, :, ::-1])
    mapping = dict(zip(HAND_FOOT_LABELS[part], ([1], [2], [3])))
    selected, _, _ = prepare_hand_foot(
        image, image, mapping, part, need_mpr=False, need_vrt=False
    )
    _, axes, _ = _estimate(selected, part)
    assert np.all(np.diag(axes) > 0.95)
    _, reversed_axes, _ = _estimate(sitk.DICOMOrient(selected, "AIR"), part)
    np.testing.assert_allclose(reversed_axes, axes, atol=1e-8)


def test_rejects_palm_arch_in_conflict_with_both_thumb_length_cues():
    # 保持拇指和第一掌骨较短，将第一掌骨反移到手背一侧，造成掌弓反向。
    seg = sitk.GetArrayFromImage(_bones("左手"))
    z, y, x = np.nonzero(seg == 2)
    thumb = x > 68
    seg[z[thumb], y[thumb], x[thumb]] = 0
    seg[z[thumb], 58 - y[thumb], x[thumb]] = 2
    with pytest.raises(ValueError, match="掌弓"):
        _estimate(sitk.GetImageFromArray(seg), "左手")


def _low_palm_hand(part, angle, wrist_offset, little_joint=54):
    seg = np.zeros((125, 110, 100), np.uint8)
    seg[93:111, 64:75, 29:62] = 1
    for ray, joint in enumerate([little_joint, 49, 46, 48, 64]):
        x, y = 17 + 14 * ray, 70 + int(ray in (1, 2, 3))
        end = 91 + (wrist_offset if ray == 0 else 0)
        seg[joint:end, y-2:y+3, x-2:x+3] = 2
        z = joint
        for segment, length in enumerate([20, 17] if ray == 4 else [18, 13, 10]):
            bend = np.radians([angle, 2 * angle, 2.8 * angle][segment] if ray == 0 else 0)
            for distance in np.arange(1.5, length + 0.2, 0.4):
                cy = round(y - distance * np.sin(bend))
                cz = round(z - distance * np.cos(bend))
                seg[cz-2:cz+3, cy-2:cy+3, x-2:x+3] = 3
            y -= length * np.sin(bend)
            z -= length * np.cos(bend)
    return sitk.GetImageFromArray(seg if part == "左手" else seg[:, :, ::-1])


@pytest.mark.parametrize("part", ["左手", "右手"])
@pytest.mark.parametrize("angle", [0, 65])
@pytest.mark.parametrize("wrist_offset", [0, 5, 8])
def test_flexing_little_finger_preserves_dorsal_direction_in_a_low_palm_arch(part, angle, wrist_offset):
    image = _low_palm_hand(part, angle, wrist_offset)
    _, axes, _ = _estimate(image, part)
    assert axes[1, 1] > 0.95
    _, reoriented, _ = _estimate(sitk.DICOMOrient(image, "AIR"), part)
    np.testing.assert_allclose(reoriented, axes, atol=1e-8)


@pytest.mark.parametrize("part", ["左手", "右手"])
def test_low_arch_with_equal_outer_metacarpals_and_short_curled_finger_rejects_flip(part):
    image = _low_palm_hand(part, 65, 0, little_joint=64)
    with pytest.raises(ValueError, match="掌面"):
        _estimate(image, part)


def test_insufficient_central_palm_support_does_not_use_curled_digit_length_alone():
    seg = sitk.GetArrayFromImage(_low_palm_hand("左手", 65, 5))
    x = np.arange(seg.shape[2])
    seg[(seg == 2) & (x > 25) & (x < 65)] = 0
    with pytest.raises(ValueError, match="掌"):
        _estimate(sitk.GetImageFromArray(seg), "左手")
