"""肱骨、股骨分侧与工作影像的合成回归。"""

import numpy as np
import pytest
import SimpleITK as sitk


def _pair():
    # 左右翻转存储，双侧软组织在中线上相连。
    seg = np.zeros((40, 32, 100), np.uint8)
    seg[4:36, 11:19, 15:23] = 7
    seg[4:36, 11:19, 77:85] = 9
    raw = np.full(seg.shape, -1000, np.int16)
    raw[:, 5:25, 5:95] = 45
    raw[:, 29:31, :] = 400
    raw[seg == 7] = 800
    raw[seg == 9] = 950
    return raw, seg


def _images(*arrays):
    images = [sitk.GetImageFromArray(a) for a in arrays]
    for image in images:
        image.SetOrigin((95.0, -15.0, 30.0))
        image.SetSpacing((0.9, 0.8, 1.5))
        image.SetDirection((-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return images


def _prepare(raw, seg, part="左股骨", *, mpr=True, vrt=True):
    from src.anatomy.long_bone import prepare_long_bone

    name = "humerus" if "肱" in part else "femur"
    mapping = {f"{name}_left": [7], f"{name}_right": [9]}
    return prepare_long_bone(raw, seg, mapping, part, need_mpr=mpr, need_vrt=vrt)


@pytest.mark.parametrize("bone", ["肱骨", "股骨"])
def test_connected_limb_mpr_and_bone_only_vrt_share_selection_without_mutating_source(bone):
    raw, seg = _pair()
    images = _images(raw, seg)
    for side, label, own, other in [("左", 7, 12, 88), ("右", 9, 88, 12)]:
        selected, mpr, vrt = _prepare(*images, side + bone)
        for image in (selected, mpr, vrt):
            assert image.GetSize() == images[0].GetSize()
            assert image.GetOrigin() == images[0].GetOrigin()
            assert image.GetSpacing() == images[0].GetSpacing()
            assert image.GetDirection() == images[0].GetDirection()
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(selected), np.where(seg == label, label, 0)
        )
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(vrt), np.where(seg == label, raw, -1000)
        )
        ct = sitk.GetArrayViewFromImage(mpr)
        assert np.all(ct[:, 10, own] == 45)
        assert np.all(ct[:, 10, other] == -1000)
        assert np.all(ct[:, 29] == -1000)
        np.testing.assert_array_equal(ct[seg == label], raw[seg == label])
        assert np.all(ct[(seg != 0) & (seg != label)] == -1000)
    for image, original in zip(images, (raw, seg)):
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(image), original)


@pytest.mark.parametrize("mpr", [False, True])
def test_unilateral_keeps_nearby_detached_fragment_and_excludes_remote_noise(mpr):
    raw, seg = _pair()
    raw[:, :, 48:] = -1000
    seg[seg == 9] = 0
    seg[14:18, 11:19, 15:23] = 0
    seg[11:17, 12:18, 27:33] = 7
    raw[11:17, 12:18, 27:33] = 610
    expected = seg.copy()
    seg[11:14, 12:15, 81:84] = 7
    seg[3, 13, 92] = 7
    selected, cleaned, vrt = _prepare(*_images(raw, seg), mpr=mpr, vrt=not mpr)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), expected)
    if mpr:
        assert vrt is None
        assert cleaned[29, 13, 14] == 610
        assert cleaned[18, 13, 16] == 800
    else:
        assert cleaned is None
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(vrt), np.where(expected, raw, -1000)
        )


@pytest.mark.parametrize("fault", ["missing", "tiny", "swapped", "same_label", "mixed", "grid"])
def test_unreliable_side_or_grid_rejected_even_for_vrt_only(fault):
    raw, seg = _pair()
    if fault in ("missing", "tiny"):
        seg[seg == 7] = 0
        if fault == "tiny":
            seg[15, 14, 20] = 7
    elif fault == "swapped":
        seg = seg[:, :, ::-1]
    elif fault == "same_label":
        seg[seg == 9] = 7
    elif fault == "mixed":
        seg[seg == 9] = 0
        seg[4:36, 11:19, 19:23] = 9
    images = _images(raw, seg)
    if fault == "grid":
        images[0].SetOrigin((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="左股骨|网格"):
        _prepare(*images, mpr=False)


def test_slanted_bilateral_limbs_follow_local_lps_divider_with_permuted_storage():
    # 两腿同步斜摆，头脚两端的左右投影重叠。每层仍有明确分界。
    seg = np.zeros((40, 32, 100), np.uint8)
    raw = np.full(seg.shape, -1000, np.int16)
    for z in range(40):
        raw[z, 4:24, 3 + z : 57 + z] = 30
        seg[z, 10:18, 12 + z : 20 + z] = 7
        seg[z, 10:18, 40 + z : 48 + z] = 9
    raw[seg > 0] = 700
    images = [sitk.PermuteAxes(i, [1, 2, 0]) for i in _images(raw, seg)]
    _, cleaned, _ = _prepare(*images, vrt=False)
    for z in range(40):
        assert cleaned[14, z, 23 + z] == 30
        assert cleaned[14, z, 36 + z] == -1000


def test_separated_aligned_shaft_segments_survive_large_missing_interval():
    # 对应斜摆股骨漏分，两个长骨段沿轴延续，中间没有模型标签。
    seg = np.zeros((112, 32, 100), np.uint8)
    seg[4:45, 11:19, 15:23] = 7
    seg[90:110, 11:19, 18:26] = 7
    seg[4:110, 11:19, 77:85] = 9
    raw = np.where(seg, 750, -1000).astype(np.int16)
    selected, _, _ = _prepare(*_images(raw, seg), mpr=False)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), np.where(seg == 7, 7, 0))


def test_short_contralateral_edge_does_not_cut_away_distant_main_shaft_tissue():
    raw, seg = _pair()
    raw[:, :, 50:] = -1000
    seg[seg == 9] = 0
    seg[35:39, 11:19, 34:40] = 9
    raw[35:39, 11:19, 34:40] = 640
    _, cleaned, _ = _prepare(*_images(raw, seg), vrt=False)
    assert cleaned[35, 12, 10] == 45
    assert cleaned[35, 12, 35] == -1000


def test_large_gap_preserves_small_fragment_near_distal_segment():
    seg = np.zeros((225, 32, 80), np.uint8)
    seg[4:120, 11:19, 15:23] = 7
    seg[192:218, 11:19, 18:26] = 7
    seg[198:205, 11:19, 32:38] = 7
    raw = np.where(seg, 750, -1000).astype(np.int16)
    selected, _, _ = _prepare(*_images(raw, seg), mpr=False, vrt=False)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), seg)


def test_long_bone_vrt_protects_real_continuous_hu_in_large_model_gap():
    raw, seg = _pair()
    seg[15:23, 11:19, 15:23] = 0
    raw[15:23, 11:19, 15:23] = 790
    for part in ("左股骨", "左肱骨"):
        selected, _, vrt = _prepare(*_images(raw, seg), part, mpr=False)
        assert selected[19, 15, 20] == 0
        assert vrt[19, 15, 20] == 790
        assert vrt[81, 15, 20] == -1000


def test_parallel_same_label_shafts_cannot_share_a_frame():
    seg = np.zeros((220, 42, 96), np.uint8)
    for col in (16, 56):
        seg[5:215, 12:28, col : col + 16] = 7
    raw = np.where(seg, 720, -1000).astype(np.int16)
    with pytest.raises(ValueError, match="同侧|骨干"):
        _prepare(*_images(raw, seg))


def test_short_opposite_end_cannot_crop_an_oblique_shaft_outside_shared_levels():
    seg = np.zeros((160, 40, 112), np.uint8)
    raw = np.full(seg.shape, -1000, np.int16)
    for z in range(160):
        x = 80 - z // 3
        seg[z, 12:28, x : x + 12] = 7
        raw[z, 6:34, x - 8 : x + 20] = 45
    seg[:4, 12:28, 50:60] = 9
    raw[seg != 0] = 720
    _, mpr, _ = _prepare(sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg))
    assert mpr[26, 10, 150] == 45
    assert mpr[52, 14, 2] == -1000


@pytest.mark.parametrize("side,other", [("左", "右"), ("右", "左")])
def test_attached_short_humerus_end_belongs_to_only_supported_shaft(side, other):
    seg = np.zeros((146, 36, 52), np.uint8)
    seg[6:110, 10:22, 12:24] = 7 if side == "左" else 9
    seg[110:126, 6:26, 10:30] = 9 if side == "左" else 7
    raw = np.where(seg, 690, -1000).astype(np.int16)
    selected, mpr, vrt = _prepare(*_images(raw, seg), side + "肱骨")
    assert selected[15, 15, 120] == selected[15, 15, 25] != 0
    assert mpr[15, 15, 120] == vrt[15, 15, 120] == 690
    with pytest.raises(ValueError, match="请求侧|缺少"):
        _prepare(*_images(raw, seg), other + "肱骨")


def test_divider_chooses_the_most_craniocaudal_direction_independent_of_spacing():
    from src.anatomy.long_bone import _divider

    theta = np.deg2rad(35)
    # 粗层体素沿前后方向，尽管其单步 Z 位移更大，取层仍应沿第三个物理轴。
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 5 * np.cos(theta), -np.sin(theta)],
            [0.0, 5 * np.sin(theta), np.cos(theta)],
        ]
    )
    indices = np.indices((4, 8, 30)).reshape(3, -1).T
    axis, _ = _divider(indices + [19, 0, 0], indices, matrix, (26, 8, 30), "左股骨")
    assert axis == 2


def test_two_long_parallel_shafts_joined_by_one_artificial_bridge_are_not_one_bone():
    labels = np.zeros((260, 64, 124), np.uint8)
    labels[5:255, 20:40, 25:45] = 7
    labels[5:255, 20:40, 70:90] = 7
    labels[130, 30, 44:71] = 7
    raw = np.where(labels, 700, 40).astype(np.int16)
    with pytest.raises(ValueError, match="骨干|混杂"):
        _prepare(*_images(raw, labels), mpr=False)


@pytest.mark.parametrize("part", ["左肱骨", "左股骨"])
def test_model_gap_does_not_admit_a_side_mass_across_a_one_voxel_contact(part):
    raw, labels = _pair()
    labels[14:25, 11:19, 15:23] = 0
    # 邻近高密度组织只由一条薄桥与骨干相连，主体在原 CT 中连续。
    raw[15:24, 10:20, 31:41] = 880
    raw[18, 15, 23:31] = 880
    _, _, vrt = _prepare(*_images(raw, labels), part, mpr=False)
    actual = sitk.GetArrayViewFromImage(vrt)
    assert np.all(actual[14:25, 11:19, 15:23] == 800)
    assert np.all(actual[15:24, 10:20, 31:41] == -1000)


def test_left_right_tie_is_not_reversed_by_roundoff_in_an_oblique_storage_direction():
    """分界恰好经过体素中心时，反向存储产生的浮点尾差不得改选或重复分配。"""
    from src.anatomy.long_bone import _divider, _split_ct

    src = np.full((20, 21, 51), 41, np.int16)
    seg = np.zeros_like(src, np.uint8)
    seg[:, 4:17, 10:16] = 9
    seg[:, 4:17, 35:41] = 7
    matrix = np.diag([0.5725650787353516, 1.0039461851119995, 0.5725650787353516])[:, ::-1]
    matrix[0, 1] = 1.8369094828781188e-16
    points = [np.argwhere(seg == i) for i in (7, 9)]
    boundary = _divider(*points, matrix, src.shape, "左肱骨")
    ct = sitk.GetImageFromArray(src)
    selected = []
    for is_left, i in ((True, 7), (False, 9)):
        image = _split_ct(ct, seg == i, points[int(is_left)], matrix, boundary, is_left)
        selected.append(sitk.GetArrayFromImage(image) != -1000)
    assert np.all(selected[0][:, :, 25])
    np.testing.assert_array_equal(selected[0], ~selected[1])
