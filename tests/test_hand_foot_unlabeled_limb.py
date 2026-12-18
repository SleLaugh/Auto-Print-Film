"""模型整侧漏标时，原 CT 的第二套骨性肢体必须阻止按请求冒领侧别。"""

import numpy as np
import pytest
import SimpleITK as sitk

from src.anatomy.hand_foot import prepare_hand_foot
from tests.test_hand_foot_selection import _labels, _limb


def _images_with_one_labeled_limb(layout):
    marked = _limb(22)
    unmarked = _limb(83)
    offset = 65 if layout == "staggered" else 0
    seg = np.pad(marked, ((0, offset), (0, 0), (0, 0)))
    raw = np.full(seg.shape, -1000, np.int16)
    raw[1:67, 3:21, 4:43] = 35
    raw[seg != 0] = 730
    if layout != "table":
        raw[1+offset:67+offset, 3:21, 65:103] = 35
        raw[offset:offset+68][unmarked != 0] = 690
    if layout == "heel_contact":
        # 后跟处的软组织宽桥在内缩后仍相连，前足分开。
        raw[2:17, 3:21, 42:66] = 40
    if layout == "table":
        raw[:, 3:19, 67:84] = 350
    images = [sitk.GetImageFromArray(a) for a in (raw, seg)]
    for im in images:
        im.SetSpacing((1.1, 1.3, 1.6))
        im.SetOrigin((160, -80, 10))
    return images


@pytest.mark.parametrize("part,layout", [
    ("左手", "separate"), ("右手", "staggered"), ("左足", "heel_contact"), ("右足", "heel_contact")
])
@pytest.mark.parametrize("orientation", ["LPS", "AIR"])
def test_complete_unlabeled_limb_blocks_request_only_selection(part, layout, orientation):
    raw, seg = [sitk.DICOMOrient(im, orientation) for im in _images_with_one_labeled_limb(layout)]
    with pytest.raises(ValueError, match="未标注"):
        prepare_hand_foot(raw, seg, _labels(part), part, need_mpr=True, need_vrt=True)


def test_single_hand_with_dense_support_keeps_original_selection():
    raw, seg = _images_with_one_labeled_limb("table")
    diagnostic = {}
    chosen, mpr, vrt = prepare_hand_foot(
        raw, seg, _labels("左手"), "左手", need_mpr=True, need_vrt=True, diagnostics=diagnostic,
    )
    assert diagnostic["side_source"] == "request_only"
    raw_values, labels = map(sitk.GetArrayFromImage, (raw, seg))
    for im, expected in ((chosen, labels), (mpr, raw_values), (vrt, np.where(labels, raw_values, -1000))):
        np.testing.assert_array_equal(sitk.GetArrayFromImage(im), expected)


@pytest.mark.parametrize("orientation", ["LPS", "AIR"])
def test_bone_groups_in_thick_continuous_tissue_block_unlabeled_foot(orientation):
    from tests.test_hand_foot_selection import _touching_heel_images

    raw, both, _, right = _touching_heel_images(30)
    raw[1:120, 8:35, 76:85] = 30
    raw[both > 0] = 800
    images = [sitk.DICOMOrient(sitk.GetImageFromArray(a), orientation) for a in (raw, right)]
    with pytest.raises(ValueError, match="未标注"):
        prepare_hand_foot(
            *images, {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, "左足",
            need_mpr=True, need_vrt=True,
        )


def test_isolated_dense_rod_alongside_only_the_metacarpals_keeps_single_hand():
    raw, seg = _images_with_one_labeled_limb("table")
    source = sitk.GetArrayFromImage(raw)
    # 掌面贴着支具，只在掌骨中段外侧出现较大的高密度插片。
    source[:, 3:21, 43:99] = 35
    source[18:39, 8:15, 76:89] = 730
    single = sitk.GetImageFromArray(source)
    single.CopyInformation(raw)
    chosen, _, _ = prepare_hand_foot(
        single, seg, _labels("右手"), "右手", need_mpr=False, need_vrt=True,
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(chosen), sitk.GetArrayFromImage(seg))


@pytest.mark.parametrize("offset", [9, 30])
def test_unlabeled_staggered_foot_with_shared_tissue_is_rejected(offset):
    from tests.test_hand_foot_selection import _touching_heel_images

    _, _, left, right = _touching_heel_images(0)
    right = np.pad(right, ((0, offset), (0, 0), (0, 0)))
    left = np.pad(left, ((offset, 0), (0, 0), (0, 0)))
    raw = np.full(right.shape, -1000, np.int16)
    raw[1:120, 5:42, 14:78] = 30
    raw[1+offset:120+offset, 5:42, 84:148] = 30
    raw[1+offset:120, 8:28, 76:85] = 30
    raw[(right + left) > 0] = 800
    with pytest.raises(ValueError, match="未标注"):
        prepare_hand_foot(
            sitk.GetImageFromArray(raw), sitk.GetImageFromArray(right),
            {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, "左足",
            need_mpr=False, need_vrt=True,
        )


def test_low_density_edge_of_marked_foot_cannot_hide_the_touching_unmarked_foot():
    from tests.test_hand_foot_selection import _touching_heel_images

    raw, both, _, right = _touching_heel_images(30)
    raw[1:120, 8:35, 76:85] = 30
    raw[both > 0] = 800
    # 同侧跟骨的模型边缘外扩至部分容积的低 HU 体素。
    right[90:96, 20:25, 76:81] = 1
    with pytest.raises(ValueError, match="未标注"):
        prepare_hand_foot(
            sitk.GetImageFromArray(raw), sitk.GetImageFromArray(right),
            {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, "右足",
            need_mpr=False, need_vrt=True,
        )


def test_shared_limbs_with_patient_left_along_their_length_block_unknown_side():
    from tests.test_hand_foot_selection import _touching_heel_images

    raw, both, _, right = _touching_heel_images(30)
    raw[1:120, 8:35, 76:85] = 30
    raw[both > 0] = 800
    images = [sitk.GetImageFromArray(a) for a in (raw, right)]
    for image in images:
        image.SetDirection((0, 0, 1, 0, 1, 0, -1, 0, 0))
    with pytest.raises(ValueError, match="未标注"):
        prepare_hand_foot(
            *images, {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, "左足",
            need_mpr=True, need_vrt=False,
        )


@pytest.mark.parametrize("part", ["左足", "右足"])
@pytest.mark.parametrize("second_limb", [True, False])
def test_digit_labels_need_independent_bone_evidence_to_block_delivery(part, second_limb):
    # 对侧的趾骨落在本侧跖骨的纵向区间，两个独立前足都带有模型标签。
    own = np.pad(_limb(22), ((18, 0), (0, 0), (0, 0)))
    other = np.pad(_limb(83), ((0, 18), (0, 0), (0, 0)))
    source = np.full(own.shape, -1000, np.int16)
    source[19:85, 3:21, 4:43] = 35
    source[1:67, 3:21, 65:103] = 35
    # 对照仅保留游离末节和软组织，已有标签能解释其中全部骨密度。
    source[(own != 0) | ((other != 0) if second_limb else (other == 8))] = 730
    seg = own.copy()
    seg[other == 8] = 8
    args = (sitk.GetImageFromArray(source), sitk.GetImageFromArray(seg), _labels(part), part)
    if second_limb:
        with pytest.raises(ValueError, match="无法确认请求侧"):
            prepare_hand_foot(*args, need_mpr=True, need_vrt=True)
    else:
        selected, _, vrt = prepare_hand_foot(*args, need_mpr=True, need_vrt=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), seg)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(seg, source, -1000))
