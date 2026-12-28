"""本侧关节与整肢的选骨范围、分侧证据和工作 CT 隔离。"""

import numpy as np
import pytest
import SimpleITK as sitk


def _mapping(part):
    if part.endswith("肘关节"):
        return {"elbow_bones": [7]}
    if part.endswith(("踝关节", "腿")):
        return {
            "femur_left": [1], "femur_right": [2], "patella": [3],
            "tibia": [4], "fibula": [5], "tarsal": [6], "metatarsal": [7], "phalanges_feet": [8],
        }
    return {
        "humerus_left": [1], "humerus_right": [2],
        "ulna": [4], "radius": [5], "carpal": [6], "metacarpal": [7], "phalanges_hand": [8],
    }


def _limb(part, x, *, slope=0):
    """从指趾到近端排列，双骨平行，腕跗骨和指趾分为多个独立块。"""
    labels = np.zeros((207, 17, 116), np.uint8)
    if part.endswith("肘关节"):
        labels[42:81, 5:12, x-5:x+6] = 7
        labels[84:118, 4:10, x-8:x-2] = 7
        labels[84:112, 5:11, x+2:x+7] = 7
        return labels
    labels[30:40, 5:12, x-6:x+4] = 6
    labels[32:37, 6:10, x+6:x+10] = 6
    labels[41:109, 5:12, x-7:x-1] = 4
    labels[41:109, 6:11, x+3:x+7] = 5
    if "全" in part:
        labels[110:201, 5:12, x-6:x+6] = 1 if x > 50 else 2
        if part.endswith("腿"):
            labels[106:115, 1:4, x-4:x+5] = 3
        labels[17:29, 5:12, x-7:x+8] = 7
        for dx in (-8, 0, 8):
            labels[5:15, 6:11, x+dx-1:x+dx+2] = 8
        labels[1, 8, x+8] = 8
    if slope:
        for level in range(len(labels)):
            labels[level] = np.roll(labels[level], int(slope * (level - 40)), axis=1)
    return labels


def _images(labels):
    source = np.full(labels.shape, 36, np.int16)
    source[labels != 0] = 333 + labels[labels != 0].astype(int) * 57
    pair = [sitk.GetImageFromArray(a) for a in (source, labels)]
    for image in pair:
        image.SetOrigin((-110, 45, -152))
        image.SetSpacing((1.25, 1.5, 2.0))
    return pair


def _prepare(part, labels, *, mpr=False, vrt=False, diagnostics=None):
    from src.anatomy.limb_group import prepare_limb_group

    return prepare_limb_group(
        *_images(labels), _mapping(part), part, need_mpr=mpr, need_vrt=vrt, diagnostics=diagnostics
    )


@pytest.mark.parametrize("part", ["左腕关节", "右踝关节", "左肘关节", "右全手", "左全腿"])
@pytest.mark.parametrize("reverse", [False, True])
def test_bilateral_sides_use_lps_and_preserve_grid_soft_tissue_and_bone_hu(part, reverse):
    from src.anatomy.limb_group import prepare_limb_group

    left, right = _limb(part, 87), _limb(part, 24)
    own, other, x = (left, right, 87) if part.startswith("左") else (right, left, 24)
    labels = left + right
    raw, mask = _images(labels)
    source = sitk.GetArrayFromImage(raw)
    if part.endswith("肘关节"):
        # 旧单类肘标签仅用于兼容路径。统一模型正例使用肱骨、尺骨和桡骨三类标签。
        source[:, 0, :] = source[:, -1, :] = -1000
        source[:, :, :10] = source[:, :, 106:] = source[:, :, 54:59] = -1000
        raw = sitk.GetImageFromArray(source)
        raw.CopyInformation(mask)
    if reverse:
        raw, mask = [sitk.DICOMOrient(i, "AIR") for i in (raw, mask)]
    diag = {}
    images = prepare_limb_group(
        raw, mask, _mapping(part), part, need_mpr=True, need_vrt=True, diagnostics=diag
    )
    assert diag["side_source"] == "bilateral_lps"
    for image in images:
        assert image.GetSize() == raw.GetSize()
        assert image.GetOrigin() == raw.GetOrigin()
        assert image.GetSpacing() == raw.GetSpacing()
        assert image.GetDirection() == raw.GetDirection()
    selected, mpr, vrt, raw_after, seg_after = [
        sitk.GetArrayFromImage(sitk.DICOMOrient(i, "LPS")) for i in (*images, raw, mask)
    ]
    expected = own.copy()
    if part.endswith(("腕关节", "踝关节")):
        # 腕/跗骨近侧界为第 39 层，沿骨干保留 25 个 2 mm 层距。
        expected[65:] = 0
    np.testing.assert_array_equal(selected, expected)
    np.testing.assert_array_equal(vrt, np.where(expected, source, -1000))
    np.testing.assert_array_equal(mpr[own != 0], source[own != 0])
    assert np.all(mpr[other != 0] == -1000)
    assert mpr[55, 3, x] == 36
    assert mpr[55, 3, 111 - x] == -1000
    np.testing.assert_array_equal(raw_after, source)
    np.testing.assert_array_equal(seg_after, labels)


@pytest.mark.parametrize("part", ["右腕关节", "左踝关节"])
def test_raised_joint_limits_follow_bone_instead_of_patient_superior(part):
    labels = _limb(part, 87)[::-1].copy()
    diag = {}
    selected, mpr, vrt = _prepare(part, labels, diagnostics=diag)
    assert diag["side_source"] == "request_only"
    assert mpr is vrt is None
    expected = labels.copy()
    expected[:-65] = 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)


def test_unequally_tilted_limbs_keep_separate_tarsal_bones_and_no_cross_side_voxels():
    part = "左踝关节"
    left, right = _limb(part, 83, slope=-0.29), _limb(part, 24, slope=0.19)
    for name, own in (("左踝关节", left), ("右踝关节", right)):
        selected, mpr, vrt = _prepare(name, left + right, vrt=True)
        assert mpr is None and vrt is not None
        actual = sitk.GetArrayFromImage(selected)
        assert np.all(actual[own == 0] == 0)
        np.testing.assert_array_equal(actual == 6, own == 6)
        assert 61 <= np.where(actual)[0].max() <= 67


@pytest.mark.parametrize("part", ["右肘关节", "左全手", "左全腿"])
def test_single_side_retains_only_real_model_voxels_and_requested_work_image(part):
    labels = _limb(part, 87)
    labels[5, 1, 2] = 93
    diag = {}
    selected, mpr, vrt = _prepare(part, labels, mpr=True, diagnostics=diag)
    assert diag["side_source"] == ("model_label" if "全" in part else "request_only")
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), np.where(labels == 93, 0, labels))
    assert mpr is not None and vrt is None


@pytest.mark.parametrize("part", ["左腕关节", "左踝关节", "左全手", "左全腿"])
def test_missing_required_bone_cannot_be_borrowed_from_opposite_limb(part):
    left, right = _limb(part, 87), _limb(part, 24)
    for missing in np.unique(left[left > 0]):
        incomplete = np.where(left == missing, 0, left)
        with pytest.raises(ValueError, match=part):
            _prepare(part, incomplete + right, vrt=True)


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_isolated_foreign_or_wrong_side_proximal_bone_does_not_complete_a_limb(part):
    labels = _limb(part, 87)
    with pytest.raises(ValueError, match="右" + part[1:]):
        _prepare("右" + part[1:], labels)
    labels[labels == 1] = 0
    labels[110:201, 5:12, 16:28] = 1
    with pytest.raises(ValueError, match=part):
        _prepare(part, labels)


@pytest.mark.parametrize("issue", ["grid", "missing", "duplicate", "ambiguous_side"])
def test_invalid_grid_label_mapping_and_ambiguous_lps_fail(issue):
    from src.anatomy.limb_group import prepare_limb_group

    part = "左腕关节"
    labels = _limb(part, 87) + _limb(part, 24)
    mapping = _mapping(part)
    if issue == "ambiguous_side":
        labels = labels.swapaxes(1, 2)
    raw, mask = _images(labels)
    if issue == "grid":
        mask.SetOrigin((0, 0, 0))
    if issue == "missing":
        del mapping["ulna"]
    if issue == "duplicate":
        mapping["radius"] = mapping["ulna"]
    with pytest.raises(ValueError, match=part):
        prepare_limb_group(raw, mask, mapping, part, need_mpr=True, need_vrt=False)


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_local_scan_with_only_a_short_proximal_stump_cannot_form_a_whole_limb(part):
    labels = _limb(part, 87)
    labels[120:] = 0
    with pytest.raises(ValueError, match=part):
        _prepare(part, labels)


def test_close_parallel_shaft_without_its_mate_cannot_join_the_other_wrist():
    part = "左腕关节"
    left, right = _limb(part, 64), _limb(part, 29)
    left[left == 5] = 0
    with pytest.raises(ValueError, match=part):
        _prepare(part, left + right)


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_opposite_proximal_bone_is_excluded_when_upper_segments_converge(part):
    left, right = _limb(part, 87), _limb(part, 24)
    for z in range(116, 201):
        left[z] = np.roll(left[z], -(z - 116) // 2, axis=1)
    sel, mpr, _ = _prepare(part, left + right, mpr=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(sel), left)
    image = sitk.GetArrayFromImage(mpr)
    assert np.all(image[right == 2] == -1000)
    assert image[199, 3, 24] == -1000
    assert image[199, 3, 45] == 36


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_swapped_proximal_side_labels_cannot_override_lps(part):
    labels = _limb(part, 71) + _limb(part, 43)
    labels = np.where(labels == 1, 2, np.where(labels == 2, 1, labels))
    with pytest.raises(ValueError, match=part):
        _prepare(part, labels)


def test_two_bones_on_separate_soft_tissue_contours_do_not_form_a_joint():
    from src.anatomy.limb_group import prepare_limb_group

    part = "右踝关节"
    labels = _limb(part, 34)
    raw, mask = _images(labels)
    source = sitk.GetArrayFromImage(raw)
    source[41:109, :, 33:37] = -1000
    image = sitk.GetImageFromArray(source)
    image.CopyInformation(raw)
    with pytest.raises(ValueError, match=part):
        prepare_limb_group(image, mask, _mapping(part), part, need_mpr=False, need_vrt=True)


def test_remote_speck_is_ignored_but_a_second_distal_group_cannot_be_selected():
    part = "右踝关节"
    labels = _limb(part, 34)
    labels[3, 2, 90] = 6
    selected, _, _ = _prepare(part, labels)
    assert sitk.GetArrayFromImage(selected)[3, 2, 90] == 0
    labels[2:6, 2:8, 90:105] = 6
    with pytest.raises(ValueError, match=part):
        _prepare(part, labels)


def test_close_separate_toes_follow_their_own_metatarsals():
    part = "左全腿"
    left, right = _limb(part, 72), _limb(part, 43)
    left[7:12, 7:10, 60:66] = 8
    right[7:12, 7:10, 50:56] = 8
    selected, _, _ = _prepare(part, left + right)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), left)


def test_isolated_tiny_elbow_speck_does_not_define_a_second_side():
    part = "右肘关节"
    labels = _limb(part, 87)
    expected = labels.copy()
    labels[64:66, 3:5, 14:16] = 7
    diag = {}
    selected, _, _ = _prepare(part, labels, diagnostics=diag)
    assert diag["side_source"] == "request_only"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)


def test_different_height_hands_can_pair_without_shared_carpal_slices():
    part = "左全手"
    left, right = _limb(part, 87), _limb(part, 24)
    left = np.pad(left, ((21, 0), (0, 0), (0, 0)))
    right = np.pad(right, ((0, 21), (0, 0), (0, 0)))
    selected, _, _ = _prepare(part, left + right)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), left)


def test_wrist_with_swapped_middle_segments_uses_each_continuous_shaft_without_changing_cache():
    """两骨各有一截互换标签，靠腕端和各自主体的标签仍然一致。"""
    from src.anatomy.limb_group import prepare_limb_group

    part = "右腕关节"
    truth = _limb(part, 34)
    labels = truth.copy()
    middle = labels[54:65]
    middle[:] = np.where(middle == 4, 5, np.where(middle == 5, 4, middle))
    raw, original = _images(labels)
    diag = {}
    selected, _, vrt = prepare_limb_group(
        raw, original, _mapping(part), part, need_mpr=False, need_vrt=True, diagnostics=diag,
    )
    assert diag["selection"] == "continuous_wrist_shafts"
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(original), labels)
    actual = sitk.GetArrayViewFromImage(selected)
    np.testing.assert_array_equal(actual[:65], truth[:65])
    np.testing.assert_array_equal(
        sitk.GetArrayViewFromImage(vrt), np.where(actual, sitk.GetArrayViewFromImage(raw), -1000)
    )


@pytest.mark.parametrize("part", ["左腕关节", "左踝关节", "左肘关节", "左全手", "左全腿"])
def test_separate_soft_tissue_takes_priority_over_midpoint_between_bones(part):
    from src.anatomy.limb_group import prepare_limb_group

    left, right = _limb(part, 72), _limb(part, 37)
    labels = left + right
    raw = np.full(labels.shape, -1000, np.int16)
    raw[:, 1:16, 24:49] = 35
    raw[:, 1:16, 51:86] = 44
    raw[labels > 0] = 500
    _, mask = _images(labels)
    image = sitk.GetImageFromArray(raw)
    image.CopyInformation(mask)
    for side, keep in (("左", 44), ("右", 35)):
        _, mpr, _ = prepare_limb_group(
            image, mask, _mapping(part), side + part[1:], need_mpr=True, need_vrt=False
        )
        for z in (55, 82 if part.endswith("肘关节") else 40):
            plane = sitk.GetArrayViewFromImage(mpr)[z]
            assert np.all(plane[raw[z] == keep] == keep)
            assert np.all(plane[raw[z] == 79 - keep] == -1000)


@pytest.mark.parametrize("bridge", [False, True])
def test_close_elbows_in_disjoint_tissue_are_not_a_single_elbow(bridge):
    from src.anatomy.limb_group import prepare_limb_group

    part = "左肘关节"
    left, right = _limb(part, 63), _limb(part, 40)
    labels = left + right
    raw = np.full(labels.shape, -1000, np.int16)
    raw[:, 1:16, 31:49] = 35
    raw[:, 1:16, 54:72] = 44
    if bridge:
        raw[55, 8, 49:54] = 40
    raw[labels > 0] = 500
    _, mask = _images(labels)
    image = sitk.GetImageFromArray(raw)
    image.CopyInformation(mask)
    for side, expected in (("左", left), ("右", right)):
        diag = {}
        selected, _, _ = prepare_limb_group(
            image, mask, _mapping(part), side + "肘关节", need_mpr=False, need_vrt=True, diagnostics=diag,
        )
        assert diag["side_source"] == "bilateral_lps"
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), expected)


def test_ambiguous_wrist_middle_swap_does_not_reverse_the_display():
    part = "右腕关节"
    labels = _limb(part, 34)
    middle = labels[48:67]
    middle[:] = np.where(middle == 4, 5, np.where(middle == 5, 4, middle))
    with pytest.raises(ValueError, match="混标"):
        _prepare(part, labels)


@pytest.mark.parametrize("part", ["左踝关节", "左腕关节"])
def test_close_distal_groups_stay_with_their_own_shafts(part):
    left, right = _limb(part, 67), _limb(part, 43)
    selected, _, _ = _prepare(part, left + right)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected) == 6, left == 6)


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_tilted_hand_or_foot_tip_is_paired_to_its_adjacent_bone(part):
    left, right = _limb(part, 72), _limb(part, 43)
    left[:15] = np.roll(left[:15], -8, axis=2)
    for z in range(17, 29):
        left[z] = np.roll(left[z], -round((29 - z) * 5 / 12), axis=1)
    for side, expected in (("左", left), ("右", right)):
        selected, _, _ = _prepare(side + part[1:], left + right)
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), expected)


def test_ambiguous_bilateral_wrist_does_not_flip_or_block_the_intact_side():
    part = "右腕关节"
    left, right = _limb(part, 87), _limb(part, 24)
    middle = right[48:67]
    middle[:] = np.where(middle == 4, 5, np.where(middle == 5, 4, middle))
    selected, _, _ = _prepare("左腕关节", left + right)
    assert np.all(sitk.GetArrayViewFromImage(selected)[left == 0] == 0)
    with pytest.raises(ValueError, match="混标"):
        _prepare(part, left + right)


@pytest.mark.parametrize("kind", ["腕关节", "踝关节", "肘关节"])
@pytest.mark.parametrize("reverse", [False, True])
def test_ct_visible_unlabelled_limb_cannot_receive_opposite_mask(kind, reverse):
    from src.anatomy.limb_group import prepare_limb_group
    from tests.test_limb_group_pipeline import _bilateral_volume

    raw, truth, mapping = _bilateral_volume(kind)
    labels = truth.copy()
    labels[:, :, 62:] = 0
    seg = sitk.GetImageFromArray(labels)
    seg.CopyInformation(raw)
    if reverse:
        raw, seg = [sitk.DICOMOrient(i, "AIR") for i in (raw, seg)]
    options = dict(need_vrt=True, need_mpr=True)
    aliases = {k: [v] for k, v in mapping.items()}
    with pytest.raises(ValueError, match="左" + kind):
        prepare_limb_group(raw, seg, aliases, "左" + kind, **options)
    selected, mpr, _ = prepare_limb_group(raw, seg, aliases, "右" + kind, **options)
    selected, mpr = [sitk.GetArrayFromImage(sitk.DICOMOrient(i, "LPS")) for i in (selected, mpr)]
    assert selected[:, :, :62].any()
    assert not selected[:, :, 62:].any()
    assert np.all(mpr[truth > labels] == -1000)


@pytest.mark.parametrize("kind", ["腕关节", "踝关节", "肘关节"])
@pytest.mark.parametrize("missing,orientation", [("左", "AIR"), ("右", "LPS")])
@pytest.mark.parametrize("lr_shift", [0, -60], ids=["separate_lr", "overlapping_lr"])
def test_ap_offset_with_one_unlabelled_joint(kind, missing, orientation, lr_shift):
    from src.anatomy.limb_group import prepare_limb_group
    from tests.test_limb_group_pipeline import _bilateral_volume

    raw, labels, mapping = _bilateral_volume(kind)
    hu = sitk.GetArrayFromImage(raw)
    # 2 mm 体素。两肢沿前后错开 146 mm，左右中心相隔 120 mm 或完全对齐。
    def offset(array, background):
        front = np.pad(array[:, :, :62], ((0, 0), (0, 73), (0, 62)), constant_values=background)
        back = np.pad(array[:, :, 62:], ((0, 0), (73, 0), (62, 0)), constant_values=background)
        return np.maximum(front, np.roll(back, lr_shift, axis=2))

    def image(array):
        result = sitk.GetImageFromArray(array)
        result.SetSpacing(raw.GetSpacing())
        return sitk.DICOMOrient(result, orientation)

    shifted_hu = offset(hu, -1000)
    if not lr_shift:
        # 少数层有高密度边缘在左右投影上仅隔一个体素，其余层的分界清楚。
        shifted_hu[40:47, 23:26, 36:62] = 600
        shifted_hu[40:47, 96:99, 62:88] = 600
    ct = image(shifted_hu)
    truth = offset(labels, 0)
    missing_region = slice(73, None) if missing == "左" else slice(None, 73)
    partial = truth.copy()
    partial[:, missing_region] = 0
    aliases = {key: [value] for key, value in mapping.items()}

    def prepare(mask, side):
        return prepare_limb_group(ct, image(mask), aliases, side + kind, need_mpr=True, need_vrt=True)

    with pytest.raises(ValueError, match=missing + kind):
        prepare(partial, missing)
    retained = "右" if missing == "左" else "左"
    if lr_shift:
        with pytest.raises(ValueError, match=retained + kind):
            prepare(partial, retained)
    else:
        selected, mpr, vrt = prepare(partial, retained)
        reference, _, _ = prepare(truth, retained)
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), sitk.GetArrayViewFromImage(reference))
        absent = truth != partial
        for output in (mpr, vrt):
            hu_lps = sitk.GetArrayFromImage(sitk.DICOMOrient(output, "LPS"))
            assert np.all(hu_lps[absent] == -1000)


@pytest.mark.parametrize("offset", [0, 9])
def test_one_elbow_keeps_two_fragments_in_one_intact_contour(offset):
    from src.anatomy.limb_group import prepare_limb_group

    tissue = np.full((96, 48, 124), -1000, np.int16)
    tissue[5:90, 8:38, 57:96 + offset] = 40
    bones = np.zeros_like(tissue, np.uint8)
    bones[18:64, 15:30, 62:72] = 7
    bones[39:75, 16:30, 80 + offset:88 + offset] = 7
    tissue[bones == 7] = 800
    raw, mask = [sitk.GetImageFromArray(a) for a in (tissue, bones)]
    for im in (raw, mask):
        im.SetSpacing((2.0, 2.0, 2.0))
    selected, _, _ = prepare_limb_group(raw, mask, _mapping("左肘关节"), "左肘关节",
                                         need_mpr=False, need_vrt=True)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), bones)


@pytest.mark.parametrize("contact", [slice(40, 51), slice(None)])
def test_two_elbows_with_local_skin_contact_keep_separate_masks(contact):
    from src.anatomy.limb_group import prepare_limb_group

    tissue = np.full((96, 48, 124), -1000, np.int16)
    tissue[:, 7:38, 40:61] = 40
    tissue[:, 7:38, 63:84] = 55
    tissue[contact, 18:28, 60:64] = 48
    bones = np.zeros_like(tissue, np.uint8)
    bones[23:70, 15:33, 42:60] = 7
    bones[23:70, 15:33, 64:82] = 7
    tissue[bones == 7] = 800
    raw, mask = [sitk.GetImageFromArray(a) for a in (tissue, bones)]
    for im in (raw, mask):
        im.SetSpacing((2.0, 2.0, 2.0))
    for side, expected in (("左", np.arange(124) > 62), ("右", np.arange(124) < 62)):
        part = side + "肘关节"
        selected, _, _ = prepare_limb_group(raw, mask, _mapping(part), part, need_mpr=False, need_vrt=True)
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), bones * expected)


@pytest.mark.parametrize("part", ["左腕关节", "左踝关节", "左全手", "左全腿"])
def test_intact_limb_survives_each_missing_opposite_label(part):
    left, right = _limb(part, 87), _limb(part, 24)
    expected, _, _ = _prepare(part, left)
    for missing in np.unique(right[right > 0]):
        selected, _, _ = _prepare(part, left + np.where(right == missing, 0, right))
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), sitk.GetArrayViewFromImage(expected))


@pytest.mark.parametrize("part", ["左全手", "左全腿"])
def test_opposite_proximal_stump_is_excluded_from_whole_limb_images(part):
    own, other = _limb(part, 87), _limb(part, 24)
    other[:150] = 0
    selected, mpr, _ = _prepare(part, own + other, mpr=True)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), own)
    assert np.all(sitk.GetArrayViewFromImage(mpr)[other > 0] == -1000)


def test_adjacent_patellae_are_assigned_by_their_own_shanks_before_merging():
    part = "左全腿"
    left, right = _limb(part, 72), _limb(part, 43)
    for labels, offset in ((left, -7), (right, 7)):
        patella = labels == 3
        labels[patella] = 0
        labels[np.roll(patella, offset, axis=2)] = 3
    for side, expected in (("左全腿", left), ("右全腿", right)):
        selected, _, _ = _prepare(side, left + right)
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), expected)


def test_uniform_shared_contour_with_two_similar_elbow_masks_requires_side_evidence():
    from src.anatomy.limb_group import prepare_limb_group

    hu = np.full((70, 50, 80), -1000, np.int16)
    hu[:, 10:40, 10:70] = 48
    labels = np.zeros_like(hu, np.uint8)
    labels[10:60, 15:35, 15:37] = 7
    labels[10:60, 15:35, 43:65] = 7
    hu[labels > 0] = 800
    raw, mask = [sitk.GetImageFromArray(a) for a in (hu, labels)]
    for part in ("左肘关节", "右肘关节"):
        with pytest.raises(ValueError, match=part):
            prepare_limb_group(raw, mask, _mapping(part), part, need_mpr=False, need_vrt=True)


def test_truncated_opposite_humerus_with_two_forearms_only_supports_soft_tissue_division():
    left, right = _limb("左全手", 87), _limb("左全手", 24)
    right[:160][right[:160] == 2] = 0
    selected, mpr, _ = _prepare("左全手", left + right, mpr=True)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), left)
    assert np.all(sitk.GetArrayViewFromImage(mpr)[right > 0] == -1000)


def test_close_separate_forearms_with_one_missing_shaft_allow_the_intact_wrist():
    from src.anatomy.limb_group import prepare_limb_group

    left, right = _limb("左腕关节", 67), _limb("左腕关节", 43)
    labels = left + right
    image, _ = _images(labels)
    hu = sitk.GetArrayFromImage(image)
    hu[:, 0, :] = hu[:, -1, :] = -1000
    hu[:, :, :32] = hu[:, :, 80:] = hu[:, :, 54:56] = -1000
    raw = sitk.GetImageFromArray(hu)
    raw.CopyInformation(image)
    _, seg = _images(left + np.where(right == 5, 0, right))
    kwargs = dict(need_mpr=False, need_vrt=True)
    sel, _, _ = prepare_limb_group(raw, seg, _mapping("左腕关节"), "左腕关节", **kwargs)
    assert np.array_equal(sitk.GetArrayViewFromImage(sel) == 6, left == 6)
    assert not np.any(sitk.GetArrayViewFromImage(sel)[right > 0])
    with pytest.raises(ValueError, match="右腕关节"):
        prepare_limb_group(raw, seg, _mapping("右腕关节"), "右腕关节", **kwargs)


@pytest.mark.parametrize("visible", [False, True])
def test_repeated_elbow_fragments_in_one_uniform_contour_do_not_define_two_sides(visible):
    from src.anatomy.limb_group import prepare_limb_group

    labels = _limb("左肘关节", 87) + _limb("左肘关节", 24)
    raw, mask = _images(labels)
    hu = sitk.GetArrayFromImage(raw)
    if visible:
        hu[:, :2, :] = hu[:, -2:, :] = -1000
        hu[:, :, :10] = hu[:, :, -10:] = -1000
    image = sitk.GetImageFromArray(hu)
    image.CopyInformation(mask)
    with pytest.raises(ValueError, match="肘关节"):
        prepare_limb_group(image, mask, _mapping("左肘关节"), "左肘关节", need_mpr=True, need_vrt=False)


def test_unlabelled_opposite_wrist_stays_out_of_mpr_through_connected_skin_slices():
    from src.anatomy.limb_group import prepare_limb_group
    from tests.test_limb_group_pipeline import _bilateral_volume

    raw, truth, mapping = _bilateral_volume("腕关节")
    hu = sitk.GetArrayFromImage(raw)
    hu[43:67, 12:35, 55:70] = 50
    image = sitk.GetImageFromArray(hu)
    image.CopyInformation(raw)
    labels = truth.copy()
    labels[:, :, 62:] = 0
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(image)
    _, mpr, _ = prepare_limb_group(image, mask, {k: [v] for k, v in mapping.items()}, "右腕关节",
                                    need_mpr=True, need_vrt=False)
    assert np.all(sitk.GetArrayViewFromImage(mpr)[truth > labels] == -1000)


@pytest.mark.parametrize(("shift", "orientation"), [(11, "LPS"), (12, "AIR"), (22, "PSL"), (35, "LPS")])
@pytest.mark.parametrize(("width", "bone_width"), [(10, 18), (22, 18), (31, 18), (22, 13), (22, 8), (31, 10)])
def test_offset_elbows_with_shared_skin_cannot_merge(shift, orientation, width, bone_width):
    from src.anatomy.limb_group import prepare_limb_group

    # 一肘整体错位；两套骨群和接触宽度可单独改变。接触宽到失去独立
    # 皮缘时，可拒绝歧义，不能用共同层数变少作为单肘依据。
    raw = np.full((140, 48, 124), -1000, np.int16)
    right = np.zeros(raw.shape, np.uint8)
    left = right.copy()
    raw[3:100, 7:38, 40:61] = 40
    raw[3+shift:100+shift, 7:38, 63:84] = 55
    raw[3+shift:100, 22-width//2:22+(width+1)//2, 60:64] = 48
    if width == 31 and bone_width == 10:
        # 整个采集深度都只有同一片宽体表，没有只见一侧的软组织末端。
        raw[:, 7:38, 40:84] = 40
    right[23:70, 15:33, 42:60] = 7
    left[23+shift:70+shift, 15:33, 64:64+bone_width] = 7
    raw[right > 0], raw[left > 0] = 1100, 750
    images = [sitk.GetImageFromArray(a) for a in (raw, right + left)]
    for im in images:
        im.SetSpacing((2., 2., 2.))
    images = [sitk.DICOMOrient(im, orientation) for im in images]
    for side, own, other in (("左", left, right), ("右", right, left)):
        part = side + "肘关节"
        try:
            outputs = prepare_limb_group(*images, _mapping(part), part, need_mpr=True, need_vrt=True)
        except ValueError as exc:
            assert width > 10 and part in str(exc)
        else:
            sel, mpr, vrt = [sitk.GetArrayFromImage(sitk.DICOMOrient(im, "LPS")) for im in outputs]
            np.testing.assert_array_equal(sel, own)
            np.testing.assert_array_equal(vrt, np.where(own, raw, -1000))
            assert np.all(mpr[other > 0] == -1000)


@pytest.mark.parametrize("shift", [0, 12])
@pytest.mark.parametrize("missing_left", [False, True])
def test_wide_shared_elbow_with_one_unlabelled_long_bone_pair_stops(shift, missing_left):
    from src.anatomy.limb_group import prepare_limb_group

    hu = np.full((120, 48, 124), -1000, np.int16)
    hu[3:100, 7:38, 40:61] = 40
    hu[3+shift:100+shift, 7:38, 63:84] = 55
    hu[3+shift:100, 11:33, 60:64] = 48
    right = np.zeros(hu.shape, np.uint8)
    left = right.copy()
    right[23:70, 15:33, 42:60] = 7
    left[23+shift:70+shift, 15:33, 64:82] = 7
    hu[right > 0], hu[left > 0] = 1100, 750
    images = [sitk.GetImageFromArray(a) for a in (hu, right if missing_left else left)]
    for im in images:
        im.SetSpacing((2., 2., 2.))
    images = [sitk.DICOMOrient(im, "AIR" if missing_left else "LPS") for im in images]
    for part in ("左肘关节", "右肘关节"):
        with pytest.raises(ValueError, match=part):
            prepare_limb_group(*images, _mapping(part), part, need_mpr=True, need_vrt=True)
