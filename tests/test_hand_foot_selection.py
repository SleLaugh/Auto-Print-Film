"""三类手足骨群的分侧、完整性及两种工作 CT。"""

import numpy as np
import pytest
import SimpleITK as sitk


def _labels(part):
    names = (
        ("carpal", "metacarpal", "phalanges_hand")
        if part.endswith("手")
        else ("tarsal", "metatarsal", "phalanges_feet")
    )
    return dict(zip(names, ([6], [3], [8])))


def _limb(x):
    seg = np.zeros((68, 23, 108), np.uint8)
    seg[5:15, 7:16, x-8:x+9] = 6
    seg[18:39, 8:15, x-6:x+7] = 3
    for dx in (-9, 0, 9):
        seg[41:53, 9:14, x+dx-2:x+dx+3] = 8
    # 独立末节仅剩一个体素，另有分离的小腕骨。
    seg[59, 11, x-9] = 8
    seg[8:11, 9:12, x+11:x+13] = 6
    return seg


def _images(seg):
    raw = np.full(seg.shape, -1000, np.int16)
    raw[:, 4:19, 4:-4] = 38
    raw[seg != 0] = 200 + 75 * seg[seg != 0].astype(int)
    images = [sitk.GetImageFromArray(a) for a in (raw, seg)]
    for image in images:
        image.SetOrigin((-20, -50, 11))
        image.SetSpacing((0.8, 0.7, 1.2))
    return images


@pytest.mark.parametrize("part", ["左手", "右手", "左足", "右足"])
@pytest.mark.parametrize("reverse", [False, True])
def test_both_sides_disconnected_tips_unchanged_hu_and_grid(part, reverse):
    from src.anatomy.hand_foot import prepare_hand_foot

    right, left = _limb(22), _limb(83)
    seg = left + right
    raw, mask = _images(seg)
    source = sitk.GetArrayFromImage(raw)
    own, other, x = (left, right, 83) if part.startswith("左") else (right, left, 22)
    if reverse:
        raw, mask = [sitk.DICOMOrient(i, "AIR") for i in (raw, mask)]
    diagnostics = {}
    images = prepare_hand_foot(
        raw, mask, _labels(part), part, need_mpr=True, need_vrt=True, diagnostics=diagnostics
    )
    assert diagnostics["side_source"] == "bilateral_lps"
    for i in images:
        assert i.GetOrigin() == raw.GetOrigin()
        assert i.GetDirection() == raw.GetDirection()
        assert i.GetSpacing() == raw.GetSpacing()
    selected, mpr, vrt, original, full = [
        sitk.GetArrayFromImage(sitk.DICOMOrient(i, "LPS")) for i in (*images, raw, mask)
    ]
    np.testing.assert_array_equal(selected, own)
    np.testing.assert_array_equal(vrt, np.where(own, source, -1000))
    np.testing.assert_array_equal(mpr[own != 0], source[own != 0])
    assert np.all(mpr[other != 0] == -1000)
    assert mpr[16, 7, x] == 38
    assert mpr[45, 7, 105 - x] == -1000
    np.testing.assert_array_equal(original, source)
    np.testing.assert_array_equal(full, seg)


@pytest.mark.parametrize("part", ["右手", "左足"])
def test_single_limb_keeps_all_groups_and_uses_request_without_other_ct(part):
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = _limb(22)
    expected = seg.copy()
    seg[0, 0, 0] = 99
    diagnostics = {}
    selected, mpr, vrt = prepare_hand_foot(
        *_images(seg), _labels(part), part, need_mpr=False, need_vrt=False, diagnostics=diagnostics
    )
    assert diagnostics["side_source"] == "request_only"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)
    assert mpr is None and vrt is None


@pytest.mark.parametrize("missing", [6, 3, 8])
def test_missing_group_on_requested_side_cannot_borrow_from_other_side(missing):
    from src.anatomy.hand_foot import prepare_hand_foot

    left = _limb(83)
    left[left == missing] = 0
    with pytest.raises(ValueError, match="左足"):
        prepare_hand_foot(
            *_images(left + _limb(22)), _labels("左足"), "左足", need_mpr=False, need_vrt=True
        )


def test_two_groups_with_identical_lps_left_projection_are_ambiguous():
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = (_limb(22) + _limb(83)).swapaxes(1, 2)
    with pytest.raises(ValueError, match="左手"):
        prepare_hand_foot(*_images(seg), _labels("左手"), "左手", need_mpr=True, need_vrt=False)


@pytest.mark.parametrize("issue", ["grid", "duplicate", "absent"])
def test_rejects_incompatible_grid_and_incomplete_labels(issue):
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = _limb(83)
    if issue == "absent":
        seg[seg == 8] = 0
    raw, mask = _images(seg)
    mapping = _labels("右足")
    if issue == "grid":
        mask.SetOrigin((1, 2, 3))
    if issue == "duplicate":
        mapping["metatarsal"] = [6]
    with pytest.raises(ValueError, match="右足"):
        prepare_hand_foot(raw, mask, mapping, "右足", need_mpr=False, need_vrt=True)


def test_single_wrist_and_palm_keep_distant_disconnected_fingers():
    """右手 01 的指骨与主体最近约 28 mm。合成更大间隙，避免按固定距离漏选。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = _limb(80)
    seg[15:39] = 0
    seg[15:17, 8:15, 74:87] = 3
    seg[8:11, 9:12, 91:93] = 0
    raw, mask = _images(seg)
    selected, _, vrt = prepare_hand_foot(
        raw, mask, _labels("右手"), "右手", need_mpr=False, need_vrt=True
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), seg)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(vrt), np.where(seg, sitk.GetArrayFromImage(raw), -1000)
    )


@pytest.mark.parametrize("touching", [False, True])
def test_close_or_touching_toes_cannot_merge_two_distinct_tarsal_groups(touching):
    from src.anatomy.hand_foot import prepare_hand_foot

    right, left = _limb(22), _limb(83)
    for x, seg in ((22, right), (83, left)):
        seg[15:41, 10:13, x-1:x+2] = 3
        seg[43:46, 10:13, x-10:x+11] = 8
    right[43:46, 10:13, 23:52] = 8
    left[43:46, 10:13, (52 if touching else 56):83] = 8
    images = _images(left + right)
    if touching:
        with pytest.raises(ValueError, match="左足"):
            prepare_hand_foot(*images, _labels("左足"), "左足", need_mpr=False, need_vrt=True)
    else:
        selected, _, _ = prepare_hand_foot(
            *images, _labels("左足"), "左足", need_mpr=True, need_vrt=False
        )
        np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), left)


@pytest.mark.parametrize("side", ["左", "右"])
def test_nearby_heels_with_independent_metatarsals_cannot_merge(side):
    """两足跟部最近 7 mm，前足向两侧张开。脚趾和孤立小骨也必须独立分侧。"""
    from src.anatomy.hand_foot import prepare_hand_foot
    from tests.test_hand_foot_frame import _bones

    foot = sitk.GetArrayFromImage(_bones("左足"))
    left = np.zeros((122, 56, 240), np.uint8)
    for z, layer in enumerate(foot):
        x = 95 + int(np.clip((103 - z) * 0.85, 0, 40))
        left[z, :, x:x + layer.shape[1]] = layer
    right = left[:, :, ::-1]
    full = left + right
    expected = left if side == "左" else right
    raw = np.where(full, 615, -1000).astype(np.int16)
    diagnostics = {}
    selected, _, vrt = prepare_hand_foot(
        sitk.GetImageFromArray(raw), sitk.GetImageFromArray(full),
        {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, side + "足",
        need_mpr=False, need_vrt=True, diagnostics=diagnostics,
    )
    assert diagnostics["side_source"] == "bilateral_lps"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(expected, raw, -1000))


def test_adjacent_carpals_with_nearby_metacarpals_stay_on_the_same_hand():
    from src.anatomy.hand_foot import prepare_hand_foot

    # 同一手中两块腕骨相距 7 mm，连接相邻掌骨，不能仅因近端分散而视为双手。
    seg = np.zeros((68, 23, 108), np.uint8)
    for x in (40, 55):
        seg[5:15, 7:16, x:x+9] = 6
        seg[15:39, 8:15, x:x+7] = 3
        seg[41:53, 9:14, x:x+5] = 8
    raw, mask = [sitk.GetImageFromArray(a) for a in (seg.astype(np.int16), seg)]
    diagnostics = {}
    selected, _, _ = prepare_hand_foot(
        raw, mask, _labels("左手"), "左手", need_mpr=False, need_vrt=True, diagnostics=diagnostics
    )
    assert diagnostics["side_source"] == "request_only"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), seg)


@pytest.mark.parametrize("side", ["左", "右"])
def test_heel_soft_tissue_follows_its_own_contour_across_bone_midline(side):
    """模拟双足 17 右跟的内侧皮缘越过骨中线，左右体表仍完全分开。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = _limb(22) + _limb(83)
    raw = np.full(seg.shape, -1000, np.int16)
    raw[:, 4:19, 5:61] = 44
    raw[:, 4:19, 66:101] = 31
    raw[seg != 0] = 615
    _, mpr, _ = prepare_hand_foot(
        sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg),
        _labels(side + "足"), side + "足", need_mpr=True, need_vrt=False,
    )
    ct = sitk.GetArrayFromImage(mpr)
    assert ct[10, 10, 59] == (44 if side == "右" else -1000)
    assert ct[16, 10, 59] == (44 if side == "右" else -1000)
    assert ct[10, 10, 68] == (31 if side == "左" else -1000)


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize("joint_gap", [0, 3])
def test_two_complete_close_parallel_feet_with_separate_contours(side, joint_gap):
    """相距 7 mm 的两组完整近端、跖骨和趾骨分属独立体表，不能共用一份选骨。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = np.zeros((125, 40, 116), np.uint8)
    for x in (5, 61):
        seg[76:114, 7:29, x:x+50] = 6
        seg[34:76-joint_gap, 13:23, x:x+50] = 3
        for dx in (1, 12, 23, 34, 45):
            seg[10:34, 15:22, x+dx:x+dx+4] = 8
    raw = np.where(seg, 800, -1000).astype(np.int16)
    for x in (5, 61):
        raw[76-joint_gap:76, 13:23, x:x+50] = 32
    chosen, _, _ = prepare_hand_foot(
        sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg),
        _labels(side + "足"), side + "足", need_mpr=False, need_vrt=True,
    )
    expected = seg.copy()
    if side == "左":
        expected[:, :, :58] = 0
    else:
        expected[:, :, 58:] = 0
    np.testing.assert_array_equal(sitk.GetArrayFromImage(chosen), expected)


@pytest.mark.parametrize("side", ["左", "右"])
def test_detached_digit_follows_own_tissue_when_other_foot_is_closer(side):
    """两侧皮肤间有空气，右足分离的趾骨比起本侧骨更靠近左足。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    right, left = _limb(22), _limb(61)
    right[44:49, 10:13, 41:45] = 8
    labels = left + right
    source = np.full(labels.shape, -1000, np.int16)
    source[:, 4:19, 5:46] = 44
    source[:, 4:19, 48:77] = 32
    source[labels > 0] = 615
    selected, mpr, vrt = prepare_hand_foot(
        sitk.GetImageFromArray(source), sitk.GetImageFromArray(labels), _labels(side + "足"),
        side + "足", need_mpr=True, need_vrt=True,
    )
    expected = left if side == "左" else right
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(expected, source, -1000))
    assert sitk.GetArrayFromImage(mpr)[46, 11, 42] == (615 if side == "右" else -1000)


@pytest.mark.parametrize("side", ["左", "右"])
def test_staggered_bilateral_feet_need_no_common_axial_source_slice(side):
    """完整双足在源头脚方向错开，各侧三类骨和体表均能独立定位。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    right = np.pad(_limb(22), ((0, 64), (0, 0), (0, 0)))
    left = np.pad(_limb(83), ((64, 0), (0, 0), (0, 0)))
    source = np.full(right.shape, -1000, np.int16)
    source[2:65, 4:19, 6:40] = 44
    source[66:129, 4:19, 66:101] = 32
    labels = left + right
    source[labels > 0] = 615
    selected, mpr, vrt = prepare_hand_foot(
        sitk.GetImageFromArray(source), sitk.GetImageFromArray(labels), _labels(side + "足"),
        side + "足", need_mpr=True, need_vrt=True,
    )
    expected = left if side == "左" else right
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(expected, source, -1000))
    cleaned = sitk.GetArrayFromImage(mpr)
    assert cleaned[9, 5, 22] == (44 if side == "右" else -1000)
    assert cleaned[73, 5, 83] == (32 if side == "左" else -1000)


@pytest.mark.parametrize("need_mpr", [True, False])
def test_staggered_bones_with_shared_tissue_do_not_bypass_laterality_check(need_mpr):
    from src.anatomy.hand_foot import prepare_hand_foot

    right = np.pad(_limb(22), ((0, 64), (0, 0), (0, 0)))
    left = np.pad(_limb(83), ((64, 0), (0, 0), (0, 0)))
    labels = left + right
    # 两侧骨均存在，整卷组织相连。轴位和独立体表都无法提供分界依据。
    with pytest.raises(ValueError, match="体表也无法独立确认"):
        prepare_hand_foot(*_images(labels), _labels("右足"), "右足",
                          need_mpr=need_mpr, need_vrt=True)


def _touching_heel_images(width):
    from tests.test_hand_foot_frame import _bones

    foot = sitk.GetArrayFromImage(_bones("左足"))
    z = np.indices(foot.shape, sparse=True)[0]
    foot[((z >= 79) & (foot == 2)) | ((z < 84) & (foot == 1))] = 0
    foot[84:99, 15:29, 14:77] = 1
    right = np.pad(foot, ((0, 0), (0, 0), (0, 73)))
    left = np.pad(foot, ((0, 0), (0, 0), (70, 3)))
    labels = left + right
    raw = np.full(labels.shape, -1000, np.int16)
    for x in (0, 70):
        raw[1:120, 5:42, x+14:x+78] = 30
    raw[90:95, 8:8+width, 76:85] = 30
    raw[labels > 0] = 800
    return raw, labels, left, right


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize(("drift", "width", "orientation"), [
    (0, 4, "LPS"), (8, 4, "AIR"), (20, 12, "LPS"), (-12, 30, "PSL"),
])
def test_touching_heel_skin_with_visible_tarsometatarsal_gaps(side, drift, width, orientation):
    """皮肤小范围接触，跗跖关节仍有间隙，两足分别保留完整骨群。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    raw, _, left, right = _touching_heel_images(width)

    # 逐层同步侧移骨与体表。补边后再移动，保留体素真值。
    def tilted(array, background):
        padded = np.pad(array, ((0, 0), (0, 0), (20, 20)), constant_values=background)
        for level, plane in enumerate(padded):
            plane[:] = np.roll(plane, round(drift * level / (len(padded) - 1)), axis=1)
        return padded

    left, right, raw = tilted(left, 0), tilted(right, 0), tilted(raw, -1000)
    labels = left + right
    images = [sitk.DICOMOrient(sitk.GetImageFromArray(a), orientation) for a in (raw, labels)]
    result = prepare_hand_foot(
        *images,
        {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]},
        side + "足", need_mpr=True, need_vrt=True,
    )
    chosen, mpr, vrt = [sitk.DICOMOrient(im, "LPS") for im in result]
    own, other = (left, right) if side == "左" else (right, left)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(chosen), own)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(own, raw, -1000))
    assert np.all(sitk.GetArrayFromImage(mpr)[other > 0] == -1000)


@pytest.mark.parametrize("width,orientation", [(6, "LPS"), (12, "AIR"), (30, "PSL")])
@pytest.mark.parametrize("side", ["左", "右"])
def test_shared_heels_with_independent_forefeet_reject_single_side_fallback(width, orientation, side):
    """足跟接触贯穿整个跗骨区。前足能确认两套跖趾骨，跟部缺少各自的体表证据。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    raw, seg, _, _ = _touching_heel_images(width)
    raw[83:119, 8:8+width, 76:85] = 30
    x = np.arange(seg.shape[2])
    seg[(seg == 2) & ((x < 40) | ((x >= 80) & (x <= 120)))] = 0
    raw[seg > 0] = 800
    images = [sitk.DICOMOrient(sitk.GetImageFromArray(a), orientation) for a in (raw, seg)]
    with pytest.raises(ValueError, match="独立的前足骨群"):
        prepare_hand_foot(
            *images, {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]},
            side + "足", need_mpr=True, need_vrt=True,
        )


@pytest.mark.parametrize("part", ["左足", "右足"])
@pytest.mark.parametrize("tarsals_joined", [False, True])
def test_connected_soft_tissue_cannot_hide_two_sets_of_metatarsal_shafts(part, tarsals_joined):
    from src.anatomy.hand_foot import prepare_hand_foot

    raw, seg, _, _ = _touching_heel_images(12)
    raw[1:120, 8:28, 76:85] = 30
    if tarsals_joined:
        seg[88:90, 18:21, 76:85] = 1
    # 两足共剩七条跖骨干。前后都由软组织连在一起，仍不能把全套骨当单足。
    x = np.arange(seg.shape[2])
    missing = (x < 25) | ((x >= 80) & (x < 115))
    seg[(seg == 2) & missing] = 0
    with pytest.raises(ValueError, match="足"):
        prepare_hand_foot(
            sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg),
            {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, part,
            need_mpr=False, need_vrt=True,
        )


@pytest.mark.parametrize("dx,dz", [(2, 12), (2, 18), (2, 24), (2, 30), (4, 21), (6, 23)])
def test_staggered_heels_and_shared_forefoot_tissue_cannot_merge(dx, dz):
    from src.anatomy.hand_foot import prepare_hand_foot

    _, _, left, right = _touching_heel_images(0)
    right = np.pad(right, ((0, dz), (0, 0), (0, 0)))
    left = np.roll(np.pad(left, ((dz, 0), (0, 0), (0, 0))), -dx, axis=2)
    seg = left + right
    raw = np.full(seg.shape, -1000, np.int16)
    raw[1:120, 5:42, 14:78] = 30
    raw[1+dz:120+dz, 5:42, 84-dx:148-dx] = 30
    raw[1+dz:120, 8:28, 76:85-dx] = 30
    raw[seg > 0] = 800
    for side, own in (("左足", left), ("右足", right)):
        try:
            chosen, _, _ = prepare_hand_foot(
                sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg),
                {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, side,
                need_mpr=False, need_vrt=True,
            )
        except ValueError as exc:
            assert side in str(exc)
        else:
            np.testing.assert_array_equal(sitk.GetArrayFromImage(chosen), own)


def test_one_foot_with_fragmented_metatarsals_keeps_every_labeled_segment():
    from src.anatomy.hand_foot import prepare_hand_foot

    raw, _, _, seg = _touching_heel_images(0)
    raw[:, :, 79:] = -1000
    seg[60:61][seg[60:61] == 2] = 0  # 同一跖骨断为两段，不能按骨块数认定双足。
    seg[96:97][seg[96:97] == 1] = 0
    selected, _, _ = prepare_hand_foot(
        sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg),
        {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]}, "右足",
        need_mpr=False, need_vrt=True,
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), seg)


@pytest.mark.parametrize("part", ["左手", "右足"])
def test_single_palm_or_sole_tissue_outside_bone_box_still_joins_its_rays(part):
    """掌面或足底软组织从骨包围盒外连通，同侧分散骨群仍须全部保留。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    seg = np.zeros((68, 30, 85), np.uint8)
    raw = np.full(seg.shape, -1000, np.int16)
    for x in (30, 45):
        seg[5:15, 11:18, x:x+9] = 6
        seg[15:39, 12:17, x:x+7] = 3
        seg[41:53, 12:16, x:x+5] = 8
        raw[3:55, 7:21, x-1:x+10] = 44
    # 宽掌弓横跨两组腕掌骨，但连接的软组织全部位于最靠掌侧的骨体素以外。
    raw[5:40, 4:11, 29:55] = 44
    raw[seg != 0] = 700
    diagnostic = {}
    selected, _, vrt = prepare_hand_foot(
        sitk.GetImageFromArray(raw), sitk.GetImageFromArray(seg), _labels(part),
        part, need_mpr=True, need_vrt=True, diagnostics=diagnostic,
    )
    assert diagnostic["side_source"] == "request_only"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(selected), seg)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(vrt), np.where(seg, raw, -1000))


@pytest.mark.parametrize("side", ["左", "右"])
def test_second_body_with_only_metatarsals_and_toes_cannot_join_single_foot(side):
    """只漏掉一侧跗骨时，残余两类骨仍在另一独立体表内。"""
    from src.anatomy.hand_foot import prepare_hand_foot

    full = np.zeros((65, 22, 87), np.uint8)
    raw = np.full(full.shape, -1000, np.int16)
    for x in (16, 36):
        # 两侧跖趾各自连通，两个跖骨最近不足 25 mm。
        full[16:38, 8:16, x:x+12] = 3
        full[38:53, 8:16, x:x+12] = 8
        raw[4:56, 5:18, x-2:x+15] = 42
    full[6:16, 7:17, 36:49] = 6
    raw[full > 0] = 700
    with pytest.raises(ValueError, match="另一独立体表"):
        prepare_hand_foot(
            sitk.GetImageFromArray(raw), sitk.GetImageFromArray(full), _labels(side + "足"),
            side + "足", need_mpr=True, need_vrt=True,
        )


@pytest.mark.parametrize("side", ["左足", "右足"])
@pytest.mark.parametrize(("drift", "orientation"), [(0, "LPS"), (6, "AIR"), (6, "RPS")])
def test_touching_heels_preserve_each_foots_mpr_soft_tissue(side, drift, orientation):
    from src.anatomy.hand_foot import prepare_hand_foot

    source, labels, left, right = _touching_heel_images(4)
    separate, *_ = _touching_heel_images(0)
    # 用接触前的体表作真值。两足之间新增的皮肤连接不计入断言。
    x = np.arange(source.shape[2])
    left_skin = (separate > -350) & (x > 80)
    right_skin = (separate > -350) & (x < 80)

    def pose(array):
        result = array.copy()
        for z, plane in enumerate(result):
            result[z] = np.roll(plane, round(drift * z / (len(result) - 1)), axis=1)
        # 足长沿患者前后方向，足跟的连接与远处已分开的前足落在同一轴位。
        return result.swapaxes(0, 1)

    def image(array):
        return sitk.DICOMOrient(sitk.GetImageFromArray(pose(array)), orientation)

    chosen, mpr, vrt = prepare_hand_foot(
        image(source), image(labels), {"tarsal": [1], "metatarsal": [2], "phalanges_feet": [3]},
        side, need_mpr=True, need_vrt=True,
    )
    own, other = (left_skin, right_skin) if side == "左足" else (right_skin, left_skin)
    expected = pose(left if side == "左足" else right)
    mask, ct, bone = [sitk.GetArrayFromImage(sitk.DICOMOrient(i, "LPS")) for i in (chosen, mpr, vrt)]
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(bone, np.where(expected, pose(source), -1000))
    np.testing.assert_array_equal(ct[pose(own)], pose(source)[pose(own)])
    assert np.all(ct[pose(other)] == -1000)


@pytest.mark.parametrize("side", ["左手", "右手"])
def test_touching_hands_keep_soft_tissue_on_its_own_side(side):
    from src.anatomy.hand_foot import prepare_hand_foot

    left, right = _limb(83), _limb(22)
    labels = left + right
    raw = np.full(labels.shape, -1000, np.int16)
    raw[2:63, 4:19, 6:50] = 35
    raw[2:63, 4:19, 52:101] = 35
    raw[labels > 0] = 800
    x = np.arange(labels.shape[2])
    left_skin = (raw > -350) & (x >= 52)
    right_skin = (raw > -350) & (x < 50)
    raw[8:11, 8:10, 50:52] = 35
    images = [sitk.GetImageFromArray(a.swapaxes(0, 1)) for a in (raw, labels)]
    chosen, mpr, vrt = prepare_hand_foot(*images, _labels(side), side, need_mpr=True, need_vrt=True)
    bones, own, other = (left, left_skin, right_skin) if side == "左手" else (right, right_skin, left_skin)
    mask, ct, bone = [sitk.GetArrayFromImage(i).swapaxes(0, 1) for i in (chosen, mpr, vrt)]
    np.testing.assert_array_equal(mask, bones)
    np.testing.assert_array_equal(bone, np.where(bones, raw, -1000))
    np.testing.assert_array_equal(ct[own], raw[own])
    assert np.all(ct[other] == -1000)
