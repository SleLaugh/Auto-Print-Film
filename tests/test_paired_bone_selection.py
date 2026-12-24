"""用可逐体素核对的病例检查两骨配对及两种工作 CT。"""

import numpy as np
import pytest
import SimpleITK as sitk


def _prepare(raw, seg, mapping, name, *, mpr=True, vrt=True, permute=False):
    from src.anatomy.paired_bone import prepare_paired_bone

    images = [sitk.GetImageFromArray(a) for a in (raw, seg)]
    for image in images:
        image.SetOrigin((80.0, -30.0, 20.0))
        image.SetDirection((-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    if permute:
        images = [sitk.PermuteAxes(image, [1, 2, 0]) for image in images]
    result = prepare_paired_bone(*images, mapping, name, need_mpr=mpr, need_vrt=vrt)
    for source, expected in zip(images, (raw, seg)):
        array = sitk.GetArrayFromImage(sitk.PermuteAxes(source, [2, 0, 1]) if permute else source)
        np.testing.assert_array_equal(array, expected)
    arrays = []
    for image in result:
        if image is not None:
            assert image.GetSize() == images[0].GetSize()
            assert image.GetDirection() == images[0].GetDirection()
            assert image.GetOrigin() == images[0].GetOrigin()
            if permute:
                image = sitk.PermuteAxes(image, [2, 0, 1])
        arrays.append(sitk.GetArrayFromImage(image) if image is not None else None)
    return arrays


def _legs():
    seg = np.zeros((108, 32, 160), np.uint8)
    seg[2:104, 10:19, 28:39] = 6
    seg[46:65, 10:19, 28:39] = 0
    seg[7:103, 12:18, 12:18] = 9
    seg[3:103, 9:18, 115:127] = 6
    seg[6:101, 12:19, 137:143] = 9
    raw = np.full(seg.shape, -1000, dtype=np.int16)
    raw[:, 4:23, 3:154] = 45
    raw[seg == 6] = 713
    raw[seg == 9] = 855
    return raw, seg


@pytest.mark.parametrize("side", ["左", "右"])
def test_bilateral_fractured_tibia_is_paired_with_ipsilateral_fibula(side):
    raw, seg = _legs()
    own = seg.copy()
    own[:, :, 80:] = 0
    if side == "右":
        own = seg - own
    selected, ct, vrt = _prepare(
        raw, seg, {"tibia": [6], "fibula": [9]}, side + "胫腓骨", permute=True
    )
    np.testing.assert_array_equal(selected, own)
    np.testing.assert_array_equal(vrt, np.where(own, raw, -1000))
    assert np.all(ct[(seg != 0) & (own == 0)] == -1000)
    assert np.all(ct[:, 6, 32 if side == "左" else 118] == 45)


@pytest.mark.parametrize("missing", ["fibula", "left_fibula", "projection_conflict"])
def test_never_pairs_across_limbs_or_accepts_indeterminate_left_right(missing):
    raw, seg = _legs()
    if missing == "fibula":
        seg[seg == 9] = 0
    elif missing == "left_fibula":
        seg[seg == 9] = np.where(np.indices(seg.shape)[2][seg == 9] > 80, 9, 0)
    else:
        seg = np.transpose(seg, (0, 2, 1)).copy()
        raw = np.transpose(raw, (0, 2, 1)).copy()
    with pytest.raises(ValueError, match="左胫腓骨"):
        _prepare(raw, seg, {"tibia": [6], "fibula": [9]}, "左胫腓骨", mpr=False)


def test_forearm_wrist_and_fingers_are_excluded_even_with_forearm_id_on_a_hand_bone():
    seg = np.zeros((153, 34, 55), np.uint8)
    seg[5:102, 12:18, 27:33] = 3
    seg[9:104, 15:21, 11:19] = 4
    expected = seg.copy()
    seg[3:8, 12:18, 3:9] = 1
    seg[106:115, 11:19, 13:27] = 5
    seg[119:133, 12:19, 12:19] = 4
    seg[121:139, 9:14, 23:29] = 6
    seg[139:150, 9:14, 23:29] = 7
    raw = np.where(seg > 0, np.indices(seg.shape)[0] + 610, 39).astype(np.int16)
    mapping = {
        "ulna": [3],
        "radius": [4],
        "carpal": [5],
        "metacarpal": [6],
        "phalanges_hand": [7],
        "humerus_left": [1],
        "humerus_right": [2],
    }
    selected, ct, vrt = _prepare(raw, seg, mapping, "右尺桡骨", mpr=False)
    assert ct is None
    np.testing.assert_array_equal(selected, expected)
    np.testing.assert_array_equal(vrt, np.where(expected > 0, raw, -1000))


def test_short_speckles_cannot_turn_a_single_forearm_into_bilateral_scan():
    seg = np.zeros((126, 30, 88), np.uint8)
    seg[8:117, 12:19, 26:33] = 3
    seg[6:111, 12:19, 45:52] = 4
    seg[116:123, 10:15, 7:12] = 4
    seg[116:123, 10:15, 77:82] = 4
    raw = np.where(seg > 0, 680, 40).astype(np.int16)
    sel, _, _ = _prepare(raw, seg, {"ulna": [3], "radius": [4]}, "右尺桡骨", mpr=False)
    assert np.all(sel[20:105, 12:19, 26:33] == 3)
    assert np.all(sel[20:105, 12:19, 45:52] == 4)


def test_adjacent_parallel_pairs_must_remain_separate():
    seg = np.zeros((105, 32, 80), np.uint8)
    for a, b in [(22, 11), (48, 60)]:
        seg[4:101, 12:19, a : a + 6] = 1
        seg[5:99, 14:19, b : b + 5] = 2
    raw = np.where(seg > 0, 850, 36).astype(np.int16)
    sel, _, vrt = _prepare(raw, seg, {"tibia": [1], "fibula": [2]}, "左胫腓骨", mpr=False)
    assert sel[51, 15, 50] == 0
    assert vrt[51, 15, 62] == -1000
    assert sel[51, 15, 24] == 1
    assert sel[51, 15, 13] == 2


def test_opposite_wrist_position_does_not_admit_a_mislabeled_hand_bone():
    seg = np.zeros((155, 32, 155), np.uint8)
    for x, stop in [(20, 85), (123, 125)]:
        seg[5:stop, 12:19, x : x + 6] = 3
        seg[5:stop, 13:20, x - 10 : x - 4] = 4
        seg[stop + 1 : stop + 9, 10:20, x - 10 : x + 6] = 5
        seg[stop + 10 : stop + 22, 12:18, x - 10 : x - 4] = 6
    seg[102:115, 12:18, 20:26] = 3
    raw = np.where(seg > 0, 860, 40).astype(np.int16)
    sel, _, _ = _prepare(
        raw,
        seg,
        {"ulna": [3], "radius": [4], "carpal": [5], "metacarpal": [6]},
        "左尺桡骨",
        mpr=False,
    )
    assert not sel[102:115, 12:18, 20:26].any()
    assert sel[84, 15, 22] == 3


@pytest.mark.parametrize("short_start, short_stop", [(5, 60), (154, 209)])
def test_short_leg_is_not_replaced_by_longer_contralateral_pair(short_start, short_stop):
    from src.anatomy.paired_bone import prepare_paired_bone

    labels = np.zeros((220, 30, 180), np.uint8)
    for lo, hi, tibia, fibula in [(5, 210, 30, 10), (short_start, short_stop, 135, 155)]:
        labels[lo:hi, 9:21, tibia : tibia + 12] = 1
        labels[lo:hi, 13:19, fibula : fibula + 6] = 2
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 750, 47).astype(np.int16), labels))
    for side, left in (("左", True), ("右", False)):
        diag = {}
        selected, _, _ = prepare_paired_bone(
            raw,
            seg,
            {"tibia": [1], "fibula": [2]},
            side + "胫腓骨",
            need_mpr=False,
            need_vrt=False,
            diagnostics=diag,
        )
        want = labels.copy()
        want[:, :, :90] = 0 if left else labels[:, :, :90]
        want[:, :, 90:] = labels[:, :, 90:] if left else 0
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(selected), want)
        assert diag["side_source"] == "bilateral_lps"


@pytest.mark.parametrize("mpr", [True, False])
def test_complementary_missing_labels_cannot_pair_separate_legs(mpr):
    from src.anatomy.paired_bone import prepare_paired_bone

    labels = np.zeros((180, 48, 125), np.uint8)
    labels[5:175, 15:29, 26:40] = 1
    labels[5:175, 19:25, 80:86] = 2
    raw = np.full(labels.shape, -1000, np.int16)
    raw[:, 8:40, 8:44] = 45
    raw[:, 8:40, 62:105] = 45
    raw[labels > 0] = 700
    images = [sitk.GetImageFromArray(image) for image in (raw, labels)]
    with pytest.raises(ValueError, match="同侧|分离"):
        prepare_paired_bone(
            *images, {"tibia": [1], "fibula": [2]}, "左胫腓骨", need_mpr=mpr, need_vrt=True
        )


def test_sequential_mislabeled_hand_bones_do_not_define_a_second_forearm():
    """两块手骨也能近似平行，仅在前臂长轴的延长线上，不能据此改判双侧。"""
    from src.anatomy.paired_bone import prepare_paired_bone

    labels = np.zeros((244, 50, 86), np.uint8)
    for left, right, lo, hi in [(17, 37, 8, 168), (32, 52, 183, 224)]:
        labels[lo:hi, 10:19, left : left + 9] = 1
        labels[lo:hi, 10:19, right : right + 9] = 2
    labels[171:180, 9:20, 21:45] = 5
    labels[187:216, 21:28, 25:32] = 6
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 740, 40).astype(np.int16), labels))
    diag = {}
    selected, _, _ = prepare_paired_bone(
        raw,
        seg,
        {"ulna": [1], "radius": [2], "carpal": [5], "metacarpal": [6]},
        "右尺桡骨",
        need_mpr=False,
        need_vrt=False,
        diagnostics=diag,
    )
    a = sitk.GetArrayViewFromImage(selected)
    assert diag["side_source"] == "request_only"
    assert not np.any(a[180:]) and np.any(a[:160])


def test_only_humerus_end_evidence_also_reaches_production_selection():
    from src.anatomy.paired_bone import prepare_paired_bone
    from tests.test_paired_bone_frame import _forearm

    labels = np.zeros((143, 40, 70), np.uint8)
    labels[30:142] = _forearm(shape=True)[::-1]
    labels[10:40, 11:29, 13:51] = 3
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 700, 40).astype(np.int16), labels))
    diag = {}
    prepare_paired_bone(
        raw,
        seg,
        {"ulna": [1], "radius": [2], "humerus_left": [3], "carpal": [5]},
        "左尺桡骨",
        need_mpr=False,
        need_vrt=True,
        diagnostics=diag,
    )
    assert diag["proximal_reference"]["source"] == "verified_humerus"
    assert diag["proximal_reference"]["axis_lps"][2] < -0.8


@pytest.mark.parametrize("requested,opposite", [("右", "humerus_left"), ("左", "humerus_right")])
def test_forearm_request_fails_when_reliable_humerus_is_only_on_opposite_side(requested, opposite):
    """带侧别肱骨已明确实际侧别时，不能把尺桡骨发布到请求的对侧目录。"""
    from src.anatomy.paired_bone import prepare_paired_bone
    from tests.test_paired_bone_frame import _forearm

    labels = np.zeros((143, 40, 70), np.uint8)
    labels[30:142] = _forearm(shape=True)[::-1]
    labels[10:40, 11:29, 13:51] = 3
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 700, 40).astype(np.int16), labels))
    with pytest.raises(ValueError, match="请求侧别与模型标签冲突"):
        prepare_paired_bone(
            raw,
            seg,
            {"ulna": [1], "radius": [2], opposite: [3], "carpal": [5]},
            requested + "尺桡骨",
            need_mpr=False,
            need_vrt=True,
        )


def test_reversed_storage_accepts_float32_spacing_roundoff_but_rejects_shifted_origins():
    from src.anatomy.paired_bone import prepare_paired_bone

    raw, seg = _legs()
    ct, labels = [sitk.GetImageFromArray(a) for a in (raw, seg)]
    ct.SetSpacing((1.0, 1.0, 1.0))
    labels.SetSpacing((1.0 + 3e-7, 1.0, 1.0))
    ct, labels = [sitk.DICOMOrient(im, "RAS") for im in (ct, labels)]
    mapping = {"tibia": [6], "fibula": [9]}
    selected, _, _ = prepare_paired_bone(
        ct, labels, mapping, "左胫腓骨", need_mpr=False, need_vrt=True
    )
    assert selected.GetOrigin() == ct.GetOrigin()
    before = labels.GetOrigin()
    labels.SetOrigin((before[0] + 0.01, *before[1:]))
    with pytest.raises(ValueError, match="物理网格"):
        prepare_paired_bone(ct, labels, mapping, "左胫腓骨", need_mpr=False, need_vrt=True)


@pytest.mark.parametrize("side", ["左", "右"])
def test_bilateral_legs_with_different_tilts_keep_the_requested_pair(side):
    from src.anatomy.paired_bone import prepare_paired_bone

    labels = np.zeros((160, 150, 200), np.uint8)
    raw = np.full(labels.shape, -1000, np.int16)
    for x, sign in [(40, -1), (160, 1)]:
        for z in range(10, 150):
            y = round(75 + sign * 0.52 * (z - 80))
            raw[z, y - 17 : y + 18, x - 32 : x + 33] = 41
            labels[z, y - 10 : y + 11, x - 9 : x + 10] = 1
            lateral = x + sign * 23
            labels[z, y - 4 : y + 5, lateral - 4 : lateral + 5] = 2
    raw[labels > 0] = 700
    diag = {}
    sel, ct, vrt = prepare_paired_bone(
        sitk.GetImageFromArray(raw),
        sitk.GetImageFromArray(labels),
        {"tibia": [1], "fibula": [2]},
        side + "胫腓骨",
        need_mpr=True,
        need_vrt=True,
        diagnostics=diag,
    )
    own = np.where((np.arange(labels.shape[2]) >= 100) == (side == "左"), labels, 0)
    assert diag["side_source"] == "bilateral_lps"
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(sel), own)
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(vrt), np.where(own, raw, -1000))
    assert np.all(sitk.GetArrayViewFromImage(ct)[(labels != 0) & (own == 0)] == -1000)
    assert np.all(sitk.GetArrayViewFromImage(ct)[own != 0] == 700)


@pytest.mark.parametrize("evidence", ["wrist", "elbow", "conflict"])
def test_bilateral_forearm_keeps_its_own_verified_direction_evidence(evidence):
    from src.anatomy.paired_bone import prepare_paired_bone
    from src.anatomy.paired_bone_frame import estimate_paired_bone_frame
    from tests.test_paired_bone_frame import _forearm

    arm = np.pad(_forearm(shape=evidence == "conflict"), ((28, 20), (0, 0), (0, 0)))
    opposite = arm[:, :, ::-1].copy()
    opposite[26:36, 15:25, 41:53] = 5
    if evidence == "conflict":
        arm[26:36, 15:25, 17:29] = 5
    elif evidence == "wrist":
        arm[129:139, 15:25, 37:49] = 5
    else:
        arm[11:36, 11:29, 13:51] = 3
    labels = np.concatenate([opposite, np.zeros_like(arm[:, :, :40]), arm], axis=2)
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 700, 40).astype(np.int16), labels))
    diag = {}
    sel, _, vrt = prepare_paired_bone(
        raw,
        seg,
        {"ulna": [1], "radius": [2], "humerus_left": [3], "carpal": [5]},
        "左尺桡骨",
        need_mpr=False,
        need_vrt=True,
        diagnostics=diag,
    )
    x = sitk.GetArrayViewFromImage(sel)
    assert diag["side_source"] == "bilateral_lps"
    assert not x[:, :, :110].any()
    assert np.all(sitk.GetArrayViewFromImage(vrt)[labels > 2] == -1000)
    indices = {"ulna": np.argwhere(x == 1), "radius": np.argwhere(x == 2)}
    reference = diag.get("proximal_reference")
    if evidence == "conflict":
        with pytest.raises(ValueError, match="冲突"):
            estimate_paired_bone_frame(
                x > 0, raw, indices, "左尺桡骨", proximal_reference=reference
            )
        return
    _, details = estimate_paired_bone_frame(
        x > 0, raw, indices, "左尺桡骨", proximal_reference=reference
    )
    expected = "verified_carpal" if evidence == "wrist" else "verified_humerus"
    assert details["proximal_reference_source"] == expected
    assert details["shaft_axis_lps"][2] < -0.99


def test_oblique_fragments_beyond_the_shaft_do_not_define_a_second_forearm():
    """同名骨段向不同方向延伸，但没有同时出现的层面，不能判成双侧。"""
    from src.anatomy.paired_bone import prepare_paired_bone

    labels = np.zeros((210, 130, 70), np.uint8)
    for x, value in [(16, 1), (39, 2)]:
        labels[5:135, 9:18, x : x + 9] = value
        for z in range(156, 196):
            y = 50 + round(1.6 * (z - 156))
            labels[z, y : y + 7, x : x + 7] = value
    raw, seg = map(sitk.GetImageFromArray, (np.where(labels, 700, 40).astype(np.int16), labels))
    diag = {}
    sel, _, _ = prepare_paired_bone(
        raw,
        seg,
        {"ulna": [1], "radius": [2]},
        "左尺桡骨",
        need_mpr=False,
        need_vrt=True,
        diagnostics=diag,
    )
    assert diag["side_source"] == "request_only"
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(sel)[:135], labels[:135])
