"""952 的局部肘腕参考仅剔除有同侧位置及原 CT 支持的邻骨。"""

import numpy as np
import pytest


def _scan():
    z, y, x = np.ogrid[:176, :64, :78]
    labels = np.zeros((176, 64, 78), np.uint8)
    for cx, label in ((28, 3), (48, 4)):
        labels[((x - cx) ** 2 + (y - 31) ** 2 <= 6**2) & (z >= 24) & (z <= 134)] = label
    # 肘端同侧肱骨、腕骨和掌骨；同格原 CT 保留软组织与骨密度。
    labels[((x - 37) / 18) ** 2 + ((y - 30) / 13) ** 2 + ((z - 18) / 10) ** 2 < 1] = 2
    labels[((x - 38) / 16) ** 2 + ((y - 30) / 11) ** 2 + ((z - 140) / 8) ** 2 < 1] = 5
    labels[((x - 36) / 6) ** 2 + ((y - 31) / 8) ** 2 + ((z - 158) / 12) ** 2 < 1] = 6
    source = np.where(labels > 0, 680, 45).astype(np.int16)
    mapping = {
        n: [i]
        for i, n in enumerate(
            (
                "background",
                "humerus_left",
                "humerus_right",
                "ulna",
                "radius",
                "carpal",
                "metacarpal",
                "phalanges_hand",
            )
        )
    }
    return source, labels, mapping


def _resolve(source, labels, mapping, matrix=None):
    from src.anatomy.forearm_landmarks import resolve_forearm_landmarks

    if matrix is None:
        matrix = np.eye(3)[:, ::-1]
    return resolve_forearm_landmarks(source, labels, mapping, matrix, part="右尺桡骨")


@pytest.mark.parametrize(
    "rot", [np.eye(3), np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])]
)
def test_elbow_wrist_and_exclusions_follow_physical_bones_in_any_pose(rot):
    raw, seg, mapping = _scan()
    result = _resolve(raw, seg, mapping, rot @ np.eye(3)[:, ::-1])
    assert result is not None
    np.testing.assert_allclose(result.proximal_axis, -rot[:, 2], atol=0.04)
    assert np.linalg.norm(np.array(result.wrist_zyx) - [140, 30, 38]) < 2
    assert 16 <= result.elbow_zyx[0] <= 28
    assert result.excluded_mask[158, 31, 36]
    assert result.excluded_mask[142, 30, 38]
    assert result.excluded_mask[16, 30, 38]
    assert not result.excluded_mask[np.isin(seg, [0, 3, 4])].any()


def test_midshaft_metal_and_its_false_hand_labels_are_preserved():
    raw, seg, mapping = _scan()
    z, y, x = np.ogrid[:176, :64, :78]
    hardware = ((x - 29) / 6) ** 2 + ((y - 31) / 6) ** 2 + ((z - 85) / 15) ** 2 < 1
    raw[hardware] = 3000
    seg[hardware] = 5
    seg[69:78, 30:35, 26:31] = 6
    # 假肱骨位于另一根骨干中部，掌骨假标贴在真实腕骨的前臂侧。
    seg[49:106, 30:35, 45:50] = 2
    seg[116:132, 28:35, 44:52] = 6
    result = _resolve(raw, seg, mapping)
    assert result.wrist_zyx[0] > 136
    assert not result.excluded_mask[48:132].any()


def test_wrist_can_sign_direction_when_bent_elbow_is_unlabeled():
    raw, seg, mapping = _scan()
    seg[seg == 2] = 0
    result = _resolve(raw, seg, mapping)
    assert result is not None and result.elbow_zyx is None
    assert result.proximal_axis[2] < -0.99


@pytest.mark.parametrize("error", ["no_ct_bone", "two_wrists", "no_wrist"])
def test_ambiguous_or_unsupported_wrist_cannot_sign_or_crop(error):
    raw, seg, mapping = _scan()
    if error == "no_ct_bone":
        raw[seg == 5] = 40
    elif error == "no_wrist":
        seg[seg == 5] = 0
    else:
        wrist = seg == 5
        seg[np.flip(wrist, axis=0)] = 5
        raw[seg == 5] = 680
    assert _resolve(raw, seg, mapping) is None


def test_elbow_mislabeled_as_only_wrist_conflicts_with_adjacent_humerus():
    raw, seg, mapping = _scan()
    seg[(seg == 5) | (seg == 6)] = 0
    seg[17:24, 23:34, 43:53] = 5
    raw[seg == 5] = 650
    assert _resolve(raw, seg, mapping) is None


def test_off_axis_isolated_carpal_cannot_sign_a_truncated_shaft():
    from test_paired_bone_frame import _forearm

    seg = _forearm(shape=False)
    seg[19:27, 2:10, 56:64] = 5
    raw = np.where(seg > 0, 710, 40).astype(np.int16)
    assert _resolve(raw, seg, {"ulna": [1], "radius": [2], "carpal": [5]}) is None


@pytest.mark.parametrize("height", [12, 22])
def test_truncated_humerus_beyond_shaft_tip_blocks_ct_growth_at_the_entire_interface(height):
    from test_forearm_ct import _forearm
    from src.anatomy.forearm_ct import cortical_forearm_pair
    from src.anatomy.forearm_landmarks import resolve_forearm_landmarks

    raw, seg, ulna, radius = _forearm()
    seg[:5, 20:37, 38:58] = 5
    raw[seg == 5] = 550
    seg = np.pad(seg, ((0, height - 12), (0, 0), (0, 0)))
    raw = np.pad(raw, ((0, height - 12), (0, 0), (0, 0)))
    seg[170:, 21:38, 25:43] = 1
    raw[seg == 1] = 720
    mapping = {"ulna": [7], "radius": [9], "carpal": [5], "humerus_left": [1]}
    matrix = np.eye(3)[:, ::-1]
    result = resolve_forearm_landmarks(raw, seg, mapping, matrix, part="左尺桡骨")
    assert result is not None
    assert result.excluded_mask[seg == 1].all()
    assert not result.excluded_mask[: len(ulna)][ulna | radius].any()
    recovered = cortical_forearm_pair(raw, seg, (7, 9), matrix, excluded=result.excluded_mask)
    assert recovered is not None and not recovered[seg == 1].any()
    assert np.mean(recovered[: len(ulna)][ulna] == 7) > 0.98


def test_humerus_contact_can_sign_forearm_independently_of_swapped_bone_names():
    from test_paired_bone_frame import _forearm
    from src.anatomy.forearm_landmarks import verified_humerus_reference

    seg = np.zeros((143, 40, 70), np.uint8)
    seg[30:142] = _forearm(shape=True)[::-1]
    seg[10:40, 11:29, 13:51] = 3
    raw = np.where(seg > 0, 700, 40)
    mapping = {"ulna": [1], "radius": [2], "humerus_left": [3], "carpal": [5]}
    ref = verified_humerus_reference(raw, seg, mapping, np.eye(3)[:, ::-1], part="左尺桡骨")
    assert ref["source"] == "verified_humerus"
    assert ref["axis_lps"][2] < -0.9


@pytest.mark.parametrize("fault", ["midshaft", "other_side", "detached"])
def test_independent_elbow_rejects_unreliable_humerus(fault):
    from src.anatomy.forearm_landmarks import verified_humerus_reference

    raw, seg, mapping = _scan()
    seg[seg == 5] = 0
    if fault == "other_side":
        seg[seg == 2] = 1
    else:
        seg[seg == 2] = 0
        if fault == "midshaft":
            seg[35:104, 26:36, 23:33] = 2
        else:
            seg[2:21, 1:20, 60:76] = 2
    raw[seg == 2] = 720
    assert (
        verified_humerus_reference(raw, seg, mapping, np.eye(3)[:, ::-1], part="右尺桡骨") is None
    )
