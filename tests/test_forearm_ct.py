"""952 的骨干漏分只能用本侧原 CT 中有证据的骨恢复。"""

import numpy as np

from src.anatomy.forearm_ct import cortical_forearm_pair


def _forearm():
    z, y, x = np.ogrid[:182, :58, :96]
    ulna = (
        ((x - 29 - z / 36) ** 2 + (y - 29) ** 2 < (5 + 6 * (z / 180) ** 4) ** 2)
        & (z > 8)
        & (z < 170)
    )
    radius = (
        ((x - 57 - z / 36) ** 2 + (y - 31) ** 2 < (5 + 6 * (1 - z / 180) ** 4) ** 2)
        & (z > 6)
        & (z < 166)
    )
    raw = np.where(ulna | radius, 720, 42).astype(np.int16)
    raw[:, 1:3, :] = 900
    raw[11:22, 40:46, 63:67] = 800
    seg = np.zeros(raw.shape, np.uint8)
    seg[ulna & (z >= 135)] = 7
    seg[radius & (z < 40)] = 9
    # 两根中段只有很少分割依据，均为原始图上观察到的骨。
    seg[radius & (z >= 55) & (z < 65)] = 7
    seg[11:22, 40:46, 63:67] = 9
    return raw, seg, ulna, radius


def test_continuous_bony_shafts_have_original_ct_support_and_no_remote_hand_or_table():
    raw, seg, ulna, radius = _forearm()
    new = cortical_forearm_pair(raw, seg, (7, 9), np.eye(3)[:, ::-1])
    assert new is not None
    assert np.mean(new[ulna] == 7) > 0.98 and np.mean(new[radius] == 9) > 0.98
    assert not new[~(ulna | radius)].any()


def test_no_complete_pair_without_two_model_labels_or_without_two_shaft_cores():
    raw, seg, ulna, radius = _forearm()
    for image, labels in [(raw, np.where(seg == 9, 0, seg)), (np.where(radius, 40, raw), seg)]:
        assert cortical_forearm_pair(image, labels, (7, 9), np.eye(3)[:, ::-1]) is None


def test_forearm_core_identity_is_invariant_to_permutation_and_physical_origin():
    raw, seg, ulna, radius = _forearm()
    order = (2, 0, 1)
    new = cortical_forearm_pair(
        raw.transpose(order), seg.transpose(order), (7, 9), np.eye(3)[:, ::-1][:, list(order)]
    )
    assert new is not None
    assert np.mean(new[ulna.transpose(order)] == 7) > 0.98


def test_forearm_working_mask_recovers_missing_shaft_and_uses_wrist_to_disambiguate_names():
    """两类模型种子反置、尺桡只有断段，腕部独立标志和骨端形态均与之冲突。"""
    import SimpleITK as sitk
    from src.anatomy.paired_bone import prepare_paired_bone

    raw, seg, ulna, radius = _forearm()
    seg = np.where(seg != 0, 16 - seg, 0).astype(np.uint8)
    seg[:5, 20:37, 38:58] = 5
    raw[seg == 5] = 550
    source, model = [sitk.GetImageFromArray(x) for x in (raw, seg)]
    diagnostics = {}
    selected, _, vrt = prepare_paired_bone(
        source,
        model,
        {"ulna": [7], "radius": [9], "carpal": [5]},
        "左尺桡骨",
        need_mpr=False,
        need_vrt=True,
        diagnostics=diagnostics,
    )
    target = sitk.GetArrayViewFromImage(selected)
    assert diagnostics["side_source"] == "request_only"
    assert diagnostics["proximal_reference"]["axis_lps"][2] > 0.8
    assert np.mean(target[ulna] == 7) > 0.98 and np.mean(target[radius] == 9) > 0.98
    np.testing.assert_array_equal(
        sitk.GetArrayViewFromImage(vrt), np.where(ulna | radius, raw, -1000)
    )
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(model), seg)


def test_a_thin_density_bridge_does_not_import_an_unmarked_mass_near_midshaft():
    raw, labels, ulna, radius = _forearm()
    raw[70:86, 23:36, 8:18] = 300
    raw[77, 30, 17:29] = 300
    selected = cortical_forearm_pair(raw, labels, (7, 9), np.eye(3)[:, ::-1])
    assert not np.any(selected[70:86, 23:36, 8:18])
    assert np.mean(selected[ulna] == 7) > 0.98
    assert np.mean(selected[radius] == 9) > 0.98


def test_enclosed_competing_marker_is_not_reclaimed_as_marrow():
    raw, labels, _, _ = _forearm()
    excluded = np.zeros_like(raw, bool)
    excluded[60:96, 28:31, 30:33] = True
    selected = cortical_forearm_pair(raw, labels, (7, 9), np.eye(3)[:, ::-1], excluded=excluded)
    assert not np.any(selected[excluded])


def test_high_density_neighbor_separating_at_a_higher_threshold_is_not_part_of_the_shaft():
    # 厚层关节内的部分容积把肱骨与尺骨在低阈值下连成一体。
    z, y, x = np.ogrid[:276, :86, :108]
    a = (x - 40) ** 2 + (y - 46) ** 2 < 7**2
    b = (x - 68) ** 2 + (y - 41) ** 2 < 7**2
    shaft = (z >= 38) & (z < 235)
    seg = np.where(a & shaft, 7, np.where(b & shaft, 9, 0)).astype(np.uint8)
    raw = np.where(seg, np.where((z < 60) | (z >= 213), 510, 905), 28).astype(np.int16)
    neighbor = (z >= 235) & (z < 263) & ((x - 40 - (z - 235)) ** 2 + (y - 46) ** 2 < 8**2)
    raw[neighbor] = 810
    selected = cortical_forearm_pair(raw, seg, (7, 9), np.eye(3)[:, ::-1])
    assert selected is not None and not np.any(selected[neighbor])
    assert np.mean(selected[seg == 7] == 7) > 0.95
    assert np.mean(selected[seg == 9] == 9) > 0.95


def test_filling_marrow_does_not_reclaim_an_independent_dense_core():
    raw, labels, ulna, _ = _forearm()
    # 髓腔内一段独立高密度结构没有对应的模型支撑。填孔只能补低密度髓腔。
    raw[58:106, 27:32, 29:35] = 45
    raw[62:101, 28:31, 31:33] = 1150
    selected = cortical_forearm_pair(raw, labels, (7, 9), np.eye(3)[:, ::-1])
    assert not selected[62:101, 28:31, 31:33].any()
    assert np.mean(selected[ulna & (raw == 45)] == 7) > 0.95


def test_distal_cortex_keeps_native_joint_gap_and_resolves_crossed_tip_without_extrapolation():
    """厚层法向的一条连接不能掩盖原始层上完整的低密度关节间隙。"""
    from src.anatomy.forearm_landmarks import ForearmLandmarks
    from src.anatomy.forearm_surfaces import recover_wrist_surface

    a = np.zeros((105, 18, 70), np.uint8)
    a[22:100, 5:14, 13:26] = 7
    a[22:100, 5:14, 43:56] = 9
    raw = np.where(a, 720, 45).astype(np.int16)
    raw[12:22, 5:14, 13:26] = 640
    raw[12:22, 5:14, 43:56] = 640
    raw[1:9, 5:14, 8:59] = 550
    raw[9:12, 10, 19] = 620
    # 模型残留的一小段骨端与真实骨干跨侧。不能用邻骨方向交换整根骨。
    a[12:22, 7:9, 43:56] = 7
    # 孤立高密度块不属于两骨；显式排除的相邻腕骨应始终留在外面。
    raw[14:21, 8:10, 30:38] = 750
    excluded = np.zeros(a.shape, bool)
    excluded[1:8] = True
    excluded[12:16, 6, 43:56] = True
    matrix = np.diag([0.8, 2.0, 1.0])[:, ::-1]
    observed = []
    for order in ((0, 1, 2), (2, 0, 1)):
        info = ForearmLandmarks(
            np.array([0.0, 0.0, 1.0]),
            np.array([4.0, 9.0, 34.0])[list(order)],
            None,
            excluded.transpose(order),
        )
        selected = a.transpose(order).copy()
        recover_wrist_surface(selected, raw.transpose(order), (7, 9), matrix[:, list(order)], info)
        new = selected.transpose(np.argsort(order))
        np.testing.assert_array_equal(new[22:], a[22:])
        assert np.all(new[12:22, 7:9, 43:56] == 9)
        assert np.all(new[12:22, 7:9, 13:26] == 7)
        assert not new[excluded].any() and not new[:10].any()
        assert not new[14:21, 8:10, 30:38].any()
        assert not new[raw == 45].any()
        observed.append(new)
    np.testing.assert_array_equal(*observed)


def test_correctly_labeled_cores_do_not_authorize_propagation_across_a_mislabeled_bridge():
    z, y, x = np.ogrid[:162, :52, :85]
    a = ((x - 26) ** 2 + (y - 24) ** 2 < 7**2) & (z > 5) & (z < 148)
    b = ((x - 55) ** 2 + (y - 27) ** 2 < 7**2) & (z > 5) & (z < 148)
    raw = np.where(a | b, 960, 45).astype(np.int16)
    labels = np.where(a, 7, np.where(b, 9, 0)).astype(np.uint8)
    # 两条高密度骨干都命中，模型仍可能把整个低密度骨端和一条跨骨薄桥标成另一骨。
    raw[a & (z < 15)] = 560
    labels[a & (z < 15)] = 9
    raw[11, 25, 32:51] = 220
    labels[11, 25, 32:51] = 9
    out = cortical_forearm_pair(raw, labels, (7, 9), np.eye(3)[:, ::-1])
    assert np.mean(out[a & (z < 15)] == 7) > 0.95
    assert np.mean(out[b] == 9) > 0.99


def test_wrist_dense_surface_supported_in_3d_corrects_a_missing_or_crossed_column_only():
    """沿单层看不到所属骨干的关节面，仍可在另外两轴与本骨的端面连续。"""
    from src.anatomy.forearm_surfaces import recover_wrist_surface
    from src.anatomy.forearm_landmarks import ForearmLandmarks

    selected = np.zeros((95, 35, 77), np.uint8)
    selected[23:90, 8:27, 11:24] = 7
    selected[23:90, 8:27, 45:61] = 9
    selected[15:19, 8:27, 40:62] = 9
    raw = np.where(selected, 700, 35).astype(np.int16)
    # 一列没有标签，另一小块由腕端的薄桥错分到邻骨。
    selected[15:19, 17, 40:62] = 0
    selected[15:19, 8:27, 40:42] = 7
    raw[7:12, 8:27, 40:62] = 720
    info = ForearmLandmarks(
        np.array([0.0, 0.0, 1.0]), np.array([3.0, 17.0, 35.0]), None, np.zeros_like(raw, bool)
    )
    recover_wrist_surface(selected, raw, (7, 9), np.diag([1.0, 2.0, 1.0])[:, ::-1], info)
    assert np.all(selected[15:19, 8:27, 40:62] == 9)
    assert not np.any(selected[:15])
    assert not np.any(selected[19:23])


def test_proximal_joint_recovers_existing_cortical_surface_without_including_oblique_neighbor():
    """肘端高密度关节面与骨干相接，但隔一条低密度关节隙的相邻肱骨不能入选。"""
    from src.anatomy.forearm_landmarks import ForearmLandmarks
    from src.anatomy.forearm_surfaces import recover_elbow_surface

    seg = np.zeros((192, 35, 80), np.uint8)
    seg[12:145, 11:25, 15:29] = 7
    seg[12:130, 12:23, 52:65] = 9
    raw = np.where(seg, 850, 35).astype(np.int16)
    raw[130:134, 11:24, 51:67] = 850
    raw[122:145, 11:25, 29:32] = 790
    raw[137:171, 9:26, 46:69] = 910
    raw[133:138, 17, 57] = 320
    raw[132:138, 14:21, 36:42] = 950
    axis = np.array([0.0, 0.0, 1.0])
    ref = ForearmLandmarks(axis, np.array([5.0, 16.0, 40.0]), None, np.zeros_like(seg, bool))
    recover_elbow_surface(seg, raw, (7, 9), np.eye(3)[:, ::-1], ref)
    assert np.all(seg[122:145, 11:25, 29:32] == 7)
    assert np.all(seg[130:133, 11:24, 51:67] == 9)
    assert not seg[137:171, 9:26, 46:69].any()
    assert not seg[132:138, 14:21, 36:42].any()
    assert not seg[raw == 35].any()


def test_articular_plane_beyond_tip_cannot_expand_from_a_small_contact():
    """斜置桡骨的下一张厚层只有一条边接触，主体已越过桡骨头。"""
    from src.anatomy.forearm_landmarks import ForearmLandmarks
    from src.anatomy.forearm_surfaces import recover_elbow_surface

    a = np.zeros((89, 72, 95), np.uint8)
    for k in range(8, 68):
        x = (68 - k) // 3
        a[k, 26:44, 11 + x : 25 + x] = 7
        a[k, 26:44, 59 + x : 74 + x] = 9
    a[68, 30:34, 69:73] = 9
    raw = np.where(a, 920, 35).astype(np.int16)
    raw[68:82, 26:44, 53:73] = 720
    info = ForearmLandmarks(
        np.array([0.0, 0.0, 1.0]), np.array([4.0, 35.0, 50.0]), None, np.zeros_like(a, bool)
    )
    recover_elbow_surface(a, raw, (7, 9), np.diag([1.0, 1.0, 3.0])[:, ::-1], info)
    assert not a[68, 26:44, 53:64].any()


def test_forearm_reference_and_dense_selection_are_storage_independent():
    """同一斜置骨干换序后，抽样点、腕端位置和端面分界都要能回到同一源坐标。"""
    import SimpleITK as sitk
    from src.anatomy.paired_bone import prepare_paired_bone

    raw, seg, _, _ = _forearm()
    seg[:5, 20:37, 38:58] = 5
    raw[seg == 5] = 550
    inputs = [sitk.GetImageFromArray(a.repeat(2, axis=1).repeat(3, axis=2)) for a in (raw, seg)]
    for image in inputs:
        image.SetSpacing((1 / 3, 0.5, 1.0))
    results = []
    for order in ("LPS", "ASR", "RAI"):
        ct, model = [sitk.DICOMOrient(im, order) for im in inputs]
        info = {}
        chosen, _, _ = prepare_paired_bone(
            ct,
            model,
            {"ulna": [7], "radius": [9], "carpal": [5]},
            "左尺桡骨",
            need_mpr=False,
            need_vrt=False,
            diagnostics=info,
        )
        origin = ct.TransformContinuousIndexToPhysicalPoint(info["wrist_center_zyx"][::-1])
        results.append(
            (
                info["proximal_reference"]["axis_lps"],
                origin,
                sitk.GetArrayFromImage(sitk.DICOMOrient(chosen, "LPS")),
            )
        )
    for axis, center, actual in results[1:]:
        np.testing.assert_allclose(axis, results[0][0], rtol=0, atol=1e-9)
        np.testing.assert_allclose(center, results[0][1], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(actual, results[0][2])
