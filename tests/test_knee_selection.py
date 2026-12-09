import numpy as np
import pytest
import SimpleITK as sitk

from src.core.capabilities import CapabilityRegistry
from src.models import SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage

LABELS = {name: [i] for i, name in enumerate(
    ("background", "femur_left", "femur_right", "patella", "tibia", "fibula", "ignore")
)}


@pytest.mark.parametrize("part", ["左膝关节", "右膝关节"])
def test_knee_request_uses_947_and_supports_axial_mpr(part):
    assert SlicePartEnum(part).value == part
    assert (part, "MPR", "横状位") in CapabilityRegistry.current().supported
    for thickness in (1, 2, 3):
        assert SegmentationStage()._match_model(part, "CT", thickness)["model_id"] == 947


def phantom():
    seg = np.zeros((60, 70, 200), np.uint8)
    # 采用左右翻转存储；在常规 LPS 存储下同一标签组合构成矛盾病例。
    for x, fibula_x, femur_id in [(35, 15, 1), (145, 170, 2)]:
        seg[5:34, 32:48, x:x+16] = 4
        seg[6:29, 42:50, fibula_x:fibula_x+6] = 5
        seg[36:58, 31:48, x:x+16] = femur_id
        seg[30:41, 17:23, x+3:x+12] = 3
    return seg


def test_bilateral_selection_preserves_only_requested_side_and_obeys_lps():
    from src.anatomy.knee import select_knee
    seg = phantom()
    image = sitk.GetImageFromArray(seg)
    image.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., 1.))
    selected = select_knee(seg, image, LABELS, "右膝关节")
    assert not selected[:, :, :100].any()
    assert np.all(selected[seg == 2] == 2)
    assert set(np.unique(selected)) == {0, 2, 3, 4, 5}
    assert set(np.unique(seg)) == {0, 1, 2, 3, 4, 5}


def test_wrong_side_in_single_knee_fails_with_or_without_fibula():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    image = sitk.GetImageFromArray(seg)
    with pytest.raises(ValueError, match="左膝关节"):
        select_knee(seg, image, LABELS, "左膝关节")
    seg[seg == 5] = 0
    with pytest.raises(ValueError, match="右膝关节|股骨"):
        select_knee(seg, image, LABELS, "右膝关节")


def test_unilateral_contradictory_femur_id_is_rejected():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    with pytest.raises(ValueError, match="股骨.*侧别"):
        select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")


@pytest.mark.parametrize("weak", [True, False], ids=["single-voxel", "supported-fibula"])
def test_only_supported_contradictory_fibula_can_veto_requested_knee(weak):
    from src.anatomy.knee import select_knee

    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    seg[seg == 5] = 0
    if weak:
        seg[18, 45, 63] = 5
        selected = select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")
        assert set(np.unique(selected)) == {0, 2, 3, 4}
    else:
        seg[6:29, 42:50, 60:66] = 5
        with pytest.raises(ValueError, match="股骨.*侧别冲突"):
            select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")


@pytest.mark.parametrize("false_patella", [False, True], ids=["anterior-patella", "detached-board"])
def test_joint_selection_stage_publishes_cleaned_ct_and_shared_frame(tmp_path, false_patella):
    import json

    from src.core.context import ProcessingContext
    from src.models import Request
    from src.stages.stage_anatomical_analysis import AnatomicalAnalysisStage
    from src.stages.stage_localization import LocalizationStage
    from src.stages.stage_spatial_correction import SpatialCorrectionStage

    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    # 皮肤、软组织和板状外物按同一体素网格构造。
    raw = np.full(seg.shape, -1000, np.int16)
    raw[:, 12:56, 10:66] = 45
    if false_patella:
        seg[seg == 3] = 0
        seg[37:42, 58:60, 40:44] = 3
    raw[seg != 0] = 700
    raw[:, 58:60, :] = 230
    raw[:, 62:64, :] = 230
    for name, array in [('raw', raw), ('seg', seg)]:
        sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / f'{name}.nii.gz'))
    (tmp_path / 'dataset.json').write_text(json.dumps({'labels': LABELS}))
    request = Request(dicom_dir=str(tmp_path), output_dir=str(tmp_path / 'out'),
                      slice_part=SlicePartEnum.右膝关节, scan_thickness=1)
    context = ProcessingContext(request)
    context.set_result('segmentation', {'seg_path': str(tmp_path / 'seg.nii.gz'), 'model': {'model_id': 947}})
    context.set_result('preprocessing', {'nifti_path': str(tmp_path / 'raw.nii.gz')})
    for stage in (SpatialCorrectionStage(), LocalizationStage(), AnatomicalAnalysisStage()):
        stage.execute(context)
    anatomy = context.get_result('anatomical_analysis')
    spatial = context.get_result('spatial_correction')
    cleaned = sitk.GetArrayFromImage(sitk.ReadImage(spatial['raw_for_reconstruction_path']))
    assert np.all(cleaned[:, 62:64, :] == -1000)
    assert np.all(cleaned[:, 30, 26] == raw[:, 30, 26])
    frame = anatomy['anatomical_regions']['default']['global_frame']
    if false_patella:
        assert np.all(cleaned[:, 58:60, :] == -1000)
        assert "前向投影" in spatial["knee_cleaning"]["omitted_landmarks"]["patella"]
        assert "patella" not in spatial["label_targets"]
        assert "patella" not in spatial["resolved_cut_config"]["regions"]["default"]["target_labels"]
        assert frame['method'] == 'knee_femorotibial_patient_posterior'
    else:
        assert frame['method'] == 'knee_patella_femorotibial'
    assert spatial['raw_input_path'] == str(tmp_path / 'raw.nii.gz')


def test_optional_opposite_side_accepts_absent_leg_with_or_without_fibula():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    image = sitk.GetImageFromArray(seg)
    assert select_knee(seg, image, LABELS, "左膝关节", allow_absent=True) is None
    seg[seg == 5] = 0
    assert select_knee(seg, image, LABELS, "左膝关节", allow_absent=True) is None


@pytest.mark.parametrize("misplaced", ["patella", "fibula", "femur_right"])
def test_isolated_distant_landmark_cannot_belong_to_only_identified_knee(misplaced):
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    mask = seg == LABELS[misplaced][0]
    seg[mask] = 0
    # 腓骨保持位于外侧，股骨及髌骨移到远端，避免由已有的左右符号门禁拒绝。
    if misplaced == "fibula":
        seg[np.roll(mask, 44, axis=1)] = LABELS[misplaced][0]
    else:
        seg[np.roll(mask, 90, axis=2)] = LABELS[misplaced][0]
    if misplaced == "femur_right":
        with pytest.raises(ValueError, match="局部配对"):
            select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")
    else:
        selected = select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")
        assert not np.any(selected == LABELS[misplaced][0])


def test_midline_patella_between_two_tibias_is_omitted():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[seg == 3] = 0
    seg[30:41, 17:23, 94:102] = 3
    image = sitk.GetImageFromArray(seg)
    image.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    selected = select_knee(seg, image, LABELS, "左膝关节")
    assert set(np.unique(selected)) == {0, 1, 4, 5}


@pytest.mark.parametrize("part,femur_id", [("左膝关节", 1), ("右膝关节", 2)])
def test_femur_and_tibia_suffice_but_bilateral_position_must_agree(part, femur_id):
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[np.isin(seg, [3, 5])] = 0
    image = sitk.GetImageFromArray(seg)
    image.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    selected = select_knee(seg, image, LABELS, part)
    assert set(np.unique(selected)) == {0, femur_id, 4}
    opposite = slice(100, None) if femur_id == 1 else slice(0, 100)
    assert not selected[:, :, opposite].any()
    with pytest.raises(ValueError, match="侧别|位置"):
        select_knee(seg, sitk.GetImageFromArray(seg), LABELS, part)

@pytest.mark.parametrize("missing,label", [(2, "股骨"), (4, "胫骨")])
def test_required_joint_bones_cannot_be_replaced_by_accessory_landmarks(missing, label):
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, :100] = 0
    seg[seg == missing] = 0
    with pytest.raises(ValueError, match=label):
        select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")


def test_short_contralateral_femur_remains_available_for_body_separation():
    from src.anatomy.knee import select_knee
    from src.anatomy.knee_preparation import clean_knee_ct

    seg = phantom()
    seg[45:, :, :100] = 0  # 只截短对侧股骨；同侧有足够骨段估计纵轴。
    raw = np.full(seg.shape, -1000, np.int16)
    raw[:, 12:56, 10:66] = 40
    raw[:, 12:56, 125:185] = 45
    image = sitk.GetImageFromArray(seg)
    image.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., 1.))
    ct = sitk.GetImageFromArray(raw)
    ct.CopyInformation(image)
    selected = sitk.GetImageFromArray(select_knee(seg, image, LABELS, "右膝关节"))
    selected.CopyInformation(image)
    cleaned, stats = clean_knee_ct(ct, selected, image, LABELS)
    output = sitk.GetArrayFromImage(cleaned)
    assert stats["contralateral_bones_checked"]
    assert np.all(output[:, 35, 140] == 45)
    assert np.all(output[:, 35, 45] == -1000)


@pytest.mark.parametrize("extra", ["thin", "distant", "large_distant", "local_fragment", "supported"])
def test_fibular_conflict_uses_only_supported_local_candidates(extra):
    from src.anatomy.knee import select_knee

    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    seg[seg == 5] = 0
    # 27 个体素的内侧腓骨与股骨侧别冲突；另外的连通块不能掩盖这条证据。
    seg[15:18, 42:45, 58:61] = 5
    if extra == "thin":
        seg[15:16, 42:45, 24:27] = 5
    elif extra == "distant":
        seg[15:18, 42:45, 76:79] = 5
    elif extra == "large_distant":
        # 远处错误标签超过局部腓骨体积十倍，仍不能掩盖其真实侧别冲突。
        seg[10:20, 42:50, 84:92] = 5
    elif extra == "local_fragment":
        # 合格的同侧腓骨主体仍有小碎片时，维持原有主体/碎片区分。
        seg[12:22, 42:48, 57:64] = 5
        seg[15:18, 42:45, 24:27] = 5
    else:
        seg[15:18, 42:45, 24:27] = 5
    image = sitk.GetImageFromArray(seg)
    if extra == "supported":
        selected = select_knee(seg, image, LABELS, "右膝关节")
        assert not np.any(selected == 5)
    else:
        with pytest.raises(ValueError, match="股骨.*侧别冲突"):
            select_knee(seg, image, LABELS, "右膝关节")


@pytest.mark.parametrize("extra", ["posterior", "supported"])
def test_patella_uniqueness_uses_only_candidates_with_anterior_evidence(extra):
    from src.anatomy.knee import select_knee

    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    seg[seg == 3] = 0
    anterior = np.s_[37:42, 20:23, 42:45]
    additional = np.s_[37:42, 57:60, 42:45] if extra == "posterior" else np.s_[37:42, 23:26, 35:38]
    seg[anterior] = seg[additional] = 3
    selected = select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")
    if extra == "supported":
        assert not np.any(selected == 3)
    else:
        assert np.all(selected[anterior] == 3)
        assert not np.any(selected[additional])
