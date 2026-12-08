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
    image.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    selected = select_knee(seg, image, LABELS, "右膝关节")
    assert not selected[:, :, :100].any()
    assert np.all(selected[seg == 2] == 2)
    assert set(np.unique(selected)) == {0, 2, 3, 4, 5}
    assert set(np.unique(seg)) == {0, 1, 2, 3, 4, 5}


def test_wrong_side_in_single_knee_and_missing_landmark_fail():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    image = sitk.GetImageFromArray(seg)
    with pytest.raises(ValueError, match="左膝关节"):
        select_knee(seg, image, LABELS, "左膝关节")
    seg[seg == 5] = 0
    with pytest.raises(ValueError, match="fibula"):
        select_knee(seg, image, LABELS, "右膝关节")


def test_unilateral_contradictory_femur_id_is_rejected():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    with pytest.raises(ValueError, match="股骨.*侧别"):
        select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")


def test_joint_selection_stage_publishes_cleaned_ct_and_shared_frame(tmp_path):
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
    raw[seg != 0] = 700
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
    assert anatomy['anatomical_regions']['default']['global_frame']['method'] == 'knee_patella_femorotibial'
    assert spatial['raw_input_path'] == str(tmp_path / 'raw.nii.gz')


def test_optional_opposite_side_accepts_an_absent_leg_but_rejects_uncertain_geometry():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[:, :, 100:] = 0
    seg[seg == 1] = 2
    image = sitk.GetImageFromArray(seg)
    assert select_knee(seg, image, LABELS, "左膝关节", allow_absent=True) is None
    seg[seg == 5] = 0
    with pytest.raises(ValueError, match="fibula"):
        select_knee(seg, image, LABELS, "左膝关节", allow_absent=True)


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
    with pytest.raises(ValueError, match="局部配对"):
        select_knee(seg, sitk.GetImageFromArray(seg), LABELS, "右膝关节")


def test_midline_patella_between_two_tibias_is_ambiguous():
    from src.anatomy.knee import select_knee
    seg = phantom()
    seg[seg == 3] = 0
    seg[30:41, 17:23, 94:102] = 3
    image = sitk.GetImageFromArray(seg)
    image.SetDirection((-1., 0., 0., 0., -1., 0., 0., 0., 1.))
    with pytest.raises(ValueError, match="侧别归属不明确"):
        select_knee(seg, image, LABELS, "左膝关节")
