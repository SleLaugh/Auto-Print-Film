import numpy as np
import pytest
import SimpleITK as sitk

from src.config import load_slice_part_config
from src.models.enums import LIMB_SLICE_PARTS, SlicePartEnum


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize("variant", ["带肱骨", "不带肱骨"])
def test_shoulder_route(side, variant):
    name = f"{side}肩关节{variant}"
    assert SlicePartEnum(name).value in LIMB_SLICE_PARTS
    part = load_slice_part_config()["slice_parts"][name]
    assert part["model_rules"]["CT"][0]["specific_model"]["model_id"] == 930
    assert part["localization"]["pose"]["display_frame"] == "anatomical"
    assert set(part["slice_rules"]["横状位"]) == {"MPR", "VRT"}


def test_render_mask_is_local_to_requested_variant():
    from src.anatomy.shoulder import shoulder_vrt_image

    seg = sitk.GetImageFromArray(np.arange(8, dtype=np.uint8).reshape(2, 2, 2))
    raw = sitk.GetImageFromArray(np.arange(8, dtype=np.int16).reshape(2, 2, 2) + 500)
    labels = {f"{bone}_{side}": [1 + i * 2 + j] for i, bone in enumerate(
        ["humerus", "scapula", "clavicula"]) for j, side in enumerate(["left", "right"])}
    for side, first in [("左", 1), ("右", 2)]:
        for variant, ids in [("带肱骨", [first, first+2, first+4]), ("不带肱骨", [first+2, first+4])]:
            part = f"{side}肩关节{variant}"
            visible = load_slice_part_config()["slice_parts"][part]["localization"]["vrt_visible_labels"]
            result = shoulder_vrt_image(raw, seg, labels, part, visible)
            values = sitk.GetArrayFromImage(result).ravel()
            np.testing.assert_array_equal(values[ids], 500 + np.array(ids))
            assert np.all(np.delete(values, ids) == -1000)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(raw).ravel(), np.arange(8) + 500)


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_glenoid_frame_tracks_oblique_joint_surface(side, sign):
    from src.anatomy.shoulder import estimate_shoulder_frame
    z, y, x = np.indices((60, 52, 80))
    lateral = sign * (x-40)
    surface = -11 + 0.26 * (z-36) + 0.2 * (y-26)
    head = (lateral**2 + (y-26)**2 + (z-36)**2) < 12**2
    scapula = ((lateral >= surface-2) & (lateral <= surface)
               & (abs(y-26) < 9) & (abs(z-36) < 10) & ~head)
    image = sitk.GetImageFromArray(head.astype(np.uint8))
    indices = {f"humerus_{side}": np.argwhere(head), f"scapula_{side}": np.argwhere(scapula)}
    geometry, _ = estimate_shoulder_frame(head | scapula, image, indices)
    lr = geometry.global_frame.left_right_axis
    normal = np.array([1, -sign * .2, -sign * .26])
    assert np.dot([lr.x, lr.y, lr.z], normal / np.linalg.norm(normal)) > .97
    with pytest.raises(ValueError):
        estimate_shoulder_frame(head, image, {f"humerus_{side}": indices[f"humerus_{side}"]})


def test_oblique_localizer_collapses_to_display_pixel_axes():
    from src.stages.stage_reconstruction import ReconstructionStage

    values = np.arange(30, dtype=np.int16).reshape(1, 5, 6)
    image = sitk.GetImageFromArray(values)
    image.SetSpacing((.7, 1.3, 1.))
    # 冠状定位图的三维行列斜向，患者方向另写入 IOP/IPP。
    angle = .64
    col = np.array([np.cos(angle), np.sin(angle), 0.])
    row = np.cross([0., 0., 1.], col) * 1e-16 - [0., 0., 1.]
    image.SetDirection(np.column_stack((col, row, np.cross(col, row))).ravel())
    out = ReconstructionStage._extract_projection_axis(image, 2)
    assert out.GetDirection() == (1., 0., 0., 1.)
    assert out.GetSpacing() == (.7, 1.3)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), values[0])


def test_mpr_separates_partial_opposite_scapula_and_preserves_soft_tissue():
    from src.anatomy.shoulder import prepare_shoulder_mpr

    # 左肩全扫，右肩只扫到肩胛骨；胸背软组织连接两侧。
    labels = np.zeros((6, 16, 80), np.uint8)
    labels[:, 6:9, 67:72] = 1
    labels[:, 6:9, 52:58] = 3
    labels[:, 6:9, 12:18] = 4
    raw = np.full(labels.shape, 45, dtype=np.int16)
    raw[labels > 0] = 650
    model = {f"{bone}_{side}": [1 + i*2 + j] for i, bone in enumerate(
        ("humerus", "scapula", "clavicula")) for j, side in enumerate(("left", "right"))}
    result = prepare_shoulder_mpr(sitk.GetImageFromArray(raw), sitk.GetImageFromArray(labels),
                                  model, "左肩关节不带肱骨")
    pixels = sitk.GetArrayFromImage(result)
    assert np.all(pixels[labels == 4] == -1000)
    assert np.all(pixels[labels == 3] == 650)
    assert pixels[2, 7, 62] == 45


@pytest.mark.parametrize("field", ["pose", "vrt_visible_labels"])
def test_shoulder_rejects_opposite_side_configuration(field):
    from src.config import validate_slice_part_config

    config = load_slice_part_config()
    loc = config["slice_parts"]["左肩关节带肱骨"]["localization"]
    labels = loc["pose"]["labels"] if field == "pose" else loc[field]
    labels[0] = "humerus_right"
    with pytest.raises(ValueError, match="同侧"):
        validate_slice_part_config(config)

def test_humerus_excluded_variant_rejects_humerus_in_configuration():
    from src.config import validate_slice_part_config

    config = load_slice_part_config()
    loc = config["slice_parts"]["左肩关节不带肱骨"]["localization"]
    loc["vrt_visible_labels"].append("humerus_left")
    with pytest.raises(ValueError, match="不带肱骨"):
        validate_slice_part_config(config)


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_shoulder_axial_normal_and_landmark_limits(side, sign):
    from src.anatomy.shoulder import shoulder_axial_geometry
    # 骨干垂直于倾斜切面，两端肩胛标志的连线故意与骨干不同向。
    zz, yy, xx = np.indices((151, 9, 9))
    humerus = np.column_stack(((xx - 4 + .3 * zz).ravel() * sign,
                               (yy - 4 - .2 * zz).ravel(), zz.ravel()))
    scapula = np.array([[sign*x, y, z] for x, z in [(30, 144), (0, 12), (4, 150)]
                        for y in range(-4, 5)], dtype=float)
    si, upper, lower = shoulder_axial_geometry(humerus, scapula, side)
    expected = np.array([sign*.3, -.2, 1])
    np.testing.assert_allclose(si, expected / np.linalg.norm(expected), atol=.01)
    np.testing.assert_allclose(upper[[0, 2]], [sign*30, 144])
    np.testing.assert_allclose(lower[[0, 2]], [0, 12])
    with pytest.raises(ValueError, match="骨干"):
        shoulder_axial_geometry(humerus[humerus[:, 2] > 124], scapula, side)


@pytest.mark.parametrize("tie,expected_y", [(False, 7), (True, 4)])
def test_coronal_localizer_selects_largest_ipsilateral_bone_section(tie, expected_y):
    from src.anatomy.shoulder import shoulder_coronal_localizer
    from src.models import AnatomicalBounds, AnatomicalFrame, AxisBounds, Point3D

    # 源层厚 2 mm，源网格绕前后轴旋转。对侧更大的骨和两层之间的软组织不参与选层。
    data = np.zeros((12, 12, 20), dtype=np.uint8)
    data[:, 1, :] = 2
    data[2:8, 7, 2:8] = 1
    data[2:8, 7, 8:11] = 3
    data[2:8, 7, 11:13] = 5
    data[:, 4, :5] = 1
    if tie:
        data[:, 4, :] = 0
        data[:, 4, :11] = 1
        data[6:, 4, :] = 0
    seg = sitk.GetImageFromArray(data)
    seg.SetOrigin([10., 20., 30.])
    seg.SetSpacing([1., 1., 2.])
    a = .43
    direction = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    seg.SetDirection(direction.ravel())
    center = seg.TransformIndexToPhysicalPoint((5, 3, 4))
    bounds = AnatomicalBounds(*[AxisBounds(0., 30.) for _ in range(3)])
    frame = AnatomicalFrame(Point3D(*center), *(Point3D(*axis) for axis in direction.T),
                            bounds, "test", 1., True)
    selection = shoulder_coronal_localizer(seg, [1, 3, 5], frame)
    np.testing.assert_allclose(selection["reference_lps"],
                               seg.TransformIndexToPhysicalPoint((5, expected_y, 4)), atol=1e-6)


def test_axial_slab_covers_joint_volume_beyond_landmarks():
    from dataclasses import astuple
    from src.anatomy.shoulder import estimate_shoulder_frame

    z, y, x = np.indices((146, 45, 62))
    head = (x-36)**2 + (y-23)**2 + (z-116)**2 <= 13**2
    shaft = ((x-36)**2 + (y-23)**2 < 6**2) & (z <= 116)
    humerus = head | shaft
    blade = (x >= 20) & (x <= 22) & (abs(y-23) <= 8) & (z >= 16) & (z <= 120)
    # 肩峰外侧端比肩胛骨主体的最高点低，另有远离关节的孤立误分点。
    blade[115:119, 19:28, 22:33] = True
    scapula = blade.copy()
    scapula[143, 42, 59] = True
    image = sitk.GetImageFromArray(humerus.astype(np.uint8))
    image.SetSpacing((.8, .9, 1.2))
    geo, _ = estimate_shoulder_frame(
        humerus | scapula, image,
        {'humerus_left': np.argwhere(humerus), 'scapula_left': np.argwhere(scapula)},
        include_axial_frame=True,
    )
    local = geo.local_frames['axial_mpr']
    axis = np.array(astuple(local.superior_inferior_axis))
    support = np.argwhere(blade | head)[:, ::-1] * image.GetSpacing()
    depths = support @ axis
    radius = np.abs(axis * image.GetSpacing()).sum() / 2
    assert local.bounds.superior_inferior.maximum == pytest.approx(depths.max() + radius)
    assert local.bounds.superior_inferior.minimum == pytest.approx(depths.min() - radius)


@pytest.mark.parametrize("narrow,method", [
    (False, "shoulder_scapular_body_fallback"), (True, "shoulder_patient_axes_fallback"),
])
def test_unpaired_shoulder_preserves_side_and_outputs_both_frames(narrow, method):
    from dataclasses import astuple
    from src.anatomy.shoulder import estimate_shoulder_frame
    from src.reconstruction.dicom import AnatomicalDisplayFrame

    z, y, x = np.indices((125, 65, 85))
    arm = ((x-65)**2 + (y-30)**2 <= 6**2) & (z < 112)
    blade = (abs(y - (50 - x * .5)) <= 2) & (x > 10) & (x < (17 if narrow else 48)) & (z > 8) & (z < 100)
    image = sitk.GetImageFromArray(arm.astype(np.uint8))
    g, diag = estimate_shoulder_frame(arm | blade, image, {
        "humerus_left": np.argwhere(arm), "scapula_left": np.argwhere(blade),
    }, include_axial_frame=True)
    frame = g.global_frame
    assert frame.method == method and frame.warnings and diag["side"] == "left"
    assert "axial_mpr" in g.local_frames
    np.testing.assert_allclose(astuple(frame.superior_inferior_axis), (0, 0, 1))
    if narrow:
        assert frame.left_right_axis.y == 0
    else:
        assert frame.left_right_axis.y < -.2
    assert method in AnatomicalDisplayFrame.from_plan({"display_anatomical_frame": frame.to_dict()}).derivation()


def test_short_shaft_still_plans_an_axial_stack():
    from src.anatomy.shoulder import estimate_shoulder_frame

    z, y, x = np.indices((38, 23, 60))
    arm = (x-48)**2 + (y-11)**2 + (z-24)**2 <= 8**2
    blade = (x > 5) & (x < 28) & (y > 7) & (y < 12) & (z > 2) & (z < 34)
    image = sitk.GetImageFromArray(arm.astype(np.uint8))
    geo, diag = estimate_shoulder_frame(arm | blade, image, {
        "humerus_left": np.argwhere(arm), "scapula_left": np.argwhere(blade)
    }, include_axial_frame=True)
    axial = geo.local_frames["axial_mpr"]
    assert axial.method == "shoulder_frame_axial_fallback"
    assert "骨干" in diag["axial_mpr"]["fallback_reason"]
    assert axial.bounds.superior_inferior.minimum <= 3
    assert axial.bounds.superior_inferior.maximum >= 33


@pytest.mark.parametrize("shaft_radius", [6, 3])
def test_axial_stack_includes_detached_head_but_excludes_remote_noise(shaft_radius):
    from src.anatomy.shoulder import estimate_shoulder_frame

    z, y, x = np.ogrid[:165, :30, :150]
    shaft = ((x-75)**2 + (y-15)**2 < shaft_radius**2) & (z <= 110)
    head = (x-75)**2 + (y-15)**2 + (z-127)**2 <= 10**2
    noise = (x-143)**2 + (y-15)**2 + (z-157)**2 <= 4**2
    arm = shaft | head | noise
    blade = (x >= 45) & (x <= 59) & (abs(y-13) < 6) & (z >= 20) & (z <= 118)
    image = sitk.GetImageFromArray(arm.astype(np.uint8))
    geo, _ = estimate_shoulder_frame(arm | blade, image, {
        "humerus_left": np.argwhere(arm), "scapula_left": np.argwhere(blade),
    }, include_axial_frame=True)
    local = geo.local_frames["axial_mpr"]
    assert local.method == "shoulder_humeral_shaft_axial"
    assert 137.49 <= local.bounds.superior_inferior.maximum <= 137.51


def test_short_scapular_landmark_span_preserves_measured_shaft_axis():
    from dataclasses import astuple
    from src.anatomy.shoulder import estimate_shoulder_frame

    z, y, x = np.ogrid[:161, :30, :150]
    arm = ((x-50-.4*z)**2 + (y-14)**2 < 25) & (z <= 145)
    blade = (x >= 25) & (x <= 40) & (abs(y-13) < 6) & (z >= 109) & (z <= 120)
    image = sitk.GetImageFromArray(arm.astype(np.uint8))
    geo, diag = estimate_shoulder_frame(arm | blade, image, {
        "humerus_left": np.argwhere(arm), "scapula_left": np.argwhere(blade),
    }, include_axial_frame=True)
    local = geo.local_frames["axial_mpr"]
    assert local.method == "shoulder_humeral_shaft_axial"
    np.testing.assert_allclose(astuple(local.superior_inferior_axis),
                               np.array([.4, 0, 1]) / np.hypot(.4, 1), atol=.005)
    assert "肩峰" in diag["axial_mpr"]["landmark_warning"]


def test_vrt_only_bypasses_mpr_side_separation(tmp_path):
    import json
    from src.core.context import ProcessingContext
    from src.models import PlaneConfig, Request
    from src.stages.stage_spatial_correction import SpatialCorrectionStage

    seg = np.zeros((101, 20, 150), np.uint8)
    for z, row in enumerate(seg):
        start = 12 + z // 2
        row[8:12, start:start+4] = 2
        row[8:12, start+35:start+39] = 1
        row[11:14, start+19:start+23] = 3
    labels = {f"{bone}_{side}": 1+i*2+j for i, bone in enumerate(
        ("humerus", "scapula", "clavicula")) for j, side in enumerate(("left", "right"))}
    (tmp_path / "dataset.json").write_text(json.dumps({"labels": dict(background=0, **labels)}))
    for name, data in [("seg", seg), ("raw", np.where(seg, 500, -1000).astype(np.int16))]:
        sitk.WriteImage(sitk.GetImageFromArray(data), str(tmp_path / f"{name}.nii.gz"))
    plan = PlaneConfig.from_dict(dict(Plane="横状位", SliceType="VRT", SliceImageCount=12,
                                      RenderMode="骨骼灰度", FillPercent=80))
    req = Request(dicom_dir=str(tmp_path), output_dir=str(tmp_path / "out"),
                  slice_part=SlicePartEnum.左肩关节带肱骨, scan_thickness=1, plane_configs=[plan])
    ctx = ProcessingContext(req)
    ctx.set_result("segmentation", {"seg_path": str(tmp_path / "seg.nii.gz"), "model": {"model_id": 930}})
    ctx.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz")})
    SpatialCorrectionStage().execute(ctx)
    work = ctx.get_result("spatial_correction")
    assert work["raw_for_reconstruction_path"] == work["vrt_for_reconstruction_path"]
    image = sitk.ReadImage(work["vrt_for_reconstruction_path"])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), np.where(np.isin(seg, [1, 3]), 500, -1000))
    assert not (tmp_path / "out/nifti/raw_shoulder_cleaned.nii.gz").exists()


@pytest.mark.parametrize("distal_radius", [4, 10], ids=["larger-proximal", "larger-distal"])
def test_detached_distal_shaft_does_not_redirect_joint_stack(distal_radius):
    from dataclasses import astuple
    from src.anatomy.shoulder import estimate_shoulder_frame

    z, y, x = np.ogrid[:245, :40, :145]
    head = (x-85)**2 + (y-20)**2 + (z-221)**2 <= 12**2
    near = ((x-85)**2 + (y-20)**2 < 7**2) & (z >= 139) & (z <= 221)
    far = ((x-85-.4*(z-131))**2 + (y-20)**2 < distal_radius**2) & (z >= 3) & (z <= 131)
    blade = (x >= 61) & (x <= 65) & (abs(y-20) < 7) & (z >= 136) & (z <= 212)
    image = sitk.GetImageFromArray(blade.astype(np.uint8))

    def axial(arm):
        geometry, _ = estimate_shoulder_frame(arm | blade, image, {
            "humerus_left": np.argwhere(arm), "scapula_left": np.argwhere(blade),
        }, include_axial_frame=True)
        return geometry.local_frames["axial_mpr"]

    reference = axial(head | near)
    actual = axial(head | near | far)
    assert actual.method == "shoulder_humeral_shaft_axial"
    np.testing.assert_allclose(astuple(actual.superior_inferior_axis), astuple(reference.superior_inferior_axis))
    assert actual.bounds.superior_inferior == reference.bounds.superior_inferior


def test_coronal_reference_uses_one_real_layer_showing_the_joint_across_the_stack():
    from src.anatomy.shoulder import shoulder_coronal_localizer
    from src.models import AnatomicalBounds, AnatomicalFrame, AxisBounds, Point3D

    # y=2 面积大，但只显示层组中段；y=7 同时看到两骨和首末层。
    # y=10 整段只有肱骨，不能取代包含关节两侧的层。
    a = np.zeros((30, 14, 50), dtype=np.uint8)
    a[9:20, 2, 2:22], a[9:20, 2, 22:44] = 1, 3
    a[2:27, 7, 4:12], a[2:27, 7, 12:20] = 1, 3
    a[:, 10, :] = 1
    seg = sitk.GetImageFromArray(a)
    bounds = AnatomicalBounds(AxisBounds(0, 49), AxisBounds(0, 13), AxisBounds(2, 26))
    frame = AnatomicalFrame(Point3D(12, 5, 15), *(Point3D(*axis) for axis in np.eye(3)),
                            bounds, "test", 1., True)
    result = shoulder_coronal_localizer(seg, [1, 3, 5], frame, axial_frame=frame,
                                      humerus_ids=[1], scapula_ids=[3])
    assert result["reference_lps"][1] == pytest.approx(7)


def _mpr_pair(labels, raw, side="左"):
    from src.anatomy.shoulder import prepare_shoulder_mpr

    model = {f"{bone}_{suffix}": [1 + i*2 + j] for i, bone in enumerate(
        ("humerus", "scapula", "clavicula")) for j, suffix in enumerate(("left", "right"))}
    cleaned = prepare_shoulder_mpr(sitk.GetImageFromArray(raw), sitk.GetImageFromArray(labels),
                                   model, side + "肩关节带肱骨")
    return sitk.GetArrayFromImage(cleaned)


@pytest.mark.parametrize("side", ["左", "右"])
def test_pair_outlier_does_not_reverse_humeral_boundary(side):
    labels = np.zeros((16, 20, 90), np.uint8)
    labels[2:12, 4:14, 67:77] = 1
    labels[2:12, 4:14, 13:23] = 2
    labels[4:6, 4:6, 3:8] = 1
    raw = np.where(labels, 700, 45).astype(np.int16)
    cleaned = _mpr_pair(labels, raw, side)
    assert cleaned[5, 5, 70] == (700 if side == "左" else -1000)
    assert cleaned[5, 5, 15] == (-1000 if side == "左" else 700)
    if side == "左":
        assert cleaned[5, 5, 5] == -1000
    with pytest.raises(ValueError, match="左右标签"):
        _mpr_pair(labels[:, :, ::-1], raw[:, :, ::-1], side)


def test_separate_reliable_humeral_fragment_on_opposite_side_keeps_conflict():
    labels = np.zeros((36, 36, 105), np.uint8)
    labels[2:32, 2:32, 70:100] = 1
    labels[2:32, 2:32, 20:50] = 2
    labels[1:6, 1:6, 4:9] = 1  # 独立 125 mm³，仅占本侧总数不到 1%。
    for z in (9, 16, 23):
        labels[z:z+3, 1:6, 4:9] = 1
    with pytest.raises(ValueError, match="左右标签"):
        _mpr_pair(labels, np.where(labels, 700, 45).astype(np.int16), "左")


def test_sparse_disconnected_voxels_cannot_establish_humeral_side():
    labels = np.zeros((16, 20, 90), np.uint8)
    labels[1:15:2, 2, 70] = 1
    labels[15, 2, 3] = 1
    labels[2:12, 4:14, 13:23] = 2
    with pytest.raises(ValueError, match="左右标签"):
        _mpr_pair(labels, np.where(labels, 700, 45).astype(np.int16), "左")


@pytest.mark.parametrize("side", ["左", "右"])
def test_unseparated_opposite_scapular_tip_checks_retained_tissue(side):
    labels = np.zeros((8, 12, 64), np.uint8)
    labels[1:7, 4:7, 48:53] = 1
    labels[1:7, 5:8, 41:45] = 3
    labels[3:5, 5, 6:9] = 4
    if side == "右":
        labels = np.array([0, 2, 1, 4, 3], dtype=np.uint8)[labels[:, :, ::-1]]
    raw = np.full(labels.shape, -1000, dtype=np.int16)
    raw[:, 2:10, 2:62] = 45
    raw[labels > 0] = 700
    with pytest.raises(ValueError, match="对侧.*分界"):
        _mpr_pair(labels, raw, side)
    raw[:, :, 23:40] = -1000  # 空气将两侧隔开，已有轮廓清理足以移除小骨块。
    cleaned = _mpr_pair(labels, raw, side)
    assert np.all(cleaned[labels == (4 if side == "左" else 3)] == -1000)
    assert np.all(cleaned[labels == (3 if side == "左" else 4)] == 700)


@pytest.mark.parametrize("localizer", ["冠状位", "矢状位", None])
def test_shoulder_searches_coronal_depth_only_for_coronal_localizers(tmp_path, localizer):
    import json
    from src.core.context import ProcessingContext
    from src.models import PlaneConfig, Request
    from src.stages.stage_spatial_correction import SpatialCorrectionStage
    from src.stages.stage_localization import LocalizationStage
    from src.stages.stage_anatomical_analysis import AnatomicalAnalysisStage
    from src.stages.stage_planning import PlanningStage

    part = SlicePartEnum.左肩关节带肱骨
    settings = load_slice_part_config()
    settings["slice_parts"][part.value]["slice_rules"]["横状位"]["MPR"]["localizer_plane"] = localizer or "矢状位"
    config = {"slice_part_config": settings}
    seg = np.zeros((100, 16, 56), np.uint8)
    seg[:, 4:12, 34:42] = 1
    seg[36:94, 5:10, 24:32] = 3
    names = {f"{bone}_{side}": 1 + i*2 + j for i, bone in enumerate(
        ("humerus", "scapula", "clavicula")) for j, side in enumerate(("left", "right"))}
    (tmp_path / "dataset.json").write_text(json.dumps({"labels": dict(background=0, **names)}))
    for key, data in (("seg", seg), ("raw", np.where(seg, 700, -1000).astype(np.int16))):
        sitk.WriteImage(sitk.GetImageFromArray(data), str(tmp_path / f"{key}.nii.gz"))
    plane = PlaneConfig.from_dict(dict(Plane="横状位", SliceType="MPR", SliceThickness=3,
                                      SliceSpacing=3, WindowPresets=["骨窗"]))
    ctx = ProcessingContext(Request(dicom_dir=str(tmp_path), output_dir=str(tmp_path / "out"),
                                    slice_part=part, scan_thickness=1, plane_configs=[plane]))
    ctx.set_result("segmentation", {"seg_path": str(tmp_path / "seg.nii.gz"), "model": {"model_id": 930}})
    ctx.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz")})
    for stage in (SpatialCorrectionStage(config), LocalizationStage(config), AnatomicalAnalysisStage(config),
                  PlanningStage()):
        stage.execute(ctx)
        if isinstance(stage, LocalizationStage) and localizer is None:
            del ctx.get_result("localization")["slice_rules"]["横状位"]["MPR"]["localizer_plane"]
    result = ctx.get_result("anatomical_analysis")
    assert "axial_mpr" in result["anatomical_geometry"]["local_frames"]
    assert ctx.get_result("planning")["plans"][0].get("localizer_plane") == localizer
    assert ("coronal_localizer" in result["anatomical_geometry_diagnostics"]) == (localizer == "冠状位")
