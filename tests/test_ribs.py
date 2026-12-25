import numpy as np
import pytest
import SimpleITK as sitk

from src.core.capabilities import CapabilityRegistry
from src.models import SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage


def test_rib_request_uses_295_for_three_mpr_planes():
    assert SlicePartEnum("肋骨").value == "肋骨"
    assert {item for item in CapabilityRegistry.current().supported if item[0] == "肋骨"} == {
        *(('肋骨', 'MPR', plane) for plane in ('横状位', '冠状位', '矢状位')),
        ('肋骨', 'VRT', '横状位'),
    }
    for thickness in (0.1, 1, 2, 5):
        assert SegmentationStage()._match_model("肋骨", "CT", thickness)["model_id"] == 295


def test_rib_transverse_vrt_uses_thorax_frame_instead_of_mpr_pitch():
    from src.models.request import PlaneConfig
    from src.planning.vrt import build_vrt_plan

    angle = np.radians(20)
    left_right = np.array([1.0, 0.0, 0.0])
    anterior_posterior = np.array([0.0, np.cos(angle), np.sin(angle)])
    superior_inferior = np.array([0.0, -np.sin(angle), np.cos(angle)])

    def frame(axes):
        return {
            "origin": {"x": 0.0, "y": 0.0, "z": 0.0},
            "left_right_axis": dict(zip("xyz", axes[0])),
            "anterior_posterior_axis": dict(zip("xyz", axes[1])),
            "superior_inferior_axis": dict(zip("xyz", axes[2])),
            "bounds": {
                name: {"minimum": -20.0, "maximum": 20.0}
                for name in ("left_right", "anterior_posterior", "superior_inferior")
            },
            "confidence": 1.0,
            "applied": True,
            "method": "rib_test",
        }

    local_axes = (left_right, anterior_posterior, superior_inferior)
    region = {
        "global_frame": frame((np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))),
        "local_frames": {"axial_mpr": frame(local_axes)},
    }
    config = PlaneConfig.from_dict({
        "Plane": "横状位", "SliceType": "VRT", "SliceImageCount": 4,
        "RenderMode": "骨骼灰度",
    })

    plan = build_vrt_plan("肋骨", config, region, {
        "regions": ["default"],
        "first_view_from": "anterior",
        "rotation_direction": "right_hand",
        "localizer_entry": "from_positive_axis",
    }).to_dict()

    np.testing.assert_allclose(plan["axis_lps"], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(plan["initial_direction_lps"], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(plan["anatomical_axes_lps"], np.eye(3))


def test_rib_sampling_preserves_complete_ct():
    from src.reconstruction.ribs import RIB_BACKGROUND, RibSampling
    from src.reconstruction.plane_stack import PlaneStackResampler

    data = np.full((3, 5, 7), 2000, dtype=np.int16)
    data[1, 2, 1:3] = [350, 850]
    labels = np.full(data.shape, 25, dtype=np.uint8)
    labels[1, 2, 1:3] = 31
    image = sitk.GetImageFromArray(data)
    ribs = RibSampling(image, sitk.GetImageFromArray(labels), {"rib_left_3": {"label_ids": [31]}},
                       dict(x=1, y=0, z=0))
    def point(x, y, z):
        return dict(x=x, y=y, z=z)
    item = dict(center=point(3, 2, 1), normal=point(0, 0, 1), row_dir=point(1, 0, 0), col_dir=point(0, 1, 0))
    plan = dict(extent_mm=dict(width=6, height=4), output_spacing_mm=dict(x=1, y=1), slice_thickness=3)
    result = ribs.sample_slice(PlaneStackResampler(), plan, item)
    result_array = sitk.GetArrayFromImage(result)
    # 肋骨方向仍由计划提供，但重建采样必须保留肋骨外的完整 CT。
    assert np.all(result_array[0, :2] == 2000)
    assert np.all(result_array[0, 3:] == 2000)
    assert result_array[0, 2, 1] == pytest.approx(1450, abs=0.001)
    assert result_array[0, 2, 2] == pytest.approx(1616.6667, abs=0.001)
    assert not np.any(result_array == RIB_BACKGROUND)
    assert ribs.projection_for("矢状位").GetSize() == (1, 5, 3)
    assert ribs.projection_for("矢状位")[0, 2, 1] == 2000
    assert ribs.projection_for("矢状位")[0, 0, 0] == 2000
    frontal = ribs.projection_for("冠状位")
    assert frontal.GetSize() == (7, 1, 3)
    assert frontal[1, 0, 1] == 2000 and frontal[2, 0, 1] == 2000
    assert frontal[0, 0, 0] == 2000
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), data)


def test_rib_vrt_source_keeps_only_labeled_bone_and_removes_bed():
    from src.reconstruction.ribs import rib_vrt_image

    raw_array = np.full((3, 5, 7), 80, dtype=np.int16)
    raw_array[1, 2, 2] = 900       # 肋骨骨性体素
    raw_array[1, 2, 3] = 120       # 标签范围内的软组织
    raw_array[1, 4, 3] = 1400      # 标签外的床板
    raw = sitk.GetImageFromArray(raw_array)
    labels = np.zeros_like(raw_array, dtype=np.uint8)
    labels[1, 2, 2:4] = 7
    segmentation = sitk.GetImageFromArray(labels)
    targets = {"rib_left_3": {"label_ids": [7]}}

    result = rib_vrt_image(raw, segmentation, targets)
    result_array = sitk.GetArrayFromImage(result)
    assert result_array[1, 2, 2] == 900
    assert result_array[1, 2, 3] == -1024
    assert result_array[1, 4, 3] == -1024
    assert np.count_nonzero(result_array != -1024) == 1
    assert result.GetOrigin() == raw.GetOrigin()
    assert result.GetDirection() == raw.GetDirection()


def test_rib_configs_exclude_empty_labels_together():
    from src.stages.stage_spatial_correction import SpatialCorrectionStage
    from types import SimpleNamespace

    names = ["rib_left_1", "rib_right_2"]
    pose = {"method": "ribs", "labels": names.copy()}
    region = {"target_labels": names.copy(), "bounds": {s: {"labels": names.copy()} for s in ("upper", "lower")}}
    cuts = {"whole_range": {"regions": {"default": region}}}
    regions = {n: SimpleNamespace(indices_zyx=np.zeros((i, 3))) for i, n in enumerate(names)}
    omitted = SpatialCorrectionStage._resolve_optional_labels(regions, pose, cuts)
    assert omitted == {names[0]}
    for group in (pose["labels"], region["target_labels"], *(b["labels"] for b in region["bounds"].values())):
        assert group == names[1:]
    with pytest.raises(ValueError, match="未找到.*肋骨"):
        SpatialCorrectionStage._resolve_optional_labels({names[0]: regions[names[0]]}, pose, cuts)


@pytest.mark.parametrize("scan_spacing", [1.0, 5.0])
@pytest.mark.parametrize("localizer,fixed_axis", [("矢状位", 0), ("冠状位", 1)])
def test_rib_projection_and_line_use_same_oblique_lr(scan_spacing, localizer, fixed_axis):
    from src.reconstruction.ribs import RibSampling
    from src.reconstruction.windowing import apply_window_to_image
    from src.stages.stage_reconstruction import ReconstructionStage

    image = sitk.Image((101, 61, 41), sitk.sitkInt16)
    image.SetSpacing((0.8, 0.8, scan_spacing))
    image.SetOrigin((45., -30., 80.))
    image.SetDirection((1., 0., 0., 0., 1., 0., 0., 0., -1.))
    labels = sitk.Image(image.GetSize(), sitk.sitkUInt8)
    labels.CopyInformation(image)
    marker = (95, 35, 21)
    image[marker] = 670
    labels[marker] = 7
    lr = np.array([0.96, 0.16, 0.23])
    lr /= np.linalg.norm(lr)
    normal = np.array([0., -0.5, 0.866])
    normal -= (lr @ normal) * lr
    normal /= np.linalg.norm(normal)
    center = image.TransformIndexToPhysicalPoint(marker)
    ribs = RibSampling(image, labels, {"rib_right_4": {"label_ids": [7]}}, dict(zip("xyz", lr)))
    plane = ribs.projection_for(localizer)
    # 横状位沿 LR 投影，矢状位沿 AP 投影。侧倾不能改变标志点在堆叠方向上的层号。
    if localizer == "冠状位":
        normal = -lr
    projected_axis = np.asarray(plane.GetDirection()).reshape(3, 3)[:, 0]
    np.testing.assert_allclose(lr, projected_axis)
    assert abs(np.asarray(plane.GetDirection()).reshape(3, 3)[:, fixed_axis] @ normal) < 1e-7
    item = {"normal": dict(zip("xyz", normal)), "center": dict(zip("xyz", center))}
    line = ReconstructionStage._slice_localizer_intersection(
        planned_slice=item, background_image=plane, fixed_axis=fixed_axis,
    )
    assert line is not None
    np.testing.assert_allclose((np.array(line) - center) @ normal, 0, atol=1e-7)
    points = np.argwhere(sitk.GetArrayFromImage(plane) == 670)
    assert len(points)
    coords = [plane.TransformIndexToPhysicalPoint(index[::-1].tolist()) for index in points]
    assert abs((np.mean(coords, axis=0) - center) @ normal) <= 0.5 * np.hypot(0.8, scan_spacing) + 0.5
    for window in ("骨窗", "肺窗"):
        pixels = sitk.GetArrayFromImage(apply_window_to_image(plane, window))
        # 完整 CT 背景参与定位图显示，不能再只剩肋骨标记点。
        assert np.count_nonzero(pixels) >= len(points)


@pytest.mark.parametrize("bad_field", ["pose", "selection", "plane", "localizer", "bound"])
def test_rib_configuration_rejects_wrong_bones_or_planes(bad_field):
    from src.config.slice_parts import load_slice_part_config, validate_slice_part_config

    config = load_slice_part_config()
    part = config["slice_parts"]["肋骨"]
    if bad_field == "pose":
        part["localization"]["pose"]["method"] = "brain"
    elif bad_field == "selection":
        config["label_aliases"]["ribs"][-1] = "sternum"
    elif bad_field == "plane":
        part["slice_rules"]["矢状位"] = part["slice_rules"].pop("横状位")
    elif bad_field == "localizer":
        part["slice_rules"]["横状位"]["MPR"]["localizer_plane"] = "冠状位"
    else:
        part["localization"]["regions"]["default"]["bounds"]["upper"]["reduce"] = "min"
    with pytest.raises(ValueError, match="肋骨"):
        validate_slice_part_config(config)


def test_rib_pipeline_uses_rib_angle_and_preserves_surrounding_tissues(tmp_path):
    """合成缺肋输入，验证肋骨只决定方向，正式片和定位图保留原始 CT。"""
    import json

    import pydicom

    from src.core.context import ProcessingContext
    from src.models import PlaneConfig, Request
    from src.stages import (
        AnatomicalAnalysisStage, LocalizationStage, PlanningStage, ReconstructionStage,
        SpatialCorrectionStage,
    )

    names = [f"rib_{side}_{n}" for side in ("left", "right") for n in range(1, 13)]
    ids = dict(zip(names, range(31, 55)))
    ids.update(background=0, sternum=1, costal_cartilages=2)
    (tmp_path / "dataset.json").write_text(json.dumps({"labels": ids}))
    seg = np.zeros((84, 80, 90), np.uint8)
    seg[:, 5:9, 40:50] = 1
    seg[:, 9:12, 40:50] = 2
    for side, x in (("left", 72), ("right", 16)):
        for n in range(3, 7):
            for y in range(12, 70):
                z = 46 - 10 * n + y // 2 + 20
                seg[z:z+4, y, x:x+4] = ids[f"rib_{side}_{n}"]
    raw = np.where(seg >= 31, 500, 1900).astype(np.int16)
    for key, array in [("raw", raw), ("seg", seg)]:
        sitk.WriteImage(sitk.GetImageFromArray(array), str(tmp_path / f"{key}.nii.gz"))
    configs = [PlaneConfig.from_dict(dict(Plane=name, SliceThickness=4, SliceSpacing=4,
                                          WindowPresets=["骨窗"], FillPercent=90))
               for name in ("横状位", "冠状位", "矢状位")]
    out = tmp_path / "out"
    ctx = ProcessingContext(Request(str(tmp_path), str(out), slice_part=SlicePartEnum.肋骨,
                                    scan_thickness=1, plane_configs=configs))
    ctx.set_result("segmentation", {"seg_path": str(tmp_path / "seg.nii.gz"), "model": {"model_id": 295}})
    ctx.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz"),
                                     "source_dicom_metadata": {"0020|000d": "1.2.3.4"}})
    for stage in (SpatialCorrectionStage(), LocalizationStage(), AnatomicalAnalysisStage(),
                  PlanningStage(), ReconstructionStage()):
        stage.execute(ctx)
    diag = ctx.get_result("anatomical_analysis")["anatomical_geometry_diagnostics"]
    assert len(diag["missing_labels"]) == 16
    assert diag["pitch"]["initial_angle_degrees"] == pytest.approx(26.565, abs=0.1)
    assert abs(diag["pitch"]["angle_degrees"] - diag["pitch"]["initial_angle_degrees"]) <= 3.0
    plans = {plan["plane"]: plan for plan in ctx.get_result("planning")["plans"]}
    assert set(plans) == {"横状位", "冠状位", "矢状位"}
    for name, axis, expected in (("冠状位", [0, 1, 0], "sagittal"), ("矢状位", [-1, 0, 0], "coronal")):
        path = out / name / "骨窗"
        loc = pydicom.dcmread(path / "Localizer.dcm")
        assert expected not in loc.DerivationDescription
        assert "Rib-only" not in loc.DerivationDescription
        loc_axes = np.array(loc.ImageOrientationPatient).reshape(2, 3)
        assert abs(np.cross(*loc_axes) @ axis) < 1e-6
        np.testing.assert_allclose(loc_axes[1], [0, 0, -1], atol=1e-7)
        images = [pydicom.dcmread(path / f"{i+1}.dcm") for i in range(len(plans[name]["slices"]))]
        for ds in images:
            row, col = np.array(ds.ImageOrientationPatient).reshape(2, 3)
            np.testing.assert_allclose(np.cross(row, col), axis, atol=1e-7)
            np.testing.assert_allclose(col, [0, 0, -1], atol=1e-7)
            assert ds.pixel_array.max() <= round((1900 + 850) * 65535 / 2500) + 1
        assert images[0].pixel_array.any() and images[-1].pixel_array.any()
        if name == "矢状位":
            # 肋骨之间的原始 CT 组织仍应出现在正式片中。
            assert images[len(images) // 2].pixel_array.any()
        positions = np.array([ds.ImagePositionPatient for ds in images])
        np.testing.assert_allclose(abs(np.diff(positions @ axis)), 4, atol=1e-5)
    plan = plans["横状位"]
    assert len(plan["source_labels"]) == 8
    folder = out / "横状位" / "骨窗"
    loc = pydicom.dcmread(folder / "Localizer.dcm")
    assert "Rib-only" not in loc.DerivationDescription
    planes = [pydicom.dcmread(folder / f"{i+1}.dcm") for i in range(len(plan["slices"]))]
    axes = np.array(planes[0].ImageOrientationPatient).reshape(2, 3)
    normal = np.cross(*axes)
    assert axes[1, 2] > 0 and normal[2] > 0
    for ds in planes:
        np.testing.assert_allclose(ds.ImageOrientationPatient, axes.ravel())
        # 肋骨外 1900 HU 的同层结构应与肋骨一起保留。
        assert np.max(ds.pixel_array) <= round((1900 + 850) * 65535 / 2500) + 1
    assert any(
        np.max(ds.pixel_array) > round((500 + 850) * 65535 / 2500) + 1
        for ds in planes
    )
    assert any(ds.pixel_array.any() for ds in planes)
    origins = np.array([ds.ImagePositionPatient for ds in planes])
    np.testing.assert_allclose(np.diff(origins @ normal), -4, atol=1e-5)
