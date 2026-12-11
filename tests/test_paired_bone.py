"""尺桡骨、胫腓骨成对定位与同侧出片。"""

import pytest

from src.config import load_slice_part_config, validate_slice_part_config
from src.core.capabilities import CapabilityRegistry
from src.models.enums import LIMB_SLICE_PARTS, SlicePartEnum


@pytest.mark.parametrize("side", ["左", "右"])
@pytest.mark.parametrize(
    "part,labels", [("尺桡骨", ["ulna", "radius"]), ("胫腓骨", ["tibia", "fibula"])]
)
def test_paired_bone_protocol(side, part, labels):
    name = side + part
    assert SlicePartEnum(name).value in LIMB_SLICE_PARTS
    config = load_slice_part_config()
    loc = config["slice_parts"][name]["localization"]
    assert loc["pose"]["labels"] == labels
    assert loc["pose"]["display_frame"] == "anatomical"
    assert {(k, p) for n, k, p in CapabilityRegistry.current(config).supported if n == name} == {
        ("MPR", "横状位"),
        ("VRT", "横状位"),
        ("VRT", "冠状位"),
        ("VRT", "矢状位"),
    }
    region = loc["regions"]["default"]
    assert region["bounds"]["upper"]["reduce"] == "max"
    assert region["bounds"]["lower"]["reduce"] == "min"
    region["target_labels"].pop()
    with pytest.raises(ValueError, match=name):
        validate_slice_part_config(config)


@pytest.mark.parametrize("part", ["左股骨", "右肱骨", "右尺桡骨", "左胫腓骨"])
def test_coronal_localizer_passes_shaft_even_when_bone_ends_shift_the_bounds(part):
    from types import SimpleNamespace
    from src.models import Point3D
    from src.planning.whole_range import _apply_localizer_preferences

    outer_center = Point3D(18.0, 33.0, 5.0)
    shaft_center = Point3D(16.0, 5.0, 5.0)
    plan = SimpleNamespace(localizer_reference=outer_center, region_geometry={"constrained": False})
    geometry = SimpleNamespace(global_frame=SimpleNamespace(origin=shaft_center))
    assert _apply_localizer_preferences(plan, part, geometry).localizer_reference == shaft_center
    plan.region_geometry["constrained"] = True
    plan.localizer_reference = outer_center
    assert _apply_localizer_preferences(plan, part, geometry).localizer_reference == outer_center


def test_lower_leg_final_dicom_has_both_requested_bones_and_excludes_opposite_leg(
    tmp_path, monkeypatch
):
    """替换分割器，随后在生产八阶段验证同一双侧输入的左侧混合出片。"""
    import json
    from pathlib import Path
    import numpy as np
    import pydicom
    import SimpleITK as sitk
    from src.models import PlaneConfig, Request
    from src.stages.stage_segmentation import SegmentationStage
    from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series

    labels = np.zeros((120, 52, 120), dtype=np.uint8)
    raw = np.full(labels.shape, -1000, dtype=np.int16)
    raw[:, 7:45, 2:55] = 35
    raw[:, 7:45, 65:118] = 45
    for tibia, fibula in [(28, 12), (76, 92)]:
        labels[3:117, 19:31, tibia : tibia + 12] = 7
        labels[6:114, 28:35, fibula : fibula + 7] = 9
    raw[labels == 7] = 700
    raw[labels == 9] = 950
    raw[:, :, :58] += np.where(labels[:, :, :58] > 0, 400, 0).astype(np.int16)
    root = _prepare_series(tmp_path, "A", sitk.GetImageFromArray(raw))

    def infer(stage, **options):
        image = sitk.ReadImage(str(options["input_path"]))
        seg = sitk.GetImageFromArray(labels)
        seg.CopyInformation(image)
        path = Path(options["output_path"])
        sitk.WriteImage(seg, str(path))
        (path.parent / "dataset.json").write_text(
            json.dumps({"labels": {"background": 0, "tibia": 7, "fibula": 9}})
        )

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    req = Request(
        str(root / "dicom"),
        str(root / "out"),
        slice_part=SlicePartEnum.左胫腓骨,
        cache_dir=str(root / "cache"),
        plane_configs=[
            PlaneConfig.from_dict(
                dict(
                    Plane="横状位",
                    SliceType="MPR",
                    SliceThickness=3,
                    SliceImageCount=5,
                    WindowPresets=["骨窗"],
                )
            ),
            PlaneConfig.from_dict(
                dict(Plane="横状位", SliceType="VRT", SliceImageCount=2, RenderMode="骨骼灰度")
            ),
        ],
    )
    pipeline = _pipeline(enabled=False)
    from dataclasses import replace

    pipeline.config = replace(
        pipeline.config,
        pipeline=replace(pipeline.config.pipeline, keep_intermediate_on_success=True),
    )
    result = pipeline.run(req)
    assert result.success, result.errors
    details = result.context.get_result("anatomical_analysis")["anatomical_geometry_diagnostics"]
    assert details["side_source"] == "bilateral_lps"
    loc = result.context.get_result("localization")
    assert set(loc["coords"]) == {"tibia", "fibula"}
    derived = sitk.ReadImage(loc["vrt_for_reconstruction_path"])
    np.testing.assert_array_equal(np.unique(sitk.GetArrayViewFromImage(derived)), [-1000, 700, 950])
    for file in (root / "out").rglob("*.dcm"):
        ds = pydicom.dcmread(file)
        assert ds.Laterality == "L"
        if file.name == "VRT.dcm":
            assert ds.NumberOfFrames == 2 and ds.pixel_array.max() > 0
        if ds.Modality == "CT" and file.stem.isdigit():
            assert ds.pixel_array.max() <= 47186


def test_same_volume_reuses_segmentation_but_never_opposite_leg_or_prior_patient(
    tmp_path, monkeypatch
):
    """同次检查四个序列。左腿仅扫到短段，复用后只能继承匹配的计划和对应影像。"""
    import json
    from pathlib import Path

    import numpy as np
    import pydicom
    import SimpleITK as sitk
    from src.models import PlaneConfig, Request
    from src.stages.stage_segmentation import SegmentationStage
    from tests.test_series_reuse_end_to_end import _forbid_middle_stages, _pipeline, _prepare_series

    labels = np.zeros((106, 48, 128), np.uint8)
    raw = np.full(labels.shape, -1000, np.int16)
    for first, last, tibia, fibula, hu in ((1, 104, 33, 12, 1050), (39, 67, 84, 105, 620)):
        raw[:, 6:43, min(tibia, fibula) - 7 : max(tibia, fibula) + 16] = 25
        labels[first:last, 17:30, tibia : tibia + 10] = 7
        labels[first + 1 : last - 1, 24:31, fibula : fibula + 7] = 9
        raw[labels.astype(bool) & (raw == 25)] = hu
    image = sitk.GetImageFromArray(raw)
    image.SetSpacing((1.0, 1.0, 2.0))
    calls = []

    def infer(stage, **options):
        calls.append(options["dataset_id"])
        seg = sitk.GetImageFromArray(labels)
        seg.CopyInformation(sitk.ReadImage(str(options["input_path"])))
        path = Path(options["output_path"])
        sitk.WriteImage(seg, str(path))
        (path.parent / "dataset.json").write_text(
            json.dumps({"labels": {"background": 0, "tibia": 7, "fibula": 9}})
        )

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    monkeypatch.setattr(
        "src.core.series_reuse._model_identity", lambda *args: {"test-model": "legs"}
    )
    monkeypatch.setattr(
        "src.core.series_reuse._engine_identity", lambda *args: {"test-engine": "v1"}
    )
    monkeypatch.setattr("src.utils.Logger_utils._logger_manager.debug_file_enabled", False)

    def run(name, part, expected_hu, mixed=False, hit=False):
        root = _prepare_series(tmp_path, name, image)
        configs = [
            PlaneConfig.from_dict(
                dict(
                    Plane="横状位",
                    SliceType="MPR",
                    SliceThickness=3,
                    SliceImageCount=5,
                    WindowPresets=["骨窗"],
                )
            )
        ]
        if mixed:
            configs.append(
                PlaneConfig.from_dict(
                    dict(Plane="横状位", SliceType="VRT", SliceImageCount=2, RenderMode="骨骼灰度")
                )
            )
        request = Request(
            str(root / "dicom"),
            str(root / "out"),
            slice_part=part,
            scan_thickness=2.0,
            cache_dir=str(root / "cache"),
            series_cache_parent=str(tmp_path),
            plane_configs=configs,
        )
        pipeline = _pipeline()
        if hit:
            _forbid_middle_stages(pipeline, monkeypatch)
        result = pipeline.run(request)
        assert result.success, result.errors
        assert len(calls) == 1
        cached = sitk.ReadImage(str(root / "cache" / "948" / "segmentation" / "seg.nii.gz"))
        np.testing.assert_array_equal(sitk.GetArrayViewFromImage(cached), labels)
        frames = []
        for file in sorted((root / "out").rglob("*.dcm")):
            ds = pydicom.dcmread(file)
            assert ds.PatientID == f"patient-{name}"
            assert ds.Laterality == ("L" if part == SlicePartEnum.左胫腓骨 else "R")
            if ds.Modality == "CT" and file.stem.isdigit():
                peak = float(ds.pixel_array.max()) * float(ds.RescaleSlope) + float(
                    ds.RescaleIntercept
                )
                assert abs(peak - expected_hu) < 1
                frames.append(ds)
        assert len(frames) == 5
        return frames

    run("A", SlicePartEnum.右胫腓骨, 1050)
    left = run("B", SlicePartEnum.左胫腓骨, 620)
    replay = run("C", SlicePartEnum.左胫腓骨, 620, hit=True)
    combined = run("D", SlicePartEnum.左胫腓骨, 620, mixed=True)
    for original, reused, separate in zip(left, replay, combined):
        for current in (reused, separate):
            assert original.SOPInstanceUID != current.SOPInstanceUID
            assert original.SeriesInstanceUID != current.SeriesInstanceUID
            np.testing.assert_array_equal(original.pixel_array, current.pixel_array)
            np.testing.assert_allclose(original.ImagePositionPatient, current.ImagePositionPatient)
            np.testing.assert_allclose(
                original.ImageOrientationPatient, current.ImageOrientationPatient
            )
