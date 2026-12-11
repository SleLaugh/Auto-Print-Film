"""旋转视图始终重算，原图与模型分割仍经过用户启用的来源门禁。"""

import json
from pathlib import Path
import shutil

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from PIL import Image

from src.models import PlaneConfig, Request, SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage
from tests.test_knee_selection import LABELS, phantom
from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series


@pytest.fixture
def knee_series(tmp_path, monkeypatch, request):
    labels = phantom()[:, :, :80].copy()
    labels[labels == 1] = 2
    for missing in getattr(request, "param", ()):
        labels[labels == LABELS[missing][0]] = 0
    raw = np.full(labels.shape, -1000, np.int16)
    raw[:, 12:56, 10:66] = 40
    raw[labels != 0] = 700
    for name in ("A", "B"):
        _prepare_series(tmp_path, name, sitk.GetImageFromArray(raw))
    calls = []

    def infer(stage, **options):
        calls.append(options["input_path"])
        image = sitk.ReadImage(str(options["input_path"]))
        mask = sitk.GetImageFromArray(labels)
        mask.CopyInformation(image)
        destination = Path(options["output_path"])
        sitk.WriteImage(mask, str(destination))
        (destination.parent / "dataset.json").write_text(json.dumps({"labels": LABELS}))

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    monkeypatch.setattr("src.core.series_reuse._model_identity", lambda *a: {"weights": 1})
    monkeypatch.setattr("src.core.series_reuse._engine_identity", lambda *a: {"engine": 1})
    return tmp_path, calls


def request_for(parent, series, modes, *, vrt_fill=None):
    root = parent / series
    configs = {
        "MPR": dict(SliceType="MPR", SliceThickness=2, SliceImageCount=2, WindowPresets=["骨窗"]),
        "VRT": dict(SliceType="VRT", SliceImageCount=1, RenderMode="骨骼灰度"),
    }
    if vrt_fill is not None:
        configs["VRT"]["FillPercent"] = vrt_fill
    return Request(
        dicom_dir=str(root / "dicom"),
        output_dir=str(root / "output"),
        cache_dir=str(root / "cache"),
        series_cache_parent=str(parent),
        scan_thickness=1,
        slice_part=SlicePartEnum.右膝关节,
        plane_configs=[PlaneConfig.from_dict(dict(Plane="横状位", **configs[m])) for m in modes],
    )


def markers(root, series):
    return list((root / series / "cache" / "series_reuse" / "v1").rglob("ready.json"))


@pytest.mark.parametrize("knee_series,expected", [
    (("fibula",), {"femur_right", "tibia", "patella"}),
    (("patella",), {"femur_right", "tibia", "fibula"}),
    (("patella", "fibula"), {"femur_right", "tibia"}),
], indirect=["knee_series"])
def test_partial_knee_mask_delivers_mpr_and_vrt_using_available_bones(knee_series, expected):
    root, _ = knee_series
    result = _pipeline().run(request_for(root, "A", ["MPR", "VRT"]))
    assert result.success, result.errors
    localization = result.context.get_result("localization")
    assert set(localization["coords"]) == set(localization["resolved_pose_config"]["labels"]) == expected
    region = result.context.get_result("anatomical_analysis")["anatomical_regions"]["default"]
    assert set(region["target_labels"]) == expected
    for bound in region["bounds_config"].values():
        assert set(bound["labels"]) == expected
    outputs = result.context.get_result("reconstruction")["outputs"]
    assert [(item["slice_type"], item["slice_count"]) for item in outputs] == [("MPR", 2), ("VRT", 1)]


@pytest.mark.parametrize("modes", [["VRT"], ["MPR", "VRT"]])
def test_vrt_replaced_source_rebuilds_raw_and_segmentation(knee_series, modes):
    root, calls = knee_series
    pipeline = _pipeline()
    first = pipeline.run(request_for(root, "A", modes))
    assert first.success, first.errors
    path = root / "A" / "dicom" / "0005.dcm"
    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array.copy()
    pixels[33, 20] = 831
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)
    second = pipeline.run(request_for(root, "A", modes))
    assert second.success, second.errors
    raw_path = second.context.get_result("preprocessing")["nifti_path"]
    assert sitk.GetArrayFromImage(sitk.ReadImage(raw_path))[4, 33, 20] == 831
    assert len(calls) == 2


@pytest.mark.parametrize(
    "first_modes,second_modes",
    [
        (["MPR"], ["MPR", "VRT"]),
        (["VRT"], ["MPR"]),
        (["MPR", "VRT"], ["MPR", "VRT"]),
    ],
)
def test_only_verified_segmentation_shared_with_vrt(knee_series, first_modes, second_modes):
    root, calls = knee_series
    first = _pipeline().run(request_for(root, "A", first_modes))
    assert first.success, first.errors
    (entry,) = markers(root, "A")
    if "VRT" in first_modes:
        assert not (entry.parent / "hu").exists()
        payload = json.loads((entry.parent / "context.json").read_text("utf-8"))
        assert list(payload["results"]) == ["segmentation"]
    second = _pipeline().run(request_for(root, "B", second_modes))
    assert second.success, second.errors
    session = second.context.metadata["series_reuse_session"]
    assert session.segmentation_hit and not session.hit
    assert len(calls) == 1
    assert Path(second.context.get_result("segmentation")["seg_path"]).is_file()
    assert len(second.context.get_result("reconstruction")["outputs"]) == len(second_modes)
    shutil.rmtree(root / "A" / "cache")
    again = _pipeline().run(request_for(root, "B", second_modes))
    assert again.success and len(calls) == 1
    assert len(markers(root, "B")) == 1


def test_vrt_does_not_publish_segmentation_replaced_during_reporting(knee_series, monkeypatch):
    root, _ = knee_series
    pipeline = _pipeline()
    reporting = pipeline.stages[-1]
    execute = reporting.execute

    def change_segmentation(context):
        result = execute(context)
        path = Path(context.get_result("segmentation")["seg_path"])
        replacement = path.with_name("replacement")
        shutil.copyfile(path, replacement)
        replacement.replace(path)
        return result

    monkeypatch.setattr(reporting, "execute", change_segmentation)
    response = pipeline.run(request_for(root, "A", ["VRT"]))
    assert response.success, response.errors
    assert not markers(root, "A")


def test_vrt_validated_local_segmentation_survives_without_shared_snapshots(knee_series):
    root, calls = knee_series
    request = request_for(root, "A", ["VRT"])
    first = _pipeline().run(request)
    assert first.success, first.errors
    shutil.rmtree(root / "A/cache/series_reuse/v1")
    second = _pipeline().run(request)
    assert second.success, second.errors
    assert not second.context.metadata["series_reuse_session"].segmentation_hit
    assert len(calls) == 1
    local_seg = root / "A/cache/953/segmentation/seg.nii.gz"
    local_seg.touch()
    shutil.rmtree(root / "A/cache/series_reuse/v1")
    third = _pipeline().run(request)
    assert third.success, third.errors
    assert len(calls) == 2


def test_vrt_cross_series_reuse_rebuilds_framing_and_current_source_references(knee_series):
    root, calls = knee_series
    summaries = []
    for series, percent in (("A", 35), ("B", 70)):
        result = _pipeline().run(request_for(root, series, ["VRT"], vrt_fill=percent))
        assert result.success, result.errors
        directory = root / series / "output"
        plane = json.loads((directory / "report.json").read_text("utf-8"))["PlaneList"][0]
        region = plane["WindowPresetList"][0]["RegionList"][0]
        assert plane["FillPercent"] == region["FillPercent"] == percent
        header = pydicom.dcmread(Path(region["Path"]) / "1.dcm", stop_before_pixels=True)
        source_uids = {pydicom.dcmread(path, stop_before_pixels=True).SOPInstanceUID
                       for path in (root / series / "dicom").glob("*.dcm")}
        for path in Path(region["Path"]).rglob("*.dcm"):
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            assert {item.ReferencedSOPInstanceUID for item in ds.SourceImageSequence} == source_uids
            assert ds.PatientID == f"patient-{series}"
        assert (Path(region["Path"]).parent.parent == directory)
        summaries.append((region, header))
    session = result.context.metadata["series_reuse_session"]
    assert session.segmentation_hit and not session.hit and len(calls) == 1
    (first, a), (second, b) = summaries
    assert a.SOPInstanceUID != b.SOPInstanceUID and a.SeriesInstanceUID != b.SeriesInstanceUID
    assert first["FieldMM"] > second["FieldMM"]
    assert first["ActualFillPercent"] < second["ActualFillPercent"]
    assert first["LocalizerFieldMM"] == second["LocalizerFieldMM"]


def test_all_vrt_percentages_share_one_centered_orbit(knee_series):
    root, _ = knee_series
    request = request_for(root, "A", ["VRT"])
    common = dict(Plane="横状位", SliceType="VRT", SliceImageCount=4, RenderMode="骨骼灰度")
    request.plane_configs = [PlaneConfig.from_dict({**common, **extra}) for extra in
                             ({}, {"FillPercent": 0}, {"FillPercent": 50}, {"FillPercent": 100})]
    result = _pipeline().run(request)
    assert result.success, result.errors
    report = json.loads((root / "A" / "output" / "report.json").read_text(encoding="utf-8"))
    regions = [p["WindowPresetList"][0]["RegionList"][0] for p in report["PlaneList"]]
    assert len(regions) == 4
    center = regions[0]["ViewCenterLPS"]
    assert not np.allclose(center, regions[0]["CenterLPS"])
    baseline = pydicom.dcmread(regions[0]["LocalizerPath"])
    for item in regions:
        localizer = pydicom.dcmread(item["LocalizerPath"])
        np.testing.assert_array_equal(localizer.pixel_array, baseline.pixel_array)
        assert localizer.SharedFunctionalGroupsSequence == baseline.SharedFunctionalGroupsSequence
        with Image.open(item["LocalizerPreviewPath"]) as preview:
            np.testing.assert_array_equal(np.asarray(preview), baseline.pixel_array)
        np.testing.assert_allclose(item["ViewCenterLPS"], center)
        frames = pydicom.dcmread(item["PreviewPath"]).pixel_array
        for frame in frames:
            rows = np.flatnonzero(np.any(frame, axis=1))
            top, bottom = rows[0], frame.shape[0] - 1 - rows[-1]
            assert abs(top - bottom) <= 2
    np.testing.assert_array_equal(pydicom.dcmread(regions[0]["PreviewPath"]).pixel_array,
                                  pydicom.dcmread(regions[1]["PreviewPath"]).pixel_array)
