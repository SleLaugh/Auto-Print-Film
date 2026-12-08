"""旋转视图始终重算，原图与模型分割仍经过用户启用的来源门禁。"""

import json
from pathlib import Path
import shutil

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from src.models import PlaneConfig, Request, SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage
from tests.test_knee_selection import LABELS, phantom
from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series


@pytest.fixture
def knee_series(tmp_path, monkeypatch):
    labels = phantom()[:, :, :80].copy()
    labels[labels == 1] = 2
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


def request_for(parent, series, modes):
    root = parent / series
    configs = {
        "MPR": dict(SliceType="MPR", SliceThickness=2, SliceImageCount=2, WindowPresets=["骨窗"]),
        "VRT": dict(SliceType="VRT", SliceImageCount=1, RenderMode="骨骼灰度"),
    }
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
    local_seg = root / "A/cache/947/segmentation/seg.nii.gz"
    local_seg.touch()
    shutil.rmtree(root / "A/cache/series_reuse/v1")
    third = _pipeline().run(request)
    assert third.success, third.errors
    assert len(calls) == 2
