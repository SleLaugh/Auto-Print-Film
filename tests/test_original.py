"""原图出片使用合成的、强度和层位可逐张核对的 DICOM。"""

import json
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, MRImageStorage, ExplicitVRLittleEndian, generate_uid

from src.core import Pipeline
from src.models import Request


def source(root, count=6, *, modality="CT", reverse=False, window=True, step=1):
    root.mkdir()
    study, series, frame = [generate_uid() for _ in range(3)]
    for i in range(count):
        path = root / f"{count-i}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(path, {}, file_meta=meta, preamble=bytes(128))
        ds.Modality = modality
        ds.SOPClassUID = CTImageStorage if modality == "CT" else MRImageStorage
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.InstanceNumber = i + 1
        ds.ImagePositionPatient = [0, 0, (-1 if reverse else 1) * i * step]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.SliceThickness = 1
        ds.PixelSpacing = [0.6, 0.4]
        ds.Rows, ds.Columns = 16, 20
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.PixelRepresentation = 0
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        if window:
            ds.WindowWidth, ds.WindowCenter = [2000, 500], [900, 100]
        ds.RescaleSlope, ds.RescaleIntercept = 2, -10
        ds.PixelData = np.full((16, 20), 10 + i * 5, dtype="<u2").tobytes()
        ds.save_as(path, enforce_file_format=True)


def plane(**kwargs):
    return {"Plane": "横状位", "SliceType": "ORIGINAL", "WindowPresets": ["原图窗"], **kwargs}


def request_for(root, configs, **kwargs):
    return Request.from_dict(dict({
        "dicom_dir": str(root / "in"), "output_dir": str(root / "out"),
        "cache_dir": str(root / "cache"), "ScanThickness": 1, "SlicePart": "任意部位",
        "plane_configs": configs,
    }, **kwargs))


def delivered(req):
    result = Pipeline().run(req)
    assert result.success, result.errors
    return json.loads((Path(req.output_dir) / "report.json").read_text(encoding="utf-8"))["PlaneList"]


def test_original_no_model(tmp_path, monkeypatch):
    source(tmp_path / "in", 100)
    def forbidden(*args, **kwargs):
        pytest.fail("纯原图不应调用模型或写 NIfTI")
    monkeypatch.setattr("src.core.preflight.validate_nnunet_command", forbidden)
    monkeypatch.setattr("src.stages.PreprocessingStage.execute", forbidden)
    monkeypatch.setattr("src.stages.SegmentationStage.execute", forbidden)
    # 调试模式允许写定位 PNG，禁止哪怕稍后会清理的 NIfTI。
    original_write = sitk.WriteImage

    def check_write(image, filename, *args, **kwargs):
        if str(filename).lower().endswith((".nii", ".nii.gz")):
            forbidden()
        return original_write(image, filename, *args, **kwargs)

    monkeypatch.setattr("src.utils.Logger_utils._logger_manager.debug_file_enabled", True)
    monkeypatch.setattr(sitk, "WriteImage", check_write)
    monkeypatch.setattr(sitk, "ReadImage", forbidden)
    monkeypatch.setattr("src.core.pipeline.load_slice_part_config", forbidden)
    req = request_for(tmp_path, [plane(SliceThickness=2, SliceSpacing=0, SliceImageCount=0)])
    item, = delivered(req)
    assert item["SliceType"] == "ORIGINAL" and item["SliceSpacing"] == 0
    region, = item["WindowPresetList"][0]["RegionList"]
    assert region["ActualSliceImageCount"] == 50
    assert region["ActualSliceThickness"] == region["ActualSliceSpacing"] == 2
    directory = Path(region["Path"])
    assert len(list(directory.glob("*.dcm"))) == 51
    assert not list(tmp_path.rglob("*.nii*")) and not (tmp_path / "cache").exists()
    ds = pydicom.dcmread(directory / "1.dcm")
    assert len(ds.SourceImageSequence) == 2
    assert ds.ImagePositionPatient == [0, 0, .5]
    assert ds.pixel_array[0, 0] == round(115 / 2000 * 65535)
    assert pydicom.dcmread(directory / "50.dcm").ImagePositionPatient[2] == 98.5


def test_original_mr_reverse_zoom_and_windows(tmp_path):
    source(tmp_path / "in", 5, modality="MR", reverse=True)
    req = request_for(tmp_path, [
        plane(SliceThickness=0, SliceSpacing=0, SliceImageCount=0),
        plane(SliceThickness=2, FillPercent=100, WindowPresets=["自定义窗", "骨窗", "原图窗"]),
    ], StudyType="MR", SlicePart="左手", window_presets=[
        {"Name": "自定义窗", "windowWidth": 0, "windowLevel": 0},
        {"Name": "原图窗", "windowWidth": 55, "windowLevel": 1},
    ])
    a, b = delivered(req)
    assert a["WindowPresetList"][0]["RegionList"][0]["ActualSliceImageCount"] == 5
    assert b["ConfigId"] == "配置02"
    for w, width in zip(b["WindowPresetList"], (2000, 2500, 2000), strict=True):
        path = Path(w["RegionList"][0]["Path"])
        assert path.parent.name == "横状位1"
        ds = pydicom.dcmread(path / "3.dcm")
        assert ds.Modality == "MR" and ds.RescaleType != "HU" and "Laterality" not in ds
        assert ds.WindowWidth == width
        assert ds.PixelSpacing == [.3, .2]
        assert list(ds.ImagePositionPatient) == pytest.approx([1.9, 2.25, -4.5])
        assert len(ds.SourceImageSequence) == 1
        loc = pydicom.dcmread(path / "Localizer.dcm")
        assert loc.WindowWidth == width and loc.Modality == "MR"


def test_missing_source_window(tmp_path):
    source(tmp_path / "in", window=False)
    result = Pipeline().run(request_for(tmp_path, [plane()]))
    assert not result.success
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert not report["PlaneList"] and "窗" in report["Message"]


@pytest.mark.parametrize("options,expected", [
    (dict(SliceThickness=1, SliceSpacing=2), [10, 30, 50, 70, 90]),
    (dict(SliceThickness=2, SliceSpacing=1), list(range(15, 100, 10))),
    (dict(SliceThickness=2.5), [18, 42, 68, 92]),
    (dict(SliceImageCount=2), [30, 80]),
    (dict(SliceSpacing=5), [30, 80]),
])
def test_sampling_pixels(tmp_path, options, expected):
    source(tmp_path / "in", count=10)
    item, = delivered(request_for(tmp_path, [plane(**options)]))
    region, = item["WindowPresetList"][0]["RegionList"]
    assert region["ActualSliceImageCount"] == len(expected)
    for i, value in enumerate(expected, 1):
        ds = pydicom.dcmread(Path(region["Path"]) / f"{i}.dcm")
        assert ds.pixel_array[0, 0] == round((value + 100) / 2000 * 65535)


def test_different_thickness_and_step(tmp_path):
    source(tmp_path / "in", count=4, step=2)
    item, = delivered(request_for(tmp_path, [plane()]))
    region, = item["WindowPresetList"][0]["RegionList"]
    assert (region["ActualSliceThickness"], region["ActualSliceSpacing"]) == (1, 2)
    for i in range(4):
        ds = pydicom.dcmread(Path(region["Path"]) / f"{i+1}.dcm")
        assert ds.ImagePositionPatient[2] == i * 2
        assert len(ds.SourceImageSequence) == 1


def test_partial_slab_rounding_and_per_slice_rescale(tmp_path):
    source(tmp_path / "in", count=2)
    path = tmp_path / "in/1.dcm"
    ds = pydicom.dcmread(path)
    ds.ImagePositionPatient = [0, 0, 1.0000004]
    ds.RescaleSlope, ds.RescaleIntercept = 4, -20
    ds.save_as(path)
    item, = delivered(request_for(tmp_path, [plane(SliceThickness=2)]))
    target = Path(item["WindowPresetList"][0]["RegionList"][0]["Path"])
    ds = pydicom.dcmread(target / "1.dcm")
    assert ds.pixel_array[0, 0] == round((25 + 100) / 2000 * 65535)


def test_mixed_vrt_mpr_and_original_share_one_report(tmp_path, monkeypatch):
    from tests.test_limb_group_pipeline import _fixed_model
    from tests.test_series_reuse_end_to_end import _pipeline
    from src.models import PlaneConfig
    root, calls, _ = _fixed_model(tmp_path, monkeypatch, "腕关节")
    req = Request(
        str(root / "dicom"), str(root / "output"), slice_part="左腕关节", scan_thickness=2,
        cache_dir=str(root / "cache"), plane_configs=[
            PlaneConfig.from_dict(plane(SliceImageCount=4, WindowPresets=["骨窗"])),
            PlaneConfig.from_dict(plane(SliceType="MPR", SliceImageCount=3, WindowPresets=["骨窗"])),
            PlaneConfig.from_dict(plane(SliceType="VRT", SliceImageCount=2, WindowPresets=[])),
        ],
    )
    result = _pipeline(enabled=False).run(req)
    assert result.success, result.errors
    assert len(calls) == 1
    report = json.loads((root / "output/report.json").read_text(encoding="utf-8"))
    assert [x["SliceType"] for x in report["PlaneList"]] == ["ORIGINAL", "MPR", "VRT"]
    assert [x["ConfigId"] for x in report["PlaneList"]] == ["配置01", "配置02", "配置03"]
    assert "Laterality" not in pydicom.dcmread(root / "output/横状位/骨窗/1.dcm")
    assert pydicom.dcmread(root / "output/横状位1/骨窗/1.dcm").Laterality == "L"
    assert (root / "output/横状位2/骨骼灰度/1.dcm").is_file()


def test_current_source_window_on_hu_cache_hit(tmp_path, monkeypatch):
    from tests.test_series_reuse_end_to_end import (
        _prepare_lung_case, _lung_image, _request, _pipeline, _forbid_middle_stages,
    )
    parent, calls = _prepare_lung_case(tmp_path, monkeypatch, _lung_image())
    for name, width in (("A", 800), ("B", 1700)):
        path = parent / name / "dicom/0001.dcm"
        ds = pydicom.dcmread(path)
        ds.WindowWidth, ds.WindowCenter = width, 0
        ds.save_as(path)
        req = _request(parent, name, width=0, center=0)
        req.plane_configs[0].window_presets = ["肺窗", "原图窗", "骨窗"]
        pipeline = _pipeline()
        if name == "B":
            _forbid_middle_stages(pipeline, monkeypatch)
        result = pipeline.run(req)
        assert result.success, result.errors
        for window in ["肺窗", "原图窗", "骨窗"]:
            for file in ("1.dcm", "Localizer.dcm"):
                ds = pydicom.dcmread(Path(req.output_dir) / "横状位" / window / file)
                assert (ds.WindowWidth, ds.WindowCenter) == ((2500, 400) if window == "骨窗" else (width, 0))
    assert len(calls) == 1


@pytest.mark.parametrize("kind", ["MPR", "CPR", "椎间隙"])
def test_source_window_on_legacy_plan(tmp_path, kind):
    from src.stages.stage_reconstruction import ReconstructionStage
    from tests.test_stage7_reconstruction import Stage7ReconstructionTest
    source(tmp_path / "in")
    context = Stage7ReconstructionTest._make_context_with_one_plan(
        str(tmp_path), dicom_dir=str(tmp_path / "in"), slice_count=1, window_presets=["原图窗", "指定窗"],
    )
    from src.models import WindowPreset
    context.request.window_presets = [WindowPreset("指定窗", 0, 0)]
    context.request.plane_configs[0].window_presets = ["原图窗", "指定窗"]
    plan = context.get_result("planning")["plans"][0]
    plan["slice_type"] = kind
    if kind == "椎间隙":
        plan["group_name"] = "L1_L2"
    if kind == "CPR":
        plan.update(geometry_type="curved_stack", plane="冠状位", group_name="CPR",
                    curve_points=[dict(x=2., y=2., z=z) for z in (2., 4., 6.)],
                    curve_spacing_mm=1., offset_axis=dict(x=1., y=0., z=0.),
                    offsets_mm=[0.], localizer_plane="矢状位", localizer_reference=dict(x=2., y=2., z=4.))
        plan["slices"][0].update(offset_mm=0., center=dict(x=2., y=2., z=4.),
                                 normal=dict(x=1., y=0., z=0.), row_dir=dict(x=0., y=1., z=0.),
                                 col_dir=dict(x=0., y=0., z=1.))
    ReconstructionStage().execute(context)
    outputs = context.get_result("reconstruction")["outputs"][0]["window_outputs"]
    assert set(outputs) == {"原图窗", "指定窗"}
    for directory in outputs.values():
        for name in ("1.dcm", "Localizer.dcm"):
            ds = pydicom.dcmread(Path(directory) / name)
            assert (ds.WindowWidth, ds.WindowCenter) == (2000, 900)


def test_oblique_source_spacing_and_reference(tmp_path):
    source(tmp_path / "in", count=4)
    for path in (tmp_path / "in").iterdir():
        ds = pydicom.dcmread(path)
        ds.ImageOrientationPatient = [1, 0, 0, 0, .8, .6]
        ds.ImagePositionPatient = [0, -.6 * (ds.InstanceNumber-1), .8 * (ds.InstanceNumber-1)]
        ds.save_as(path)
    item, = delivered(request_for(tmp_path, [plane(SliceThickness=2)]))
    directory = Path(item["WindowPresetList"][0]["RegionList"][0]["Path"])
    ds = pydicom.dcmread(directory / "2.dcm")
    assert list(ds.ImagePositionPatient) == pytest.approx([0, -1.5, 2])
    assert list(ds.ImageOrientationPatient) == pytest.approx([1, 0, 0, 0, .8, .6])
    loc = pydicom.dcmread(directory / "Localizer.dcm")
    assert list(loc.ImageOrientationPatient) == pytest.approx([1, 0, 0, 0, -.6, .8])


def test_debug_keeps_existing_cache_untouched(tmp_path, monkeypatch):
    from src.config import AppConfig, LoggingConfig
    source(tmp_path / "in")
    cache = tmp_path / "cache/nifti/raw_0000.nii.gz"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"existing")
    monkeypatch.setattr("src.utils.Logger_utils._logger_manager.debug_file_enabled", True)
    monkeypatch.setattr("src.core.pipeline.load_app_config", lambda: pytest.fail("不应加载推理配置"))
    req = request_for(tmp_path, [plane()], StudyType="自定义类型")
    result = Pipeline(config=AppConfig(logging=LoggingConfig(debug_file_enabled=True))).run(req)
    assert result.success, result.errors
    assert not list((tmp_path / "out").rglob("*.nii*"))
    assert cache.read_bytes() == b"existing"
    assert (tmp_path / "out/横状位/原图窗/Localizer.png").is_file()
    assert (tmp_path / "out/metadata/处理报告_调试.json").is_file()


def test_original_zoom_excludes_padding_from_interpolation(tmp_path):
    source(tmp_path / "in", count=3)
    for path in (tmp_path / "in").iterdir():
        ds = pydicom.dcmread(path)
        ds.Rows, ds.Columns = 17, 21
        values = np.full((17, 21), 500, dtype="<u2")
        values[:, 15:] = 0
        ds.add_new(0x00280120, "US", 0)  # PixelPaddingValue
        ds.PixelData = values.tobytes()
        ds.save_as(path)
    native, enlarged = delivered(request_for(tmp_path, [plane(), plane(FillPercent=100)]))

    def pixels(item):
        folder = Path(item["WindowPresetList"][0]["RegionList"][0]["Path"])
        return pydicom.dcmread(folder / "1.dcm").pixel_array

    # 放大后第 18、19、20 列（从零起算）对应原图的 14、14.5、15 列。
    expected = pixels(native)[8, 14]
    assert expected == 35717
    assert list(pixels(enlarged)[8, 18:]) == [expected, expected, 0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("options,centers", [
    (dict(SliceThickness=5), [2, 7]),
    (dict(SliceThickness=3, SliceSpacing=4, SliceImageCount=3), [-1.5, 2.5, 6.5]),
])
def test_localizer_covers_derived_centers(tmp_path, reverse, options, centers):
    source(tmp_path / "in", count=6, reverse=reverse)
    item, = delivered(request_for(tmp_path, [plane(**options)]))
    region, = item["WindowPresetList"][0]["RegionList"]
    directory = Path(region["Path"])
    loc = pydicom.dcmread(directory / "Localizer.dcm")
    direction = np.asarray(loc.ImageOrientationPatient[3:], float)
    origin = np.dot(loc.ImagePositionPatient, direction)
    dz = float(loc.PixelSpacing[0])
    assert region["ActualSliceImageCount"] == len(centers)
    for i, center in enumerate(centers, 1):
        ds = pydicom.dcmread(directory / f"{i}.dcm")
        assert np.dot(ds.ImagePositionPatient, direction) == pytest.approx(center)
        row = (center - origin) / dz
        assert -1e-6 <= row <= loc.Rows - 1 + 1e-6
        # 中位数排除四边的方向字母。最近行至少有一半白色定位线覆盖。
        assert np.median(loc.pixel_array[round(row)]) >= 32767


def test_mixed_reverse_stack_uses_first_instance_window(tmp_path, monkeypatch):
    from tests.test_limb_group_pipeline import _fixed_model
    from tests.test_series_reuse_end_to_end import _pipeline
    from src.models import PlaneConfig

    root, _, _ = _fixed_model(tmp_path, monkeypatch, "腕关节")
    paths = sorted((root / "dicom").glob("*.dcm"), reverse=True,
                   key=lambda p: pydicom.dcmread(p).ImagePositionPatient[2])
    for i, path in enumerate(paths, 1):
        ds = pydicom.dcmread(path)
        ds.InstanceNumber = i
        ds.WindowWidth, ds.WindowCenter = (400, 40) if i == 1 else (1200, 250)
        ds.save_as(path)
    req = Request(
        str(root / "dicom"), str(root / "output"), slice_part="左腕关节", scan_thickness=2,
        cache_dir=str(root / "cache"), plane_configs=[
            PlaneConfig.from_dict(plane(SliceType=kind, SliceImageCount=4, WindowPresets=["原图窗", "现场窗"]))
            for kind in ("ORIGINAL", "MPR")
        ], window_presets=[{"Name": "现场窗", "windowWidth": 0, "windowLevel": 0}],
    )
    result = _pipeline(enabled=False).run(req)
    assert result.success, result.errors
    for folder in ("横状位", "横状位1"):
        for window in ("原图窗", "现场窗"):
            for name in ("1.dcm", "Localizer.dcm"):
                ds = pydicom.dcmread(root / "output" / folder / window / name)
                assert (ds.WindowWidth, ds.WindowCenter) == (400, 40)
