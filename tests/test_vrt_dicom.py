from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom.uid import CTImageStorage, SecondaryCaptureImageStorage, generate_uid

from src.stages.stage_reporting import ReportingStage


def make_output(root, count=2, *, frame_count=None, part="左膝关节", study_uid=None, metadata=None, vary_frames=False, reverse=False, entry=None, camera=None):
    from src.reconstruction.vrt_dicom import write_vrt_series

    plan = dict(
        plan_id="trial",
        plane="横状位",
        output_plane="横状位1",
        config_id="配置02",
        slice_part=part,
        slice_type="VRT",
        geometry_type="volume_render",
        group_name="whole_range",
        render_mode="骨骼灰度",
        angles_deg=[(-360 if reverse else 360) * i / count for i in range(count)],
        center_lps=[10, 20, 30],
        axis_lps=[0, 0, 1],
        initial_direction_lps=[0, -1, 0],
        field_mm=120.0,
    )
    if entry is not None:
        plan["localizer_entry"] = entry
    if camera:
        plan.update(camera)
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    sources = [(str(CTImageStorage), generate_uid()) for _ in range(2)]
    out = write_vrt_series(
        plan,
        root,
        {"source_references": sources, "0010|0020": "test", **(metadata or {})},
        study_uid or generate_uid(),
        (image + (i if vary_frames else 0) for i in range(count if frame_count is None else frame_count)),
        image,
    )
    return out, image, sources


@pytest.mark.parametrize("extra_name", ["IM0001", "other.DCM"])
def test_preview_directory_rejects_an_extra_instance(tmp_path, extra_name):
    output, _, _ = make_output(tmp_path)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    data = (directory / "1.dcm").read_bytes() if extra_name == "IM0001" else b"incomplete"
    (directory / "预览" / extra_name).write_bytes(data)
    result = ReportingStage._validate_reconstruction({"outputs": [output]})
    assert not result["valid"] and any("预览" in error for error in result["errors"])


def test_preview_directory_allows_viewer_sidecar(tmp_path):
    output, _, _ = make_output(tmp_path)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    (directory / "预览" / "viewer.json").write_text("{}", encoding="utf-8")
    result = ReportingStage._validate_reconstruction({"outputs": [output]})
    assert result["valid"], result["errors"]


@pytest.mark.parametrize("relative_path", ["1.dcm", "预览/VRT.dcm"])
def test_invalid_dicom_header_reports_failing_file(tmp_path, relative_path):
    output, _, _ = make_output(tmp_path)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    (directory / relative_path).write_bytes(b"broken header")
    result = ReportingStage._validate_reconstruction({"outputs": [output]})
    assert not result["valid"] and any(str(Path(relative_path)) in error for error in result["errors"])


@pytest.mark.parametrize(("attribute", "value"), [
    ("PatientID", "other"), ("PatientName", "Other^Patient"),
    ("FrameOfReferenceUID", None), ("FrameOfReferenceUID", ""),
])
def test_preview_rejects_patient_or_reference_frame_errors(tmp_path, attribute, value):
    output, _, _ = make_output(tmp_path)
    path = Path(output["window_outputs"]["骨骼灰度"]) / "预览" / "VRT.dcm"
    ds = pydicom.dcmread(path)
    if value is None:
        delattr(ds, attribute)
    else:
        setattr(ds, attribute, value)
    ds.save_as(path)
    result = ReportingStage._validate_reconstruction({"outputs": [output]})
    assert not result["valid"] and any(attribute in error for error in result["errors"])


def test_display_dicom_and_report(tmp_path):
    output, image, refs = make_output(tmp_path)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    assert directory.name == "骨骼灰度"
    localizer = pydicom.dcmread(directory / "Localizer.dcm")
    for i in (1, 2):
        d = pydicom.dcmread(directory / f"{i}.dcm")
        assert d.SOPClassUID == d.file_meta.MediaStorageSOPClassUID == SecondaryCaptureImageStorage
        assert d.PatientID == "test"
        assert [
            (x.ReferencedSOPClassUID, x.ReferencedSOPInstanceUID) for x in d.SourceImageSequence
        ] == refs
        assert str((i - 1) * 180) in d.DerivationDescription
        assert "SliceThickness" not in d and "RescaleSlope" not in d
        np.testing.assert_array_equal(d.pixel_array, image)
        assert d.SeriesInstanceUID != localizer.SeriesInstanceUID
    assert "LOCALIZER" in localizer.ImageType
    reconstruction = {"outputs": [output]}
    validation = ReportingStage._validate_reconstruction(reconstruction)
    assert validation["valid"], validation["errors"]
    config = SimpleNamespace(
        output_plane="横状位1",
        config_id="配置02",
        requested_slice_image_count=2,
        requested_slice_thickness=None,
        requested_slice_spacing=None,
        to_dict=lambda: dict(Plane="横状位", SliceType="VRT", RenderMode="骨骼灰度"),
    )
    ctx = SimpleNamespace(
        request=SimpleNamespace(plane_configs=[config], to_dict=lambda: {}),
        get_result=lambda stage: reconstruction if stage == "reconstruction" else {},
    )
    plane = ReportingStage()._build_delivery_report(ctx)["PlaneList"][0]
    assert plane["RenderMode"] == "骨骼灰度" and plane["SliceImageCount"] == 2
    assert plane["WindowPresetList"][0]["Name"] == "骨骼灰度"
    region = plane["WindowPresetList"][0]["RegionList"][0]
    assert region["ActualSliceImageCount"] == 2 and region["Path"] == str(directory)
    assert region["PreviewPath"] == str(directory / "预览" / "VRT.dcm")
    from PIL import Image
    assert region["LocalizerPreviewPath"] == str(directory / "Localizer.png")
    with Image.open(region["LocalizerPreviewPath"]) as native:
        np.testing.assert_array_equal(np.asarray(native), localizer.pixel_array.reshape(image.shape))
    assert region["AnglesDeg"] == [0, 180] and region["AxisLPS"] == [0, 0, 1]
    assert "ActualSliceThickness" not in region and region["LocalizerPath"] == str(
        directory / "Localizer.dcm"
    )


@pytest.mark.parametrize(
    "filename,attribute,value",
    [
        ("2.dcm", "DerivationDescription", "angle=0"),
        ("1.dcm", "SOPClassUID", CTImageStorage),
        ("2.dcm", "SourceImageSequence", []),
        ("Localizer.dcm", "ImageType", ["DERIVED", "SECONDARY"]),
        ("1.dcm", "PixelData", b""),
        ("2.dcm", "Laterality", "R"),
        ("Localizer.dcm", "Laterality", "R"),
    ],
)
def test_disk_gate_rejects_corrupted_view(tmp_path, filename, attribute, value):
    out, _, _ = make_output(tmp_path)
    path = Path(out["window_outputs"]["骨骼灰度"]) / filename
    ds = pydicom.dcmread(path)
    setattr(ds, attribute, value)
    ds.save_as(path)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"] and any(filename in e for e in result["errors"])


@pytest.mark.parametrize("count", [1, 3])
def test_view_count_must_match_before_publication(tmp_path, count):
    with pytest.raises(ValueError):
        make_output(tmp_path, frame_count=count)
    assert not list(tmp_path.rglob("*.dcm"))


@pytest.mark.parametrize("declared_count,mode", [(3, "骨骼灰度"), (2, "unknown")])
def test_request_mismatch_fails_delivery(tmp_path, declared_count, mode):
    out, _, _ = make_output(tmp_path)
    config = SimpleNamespace(
        config_id="配置02",
        to_dict=lambda: {
            "SliceType": "VRT",
            "Plane": "横状位",
            "RenderMode": mode,
            "SliceImageCount": declared_count,
        },
    )
    result = ReportingStage._validate_reconstruction({"outputs": [out]}, plane_configs=[config])
    assert not result["valid"]
    assert any("配置02" in e for e in result["errors"])


def test_different_frame_matrix_fails_delivery(tmp_path):
    out, _, _ = make_output(tmp_path)
    path = Path(out["window_outputs"]["骨骼灰度"]) / "2.dcm"
    ds = pydicom.dcmread(path)
    ds.Rows, ds.Columns = ds.Columns, ds.Rows
    ds.save_as(path)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"]
    assert any("2.dcm" in e for e in result["errors"])


def test_collect_only_one_selected_source_series(tmp_path):
    from src.reconstruction.vrt_dicom import read_vrt_source_references

    out, _, _ = make_output(tmp_path)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    files = [directory / "1.dcm", directory / "2.dcm"]
    expected = [
        (str(SecondaryCaptureImageStorage), str(pydicom.dcmread(f).SOPInstanceUID)) for f in files
    ]
    assert read_vrt_source_references(files) == expected
    with pytest.raises(ValueError, match="序列"):
        read_vrt_source_references(files + [directory / "Localizer.dcm"])


@pytest.mark.parametrize("part,side", [
    ("左膝关节", "L"), ("右膝关节", "R"), ("右肘关节", "R"), ("全腹部", ""),
])
def test_all_frames_identify_selected_side(tmp_path, part, side):
    output, _, _ = make_output(tmp_path, part=part)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    assert all(pydicom.dcmread(path).Laterality == side for path in directory.glob("*.dcm"))


@pytest.mark.parametrize("fault", [None, "missing_mpr", "wrong_center", "wrong_directory", "wrong_mpr_side", "wrong_localizer_side"])
def test_mixed_stacks_report_order_and_global_uid_gate(tmp_path, fault):
    from src.models import Request
    from src.core.context import ProcessingContext
    from tests.test_reporting_plane_configs import ReportingPlaneConfigsTest as Fixture

    mpr_dir = tmp_path / "横状位" / "骨窗"
    Fixture._write_dicom_series(mpr_dir, count=2, series_uid="1.2.3.77")
    for path in mpr_dir.glob("*.dcm"):
        ds = pydicom.dcmread(path)
        bad_slice = fault == "wrong_mpr_side" and path.name == "1.dcm"
        bad_localizer = fault == "wrong_localizer_side" and path.name == "Localizer.dcm"
        ds.Laterality = "R" if bad_slice or bad_localizer else "L"
        ds.save_as(path, enforce_file_format=True)
    reconstruction = Fixture._make_context(tmp_path, mpr_dir, slice_count=2).get_result(
        "reconstruction"
    )
    mpr = reconstruction["outputs"][0]
    mpr["config_id"] = "配置01"
    vrt, _, _ = make_output(tmp_path, study_uid="1.2.3.1")
    request = Request.from_dict(
        dict(
            dicom_dir="in",
            output_dir=str(tmp_path),
            ScanThickness=1,
            SlicePart="左膝关节",
            plane_configs=[
                dict(
                    Plane="横状位",
                    SliceType="MPR",
                    SliceThickness=1,
                    SliceSpacing=1,
                    WindowPresets=["骨窗"],
                ),
                dict(Plane="横状位", SliceType="VRT", RenderMode="骨骼灰度", SliceImageCount=2),
            ],
        )
    )
    # 落盘顺序即使改变，交付仍按请求顺序。所有文件必须同属一个检查。
    mixed = dict(outputs=[vrt, mpr], plan_count=2, slice_count=4, image_count=4)
    ctx = ProcessingContext(request)
    from copy import deepcopy
    from src.core.errors import OutputValidationError

    mpr_plan = dict(plan_id=mpr["plan_id"], config_id="配置01", slice_type="MPR",
                    geometry_type="plane_stack", plane="横状位", slices=[{}, {}])
    vrt_plan = {key: deepcopy(vrt[key]) for key in (
        "plan_id", "config_id", "slice_type", "geometry_type", "render_mode",
        "center_lps", "axis_lps", "initial_direction_lps", "field_mm", "angles_deg",
    )}
    vrt_plan.update(plane="横状位", output_plane="横状位1")
    ctx.set_result("planning", {"plans": [mpr_plan, vrt_plan]})
    if fault == "missing_mpr":
        mixed.update(outputs=[vrt], plan_count=1, slice_count=2, image_count=2)
    elif fault == "wrong_center":
        vrt_plan["center_lps"] = [999, 999, 999]
    elif fault == "wrong_directory":
        vrt["plane"] = "横状位"
    ctx.set_result("reconstruction", mixed)
    if fault:
        with pytest.raises(OutputValidationError, match="侧别" if fault.endswith("_side") else "第六阶段"):
            ReportingStage().execute(ctx)
        import json
        assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["Success"] is False
        return
    ReportingStage().execute(ctx)
    import json

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    planes = report["PlaneList"]
    assert [p["SliceType"] for p in planes] == ["MPR", "VRT"]
    regions = [p["WindowPresetList"][0]["RegionList"][0] for p in planes]
    assert [r["Path"] for r in regions] == [str(mpr_dir), vrt["window_outputs"]["骨骼灰度"]]
    assert regions[0]["ActualSliceThickness"] == 1
    assert "ActualSliceThickness" not in regions[1]

    path = Path(vrt["window_outputs"]["骨骼灰度"]) / "1.dcm"
    ds = pydicom.dcmread(path)
    ds.SOPInstanceUID = pydicom.dcmread(mpr_dir / "Localizer.dcm").SOPInstanceUID
    ds.save_as(path, enforce_file_format=True)
    result = ReportingStage._validate_reconstruction(mixed)
    assert any("重复使用 SOPInstanceUID" in e for e in result["errors"])


def test_report_rejects_output_for_opposite_knee(tmp_path):
    out, _, _ = make_output(tmp_path, part="右膝关节")
    result = ReportingStage._validate_reconstruction({"outputs": [out]}, requested_part="左膝关节")
    assert not result["valid"] and any("部位" in e for e in result["errors"])


def test_vrt_preserves_gb18030_names_in_views_and_localizer(tmp_path):
    source_name = "测试姓名"
    raw_name = source_name.encode("gb18030").decode("utf-8", errors="surrogateescape")
    out, _, _ = make_output(tmp_path, metadata={
        "0008|0005": "GB18030", "0010|0010": raw_name, "0008|0090": raw_name,
    })
    for path in Path(out["window_outputs"]["骨骼灰度"]).glob("*.dcm"):
        ds = pydicom.dcmread(path)
        assert ds.SpecificCharacterSet == "ISO_IR 192"
        assert str(ds.PatientName) == str(ds.ReferringPhysicianName) == source_name
        assert "骨骼灰度 transverse" in ds.SeriesDescription
        assert "preset=骨骼灰度" in ds.DerivationDescription


@pytest.mark.parametrize(("part", "label"), [("左膝关节", "Left knee"), ("右膝关节", "Right knee")])
def test_vrt_identifies_target_in_all_series_names(tmp_path, part, label):
    out, _, _ = make_output(tmp_path, part=part)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    for path in directory.rglob("*.dcm"):
        assert pydicom.dcmread(path, stop_before_pixels=True).SeriesDescription.startswith(label)


def test_localizer_patient_geometry_and_gate(tmp_path):
    from pydicom.uid import MultiFrameGrayscaleByteSecondaryCaptureImageStorage

    out, image, _ = make_output(tmp_path)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    path = directory / "Localizer.dcm"
    ds = pydicom.dcmread(path)
    assert ds.SOPClassUID == MultiFrameGrayscaleByteSecondaryCaptureImageStorage
    assert ds.NumberOfFrames == 1 and "FrameIncrementPointer" not in ds
    assert len(ds.PerFrameFunctionalGroupsSequence) == 1
    shared = ds.SharedFunctionalGroupsSequence[0]
    np.testing.assert_allclose(shared.PixelMeasuresSequence[0].PixelSpacing, [30, 20])
    np.testing.assert_allclose(shared.PlaneOrientationSequence[0].ImageOrientationPatient, [1, 0, 0, 0, -1, 0])
    np.testing.assert_allclose(shared.PlanePositionSequence[0].ImagePositionPatient, [-50, 80, 30])
    assert "SliceThickness" not in shared.PixelMeasuresSequence[0]
    preview = pydicom.dcmread(directory / "预览" / "VRT.dcm", stop_before_pixels=True)
    assert ds.FrameOfReferenceUID == preview.FrameOfReferenceUID
    np.testing.assert_array_equal(ds.pixel_array, image)
    shared.PlaneOrientationSequence[0].ImageOrientationPatient = [-1, 0, 0, 0, -1, 0]
    ds.save_as(path)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"] and any("Localizer.dcm" in error for error in result["errors"])


@pytest.mark.parametrize("count", [1, 2])
def test_limb_projection_geometry_is_relative_to_its_anatomical_frame(tmp_path, count):
    # 扫描中解剖左轴朝 +Y、后轴朝 -X，关节框原点也有平移。
    # 原 CT 中中心 (-15,30,130) 在部位标准帧内是 (10,20,30)。
    frame = {
        "origin": {"x": 5, "y": 20, "z": 100},
        "left_right_axis": {"x": 0, "y": 1, "z": 0},
        "anterior_posterior_axis": {"x": -1, "y": 0, "z": 0},
        "superior_inferior_axis": {"x": 0, "y": 0, "z": 1},
    }
    output, _, _ = make_output(tmp_path, count=count, camera={
        "display_anatomical_frame": frame, "center_lps": [-15, 30, 130],
        "initial_direction_lps": [1, 0, 0],
    })
    directory = Path(output["window_outputs"]["骨骼灰度"])
    localizer = pydicom.dcmread(directory / "Localizer.dcm")
    preview = pydicom.dcmread(directory / "预览" / "VRT.dcm")
    group = localizer.SharedFunctionalGroupsSequence[0]
    np.testing.assert_allclose(group.PlaneOrientationSequence[0].ImageOrientationPatient, [1, 0, 0, 0, -1, 0])
    np.testing.assert_allclose(group.PlanePositionSequence[0].ImagePositionPatient, [-50, 80, 30])
    groups = preview.SharedFunctionalGroupsSequence if count == 1 else preview.PerFrameFunctionalGroupsSequence
    for i, view in enumerate(groups):
        sign = -1 if i == 0 else 1
        np.testing.assert_allclose(view.PlaneOrientationSequence[0].ImageOrientationPatient, [sign, 0, 0, 0, 0, -1], atol=1e-10)
        np.testing.assert_allclose(view.PlanePositionSequence[0].ImagePositionPatient, [10 - 60 * sign, 20, 90])
    for ds in (localizer, preview):
        assert "center_LPS_mm=(-15,30,130)" in ds.DerivationDescription
        assert "Source LPS origin" in ds.DerivationDescription
    assert ReportingStage._validate_reconstruction({"outputs": [output]})["valid"]


def test_vrt_preview_supports_windows_temporary_file(tmp_path, monkeypatch):
    from src.reconstruction import vrt_preview

    # Windows 的 TemporaryFile 返回 NamedTemporaryFile 包装对象。
    monkeypatch.setattr(vrt_preview, "TemporaryFile", NamedTemporaryFile)
    output, image, _ = make_output(tmp_path, count=3, vary_frames=True)
    directory = Path(output["window_outputs"]["骨骼灰度"]) / "预览"
    path = directory / "VRT.dcm"
    assert list(directory.iterdir()) == [path]
    expected = b"".join((image + i).tobytes() for i in range(3)) + b"\x00"
    assert pydicom.dcmread(path).PixelData == expected


@pytest.mark.parametrize("count", [1, 2, 13])
def test_vrt_multiframe_preview(tmp_path, count):
    from pydicom.uid import MultiFrameGrayscaleByteSecondaryCaptureImageStorage
    from pydicom.tag import Tag

    output, image, _ = make_output(tmp_path, count=count, vary_frames=True)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    path = directory / "预览" / "VRT.dcm"
    ds = pydicom.dcmread(path)
    first = pydicom.dcmread(directory / "1.dcm")
    assert ds.SOPClassUID == MultiFrameGrayscaleByteSecondaryCaptureImageStorage
    assert ds.file_meta.MediaStorageSOPClassUID == ds.SOPClassUID
    assert ds.SeriesInstanceUID not in {output["series_uid"], output["localizer_uid"]}
    assert ds.SOPInstanceUID != first.SOPInstanceUID
    assert len(ds.PixelData) == (image.size * count + 1) // 2 * 2
    if count > 1:
        assert ds.FrameIncrementPointer == Tag("FramePrimaryAngleVector")
        np.testing.assert_allclose(np.atleast_1d(ds.FramePrimaryAngleVector), output["angles_deg"])
    else:
        assert "FrameIncrementPointer" not in ds
    assert int(ds.NumberOfFrames) == len(ds.PerFrameFunctionalGroupsSequence) == count
    # 此测试相机绕 +Z，首图射线指向 −Y。每帧投影画框的几何中心落在同一关节中心。
    pixel_mm = ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing
    np.testing.assert_allclose(pixel_mm, [120 / 4, 120 / 6])
    groups = ds.PerFrameFunctionalGroupsSequence if count > 1 else ds.SharedFunctionalGroupsSequence
    for angle, frame in zip(np.deg2rad(output["angles_deg"]), groups, strict=True):
        right, down = np.array(frame.PlaneOrientationSequence[0].ImageOrientationPatient).reshape(2, 3)
        start = frame.PlanePositionSequence[0].ImagePositionPatient
        np.testing.assert_allclose(right, [-np.cos(angle), -np.sin(angle), 0], atol=1e-10)
        np.testing.assert_allclose(down, [0, 0, -1])
        np.testing.assert_allclose(start + 60 * (right + down), output["center_lps"])
    assert ds.Laterality == first.Laterality and ds.SourceImageSequence == first.SourceImageSequence
    assert "SliceThickness" not in ds and "SpacingBetweenSlices" not in ds
    np.testing.assert_array_equal(ds.pixel_array.reshape(count, *image.shape), [image + i for i in range(count)])
    assert ReportingStage._validate_reconstruction({"outputs": [output]})["valid"]

    ds.PixelData = bytes(len(ds.PixelData))
    ds.save_as(path)
    result = ReportingStage._validate_reconstruction({"outputs": [output]})
    assert not result["valid"] and any("VRT.dcm" in error for error in result["errors"])

@pytest.mark.parametrize(("count", "reverse", "rotation"), [
    (1, False, "none"), (4, False, "right-hand"), (4, True, "left-hand"),
])
@pytest.mark.parametrize("entry", ["from_positive_axis", "from_negative_axis"])
def test_vrt_localizer_dicom_records_actual_screen_turn(tmp_path, count, reverse, rotation, entry):
    output, _, _ = make_output(tmp_path, count=count, reverse=reverse, entry=entry)
    directory = Path(output["window_outputs"]["骨骼灰度"])
    ds = pydicom.dcmread(directory / "Localizer.dcm")
    positive = entry == "from_positive_axis"
    expected_view = ("H->F", "P,L,A,R") if positive else ("F->H", "P,R,A,L")
    sight, edges = expected_view
    assert f"view={sight}; first view=P->A; edges(top,right,bottom,left)={edges}" in ds.DerivationDescription
    turn = "none" if count == 1 else ("clockwise" if positive == reverse else "counterclockwise")
    assert f"screen turn={turn};" in ds.DerivationDescription
    for path in (directory / "1.dcm", directory / "Localizer.dcm", directory / "预览" / "VRT.dcm"):
        description = pydicom.dcmread(path, stop_before_pixels=True).DerivationDescription
        assert f"rotation={rotation}; positive angle=right-hand;" in description
    assert ReportingStage._validate_reconstruction({"outputs": [output]})["valid"]


def positive_camera():
    # 偏心目标宽 36 mm，按请求应取 40 mm，但安全边界要求 60 mm。
    return dict(fill_percent=90, actual_fill_percent=60, field_mm=60.0,
                base_field_mm=42.0, localizer_field_mm=52.0, depth_mm=60.0, localizer_depth_mm=42.0,
                target_extent_mm=36.0, safety_field_mm=60.0)


def test_positive_fill_uses_each_projection_field_and_reports_effective_percent(tmp_path):
    camera = positive_camera()
    out, _, _ = make_output(tmp_path, camera=camera)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    view = pydicom.dcmread(directory / "1.dcm")
    preview = pydicom.dcmread(directory / "预览/VRT.dcm")
    localizer = pydicom.dcmread(directory / "Localizer.dcm")
    group = localizer.SharedFunctionalGroupsSequence[0]
    np.testing.assert_allclose(group.PixelMeasuresSequence[0].PixelSpacing, [13, 52 / 6])
    np.testing.assert_allclose(group.PlanePositionSequence[0].ImagePositionPatient, [-16, 46, 30])
    assert "field_mm=52;" in localizer.DerivationDescription
    assert "field_mm=60;" in view.DerivationDescription and "field_mm=60;" in preview.DerivationDescription
    np.testing.assert_allclose(view.PixelSpacing, [15, 10])
    np.testing.assert_allclose(preview.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing, [15, 10])
    for index, frame in enumerate(preview.PerFrameFunctionalGroupsSequence, 1):
        ds = pydicom.dcmread(directory / f"{index}.dcm")
        assert ds.FrameOfReferenceUID == preview.FrameOfReferenceUID
        np.testing.assert_allclose(ds.ImagePositionPatient, frame.PlanePositionSequence[0].ImagePositionPatient)
        np.testing.assert_allclose(ds.ImageOrientationPatient, frame.PlaneOrientationSequence[0].ImageOrientationPatient)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert result["valid"], result["errors"]
    region = ReportingStage._delivery_region(out, "骨骼灰度")
    assert {key: region[key] for key in ("FillPercent", "ActualFillPercent", "FieldMM", "LocalizerFieldMM")} == {
        "FillPercent": 90, "ActualFillPercent": 60, "FieldMM": 60, "LocalizerFieldMM": 52,
    }
    assert {key: out[key] for key in camera} == camera
    view.PixelSpacing = [36, 24]
    view.save_as(directory / "1.dcm")
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"] and any("1.dcm" in error for error in result["errors"])


@pytest.mark.parametrize("change", [None, {"actual_fill_percent": 59}, {"field_mm": 59},
                                    {"base_field_mm": 119}, {"depth_mm": 0},
                                    {"localizer_field_mm": 40}, {"fill_percent": 80},
                                    {"depth_mm": 100}, {"localizer_depth_mm": 22}])
def test_gate_checks_positive_framing_against_request_and_plan(tmp_path, change):
    out, _, _ = make_output(tmp_path, camera=positive_camera())
    plan = dict(out, plane="横状位", output_plane="横状位1", fill_percent=90, field_mm=42.0)
    cfg = SimpleNamespace(config_id="配置02", to_dict=lambda: dict(
        Plane="横状位", SliceImageCount=2, SliceType="VRT", RenderMode="骨骼灰度", FillPercent=90,
    ))
    if change:
        out.update(change)
    result = ReportingStage._validate_reconstruction({"outputs": [out]}, planned=[plan], plane_configs=[cfg])
    assert result["valid"] is (change is None), result["errors"]


def test_projection_gate_uses_representable_dicom_geometry_for_small_fill(tmp_path):
    camera = positive_camera()
    camera.update(fill_percent=3.67583927346728e-113, actual_fill_percent=3.67583927346728e-113)
    camera["field_mm"] = camera["target_extent_mm"] * 100 / camera["fill_percent"]
    out, _, _ = make_output(tmp_path, camera=camera)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert result["valid"], result["errors"]


def test_positive_fill_identifies_anatomical_display_frame_in_formal_dicom(tmp_path):
    camera = dict(positive_camera(), display_anatomical_frame={
        "origin": {"x": 5, "y": 20, "z": 100},
        "left_right_axis": {"x": 0, "y": 1, "z": 0},
        "anterior_posterior_axis": {"x": -1, "y": 0, "z": 0},
        "superior_inferior_axis": {"x": 0, "y": 0, "z": 1},
    })
    out, _, _ = make_output(tmp_path, camera=camera)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    for path in directory.rglob("*.dcm"):
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        assert ds.DerivationDescription.count("Rigid anatomical display frame") == 1
    assert ReportingStage._validate_reconstruction({"outputs": [out]})["valid"]


@pytest.mark.parametrize("invalid", [False, True])
def test_empty_visible_target_preserves_base_fields_and_zero_actual_fill(tmp_path, invalid):
    camera = dict(positive_camera(), target_extent_mm=0., actual_fill_percent=0.,
                  field_mm=42., safety_field_mm=42., localizer_field_mm=42., depth_mm=42.)
    out, _, _ = make_output(tmp_path, camera=camera)
    if invalid:
        out["actual_fill_percent"] = 1
    gate = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert gate["valid"] is (not invalid), gate["errors"]


def shifted_camera(percent):
    # 倾斜旋转轴 (0,.6,.8)，目标在解剖中心正向 4 到 36 mm，画框沿轴移动 20 mm。
    return dict(positive_camera(), axis_lps=[0, 0.6, 0.8], initial_direction_lps=[1, 0, 0],
                view_center_lps=[10, 32, 46], axial_bounds_mm=[4, 36], fill_percent=percent,
                localizer_field_mm=52., localizer_depth_mm=82.)


@pytest.mark.parametrize("percent", [None, 0, 90])
def test_view_center_applies_to_formal_frames_only(tmp_path, percent):
    camera = shifted_camera(percent)
    out, _, _ = make_output(tmp_path, camera=camera)
    directory = Path(out["window_outputs"]["骨骼灰度"])
    preview = pydicom.dcmread(directory / "预览/VRT.dcm")
    for index, frame in enumerate(preview.PerFrameFunctionalGroupsSequence, 1):
        view = pydicom.dcmread(directory / f"{index}.dcm")
        assert "view_center_LPS_mm=(10,32,46)" in view.DerivationDescription
        for position, orientation in [(view.ImagePositionPatient, view.ImageOrientationPatient),
                (frame.PlanePositionSequence[0].ImagePositionPatient,
                 frame.PlaneOrientationSequence[0].ImageOrientationPatient)]:
            across, down = np.reshape(orientation, (2, 3))
            np.testing.assert_allclose(position + 30 * (across + down), [10, 32, 46])
    loc = pydicom.dcmread(directory / "Localizer.dcm")
    assert "view_center_LPS_mm" not in loc.DerivationDescription
    group = loc.SharedFunctionalGroupsSequence[0]
    across, down = np.reshape(group.PlaneOrientationSequence[0].ImageOrientationPatient, (2, 3))
    np.testing.assert_allclose(group.PlanePositionSequence[0].ImagePositionPatient +
                               camera["localizer_field_mm"] * (across + down) / 2, [10, 20, 30])
    region = ReportingStage._delivery_region(out, "骨骼灰度")
    assert region["CenterLPS"] == [10, 20, 30] and region["ViewCenterLPS"] == [10, 32, 46]
    plan = dict(out, plane="横状位", output_plane="横状位1", field_mm=42.)
    cfg = SimpleNamespace(config_id="配置02", to_dict=lambda: dict(
        Plane="横状位", SliceImageCount=2, SliceType="VRT", RenderMode="骨骼灰度", FillPercent=percent,
    ))
    result = ReportingStage._validate_reconstruction({"outputs": [out]}, planned=[plan], plane_configs=[cfg])
    assert result["valid"], result["errors"]
    # 不能用与旧解剖中心对应的正式投影位置替换新位置。
    view.ImagePositionPatient = list(np.asarray(view.ImagePositionPatient) - [0, 12, 16])
    view.save_as(directory / f"{index}.dcm")
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"] and any(f"{index}.dcm" in error for error in result["errors"])


@pytest.mark.parametrize("wrong_center", [[10, 20, 30], [11, 32, 46], [10, 50, 30]])
def test_gate_rejects_consistently_written_wrong_view_center(tmp_path, wrong_center):
    # 使摘要、正式图及预览一致地写错；第八阶段须自行对照轴向有效范围的中点。
    out, _, _ = make_output(tmp_path, camera=dict(shifted_camera(0), view_center_lps=wrong_center))
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"], result


def test_zero_fill_gate_rejects_invalid_safety_hidden_by_larger_base(tmp_path):
    camera = dict(shifted_camera(0), base_field_mm=80., field_mm=80., target_extent_mm=36.,
                  depth_mm=80., localizer_field_mm=80., localizer_depth_mm=80.,
                  actual_fill_percent=45., safety_field_mm=20.)
    out, _, _ = make_output(tmp_path, camera=camera)
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"]


@pytest.mark.parametrize("change", [
    {"target_extent_mm": 30., "actual_fill_percent": 50.},
    {"safety_field_mm": 62., "field_mm": 62., "actual_fill_percent": 3600 / 62},
])
def test_gate_checks_axial_span_and_safety_against_independent_depth(tmp_path, change):
    out, _, _ = make_output(tmp_path, camera=dict(shifted_camera(90), **change))
    result = ReportingStage._validate_reconstruction({"outputs": [out]})
    assert not result["valid"]


def test_formal_frames_must_match_configured_resolution(tmp_path):
    with pytest.raises(ValueError, match="vrt_resolution"):
        make_output(tmp_path, camera={"vrt_resolution": 512})
