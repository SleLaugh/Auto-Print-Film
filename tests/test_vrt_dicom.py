from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom.uid import CTImageStorage, SecondaryCaptureImageStorage, generate_uid

from src.stages.stage_reporting import ReportingStage


def make_output(root, count=2, *, frame_count=None, part="左膝关节", study_uid=None, metadata=None):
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
        angles_deg=[360 * i / count for i in range(count)],
        center_lps=[10, 20, 30],
        axis_lps=[0, 0, 1],
        initial_direction_lps=[0, -1, 0],
        field_mm=120.0,
    )
    image = np.arange(30, dtype=np.uint8).reshape(5, 6)
    sources = [(str(CTImageStorage), generate_uid()) for _ in range(2)]
    out = write_vrt_series(
        plan,
        root,
        {"source_references": sources, "0010|0020": "test", **(metadata or {})},
        study_uid or generate_uid(),
        (image for _ in range(count if frame_count is None else frame_count)),
        image,
    )
    return out, image, sources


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
