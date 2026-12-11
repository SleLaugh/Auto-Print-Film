"""肱骨、股骨必须按同一侧配置选骨、排层和交付。"""

import pytest

from src.config import load_slice_part_config, validate_slice_part_config
from src.core.capabilities import CapabilityRegistry
from src.models.enums import LIMB_SLICE_PARTS, SlicePartEnum


@pytest.mark.parametrize("bone,base", [("肱骨", "humerus"), ("股骨", "femur")])
@pytest.mark.parametrize("side,suffix", [("左", "left"), ("右", "right")])
def test_long_bone_protocol(bone, base, side, suffix):
    part = side + bone
    assert SlicePartEnum(part).value in LIMB_SLICE_PARTS
    config = load_slice_part_config()
    capabilities = CapabilityRegistry.current(config)
    assert {(kind, plane) for name, kind, plane in capabilities.supported if name == part} == {
        ("MPR", "横状位"),
        ("VRT", "横状位"),
        ("VRT", "冠状位"),
        ("VRT", "矢状位"),
    }
    settings = config["slice_parts"][part]
    assert settings["slice_rules"]["横状位"]["MPR"]["localizer_plane"] == "冠状位"
    pose = settings["localization"]["pose"]
    assert pose["display_frame"] == "anatomical"
    assert pose["labels"] == [f"{base}_{suffix}"]


@pytest.mark.parametrize("field", ["method", "pose", "target", "lower", "upper"])
def test_long_bone_rejects_inconsistent_selection(field):
    config = load_slice_part_config()
    loc = config["slice_parts"]["左肱骨"]["localization"]
    region = loc["regions"]["default"]
    if field == "method":
        loc["pose"]["method"] = "brain"
    elif field == "pose":
        loc["pose"]["labels"] = ["humerus_right"]
    elif field == "target":
        region["target_labels"] = ["femur_left"]
    else:
        region["bounds"][field]["labels"] = ["humerus_right"]
    with pytest.raises(ValueError, match="左肱骨"):
        validate_slice_part_config(config)


@pytest.mark.parametrize("modes", [("MPR",), ("VRT",), ("MPR", "VRT")])
def test_long_bone_pipeline_separates_soft_tissue_from_bone_projection(
    tmp_path, monkeypatch, modes
):
    """模拟模型返回非默认编号；真实执行选侧、坐标、规划、重建和 DICOM 回读。"""
    import json
    from pathlib import Path

    import numpy as np
    import pydicom
    import SimpleITK as sitk

    from src.models import PlaneConfig, Request
    from src.stages.stage_segmentation import SegmentationStage
    from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series

    labels = np.zeros((84, 42, 90), dtype=np.uint8)
    labels[3:81, 16:26, 60:72] = 7
    labels[3:81, 16:26, 18:30] = 9
    raw = np.full(labels.shape, -1000, dtype=np.int16)
    raw[:, 6:36, 5:85] = 45
    raw[labels == 7] = 720
    raw[labels == 9] = 1250
    root = _prepare_series(tmp_path, "A", sitk.GetImageFromArray(raw))

    def infer(stage, **options):
        image = sitk.ReadImage(str(options["input_path"]))
        seg = sitk.GetImageFromArray(labels)
        seg.CopyInformation(image)
        path = Path(options["output_path"])
        sitk.WriteImage(seg, str(path))
        (path.parent / "dataset.json").write_text(
            json.dumps(
                {
                    "labels": {"background": 0, "femur_left": 7, "femur_right": 9},
                }
            )
        )

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    options = {
        "MPR": dict(SliceThickness=3, SliceImageCount=5, WindowPresets=["骨窗"]),
        "VRT": dict(SliceImageCount=2, RenderMode="骨骼灰度"),
    }
    request = Request(
        str(root / "dicom"),
        str(root / "out"),
        slice_part=SlicePartEnum.左股骨,
        cache_dir=str(root / "cache"),
        plane_configs=[
            PlaneConfig.from_dict(dict(Plane="横状位", SliceType=m, **options[m])) for m in modes
        ],
    )
    result = _pipeline(enabled=False).run(request)
    assert result.success, result.errors
    ctx = result.context
    details = ctx.get_result("anatomical_analysis")["anatomical_geometry_diagnostics"]
    assert details["side_source"] == "bilateral_lps"
    assert details["selection"] == "model_components"
    loc = ctx.get_result("localization")
    assert set(loc["coords"]) == {"femur_left"}
    plans = ctx.get_result("planning")["plans"]
    assert [p["slice_type"] for p in plans] == list(modes)
    assert all(p["display_anatomical_frame"] == plans[0]["display_anatomical_frame"] for p in plans)
    files = list((root / "out").rglob("*.dcm"))
    assert len(files) == sum({"MPR": 6, "VRT": 4}[m] for m in modes)
    for file in files:
        ds = pydicom.dcmread(file)
        assert ds.Laterality == "L"
        if file.stem.isdigit() and ds.Modality == "CT":
            # 骨窗宽 2500、中心 400，720 HU 和 45 HU 映射成 16 位显示灰度。
            assert ds.pixel_array.max() == 41156
            assert 23462 in ds.pixel_array
            np.testing.assert_allclose(ds.ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=1e-5)
        if file.name == "VRT.dcm":
            assert ds.NumberOfFrames == 2 and ds.pixel_array.max() > 0
    original = sitk.ReadImage(ctx.get_result("segmentation")["seg_path"])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(original), labels)


@pytest.mark.parametrize("continuous", [True, False])
def test_femur_vrt_requires_real_ct_continuity_across_model_gap(continuous):
    """斜置骨干发生漏分时，只保留原 CT 两端都有骨支持的连通区。"""
    import numpy as np
    from src.anatomy.long_bone_gap import preserve_shaft_hu

    z, y, x = np.ogrid[:140, :54, :136]
    bone = (x - (65 + z // 4)) ** 2 + (y - 26) ** 2 < 8**2
    selected = np.uint8(bone & ((z < 42) | (z > 95)))
    labels = selected.copy()
    labels[:, 24:28, 56:60] = 2
    raw = np.where(bone, 610 + z, 32).astype(np.int16)
    raw[labels == 2] = 1000
    raw[46:83, 9:12, 70:76] = 760
    if not continuous:
        raw[65:70][bone[65:70]] = 24
    rendered = np.where(selected, raw, -1000)
    matrix = np.eye(3)[:, ::-1]
    preserve_shaft_hu(rendered, raw, selected, labels, matrix, (0, np.full(140, 60.0)), True)
    want = np.where(bone if continuous else selected, raw, -1000)
    np.testing.assert_array_equal(rendered, want)


def test_vrt_gap_evidence_must_not_add_remote_density_outside_missing_section():
    import numpy as np
    from src.anatomy.long_bone_gap import preserve_shaft_hu

    mask = np.zeros((230, 45, 64), np.uint8)
    mask[15:215, 12:28, 24:40] = 1
    raw = np.where(mask, 700, 20).astype(np.int16)
    raw[66:70, 13:20, 40:57] = 1100
    mask[100:112] = 0
    rendered = np.where(mask, raw, -1000)
    preserve_shaft_hu(rendered, raw, mask, mask, np.eye(3)[:, ::-1], None, True)
    assert np.all(rendered[66:70, 13:20, 40:57] == -1000)
    assert np.all(rendered[100:112, 12:28, 24:40] == 700)
