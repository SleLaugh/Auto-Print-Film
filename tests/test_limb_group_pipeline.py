"""固定模型输出，核对关节与整肢通过实际八阶段后的成片和复用。"""

import json
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from src.models import PlaneConfig, Request
from src.models.enums import SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage
from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series


def _bilateral_volume(part):
    """两个分离的肢体有不同 HU。用模型自己的标签编号模拟 2 mm 体素。"""
    whole = part.startswith("全")
    upper = part in ("全手", "腕关节")
    labels = np.zeros((205 if whole else 96, 48, 124), np.uint8)
    raw = np.full_like(labels, -1000, dtype=np.int16)
    if part == "肘关节":
        names = ["humerus_left", "humerus_right", "ulna", "radius"]
    else:
        names = ["ulna", "radius", "carpal"] if upper else ["tibia", "fibula", "tarsal"]
        if whole:
            names = (
                ["humerus_left", "humerus_right", *names, "metacarpal", "phalanges_hand"]
                if upper else
                ["femur_left", "femur_right", "patella", *names, "metatarsal", "phalanges_feet"]
            )
    mapping = {name: n for n, name in enumerate(names, 1)}
    for x, sign, hu in [(32, -1, 1200), (92, 1, 700)]:
        raw[:, 4:44, x-24:x+24] = 40
        if part == "肘关节":
            side = "left" if sign > 0 else "right"
            labels[23:70, 15:33, x-9:x+1] = mapping[f"humerus_{side}"]
            labels[28:73, 18:29, x+3:x+9] = mapping["ulna"]
            labels[28:73, 21:31, x-2:x+4] = mapping["radius"]
        else:
            side = "left" if sign > 0 else "right"
            y = x + 11 * sign
            labels[38:100, 18:29, x-5:x+5] = mapping["ulna" if upper else "tibia"]
            labels[38:100, 21:28, y-3:y+4] = mapping["radius" if upper else "fibula"]
            labels[26:37, 17:30, x-10:x+11] = mapping["carpal" if upper else "tarsal"]
            if whole:
                labels[102:187, 17:31, x-7:x+7] = mapping[("humerus_" if upper else "femur_") + side]
                if not upper:
                    labels[97:107, 9:15, x-4:x+4] = mapping["patella"]
                labels[14:25, 19:27, x-8:x+9] = mapping[names[-2]]
                labels[2:13, 20:26, x-7:x+8] = mapping[names[-1]]
        raw[(raw == 40) & (labels != 0)] = hu
    # 本侧模型外高密度结构，仅允许出现在软组织工作图中。
    raw[:, 12:15, 72:75] = 1800
    image = sitk.GetImageFromArray(raw)
    image.SetSpacing((2.0, 2.0, 2.0))
    return image, labels, mapping


def _fixed_model(tmp_path, monkeypatch, part, *, missing=False):
    image, labels, mapping = _bilateral_volume(part)
    if missing:
        labels[labels == max(mapping.values())] = 0
    root = _prepare_series(tmp_path, "A", image)
    calls = []

    def infer(stage, **options):
        calls.append(options["dataset_id"])
        seg = sitk.GetImageFromArray(labels)
        seg.CopyInformation(sitk.ReadImage(str(options["input_path"])))
        path = Path(options["output_path"])
        sitk.WriteImage(seg, str(path))
        (path.parent / "dataset.json").write_text(json.dumps({"labels": {"background": 0, **mapping}}))

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    return root, calls, labels


def _run(root, part, kinds=("MPR", "VRT")):
    configs = {
        "MPR": dict(Plane="横状位", SliceType="MPR", SliceThickness=3, SliceImageCount=7,
                    WindowPresets=["骨窗"], FillPercent=80),
        "VRT": dict(Plane="横状位", SliceType="VRT", SliceImageCount=2, RenderMode="骨骼灰度", FillPercent=80),
    }
    output = root / (part + "".join(kinds))
    request = Request(
        str(root / "dicom"), str(output), slice_part=SlicePartEnum(part), scan_thickness=2.0,
        cache_dir=str(root / "cache"), plane_configs=[PlaneConfig.from_dict(configs[k]) for k in kinds],
    )
    response = _pipeline(enabled=False).run(request)
    report = json.loads((output / "report.json").read_text(encoding="utf-8-sig"))
    assert report["Success"] == response.success
    return response, output, report


@pytest.mark.parametrize("part,model", [("腕关节", 958), ("踝关节", 958), ("肘关节", 958), ("全手", 958), ("全腿", 958)])
def test_bilateral_group_delivers_each_side_from_one_cached_mask(tmp_path, monkeypatch, part, model):
    root, calls, labels = _fixed_model(tmp_path, monkeypatch, part)
    for side, expected in [("左", "L"), ("右", "R")]:
        result, output, report = _run(root, side + part)
        assert result.success, result.errors
        assert len(report["PlaneList"]) == 2
        anatomy = result.context.get_result("anatomical_analysis")
        assert anatomy["anatomical_geometry_diagnostics"]["side_source"] == "bilateral_lps"
        assert anatomy["anatomical_geometry"]["global_frame"]["method"] == "limb_group_frame"
        datasets = {p: pydicom.dcmread(p) for p in sorted(output.rglob("*.dcm"))}
        assert datasets and all(ds.Laterality == expected for ds in datasets.values())
        mpr = [ds for p, ds in datasets.items() if p.stem.isdigit() and ds.Modality == "CT"]
        assert len(mpr) == 7
        assert "Approximate orientation: limb_group_frame" in mpr[0].DerivationDescription
        np.testing.assert_allclose(mpr[0].ImageOrientationPatient, [1, 0, 0, 0, 1, 0], atol=1e-6)
        assert sum(p.name == "Localizer.dcm" for p in datasets) == 2
        preview = next(ds for p, ds in datasets.items() if p.name == "VRT.dcm")
        views = [ds.pixel_array for p, ds in datasets.items() if p.stem.isdigit() and ds.Modality != "CT"]
        assert len(views) == 2 and preview.pixel_array.max() > 0
        np.testing.assert_array_equal(preview.pixel_array, views)
    assert list(map(int, calls)) == [model]
    cached = sitk.ReadImage(str(root / "cache" / str(model) / "segmentation" / "seg.nii.gz"))
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(cached), labels)


def test_mixed_and_separate_use_the_same_working_images(tmp_path, monkeypatch):
    root, _, _ = _fixed_model(tmp_path, monkeypatch, "腕关节")
    outputs = []
    for kinds in (("VRT", "MPR"), ("VRT",), ("MPR",)):
        result, output, _ = _run(root, "左腕关节", kinds)
        assert result.success, result.errors
        outputs.append([pydicom.dcmread(p) for p in sorted(output.rglob("*.dcm")) if p.stem.isdigit()])
    mixed, vrt, mpr = outputs
    assert len(mixed) == len(vrt) + len(mpr) == 9
    for both, single in zip(mixed, vrt + mpr):
        np.testing.assert_array_equal(both.pixel_array, single.pixel_array)
        assert both.SOPInstanceUID != single.SOPInstanceUID


@pytest.mark.parametrize("part", ["全手", "全腿", "腕关节", "肘关节", "踝关节"])
def test_missing_target_fails_before_delivery(tmp_path, monkeypatch, part):
    root, _, _ = _fixed_model(tmp_path, monkeypatch, part, missing=True)
    result, output, report = _run(root, "左" + part)
    assert not result.success and not report["PlaneList"]
    assert not list(output.rglob("*.dcm"))
