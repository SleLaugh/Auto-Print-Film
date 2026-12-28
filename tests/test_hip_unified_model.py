"""髋骨改用四肢统一分割后仍只按双髋回正和规划。"""

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from src.models import PlaneConfig, Request, SlicePartEnum
from src.models.enums import PlaneTypeEnum
from src.stages.stage_segmentation import SegmentationStage
from tests.test_hip_pose_symmetry import _make_pair
from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series


@pytest.mark.parametrize("missing", [None, "hip_left", "hip_right"])
def test_hip_uses_only_bilateral_targets_in_unified_segmentation(tmp_path, monkeypatch, missing):
    left, right, image, _ = _make_pair(0, 0)
    labels = {"background": 0, "femur_left": 12, "femur_right": 13, "hip_left": 20, "hip_right": 21}
    mask = np.zeros(left.shape, np.uint8)
    mask[left], mask[right] = labels["hip_left"], labels["hip_right"]
    # 股骨远端在双髋投影范围外，不能参与回正、扩展髋骨范围或补齐缺失的髋骨。
    mask[:12, 30:50, 60:72] = labels["femur_left"]
    mask[:12, 30:50, 24:36] = labels["femur_right"]
    if missing:
        mask[mask == labels[missing]] = 0

    raw = sitk.GetImageFromArray(np.where(mask, 800, 40).astype(np.int16))
    raw.CopyInformation(image)
    root = _prepare_series(tmp_path, "A", raw)
    for old in ("902", "958"):
        old_path = root / "cache" / old / "segmentation"
        old_path.mkdir(parents=True)
        sitk.WriteImage(image, str(old_path / "seg.nii.gz"))
    calls = []

    def infer(stage, **options):
        calls.append(int(options["dataset_id"]))
        path = Path(options["output_path"])
        seg = sitk.GetImageFromArray(mask)
        seg.CopyInformation(image)
        sitk.WriteImage(seg, str(path))
        (path.parent / "dataset.json").write_text(json.dumps({"labels": labels}))

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)
    request = Request(
        str(root / "dicom"), str(root / "out"), slice_part=SlicePartEnum.髋骨,
        scan_thickness=1.0, cache_dir=str(root / "cache"),
        plane_configs=[PlaneConfig(plane=plane, slice_thickness=3, slice_spacing=None, slice_image_count=3,
                                   window_presets=["骨窗"], fill_percent=80) for plane in PlaneTypeEnum],
    )
    result = _pipeline(enabled=False).run(request)
    assert calls == [959]
    if missing:
        assert not result.success and missing in str(result.errors)
        assert not list((root / "out").rglob("*.dcm"))
        return

    assert result.success, result.errors
    targets = result.context.get_result("localization")["label_targets"]
    assert {k: v["label_ids"] for k, v in targets.items()} == {"hip_left": [20], "hip_right": [21]}
    analysis = result.context.get_result("anatomical_analysis")
    frame = analysis["anatomical_regions"]["default"]["global_frame"]
    axis = np.array([frame["superior_inferior_axis"][k] for k in "xyz"])
    points = np.argwhere(left | right)[:, ::-1] + image.GetOrigin()
    expected = points @ axis
    assert frame["bounds"]["superior_inferior"] == pytest.approx(
        {"minimum": expected.min(), "maximum": expected.max()}, abs=1e-5
    )
    plans = result.context.get_result("planning")["plans"]
    assert {plan["plane"] for plan in plans} == {"横状位", "冠状位", "矢状位"}
    for plan in plans:
        # 横状位在双髋头脚两端各加 3 mm，冠、矢状位直接沿用完整区域。
        margin = 3 if plan["plane"] == "横状位" else 0
        planned = plan["region_geometry"]["frame"]
        assert planned["superior_inferior_axis"] == frame["superior_inferior_axis"]
        assert planned["bounds"]["superior_inferior"] == pytest.approx(
            {"minimum": expected.min() - margin, "maximum": expected.max() + margin}, abs=1e-5
        )
