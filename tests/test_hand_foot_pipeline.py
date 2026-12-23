"""固定模型输出，经八阶段核验手足端点顺序、侧标与工作影像。"""

import json
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from src.models import PlaneConfig, Request, SlicePartEnum
from src.models.enums import HAND_FOOT_LABELS
from src.stages.stage_segmentation import SegmentationStage
from tests.test_hand_foot_frame import _bones
from tests.test_series_reuse_end_to_end import _pipeline, _prepare_series


def _case(tmp_path, monkeypatch, part, *, missing=False, staggered_feet=False, seg=None,
          broad_model_id=None):
    if seg is None:
        seg = _bones(part)
    labels = sitk.GetArrayFromImage(seg)
    if missing:
        labels[labels == 3] = 0
    # 三组骨用独立 HU 区分，可从正式片直接验证首末方向。
    raw = sitk.GetImageFromArray(np.choose(labels, [30, 700, 900, 1200]).astype(np.int16))
    raw.CopyInformation(seg)
    if staggered_feet:
        # 两足分别占据互不相交的源轴位，背景为空气，体表与骨群一一对应。
        z, y, x = labels.shape
        bilateral = np.zeros((2*z, y, 2*x), dtype=labels.dtype)
        tissue = np.full(bilateral.shape, -1000, dtype=np.int16)
        for box, foot in ((np.s_[:z, :, :x], labels), (np.s_[z:, :, x:], labels[:, :, ::-1])):
            bilateral[box] = foot
            tissue[box] = np.choose(foot, [30, 700, 900, 1200])
        # 在相邻盒子的对角交界处留出空气，避免两足体表仅因填充范围接触。
        tissue[:, :, x-1:x+1] = -1000
        labels = bilateral
        raw = sitk.GetImageFromArray(tissue)
        raw.SetSpacing(seg.GetSpacing())
    root = _prepare_series(tmp_path, "A", raw)
    calls = []

    def infer(stage, **options):
        calls.append(options["dataset_id"])
        # 模拟统一模型的足部编号，并在足外额外标出一小块胫骨。
        is_broad = options["dataset_id"] == broad_model_id
        values = labels
        if is_broad:
            values = np.where(labels, labels + 16, 0).astype(np.uint8)
            values[-3:, :4, :4] = 15
        predicted = sitk.GetImageFromArray(values)
        predicted.CopyInformation(sitk.ReadImage(str(options["input_path"])))
        path = Path(options["output_path"])
        sitk.WriteImage(predicted, str(path))
        mapping = dict(zip(HAND_FOOT_LABELS[part], (17, 18, 19) if is_broad else (1, 2, 3)))
        if is_broad:
            mapping["tibia"] = 15
        (path.parent / "dataset.json").write_text(json.dumps({"labels": {"background": 0, **mapping}}))

    monkeypatch.setattr(SegmentationStage, "_run_nnunet_inference", infer)

    def run(name, kinds, fill=80, count=None, *, broad=False):
        configs = {
            "MPR": dict(SliceThickness=3, SliceSpacing=3, WindowPresets=["骨窗"]),
            "VRT": dict(SliceImageCount=4, RenderMode="骨骼灰度"),
        }
        if count is not None:
            configs["MPR"] = dict(SliceImageCount=count, WindowPresets=["骨窗"])
        output = root / name
        request = Request(
            str(root / "dicom"), str(output), slice_part=SlicePartEnum(part),
            cache_dir=str(root / "cache"), scan_thickness=1.3, is_broad_tag=broad,
            plane_configs=[PlaneConfig.from_dict(dict(
                Plane="横状位", SliceType=k, FillPercent=fill, **configs[k],
            )) for k in kinds],
        )
        pipeline = _pipeline(enabled=False)
        if broad_model_id is not None:
            rule = pipeline.config.slice_part_config["slice_parts"][part]["model_rules"]["CT"][0]
            rule["broad_model"] = {"model_id": broad_model_id}
        result = pipeline.run(request)
        if broad_model_id is None:
            assert len(calls) == 1
        else:
            assert calls == ([955, broad_model_id] if broad else [955])
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        if missing:
            assert not result.success and not report["Success"] and report["PlaneList"] == []
            return
        assert result.success, result.errors
        assert report["Success"]
        frames = {}
        for path in output.rglob("*.dcm"):
            ds = pydicom.dcmread(path)
            assert ds.Laterality == ("L" if part.startswith("左") else "R")
            frames[str(path.relative_to(output))] = ds
        return frames
    return run


@pytest.mark.parametrize("part", ["左手", "右手", "左足", "右足"])
def test_hand_wrist_first_and_foot_toes_first_in_final_dicom(tmp_path, monkeypatch, part):
    run = _case(tmp_path, monkeypatch, part)
    frames = run("both", ["MPR", "VRT"])
    mpr = sorted((ds for path, ds in frames.items()
                  if ds.Modality == "CT" and Path(path).stem.isdigit()), key=lambda ds: int(ds.InstanceNumber))
    assert len(mpr) > 30
    assert sum(path.endswith("Localizer.dcm") for path in frames) == 2
    assert "hand_foot_frame" in mpr[0].DerivationDescription
    z = np.array([float(ds.ImagePositionPatient[2]) for ds in mpr])
    foot = part.endswith("足")
    np.testing.assert_allclose(np.diff(z), 3 if foot else -3, atol=1e-4)
    peaks = np.array([ds.pixel_array.max() * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
                      for ds in mpr])
    # 脚尖或手指端高密度，腕或足跟端低密度；不能只翻转编号或位置标签。
    if not foot:
        peaks = peaks[::-1]
    assert peaks[:12].max() > 1100 and 650 < peaks[-8:].max() < 800
    preview, = (ds for path, ds in frames.items() if path.endswith("VRT.dcm"))
    assert preview.NumberOfFrames == 4 and preview.pixel_array.max() > 0



@pytest.mark.parametrize(("part", "fill"), [("左手", 0), ("右足", 0), ("右足", 80)])
def test_storage_axis_permutation_preserves_axial_dicom_sampling(tmp_path, monkeypatch, part, fill):
    seg = _bones(part)
    if part.endswith("足"):
        # 层厚轴落在足的标准横切面内，另外两条源轴均有 0.85 mm 的采样。
        seg.SetSpacing((0.85, 2.5, 0.85))

    def reconstruct(name, image):
        run = _case(tmp_path / name, monkeypatch, part, seg=image)
        frames = run("out", ["MPR"], fill=fill)
        localizer, = (ds for path, ds in frames.items() if path.endswith("Localizer.dcm"))
        slices = {int(ds.InstanceNumber): ds for path, ds in frames.items() if Path(path).stem.isdigit()}
        return slices, localizer

    original, original_localizer = reconstruct("original", seg)
    reordered, reordered_localizer = reconstruct("reordered", sitk.DICOMOrient(seg, "LPS"))
    # 斜轴写回 NIfTI 后可能有单灰阶舍入差，排层线不能因为跨过整数采样边界改变亮度。
    np.testing.assert_allclose(
        original_localizer.pixel_array.astype(float), reordered_localizer.pixel_array, rtol=0, atol=1,
    )
    assert original.keys() == reordered.keys()
    for index, a in original.items():
        b = reordered[index]
        assert (a.Rows, a.Columns) == (b.Rows, b.Columns)
        for tag in ("PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient", "SliceThickness"):
            np.testing.assert_allclose(np.asarray(a[tag].value, float), np.asarray(b[tag].value, float), atol=2e-5)
        np.testing.assert_allclose(a.pixel_array.astype(float), b.pixel_array, atol=1)
    if fill == 0:
        # 手的标准切面接近两个细轴；斜摆足也应保留 CT 原有的细网格。
        expected = (0.8, 0.9) if part.endswith("手") else (0.85, 0.85)
        np.testing.assert_allclose(original[1].PixelSpacing, expected, atol=0.02)


def test_left_foot_broad_labels_and_extra_tibia_keep_the_same_requested_dicom(tmp_path, monkeypatch):
    run = _case(tmp_path, monkeypatch, "左足", broad_model_id=12345)
    foot = run("foot", ["MPR", "VRT"], count=8)
    extr = run("extr", ["MPR", "VRT"], count=8, broad=True)
    assert foot.keys() == extr.keys()
    assert len(foot) == 8 + 4 + 1 + 2  # MPR、VRT 正式片、多帧预览和两张定位图。
    for name, ds in foot.items():
        np.testing.assert_array_equal(ds.pixel_array, extr[name].pixel_array)
        assert ds.SOPInstanceUID != extr[name].SOPInstanceUID


def test_missing_toes_returns_empty_failure_report(tmp_path, monkeypatch):
    _case(tmp_path, monkeypatch, "左足", missing=True)("bad", ["MPR", "VRT"])


def test_foot_fixed_count_keeps_toe_first_order(tmp_path, monkeypatch):
    frames = _case(tmp_path, monkeypatch, "右足")("fixed", ["MPR"], count=24)
    slices = sorted((ds for name, ds in frames.items() if Path(name).stem.isdigit()),
                    key=lambda ds: int(ds.InstanceNumber))
    assert len(slices) == 24
    positions = [float(ds.ImagePositionPatient[2]) for ds in slices]
    np.testing.assert_allclose(np.diff(positions), float(slices[0].SliceThickness), atol=1e-4)
    assert max(ds.pixel_array.max() for ds in slices[:6]) > max(ds.pixel_array.max() for ds in slices[-4:])


def test_hand_mixed_and_single_reuse_segmentation_and_keep_localizers(tmp_path, monkeypatch):
    run = _case(tmp_path, monkeypatch, "左手")
    mixed = run("mixed", ["MPR", "VRT"])
    for kind in ("MPR", "VRT"):
        single = run(kind, [kind])
        for name, ds in single.items():
            # 同状位混排时第二个目录有数字后缀，按窗位及文件名核对。
            match, = (image for path, image in mixed.items() if Path(path).parts[1:] == Path(name).parts[1:])
            np.testing.assert_array_equal(ds.pixel_array, match.pixel_array)
    smaller = run("smaller", ["MPR", "VRT"], fill=50)
    for name, ds in mixed.items():
        if name.endswith("Localizer.dcm"):
            np.testing.assert_array_equal(ds.pixel_array, smaller[name].pixel_array)


@pytest.mark.parametrize("part", ["左足", "右足"])
def test_staggered_feet_reach_mixed_delivery_with_toes_first(tmp_path, monkeypatch, part):
    run = _case(tmp_path, monkeypatch, part, staggered_feet=True)
    frames = run("staggered", ["MPR", "VRT"])
    mpr = sorted((ds for name, ds in frames.items() if ds.Modality == "CT" and Path(name).stem.isdigit()),
                 key=lambda ds: int(ds.InstanceNumber))
    positions = [float(ds.ImagePositionPatient[2]) for ds in mpr]
    np.testing.assert_allclose(np.diff(positions), 3, atol=1e-4)
    peaks = [ds.pixel_array.max() * float(ds.RescaleSlope) + float(ds.RescaleIntercept) for ds in mpr]
    assert max(peaks[:12]) > 1100 and 650 < max(peaks[-8:]) < 800
    preview, = (ds for name, ds in frames.items() if name.endswith("VRT.dcm"))
    assert preview.NumberOfFrames == 4 and preview.pixel_array.max() > 0


@pytest.mark.parametrize(("condition", "kind"), [("heel_contact", "VRT"), ("missing_left", "MPR")])
def test_uncertain_feet_cannot_deliver_a_laterality(tmp_path, condition, kind):
    # 两侧各自保留足跟、跖骨、趾骨。只改连接两足的软组织或缓存标签，
    # 由实际阶段读取两份图，核对失败报告和输出目录。
    foot = sitk.GetArrayFromImage(_bones("左足"))
    foot[79:][foot[79:] == 2] = 0
    foot[:84][foot[:84] == 1] = 0
    foot[84:99, 15:29, 14:77] = 1
    gap = 70 if condition == "heel_contact" else 110
    shape = (*foot.shape[:2], foot.shape[2] + gap)
    labels = np.zeros(shape, np.uint8)
    tissue = np.full(shape, -1000, np.int16)
    for offset in (0, gap):
        labels[:, :, offset:offset+foot.shape[2]] += foot
        tissue[1:120, 5:42, offset+14:offset+78] = 30
    if condition == "heel_contact":
        tissue[80:120, 5:42, 76:85] = 30
    tissue[labels != 0] = 800
    if condition == "missing_left":
        labels[:, :, gap:] = 0
    root = _prepare_series(tmp_path, "A", sitk.GetImageFromArray(tissue))
    cache = root / "cache"
    seg = cache / "955" / "segmentation"
    seg.mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(labels), str(seg / "seg.nii.gz"))
    names = dict(zip(HAND_FOOT_LABELS["左足"], (1, 2, 3)))
    (seg / "dataset.json").write_text(json.dumps({"labels": {"background": 0, **names}}))
    output = root / "out"
    options = (dict(SliceImageCount=4, RenderMode="骨骼灰度") if kind == "VRT"
               else dict(SliceSpacing=3, SliceThickness=3, WindowPresets=["骨窗"]))
    request = Request(
        str(root / "dicom"), str(output), slice_part=SlicePartEnum("左足"),
        cache_dir=str(cache), scan_thickness=1,
        plane_configs=[PlaneConfig.from_dict(dict(Plane="横状位", SliceType=kind, **options))],
    )
    response = _pipeline(enabled=False).run(request)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert not response.success and report["Success"] is False
    assert "侧" in report["Message"]
    assert report["PlaneList"] == [] and not list(output.rglob("*.dcm"))
