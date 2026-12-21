"""原图逐层解码、合层、取景与 DICOM 交付。"""

from functools import lru_cache

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, MRImageStorage, SecondaryCaptureImageStorage
from pydicom.valuerep import format_number_as_ds
from scipy.ndimage import affine_transform, zoom
import SimpleITK as sitk

from src.utils import is_debug_file_enabled
from src.reconstruction.dicom import _INHERITED_TAGS, _set_windowed_pixel_metadata, new_uid
from src.reconstruction.localizer_orientation import annotate_localizer
from src.reconstruction.windowing import unique_window_presets, window_pixels


def _decode(header):
    """同图各层可能有不同斜率和截距，合并前转换。压缩传输语法可由 GDCM 解码。"""
    try:
        pixels = pydicom.pixels.pixel_array(header.filename)
    except (RuntimeError, NotImplementedError):
        image = sitk.ReadImage(str(header.filename), sitk.sitkFloat64)
        values = sitk.GetArrayFromImage(image).reshape(header.Rows, header.Columns)
        if "PixelPaddingValue" in header:
            slope, intercept = float(header.get("RescaleSlope", 1)), float(header.get("RescaleIntercept", 0))
            lo, hi = sorted(((v * slope + intercept) for v in (
                header.PixelPaddingValue, header.get("PixelPaddingRangeLimit", header.PixelPaddingValue)
            )))
            values[(values >= lo) & (values <= hi)] = np.nan
        return values
    values = pixels.astype(np.float64) * float(header.get("RescaleSlope", 1))
    values += float(header.get("RescaleIntercept", 0))
    if "PixelPaddingValue" in header:
        lo, hi = sorted((header.PixelPaddingValue, header.get("PixelPaddingRangeLimit", header.PixelPaddingValue)))
        values[(pixels >= lo) & (pixels <= hi)] = np.nan
    return values


def _average(read, weights):
    """无源像素不占权重，全部无源留给窗化时显示为黑色。"""
    if len(weights) == 1:
        return read(weights[0][0])
    total = norm = 0.
    for index, weight in weights:
        values = read(index)
        valid = np.isfinite(values)
        total = total + np.where(valid, values * weight, 0.)
        norm = norm + valid * weight
    return np.divide(total, norm, out=np.full_like(total, np.nan), where=norm > 0)


def _interpolate_valid(values, transform, *args, **kwargs):
    """线性插值时排除背景。即使邻居权重为零，直接计算 NaN × 0 也会污染有效像素。"""
    valid = np.isfinite(values)
    if valid.all():
        return transform(values, *args, order=1, **kwargs)
    total = transform(np.where(valid, values, 0.), *args, order=1, **kwargs)
    norm = transform(valid.astype(float), *args, order=1, **kwargs)
    return np.divide(total, norm, out=np.full_like(total, np.nan), where=norm > 0)


def _ds(values):
    return [format_number_as_ds(float(value)) for value in values]


def _template(source, frame):
    """只继承患者、检查和必要模态属性，派生图像重建像素、空间及来源标签。"""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    for tag in _INHERITED_TAGS:
        number = int(tag.replace("|", ""), 16)
        if number in source and tag != "0008|0005":
            ds.add(source[number])
    ds.SpecificCharacterSet = "ISO_IR 192"
    ds.StudyInstanceUID = source.StudyInstanceUID
    ds.FrameOfReferenceUID = frame
    ds.Modality = source.Modality
    ds.SOPClassUID = {"CT": CTImageStorage, "MR": MRImageStorage}.get(ds.Modality, SecondaryCaptureImageStorage)
    if ds.SOPClassUID == SecondaryCaptureImageStorage:
        ds.ConversionType = "SYN"
    for name in ("Laterality", "ImageLaterality", "PatientPosition", "PositionReferenceIndicator",
                 "ScanningSequence", "SequenceVariant", "ScanOptions", "MRAcquisitionType",
                 "RepetitionTime", "EchoTime", "EchoTrainLength", "MagneticFieldStrength", "KVP"):
        if name in source:
            setattr(ds, name, source.get(name))
    ds.Manufacturer = "AutoPrintFilm"
    ds.PhotometricInterpretation = source.PhotometricInterpretation
    ds.SamplesPerPixel = 1
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    return ds


def _write(path, source, frame, series, window, pixels, position, axes, spacing, refs, *, plan=None, index=1):
    """pydicom 串行写出未压缩派生片，临时文件完整后原子替换。"""
    ds = _template(source, frame)
    ds.SeriesInstanceUID, ds.SOPInstanceUID = series, new_uid()
    ds.InstanceNumber = index
    ds.SeriesNumber = source.get("SeriesNumber", 1)
    ds.ImageOrientationPatient = _ds(np.ravel(axes))
    ds.ImagePositionPatient = _ds(position)
    ds.PixelSpacing = _ds(spacing)
    ds.SourceImageSequence = []
    for header in refs:
        ref = Dataset()
        ref.ReferencedSOPClassUID = header.SOPClassUID
        ref.ReferencedSOPInstanceUID = header.SOPInstanceUID
        ds.SourceImageSequence.append(ref)
    ds.ImageType = ["DERIVED", "SECONDARY", "LOCALIZER" if plan is None else "OTHER"]
    ds.SeriesDescription = (("Localizer" if plan is None else "ORIGINAL") + "-" + window.name)[:64]
    if plan is not None:
        ds.SliceThickness, ds.SpacingBetweenSlices = _ds([plan["slice_thickness"], plan["slice_spacing"]])
        ds.DerivationDescription = f"Original plane, {len(ds.SourceImageSequence)} source images, weighted mean"
    else:
        ds.DerivationDescription = "Central orthogonal section with slice centers"
    unit = source.get("RescaleType") or ("HU" if ds.Modality == "CT" else "US")
    _set_windowed_pixel_metadata(ds, window, rescale_type=unit if plan else "US")
    ds.Rows, ds.Columns = pixels.shape
    ds.PixelData = pixels.astype("<u2", copy=False).tobytes()
    temporary = path.with_suffix(".tmp")
    try:
        ds.save_as(temporary, enforce_file_format=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _localizer(stack, profiles, plan):
    """由原图中央行组成正交截面，保持原图视野，线的位置按实际中心投影。"""
    first = stack.headers[0]
    right = np.asarray(first.ImageOrientationPatient[:3], float)
    down = np.asarray(first.ImageOrientationPatient[3:], float)
    dy, dx = map(float, first.PixelSpacing)
    position = np.asarray(first.ImagePositionPatient) + down * (first.Rows // 2) * dy
    rows = len(profiles)
    # 源首末像素保持原来的物理位置，超出这一范围的成片中心单独扩展画布。
    target = min(dx, 1., plan["slice_spacing"] / 2)
    height = max(rows, 1 + int(np.ceil(stack.positions[-1] / target)))
    dz = stack.positions[-1] / (height - 1) if height > 1 else target
    centers = [item["center_mm"] for item in plan["slices"]]
    before = max(0, int(np.ceil(-centers[0] / dz)))
    after = max(0, int(np.ceil((centers[-1] - stack.positions[-1]) / dz)))
    if before + height + after > 65535:
        raise ValueError("原图定位图高度超过 DICOM 矩阵范围")
    if height > rows:
        profiles = _interpolate_valid(profiles, zoom, (height / rows, 1))
    if before or after:
        profiles = np.pad(profiles, ((before, after), (0, 0)), constant_values=np.nan)
        position -= stack.direction * (before * dz)
    alpha = np.zeros((len(profiles), 1))
    for center in centers:
        # 仅消除浮点舍入对首尾索引的影响。定位线投影与正式片使用同一中心。
        y = np.clip(before + center / dz, 0, len(profiles) - 1)
        for row in {int(np.floor(y)), int(np.ceil(y))}:
            alpha[row, 0] = max(alpha[row, 0], 1. - abs(y - row))
    return profiles, alpha, position, [right, stack.direction], (dz, dx)


def render_original(stack, plans, presets, root):
    """按计划逐张输出。仅保留最近源片与定位图中央行，多窗共用同一份合层像素。"""
    first = stack.headers[0]
    frame = first.get("FrameOfReferenceUID") or new_uid()
    axes = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
    origin = np.asarray(first.ImagePositionPatient, float)
    spacing = np.asarray(first.PixelSpacing, float)
    profiles = np.empty((len(stack.headers), first.Columns), dtype=float)
    captured = set()

    @lru_cache(maxsize=8)
    def read(index):
        values = _decode(stack.headers[index])
        profiles[index] = values[first.Rows // 2]
        captured.add(index)
        return values

    inverse = first.PhotometricInterpretation == "MONOCHROME1"
    black = np.inf if inverse else -np.inf
    white = 0 if inverse else 65535
    for plan in plans:
        windows = unique_window_presets(plan["window_presets"], presets)
        directories = {w.name: root / plan["output_plane"] / w.name for w in windows}
        series = {w.name: new_uid() for w in windows}
        for directory in directories.values():
            directory.mkdir(parents=True, exist_ok=True)
        scale = 1 + (plan["fill_percent"] or 0) / 100
        offset = (np.array([first.Rows, first.Columns]) - 1) * (1 - 1 / scale) / 2
        # 数组按行、列索引，DICOM 方向余弦按列增量、行增量排列。
        shift = (offset * spacing)[::-1] @ axes
        for item in plan["slices"]:
            pixels = _average(read, item["weights"])
            if scale != 1:
                pixels = _interpolate_valid(pixels, affine_transform, np.eye(2) / scale, offset=offset)
            refs = [stack.headers[i] for i, _ in item["weights"]]
            # 保留源片在平面内的实际位移，法向坐标由计划中心给出。
            base = np.average([ds.ImagePositionPatient for ds in refs], axis=0,
                              weights=[weight for _, weight in item["weights"]])
            position = base + stack.direction * (item["center_mm"] - (base - origin) @ stack.direction) + shift
            for window in windows:
                gray = window_pixels(np.where(np.isnan(pixels), black, pixels), window)
                _write(directories[window.name] / f"{item['index']}.dcm", first, frame,
                       series[window.name], window, gray, position, axes, spacing / scale, refs,
                       plan=plan, index=item["index"])
        for i in range(len(stack.headers)):
            if i not in captured:
                read(i)
        background, alpha, position, directions, grid = _localizer(stack, profiles, plan)
        for window in windows:
            gray = window_pixels(np.where(np.isnan(background), black, background), window)
            if is_debug_file_enabled():
                from src.stages.stage_reconstruction import ReconstructionStage
                image = sitk.GetImageFromArray(65535 - gray if inverse else gray)
                image.SetSpacing(grid[::-1])
                ReconstructionStage._write_debug_localizer_png(
                    windowed_background=image, line_alpha=np.broadcast_to(alpha, gray.shape),
                    output_path=directories[window.name] / "Localizer.png",
                    orientation="\\".join(_ds(np.ravel(directions))),
                )
            gray = np.rint(gray * (1 - alpha) + white * alpha).astype(np.uint16)
            if inverse:
                gray = 65535 - gray
            gray = annotate_localizer(gray, "\\".join(_ds(np.ravel(directions))), grid[::-1])
            _write(directories[window.name] / "Localizer.dcm", first, frame, new_uid(), window,
                   65535 - gray if inverse else gray, position, directions, grid, stack.headers)
        yield {
            "plan_id": plan["plan_id"], "config_id": plan["config_id"], "slice_type": "ORIGINAL",
            "geometry_type": plan["geometry_type"], "plane": plan["output_plane"], "source_plane": plan["plane"],
            "display_frame_uid": frame, "source_side": first.get("Laterality", ""),
            "slice_count": len(plan["slices"]), "image_count": len(plan["slices"]) * len(windows),
            "slice_thickness": plan["slice_thickness"], "slice_spacing": plan["slice_spacing"],
            "window_outputs": {name: str(path) for name, path in directories.items()},
        }
