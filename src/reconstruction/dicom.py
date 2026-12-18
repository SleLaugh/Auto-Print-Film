"""使用 SimpleITK/GDCM 写出重建后的 CT DICOM。"""

import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.valuerep import format_number_as_ds

from src.models import WindowPreset
from src.reconstruction.localizer_orientation import (
    MIN_LABELED_SIDE, annotate_localizer, edge_labels, standard_view_edges,
)
from src.reconstruction.windowing import apply_window_to_image


_UID_ROOT = "1.2.826.0.1.3680043.2.1125"
_DERIVED_CHARACTER_SET = "ISO_IR 192"

# SimpleITK 的 DICOM 写出由 GDCM 原生库完成。不同窗位可以并行准备图像，
# 但同一进程内并发创建和执行 GDCM 写入器可能触发原生内存重复释放，因此
# CT 成片与定位图必须共用这一把进程内锁。
_GDCM_WRITE_LOCK = threading.Lock()

# 可从原始序列继承的患者/检查级标签。序列 UID、实例 UID、实例编号以及
# 像素/几何标签不在这里，它们必须由派生序列重新生成或按新切片写入。
_INHERITED_TAGS = (
    "0008|0005",  # Specific Character Set
    "0008|0020",  # Study Date
    "0008|0022",  # Acquisition Date
    "0008|0030",  # Study Time
    "0008|0032",  # Acquisition Time
    "0008|0050",  # Accession Number
    "0008|0080",  # Institution Name
    "0008|0081",  # Institution Address
    "0008|0090",  # Referring Physician Name
    "0008|1030",  # Study Description
    "0008|1070",  # Operators' Name
    "0010|0010",  # Patient Name
    "0010|0020",  # Patient ID
    "0010|0030",  # Patient Birth Date
    "0010|0040",  # Patient Sex
    "0010|1000",  # Other Patient IDs
    "0010|1010",  # Patient Age
    "0018|0015",  # Body Part Examined
    "0018|1030",  # Protocol Name
    "0020|0010",  # Study ID
    "0020|0052",  # Frame of Reference UID
)

_DICOM_CHARSET_CODECS = {
    "GB18030": "gb18030",
    "GBK": "gbk",
    "ISO 2022 IR 58": "gb2312",
    "ISO_IR 192": "utf-8",
    "ISO_IR 100": "latin-1",
    "ISO_IR 6": "ascii",
}


def target_laterality(slice_part: str | None) -> str:
    """按已选侧部位的左右前缀给派生图标侧；整体部位留空。"""
    return {"左": "L", "右": "R"}.get((slice_part or "")[:1], "")


@dataclass(frozen=True)
class AnatomicalDisplayFrame:
    """在写盘边界把源 LPS 位置和方向刚性映射到部位标准 LR/AP/SI 坐标。"""

    axes: np.ndarray
    origin: np.ndarray
    uid: str
    orientation_method: str = ""
    axial_fallback: bool = False

    @classmethod
    def from_plan(cls, plan, *, uid=None):
        frame = plan.get("display_anatomical_frame")
        if frame is None:
            return None

        def vector(key):
            return np.array([frame[key][axis] for axis in "xyz"], dtype=float)

        axes = np.array([vector(name) for name in (
            "left_right_axis", "anterior_posterior_axis", "superior_inferior_axis",
        )])
        origin = vector("origin")
        if (not np.all(np.isfinite(origin))
                or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0)
                or np.linalg.det(axes) < 0):
            raise ValueError("部位显示坐标必须有有限的原点和右手正交三轴")
        return cls(axes, origin, uid if uid is not None else new_uid(),
                   frame.get("method", ""), frame.get("axial_fallback", False))

    def map_plane(self, position, row, column):
        """首像素减去部位原点后投影；行列为自由向量，只做旋转。"""
        return self.axes @ (position - self.origin), self.axes @ row, self.axes @ column

    def derivation(self):
        note = ""
        if self.orientation_method in {
            "shoulder_scapular_body_fallback", "shoulder_patient_axes_fallback", "long_bone_shaft_patient_posterior",
            "paired_bone_shaft", "hand_foot_frame", "limb_group_frame",
        }:
            note = f"Approximate orientation: {self.orientation_method}. "
        if self.axial_fallback:
            note += "Axial MPR uses display superior axis. "
        return (
            f"{note}"
            "Rigid anatomical display frame (left, posterior, superior). "
            f"Source LPS origin mm: {_format_point(self.origin)}. "
            "Axes in source LPS: " + "; ".join(_format_point(axis) for axis in self.axes)
        )

    def localizer_metadata(self, metadata):
        """将冻结的定位平面与成片置于同一帧，保留背景投影本身的派生说明。"""
        orientation = np.array(metadata["0020|0037"].split("\\"), dtype=float)
        position, row, column = self.map_plane(
            np.array(metadata["0020|0032"].split("\\"), dtype=float),
            orientation[:3], orientation[3:],
        )
        return {
            **metadata,
            "0020|0052": self.uid,
            "0020|0032": _format_point(position),
            "0020|0037": _format_point((*row, *column)),
            "0020|1041": _format_number(position @ np.cross(row, column)),
            "0008|2111": (metadata.get("0008|2111", "") + " " + self.derivation()).strip(),
        }


def read_source_dicom_metadata(source: str | Path) -> Dict[str, str]:
    """读取原始序列的患者/检查级标签，供派生 DICOM 继承。"""

    source_path = Path(source)
    if source_path.is_file():
        candidate = source_path
    elif source_path.is_dir():
        candidate = _first_dicom_file(source_path)
    else:
        return {}
    if candidate is None:
        return {}

    reader = sitk.ImageFileReader()
    reader.LoadPrivateTagsOn()
    reader.SetFileName(str(candidate))
    try:
        reader.ReadImageInformation()
    except RuntimeError:
        return {}

    metadata: Dict[str, str] = {}
    for tag in _INHERITED_TAGS + ("0020|000d",):
        if reader.HasMetaDataKey(tag):
            value = reader.GetMetaData(tag).strip()
            if value:
                metadata[tag] = value
    return metadata


def _first_dicom_file(directory: Path) -> Path | None:
    """按 SimpleITK 的序列排序规则优先选择一个原始 DICOM 文件。"""

    try:
        names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory))
    except RuntimeError:
        names = ()
    if names:
        return Path(names[0])

    # 某些输入目录只有一个文件且 GDCM 未识别为序列，递归兜底查找。
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            return path
    return None


def new_uid() -> str:
    """生成长度合法的 DICOM UID。"""

    suffix = uuid.uuid4().int % (10 ** 30)
    return f"{_UID_ROOT}.{suffix}"


def _execute_gdcm_write(image: sitk.Image, output_path: Path) -> None:
    """串行执行一次 GDCM 写盘，并在释放锁前销毁原生写入器。"""

    with _GDCM_WRITE_LOCK:
        writer = sitk.ImageFileWriter()
        try:
            writer.SetFileName(str(output_path))
            writer.KeepOriginalImageUIDOn()
            writer.Execute(image)
        finally:
            # SWIG 包装对象的析构也属于 GDCM 生命周期；显式在锁内释放，避免
            # 下一个窗位开始写入时上一个原生写入器仍在销毁。
            del writer


def write_ct_dicom(
    image: sitk.Image,
    output_path: Path,
    plan: Dict[str, Any],
    planned_slice: Dict[str, Any],
    window: WindowPreset,
    series_uid: str,
    study_uid: str,
    total_slices: int,
    source_metadata: Dict[str, str] | None = None,
    display_frame: AnatomicalDisplayFrame | None = None,
) -> None:
    """按实际窗宽窗位生成派生显示 CT，像素与标签使用同一组参数。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    first_pixel = image.GetOrigin()
    # 直接窗化重建后的浮点 HU，不先取整为整数 HU。16 位灰度用于存储，
    # 写盘后补入 Rescale 与实际窗口，查看器显示仍由调用方的窗宽窗位决定。
    image_2d = _extract_2d_image(apply_window_to_image(image, window))
    output_spacing = planned_slice.get("framing", {}).get(
        "output_spacing_mm", plan["output_spacing_mm"]
    )
    image_2d.SetSpacing((
        float(output_spacing["x"]),
        float(output_spacing["y"]),
    ))

    inherited_metadata = source_metadata or {}
    specific_character_set = str(inherited_metadata.get("0008|0005", ""))
    for tag, value in inherited_metadata.items():
        if tag in _INHERITED_TAGS and tag != "0008|0005":
            image_2d.SetMetaData(
                tag,
                normalize_dicom_text(value, specific_character_set),
            )
    # GDCM 接收的是 Python Unicode 文本，派生文件统一声明 UTF-8，避免继承
    # GB18030 声明后实际仍写出 UTF-8 字节，导致标准 DICOM 读取器解码乱码。
    image_2d.SetMetaData("0008|0005", _DERIVED_CHARACTER_SET)

    plan_id = str(plan.get("plan_id", "plan"))
    plane = str(plan.get("plane", ""))
    group_name = str(plan.get("group_name", ""))
    if group_name == "whole_range":
        group_name = "整切"
    elif group_name == "interspace":
        group_name = "区间切"
    index = int(planned_slice["index"])
    center = planned_slice["center"]
    normal = _normalize(planned_slice["normal"])
    row_dir = _normalize(planned_slice["row_dir"])
    col_dir = _normalize(planned_slice["col_dir"])
    if "framing" in planned_slice:
        # 使用实际成片方向；CPR 展开图的方向可能不同于规划参考平面。
        direction = image.GetDirection()
        row_dir = (direction[0], direction[3], direction[6])
        col_dir = (direction[1], direction[4], direction[7])
        normal = (
            row_dir[1] * col_dir[2] - row_dir[2] * col_dir[1],
            row_dir[2] * col_dir[0] - row_dir[0] * col_dir[2],
            row_dir[0] * col_dir[1] - row_dir[1] * col_dir[0],
        )
        # 同一平面任一点的法向投影相同，避免 SliceLocation 沿用旧中心/法向。
        center = dict(zip("xyz", first_pixel))

    slice_location = _dot(center, normal)
    if display_frame is not None:
        first_pixel, row_dir, col_dir = display_frame.map_plane(first_pixel, row_dir, col_dir)
        slice_location = first_pixel @ np.cross(row_dir, col_dir)
        image_2d.SetMetaData("0020|0052", display_frame.uid)
        image_2d.SetMetaData("0008|2111", display_frame.derivation())
    side = target_laterality(plan.get("slice_part"))
    part_prefix = f"{plan['slice_part']}-" if side else ""
    image_2d.SetMetaData("0008|0016", "1.2.840.10008.5.1.4.1.1.2")
    image_2d.SetMetaData("0008|0018", new_uid())
    image_2d.SetMetaData("0008|0008", "DERIVED\\SECONDARY")
    image_2d.SetMetaData("0008|0060", "CT")
    image_2d.SetMetaData(
        "0008|103e",
        f"{part_prefix}{plane}-{window.name}-W{window.window_width}-C{window.window_center}-"
        f"{group_name}_{index}_{total_slices}",
    )
    image_2d.SetMetaData("0020|000d", study_uid)
    if side:
        image_2d.SetMetaData("0020|0060", side)
    image_2d.SetMetaData("0020|000e", series_uid)
    image_2d.SetMetaData("0020|0013", str(index))
    image_2d.SetMetaData("0020|0032", _format_point(first_pixel))
    image_2d.SetMetaData(
        "0020|0037",
        "\\".join(_format_number(value) for value in (*row_dir, *col_dir)),
    )
    image_2d.SetMetaData("0018|0050", _format_number(plan["slice_thickness"]))
    image_2d.SetMetaData("0018|0088", _format_number(plan["slice_spacing"]))
    image_2d.SetMetaData(
        "0028|0030",
        f"{_format_number(output_spacing['y'])}\\{_format_number(output_spacing['x'])}",
    )
    _set_window_metadata(image_2d, window)
    image_2d.SetMetaData("0028|1052", "0")
    image_2d.SetMetaData("0028|1053", "1")
    image_2d.SetMetaData("0028|1054", "HU")
    image_2d.SetMetaData("0028|0002", "1")
    image_2d.SetMetaData("0028|0004", "MONOCHROME2")
    image_2d.SetMetaData("0028|0100", "16")
    image_2d.SetMetaData("0028|0101", "16")
    image_2d.SetMetaData("0028|0102", "15")
    image_2d.SetMetaData("0028|0103", "0")
    image_2d.SetMetaData("0020|1041", _format_number(slice_location))
    image_2d.SetMetaData("0020|4000", plan_id)

    gdcm_temporary_path = _temporary_dicom_path(output_path, "gdcm")
    try:
        # GDCM、pydicom 标签校正全部在同目录临时文件完成，只有所有步骤成功
        # 后才原子替换正式文件，异常时不会遗留层厚/层间距错误的半成品。
        _execute_gdcm_write(image_2d, gdcm_temporary_path)
        _restore_planned_slice_geometry_tags(
            gdcm_temporary_path,
            slice_thickness=plan["slice_thickness"],
            slice_spacing=plan["slice_spacing"],
            window=window,
        )
        gdcm_temporary_path.replace(output_path)
    finally:
        if gdcm_temporary_path.exists():
            gdcm_temporary_path.unlink()


def _restore_planned_slice_geometry_tags(
    output_path: Path,
    *,
    slice_thickness: Any,
    slice_spacing: Any,
    window: WindowPreset | None = None,
) -> None:
    """
    在 GDCM 写出后恢复计划层厚、层间距及按实际窗口显示的像素转换关系。

    SimpleITK/GDCM 写二维 DICOM 时可能根据二维图像默认几何覆盖已经设置的
    ``SliceThickness`` 和 ``SpacingBetweenSlices``。Rescale 也必须在此时写入，
    避免 GDCM 对已窗化的灰度再次反向缩放；校正后原子替换待发布结果。
    """

    dataset = pydicom.dcmread(str(output_path))
    dataset.SliceThickness = _format_number(slice_thickness)
    dataset.SpacingBetweenSlices = _format_number(slice_spacing)
    if window is not None:
        _set_windowed_pixel_metadata(dataset, window, rescale_type="HU")
    temporary_path = _temporary_dicom_path(output_path, "pydicom")
    try:
        dataset.save_as(str(temporary_path), enforce_file_format=True)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _restore_localizer_geometry_tags(
    output_path: Path,
    geometry_metadata: Dict[str, str],
    window: WindowPreset,
) -> None:
    """恢复三维几何，并将定位图显示灰度映射到实际窗口的数值范围。"""

    dataset = pydicom.dcmread(str(output_path))
    position = geometry_metadata.get("0020|0032")
    orientation = geometry_metadata.get("0020|0037")
    if position:
        dataset.ImagePositionPatient = [
            float(value) for value in position.split("\\")
        ]
    if orientation:
        dataset.ImageOrientationPatient = [
            float(value) for value in orientation.split("\\")
        ]
    # 曲面定位背景只有二维参考网格；保留派生说明，避免被解释为普通冠状切面。
    stored_axes = np.asarray(dataset.ImageOrientationPatient, dtype=float).reshape(2, 3)
    stored_edges = edge_labels(*stored_axes)
    if min(dataset.Rows, dataset.Columns) < MIN_LABELED_SIDE:
        # 极小矩阵保留原始灰阶和间距，在阅片器序列名中直接展示标准阅片四向。
        view_edges, _ = standard_view_edges(stored_axes)
        suffix = f" [Std view top/right/bottom/left: {'/'.join(view_edges)}]"
        dataset.SeriesDescription = dataset.SeriesDescription[:64 - len(suffix)] + suffix
    edge_description = f"Stored pixel edges (top/right/bottom/left): {'/'.join(stored_edges)}."
    dataset.DerivationDescription = " ".join(filter(None, (geometry_metadata.get("0008|2111"), edge_description)))
    if "0020|1041" in geometry_metadata:
        dataset.SliceLocation = geometry_metadata["0020|1041"]
    # 定位图含合成定位线，不是定量 CT；背景与白线保留原有显示灰度。
    _set_windowed_pixel_metadata(dataset, window, rescale_type="US")
    temporary_path = _temporary_dicom_path(output_path, "pydicom")
    try:
        dataset.save_as(str(temporary_path), enforce_file_format=True)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _temporary_dicom_path(output_path: Path, stage: str) -> Path:
    """为一次 DICOM 写出步骤生成同目录、不可见且不重名的临时路径。"""

    return output_path.with_name(
        f".{output_path.stem}.{stage}.{uuid.uuid4().hex}.tmp.dcm"
    )


def write_localizer_dicom(
    image: sitk.Image,
    output_path: Path,
    window: WindowPreset,
    series_uid: str,
    study_uid: str,
    source_metadata: Dict[str, str] | None = None,
    geometry_metadata: Dict[str, str] | None = None,
    slice_part: str | None = None,
) -> None:
    """写出不参与正式切片编号的定位图 DICOM。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if geometry_metadata is None:
        geometry_metadata = {
            tag: image.GetMetaData(tag)
            for tag in ("0020|0032", "0020|0037", "0008|2111")
            if image.HasMetaDataKey(tag)
        }
    else:
        geometry_metadata = dict(geometry_metadata)
    missing_geometry_tags = [
        tag
        for tag in ("0020|0032", "0020|0037")
        if not str(geometry_metadata.get(tag, "")).strip()
    ]
    if missing_geometry_tags:
        raise ValueError(
            "Localizer 缺少必要空间标签: "
            + ", ".join(missing_geometry_tags)
        )
    reference = extract_localizer_plane(image)
    annotated = annotate_localizer(
        sitk.GetArrayViewFromImage(reference), geometry_metadata["0020|0037"], reference.GetSpacing(),
    )
    image_2d = sitk.GetImageFromArray(annotated)
    image_2d.CopyInformation(reference)
    for tag in reference.GetMetaDataKeys():
        image_2d.SetMetaData(tag, reference.GetMetaData(tag))
    inherited_metadata = source_metadata or {}
    specific_character_set = str(inherited_metadata.get("0008|0005", ""))
    for tag, value in inherited_metadata.items():
        if tag in _INHERITED_TAGS and tag != "0008|0005":
            image_2d.SetMetaData(
                tag,
                normalize_dicom_text(value, specific_character_set),
            )
    image_2d.SetMetaData("0008|0005", _DERIVED_CHARACTER_SET)

    image_2d.SetMetaData("0008|0016", "1.2.840.10008.5.1.4.1.1.2")
    image_2d.SetMetaData("0008|0018", new_uid())
    image_2d.SetMetaData("0008|0008", "DERIVED\\SECONDARY\\LOCALIZER")
    image_2d.SetMetaData("0008|0060", "CT")
    part_prefix = f"{slice_part}-" if target_laterality(slice_part) else ""
    image_2d.SetMetaData("0008|103e", f"{part_prefix}Localizer-{window.name}")
    image_2d.SetMetaData("0020|000d", study_uid)
    if side := target_laterality(slice_part):
        image_2d.SetMetaData("0020|0060", side)
    image_2d.SetMetaData("0020|000e", series_uid)
    image_2d.SetMetaData("0020|0013", "1")
    _set_window_metadata(image_2d, window)
    # 写盘阶段使用恒等变换，保证输入灰度字节不变；最终 Rescale 在写盘后补入。
    image_2d.SetMetaData("0028|1052", "0")
    image_2d.SetMetaData("0028|1053", "1")
    image_2d.SetMetaData("0028|1054", "US")
    image_2d.SetMetaData("0028|0002", "1")
    image_2d.SetMetaData("0028|0004", "MONOCHROME2")
    image_2d.SetMetaData("0028|0100", "16")
    image_2d.SetMetaData("0028|0101", "16")
    image_2d.SetMetaData("0028|0102", "15")
    image_2d.SetMetaData("0028|0103", "0")
    for tag, value in geometry_metadata.items():
        image_2d.SetMetaData(tag, value)

    gdcm_temporary_path = _temporary_dicom_path(output_path, "gdcm")
    try:
        # GDCM 会按二维图像内部轴重写方向；定位图必须保留曲面投影时
        # 计算出的三维 ImagePositionPatient/ImageOrientationPatient。
        _execute_gdcm_write(image_2d, gdcm_temporary_path)
        _restore_localizer_geometry_tags(
            gdcm_temporary_path,
            geometry_metadata,
            window,
        )
        gdcm_temporary_path.replace(output_path)
    finally:
        if gdcm_temporary_path.exists():
            gdcm_temporary_path.unlink()


def _set_window_metadata(image: sitk.Image, window: WindowPreset) -> None:
    """写入实际窗口，使用与显示灰度计算一致的线性公式。"""

    image.SetMetaData("0028|1050", format_number_as_ds(float(window.window_center)))
    image.SetMetaData("0028|1051", format_number_as_ds(float(window.window_width)))
    image.SetMetaData("0028|1056", "LINEAR_EXACT")


def _set_windowed_pixel_metadata(
    dataset: pydicom.dataset.Dataset,
    window: WindowPreset,
    *,
    rescale_type: str,
) -> None:
    """把存储灰度还原到窗口对应数值，保证真实窗位标签与显示一致。"""

    # 对存储灰度 g，先得到 x=g*W/65535+C-W/2，再按 W/C 显示，
    # 归一化亮度恰好是 g/65535。必须在 GDCM 写盘后设置这些标签。
    dataset.WindowCenter = format_number_as_ds(float(window.window_center))
    dataset.WindowWidth = format_number_as_ds(float(window.window_width))
    dataset.VOILUTFunction = "LINEAR_EXACT"
    dataset.RescaleSlope = format_number_as_ds(float(window.window_width) / 65535.0)
    dataset.RescaleIntercept = format_number_as_ds(
        float(window.window_center) - float(window.window_width) / 2.0
    )
    dataset.RescaleType = rescale_type


def _extract_2d_image(image: sitk.Image) -> sitk.Image:
    """把平面重建得到的单层三维图像压缩为可写 DICOM 的二维图像。"""

    if image.GetDimension() == 2:
        return sitk.Image(image)
    size = image.GetSize()
    if size[2] != 1:
        raise ValueError("plane_stack 输出图像必须只有一个 z 层")
    return sitk.Extract(image, [size[0], size[1], 0], [0, 0, 0])


def extract_localizer_plane(image: sitk.Image) -> sitk.Image:
    """从投影后的三维单层图像中移除唯一长度为 1 的轴。"""

    if image.GetDimension() == 2:
        return sitk.Image(image)
    size = list(image.GetSize())
    singleton_axes = [axis for axis, length in enumerate(size) if length == 1]
    if len(singleton_axes) != 1:
        raise ValueError("定位图投影必须且只能保留一个单体素轴")
    size[singleton_axes[0]] = 0
    return sitk.Extract(image, size, [0, 0, 0])


def normalize_dicom_text(value: Any, specific_character_set: str) -> str:
    """把含 surrogateescape 字节的 DICOM 文本恢复成合法 Unicode。"""

    text = str(value)
    if not any(0xD800 <= ord(character) <= 0xDFFF for character in text):
        return text

    # GDCM/SWIG 有时先按 UTF-8+surrogateescape 暴露 GB18030 原始字节。
    # 先无损恢复原始字节，再依据 (0008,0005) 指定的字符集重新解码。
    raw_value = text.encode("utf-8", errors="surrogateescape")
    charset = specific_character_set.strip().upper()
    codec = _DICOM_CHARSET_CODECS.get(charset, "utf-8")
    try:
        return raw_value.decode(codec)
    except (LookupError, UnicodeDecodeError):
        return raw_value.decode(codec, errors="replace")


def _normalize(value: Dict[str, float]) -> tuple[float, float, float]:
    """读取 x/y/z 方向字典并归一化为 DICOM 使用的单位向量。"""

    vector = (float(value["x"]), float(value["y"]), float(value["z"]))
    length = sum(component * component for component in vector) ** 0.5
    if length <= 0:
        raise ValueError("DICOM 方向向量长度不能为 0")
    return tuple(component / length for component in vector)


def _dot(point: Dict[str, float], vector: tuple[float, float, float]) -> float:
    """计算物理点在指定单位方向上的标量投影。"""

    return sum(float(point[axis]) * vector[index] for index, axis in enumerate(("x", "y", "z")))


def _format_point(point: Any) -> str:
    """把坐标序列格式化为 DICOM 多值字段使用的反斜杠分隔文本。"""

    return "\\".join(_format_number(value) for value in point)


def _format_number(value: Any) -> str:
    """以紧凑且稳定的形式格式化 DICOM 小数字符串值。"""

    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.8f}".rstrip("0").rstrip(".")
