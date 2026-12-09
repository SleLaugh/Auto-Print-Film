"""生成供 DICOM 查看器按帧翻看的 VRT 角度序列。"""

from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.misc import is_dicom
from pydicom.pixels import iter_pixels
from pydicom.tag import Tag
from pydicom.uid import (
    ImplicitVRLittleEndian,
    MultiFrameGrayscaleByteSecondaryCaptureImageStorage,
    generate_uid,
)
from pydicom.valuerep import format_number_as_ds

from src.reconstruction.dicom import AnatomicalDisplayFrame
from src.reconstruction.vrt import camera_axes
from src.reconstruction.vrt_localizer import localizer_axes


PREVIEW_PATH = Path("预览") / "VRT.dcm"


def projection_field_mm(plan, angle):
    """定位图使用轴端投影视野；旧计划中所有投影共用正式视野。"""
    return plan.get("localizer_field_mm", plan["field_mm"]) if angle is None else plan["field_mm"]


def has_formal_projection_geometry(plan):
    # 旧的正数占比系列也写过正式帧几何。新计划的所有档位都有独立画框中心。
    return "view_center_lps" in plan or bool(plan.get("fill_percent"))


def _dicom_decimal_vector(values):
    # DICOM DS 每项最多 16 个字符，写入与校验均以最终可表达的几何为准。
    result = [format_number_as_ds(float(v)) for v in values]
    # 十进制临界点进位时 pydicom 可能多写一位，重新格式化该舍入值可去掉多余的零。
    return [format_number_as_ds(float(v)) if len(v) > 16 else v for v in result]


def _pixel_spacing(field, rows, columns):
    return _dicom_decimal_vector(field / max(n - 1, 1) for n in (rows, columns))


def _projection_geometry(plan, angle, rows, columns, display_frame):
    # 投影参考平面经过旋转中心；单像素轴的唯一采样点位于中心。
    axes = localizer_axes(plan) if angle is None else camera_axes(plan, angle)
    across, down, _ = axes.T
    offset = (across * (columns > 1) + down * (rows > 1)) * (projection_field_mm(plan, angle) / 2)
    center = plan["center_lps"] if angle is None else plan.get("view_center_lps", plan["center_lps"])
    first_pixel = np.asarray(center) - offset
    if display_frame is not None:
        first_pixel, across, down = display_frame.map_plane(first_pixel, across, down)
    return _dicom_decimal_vector((*across, *down)), _dicom_decimal_vector(first_pixel)


def formal_projection_geometry(plan, angle, rows, columns, frame_uid):
    """单帧正式图与多帧预览共用投影参考平面及行列间距。"""
    display_frame = AnatomicalDisplayFrame.from_plan(plan, uid=frame_uid)
    orientation, first_pixel = _projection_geometry(plan, angle, rows, columns, display_frame)
    return {
        "PixelSpacing": _pixel_spacing(plan["field_mm"], rows, columns),
        "ImageOrientationPatient": orientation,
        "ImagePositionPatient": first_pixel,
    }


def set_projection_frames(ds, plan, angles, frame_uid):
    """写入实际投影的帧几何。单张定位图的角度用 None 表示。"""
    ds.SOPClassUID = MultiFrameGrayscaleByteSecondaryCaptureImageStorage
    ds.BurnedInAnnotation = "NO"
    ds.PresentationLUTShape = "IDENTITY"
    ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = 0, 1, "US"
    ds.FrameOfReferenceUID = frame_uid
    display_frame = AnatomicalDisplayFrame.from_plan(plan, uid=frame_uid)
    if display_frame is not None and (angles[0] is None or not has_formal_projection_geometry(plan)):
        ds.DerivationDescription += " " + display_frame.derivation()
    ds.PositionReferenceIndicator = ""
    ds.NumberOfFrames = len(angles)
    if len(angles) > 1:
        ds.FrameIncrementPointer = Tag("FramePrimaryAngleVector")
        ds.FramePrimaryAngleVector = [format_number_as_ds(float(a)) for a in angles]
    shared = Dataset()
    measures = Dataset()
    measures.PixelSpacing = _pixel_spacing(projection_field_mm(plan, angles[0]), ds.Rows, ds.Columns)
    shared.PixelMeasuresSequence = [measures]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.PerFrameFunctionalGroupsSequence = []
    for angle in angles:
        orientation, first_pixel = _projection_geometry(plan, angle, ds.Rows, ds.Columns, display_frame)
        frame, position, direction = Dataset(), Dataset(), Dataset()
        position.ImagePositionPatient = first_pixel
        direction.ImageOrientationPatient = orientation
        # ITK-SNAP 3.8 从共享功能组读取单帧几何，旋转预览的各帧则有各自的位置和方向。
        group = shared if len(angles) == 1 else frame
        group.PlanePositionSequence = [position]
        group.PlaneOrientationSequence = [direction]
        ds.PerFrameFunctionalGroupsSequence.append(frame)


def write_vrt_preview(directory, plan, frame_uid, series_description):
    """按数字序号打包已写出的单帧图，保留非定量显示像素、当前检查及源影像引用。"""
    angles = plan["angles_deg"]
    ds = pydicom.dcmread(directory / "1.dcm", stop_before_pixels=True)
    # 隐式 VR 的长度字段可以容纳较长的帧角度向量。
    ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    # 单帧顶层空间标签不适用于整圈所有视角，旋转预览逐帧记录其空间几何。
    for tag in ("PixelSpacing", "ImageOrientationPatient", "ImagePositionPatient"):
        if tag in ds:
            del ds[tag]
    set_projection_frames(ds, plan, angles, frame_uid)
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 3
    ds.SeriesDescription = series_description
    ds.DerivationDescription = f"VRT rotation. First frame: {ds.DerivationDescription}"
    path = directory / PREVIEW_PATH
    path.parent.mkdir(exist_ok=True)
    with TemporaryFile(dir=path.parent) as pixels:
        for n in range(1, len(angles) + 1):
            image = pydicom.dcmread(directory / f"{n}.dcm").pixel_array
            if image.shape != (ds.Rows, ds.Columns) or image.dtype != np.uint8:
                raise ValueError("VRT 预览要求所有视角共用 8 位灰度矩阵")
            # 单帧 DICOM 的奇数长度补齐字节不属于图像，不能拼入两帧之间。
            pixels.write(image.tobytes())
        # 整个像素元素补齐一次，缓冲区长度与 DICOM 中声明的偶数字节数一致。
        if pixels.tell() % 2:
            pixels.write(b"\x00")
        pixels.seek(0)
        # pydicom 只对 BufferedIOBase 分块写出；Windows 的临时文件包装对象不属于该类型。
        with BufferedReader(pixels) as reader:
            ds.add_new(Tag("PixelData"), "OB", reader)
            ds.save_as(path, enforce_file_format=True)


def read_checked_preview(directory, output, pixel_digest, series_description):
    """核对预览的身份、角度、投影几何和按正式视角顺序计算的像素摘要。"""
    path = directory / PREVIEW_PATH
    # 查看器可写入自己的附件；扩展名和 DICOM 文件头均可识别混入的其他实例。
    for other in path.parent.iterdir():
        if other != path and other.is_file() and (other.suffix.lower() == ".dcm" or is_dicom(other)):
            raise ValueError(f"预览目录包含额外的 DICOM 文件 {other.name}")
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    if (ds.SOPClassUID != MultiFrameGrayscaleByteSecondaryCaptureImageStorage
            or ds.file_meta.MediaStorageSOPClassUID != ds.SOPClassUID
            or ds.file_meta.MediaStorageSOPInstanceUID != ds.SOPInstanceUID
            or ds.StudyInstanceUID != output["study_uid"]
            or not all(uid and uid.is_valid for uid in (ds.SeriesInstanceUID, ds.SOPInstanceUID))):
        raise ValueError("多帧预览的 Study/Series/SOP 标识不符")
    first = pydicom.dcmread(directory / "1.dcm", stop_before_pixels=True)
    validate_projection_frames(ds, output, output["angles_deg"], f"VRT rotation. First frame: {first.DerivationDescription}")
    if ds.SeriesDescription != series_description:
        raise ValueError("预览 SeriesDescription 与计划不符")
    for attribute in ("PatientID", "PatientName"):
        if getattr(ds, attribute) != getattr(first, attribute):
            raise ValueError(f"预览的 {attribute} 与正式图不符")
    if (ds.Laterality != first.Laterality or ds.SourceImageSequence != first.SourceImageSequence
            or (ds.Rows, ds.Columns) != (first.Rows, first.Columns)):
        raise ValueError("预览的侧别、来源或像素矩阵与正式图不符")
    digest = sha256()
    for pixels in iter_pixels(path):
        digest.update(pixels)
    if digest.digest() != pixel_digest:
        raise ValueError("预览像素或帧顺序与正式图不符")
    return ds.SeriesInstanceUID, ds.SOPInstanceUID


def validate_projection_frames(ds, output, angles, description):
    """逐帧核对投影参考系、间距、方向与位置，确保它们对应实际显示图。"""
    frame_uid = ds.get("FrameOfReferenceUID")
    if not frame_uid or not frame_uid.is_valid or frame_uid != output["projection_frame_uid"]:
        raise ValueError("投影平面的 FrameOfReferenceUID 缺失或不符")
    display_frame = AnatomicalDisplayFrame.from_plan(output, uid=frame_uid)
    if display_frame is not None and (angles[0] is None or not has_formal_projection_geometry(output)):
        description += " " + display_frame.derivation()
    if ds.DerivationDescription != description:
        raise ValueError("投影的来源或参考系描述与计划不符")
    count = len(angles)
    frames = ds.PerFrameFunctionalGroupsSequence
    if int(ds.NumberOfFrames) != count or len(frames) != count or len(ds.SharedFunctionalGroupsSequence) != 1:
        raise ValueError("投影帧数与计划不符")
    if count == 1:
        if "FrameIncrementPointer" in ds or "FramePrimaryAngleVector" in ds or len(frames[0]):
            raise ValueError("单帧投影应在共享功能组记录几何")
    elif (ds.FrameIncrementPointer != Tag("FramePrimaryAngleVector")
            or np.atleast_1d(ds.FramePrimaryAngleVector).shape != (count,)
            or not np.allclose(ds.FramePrimaryAngleVector, angles, atol=1e-8, rtol=0)):
        raise ValueError("投影角度顺序与计划不符")
    shared = ds.SharedFunctionalGroupsSequence[0]
    measures = shared.PixelMeasuresSequence[0]
    spacing = _pixel_spacing(projection_field_mm(output, angles[0]), ds.Rows, ds.Columns)
    if len(measures.PixelSpacing) != 2 or not np.allclose(measures.PixelSpacing, np.asarray(spacing, dtype=float)):
        raise ValueError("投影平面的像素间距不符")
    if any(tag in item for item in (ds, measures) for tag in ("SliceThickness", "SpacingBetweenSlices")):
        raise ValueError("投影平面包含切层标签")
    for frame, angle in zip(frames, angles, strict=True):
        group = shared if count == 1 else frame
        direction, position = _projection_geometry(output, angle, ds.Rows, ds.Columns, display_frame)
        ipp = group.PlanePositionSequence[0].ImagePositionPatient
        iop = group.PlaneOrientationSequence[0].ImageOrientationPatient
        if (len(ipp) != 3 or len(iop) != 6 or not np.allclose(ipp, np.asarray(position, dtype=float), rtol=0, atol=1e-6)
                or not np.allclose(iop, np.asarray(direction, dtype=float), rtol=0, atol=1e-8)):
            raise ValueError("投影平面的位置或方向不符")
    if (ds.PhotometricInterpretation != "MONOCHROME2" or ds.SamplesPerPixel != 1
            or (ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation) != (8, 8, 7, 0)
            or (ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType) != (1, 0, "US")
            or ds.PresentationLUTShape != "IDENTITY"):
        raise ValueError("投影灰度显示标签不符")
