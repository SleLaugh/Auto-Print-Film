"""将 VRT 视角和独立定位背景作为单帧、无定量单位的派生显示图交付。"""

from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import (
    ExplicitVRLittleEndian, MultiFrameGrayscaleByteSecondaryCaptureImageStorage,
    SecondaryCaptureImageStorage, UID, generate_uid,
)

from src.config.vrt import DEFAULT_LOCALIZER_ENTRY, localizer_ray_sign
from src.models.enums import VRTRenderMode
from src.models.reconstruction import uniform_vrt_angles
from src.reconstruction.dicom import AnatomicalDisplayFrame, normalize_dicom_text, target_laterality
from src.reconstruction.vrt_localizer import localizer_axes, localizer_label_axes, orbit_sign, orientation_labels
from src.reconstruction.vrt_preview import (
    PREVIEW_PATH, formal_projection_geometry, has_formal_projection_geometry, projection_field_mm, read_checked_preview,
    set_projection_frames, validate_projection_frames, write_vrt_preview,
)


_PLANE_NAMES = {"横状位": "transverse", "冠状位": "coronal", "矢状位": "sagittal"}


def _series_description(plan, kind):
    part = plan["slice_part"]
    label = {"左膝关节": "Left knee", "右膝关节": "Right knee"}.get(part, part)
    plane = _PLANE_NAMES[plan.get("source_plane") or plan["plane"]]
    return f"{label} VRT {plan['render_mode']} {plane} {kind}"


def read_vrt_source_references(paths):
    """仅从实际送入预处理的同一序列读取源 SOP，不读取像素。"""
    references = []
    series = set()
    for path in paths:
        ds = pydicom.dcmread(
            path,
            specific_tags=[
                "StudyInstanceUID",
                "SeriesInstanceUID",
                "SOPClassUID",
                "SOPInstanceUID",
            ],
            stop_before_pixels=True,
        )
        series.add((str(ds.StudyInstanceUID), str(ds.SeriesInstanceUID)))
        references.append((str(ds.SOPClassUID), str(ds.SOPInstanceUID)))
    if len(series) != 1:
        raise ValueError("VRT 输入必须来自一个非空 DICOM 序列")
    return _checked_references(references)


def _checked_references(refs):
    pairs = [(str(sop_class), str(sop_instance)) for sop_class, sop_instance in refs]
    if not pairs or not all(uid and UID(uid).is_valid for pair in pairs for uid in pair):
        raise ValueError("VRT 源影像引用缺失或 UID 无效")
    if len({instance for _, instance in pairs}) != len(pairs):
        raise ValueError("VRT 输入源 SOPInstanceUID 重复")
    return pairs


def _description(plan, angle):
    # 相机参数均按患者 LPS 表达。定位图沿配置的轴向投射，单独标明画面上的翻页转向。
    def vector(key):
        return "(" + ",".join(format(float(v), ".12g") for v in plan[key]) + ")"

    plane = _PLANE_NAMES[plan.get("source_plane") or plan["plane"]]
    # 有符号角按右手规则度量，实际出图顺序可以反向，单帧没有翻页转向。
    progression = orbit_sign(plan["angles_deg"])
    rotation = {0: "none", 1: "right-hand", -1: "left-hand"}[progression]
    if angle is None:
        sign = localizer_ray_sign(plan)
        turn = {0: "none", 1: "clockwise", -1: "counterclockwise"}[sign * progression]
        axes = localizer_axes(plan)
        sight, edges = orientation_labels(localizer_label_axes(plan, axes))
        label_frame = "anatomical" if plan.get("anatomical_axes_lps") is not None else "scan LPS"
        view = (
            f"{plane} localizer; volume projection along {'+' if sign > 0 else '-'}axis; view={sight.replace('→', '->')}; "
            f"first view={edges[0]}->{edges[2]}; edges(top,right,bottom,left)={','.join(edges)}; "
            f"label frame={label_frame}; inward view arrows; screen turn={turn}"
        )
    else:
        view = f"view angle={float(angle):.12g} deg"
    description = (
        f"VRT {view}; preset={plan['render_mode']}; center_LPS_mm={vector('center_lps')}; "
        f"axis_LPS={vector('axis_lps')}; initial_direction_LPS={vector('initial_direction_lps')}; "
        f"field_mm={float(projection_field_mm(plan, angle)):.12g}; rotation={rotation}; positive angle=right-hand; direction=ray"
    )
    if angle is not None and "view_center_lps" in plan:
        description += f"; view_center_LPS_mm={vector('view_center_lps')}"
    if angle is not None and has_formal_projection_geometry(plan) and plan.get("display_anatomical_frame"):
        description += " " + AnatomicalDisplayFrame.from_plan(plan, uid="").derivation()
    return description


def write_vrt_series(plan, output_root, source_metadata, study_uid, views, localizer):
    """按计划顺序消费 uint8 二维显示图，完整写盘后一次发布该渲染目录。"""
    refs = _checked_references(source_metadata.get("source_references", []))
    angles = list(map(float, plan["angles_deg"]))
    mode = VRTRenderMode.require_available(plan["render_mode"]).value
    if not uniform_vrt_angles(angles):
        raise ValueError("VRT 需要均匀一周的非重复视角")
    output_plane = str(plan.get("output_plane") or plan["plane"])
    directory = Path(output_root) / output_plane / mode
    directory.parent.mkdir(parents=True, exist_ok=True)
    series_uid, localizer_uid, projection_frame_uid = generate_uid(), generate_uid(), generate_uid()
    template = Dataset()
    template.SpecificCharacterSet = "ISO_IR 192"
    # SC IOD 的二类标签允许未知值；患者及检查标识只能从当前输入继承。
    for name, tag in {
        "PatientName": "0010|0010",
        "PatientID": "0010|0020",
        "PatientBirthDate": "0010|0030",
        "PatientSex": "0010|0040",
        "StudyDate": "0008|0020",
        "StudyTime": "0008|0030",
        "ReferringPhysicianName": "0008|0090",
        "StudyID": "0020|0010",
        "AccessionNumber": "0008|0050",
    }.items():
        value = normalize_dicom_text(source_metadata.get(tag, ""), source_metadata.get("0008|0005", ""))
        setattr(template, name, value)
    template.StudyInstanceUID = study_uid
    template.SOPClassUID = SecondaryCaptureImageStorage
    template.Modality = "OT"
    template.ConversionType = "SYN"
    template.SecondaryCaptureDeviceManufacturer = "AutoPrintFilm"
    template.PatientOrientation = ""
    template.Laterality = target_laterality(plan["slice_part"])
    now = datetime.now()
    template.ContentDate = now.strftime("%Y%m%d")
    template.ContentTime = now.strftime("%H%M%S.%f")
    template.SourceImageSequence = []
    for sop_class, instance in refs:
        ref = Dataset()
        ref.ReferencedSOPClassUID, ref.ReferencedSOPInstanceUID = sop_class, instance
        template.SourceImageSequence.append(ref)
    template.SamplesPerPixel = 1
    template.PhotometricInterpretation = "MONOCHROME2"
    template.BitsAllocated = template.BitsStored = 8
    template.HighBit = 7
    template.PixelRepresentation = 0

    def write_frame(path, pixels, instance, angle):
        pixels = np.asarray(pixels)
        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 2
            or not all(0 < s <= 65535 for s in pixels.shape)
        ):
            raise ValueError("VRT 显示图必须为有效大小的二维 uint8 灰度图")
        resolution = plan.get("vrt_resolution")
        if angle is not None and resolution is not None and pixels.shape != (resolution, resolution):
            raise ValueError("VRT 正式图矩阵与部位配置的 vrt_resolution 不符")
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(path, dict(template), file_meta=meta, preamble=bytes(128))
        ds.SOPInstanceUID = generate_uid()
        is_localizer = angle is None
        ds.SeriesInstanceUID = localizer_uid if is_localizer else series_uid
        series_kind = "localizer" if is_localizer else "views"
        ds.SeriesDescription = _series_description(plan, series_kind)
        ds.SeriesNumber = 2 if is_localizer else 1
        ds.InstanceNumber = instance
        ds.ImageType = ["DERIVED", "SECONDARY", "LOCALIZER" if is_localizer else "VRT"]
        ds.DerivationDescription = _description(plan, angle)
        ds.Rows, ds.Columns = pixels.shape
        if is_localizer:
            set_projection_frames(ds, plan, [None], projection_frame_uid)
        elif has_formal_projection_geometry(plan):
            ds.FrameOfReferenceUID = projection_frame_uid
            ds.PositionReferenceIndicator = ""
            for tag, value in formal_projection_geometry(plan, angle, ds.Rows, ds.Columns, projection_frame_uid).items():
                setattr(ds, tag, value)
        ds.PixelData = pixels.tobytes()
        ds.save_as(path, enforce_file_format=True)

    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / mode
        staged.mkdir()
        for index, (angle, image) in enumerate(zip(angles, views, strict=True), 1):
            write_frame(staged / f"{index}.dcm", image, index, angle)
        write_frame(staged / "Localizer.dcm", localizer, 1, None)
        # 二维原图保留配置的观察端和字形，供默认重排患者坐标的查看器对照。
        Image.fromarray(np.asarray(localizer)).save(staged / "Localizer.png")
        write_vrt_preview(staged, plan, projection_frame_uid, _series_description(plan, "rotation"))
        staged.rename(directory)
    return {
        **{
            key: plan[key]
            for key in (
                "plan_id",
                "slice_part",
                "config_id",
                "group_name",
                "geometry_type",
                "slice_type",
                "render_mode",
                "field_mm",
            )
        },
        **{
            key: list(map(float, plan[key]))
            for key in ("axis_lps", "center_lps", "initial_direction_lps")
        },
        **({key: plan[key] for key in (
            "fill_percent", "actual_fill_percent", "base_field_mm", "localizer_field_mm",
            "depth_mm", "localizer_depth_mm", "target_extent_mm", "safety_field_mm",
        )} if has_formal_projection_geometry(plan) else {}),
        **({key: list(plan[key]) for key in ("view_center_lps", "axial_bounds_mm")}
           if "view_center_lps" in plan else {}),
        "source_plane": plan["plane"],
        "plane": output_plane,
        "angles_deg": angles,
        "display_anatomical_frame": plan.get("display_anatomical_frame"),
        "anatomical_axes_lps": plan.get("anatomical_axes_lps"),
        "localizer_entry": plan.get("localizer_entry", DEFAULT_LOCALIZER_ENTRY),
        "slice_count": len(angles),
        "image_count": len(angles),
        "slice_image_count": len(angles),
        "window_outputs": {mode: str(directory)},
        "source_references": refs,
        "study_uid": str(study_uid),
        "series_uid": series_uid,
        "localizer_uid": localizer_uid,
        "projection_frame_uid": projection_frame_uid,
    }


def validate_vrt_series(output, window_name, directory):
    """逐张从磁盘核对派生语义、来源、像素，以及交给通用 UID 门禁的标识。"""
    plan_id = output["plan_id"]
    errors = []
    count = output["slice_count"]
    angles = output.get("angles_deg") or []
    files = [directory / f"{i}.dcm" for i in range(1, count + 1)]
    localizer = directory / "Localizer.dcm"
    actual = set(directory.glob("*.dcm"))
    if actual != set(files + [localizer]):
        errors.append(f"{plan_id} VRT 文件清单与计划不符")
    if (
        count <= 0
        or len(angles) != count
        or not uniform_vrt_angles(angles)
    ):
        errors.append(f"{plan_id} VRT 计划角度与数量不符")
    series_uids, study_uids, sop_uids = set(), set(), []
    localizer_series = localizer_sop = localizer_study = ""
    pixel_digest = sha256()
    view_shape = None
    for i, path in enumerate([*files, localizer]):
        is_localizer = path == localizer
        try:
            ds = pydicom.dcmread(path)
            expected_sop = MultiFrameGrayscaleByteSecondaryCaptureImageStorage if is_localizer else SecondaryCaptureImageStorage
            if (
                ds.SOPClassUID != expected_sop
                or ds.file_meta.MediaStorageSOPClassUID != ds.SOPClassUID
                or ds.file_meta.MediaStorageSOPInstanceUID != ds.SOPInstanceUID
            ):
                raise ValueError("Secondary Capture SOP 标识不符")
            if (
                str(ds.StudyInstanceUID) != output["study_uid"]
                or str(ds.SeriesInstanceUID)
                != output["localizer_uid" if is_localizer else "series_uid"]
                or not all(
                    UID(str(uid)).is_valid and uid
                    for uid in (ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SOPInstanceUID)
                )
            ):
                raise ValueError("Study/Series/SOP UID 不符")
            if is_localizer:
                localizer_series = str(ds.SeriesInstanceUID)
                localizer_sop = str(ds.SOPInstanceUID)
                localizer_study = str(ds.StudyInstanceUID)
            else:
                series_uids.add(str(ds.SeriesInstanceUID))
                sop_uids.append(str(ds.SOPInstanceUID))
                study_uids.add(str(ds.StudyInstanceUID))
            if ds.Laterality != target_laterality(output["slice_part"]):
                raise ValueError("Laterality 与目标部位侧别不符")
            if ds.SeriesDescription != _series_description(output, "localizer" if is_localizer else "views"):
                raise ValueError("SeriesDescription 与目标部位或状位不符")
            if int(ds.InstanceNumber) != (1 if is_localizer else i + 1):
                raise ValueError("InstanceNumber 与文件序号不符")
            expected_type = ["DERIVED", "SECONDARY", "LOCALIZER" if is_localizer else "VRT"]
            if list(ds.ImageType) != expected_type or ds.ConversionType != "SYN":
                raise ValueError("派生显示图类型不符")
            if not is_localizer and ds.DerivationDescription != _description(output, angles[i]):
                raise ValueError("派生视图角度或相机信息与计划不符")
            refs = [
                (str(x.ReferencedSOPClassUID), str(x.ReferencedSOPInstanceUID))
                for x in ds.SourceImageSequence
            ]
            if _checked_references(refs) != [tuple(r) for r in output["source_references"]]:
                raise ValueError("SourceImageSequence 与源影像不符")
            if is_localizer:
                validate_projection_frames(ds, output, [None], _description(output, None))
            elif any(
                tag in ds
                for tag in ("SliceThickness", "SpacingBetweenSlices", "RescaleType", "RescaleSlope")
            ):
                raise ValueError("显示投影包含 CT 定量或切层标签")
            if not is_localizer and has_formal_projection_geometry(output):
                frame_uid = output["projection_frame_uid"]
                if ds.FrameOfReferenceUID != frame_uid:
                    raise ValueError("正式投影平面参考系不符")
                for tag, value in formal_projection_geometry(output, angles[i], ds.Rows, ds.Columns, frame_uid).items():
                    if not np.array_equal(getattr(ds, tag), np.asarray(value, dtype=float)):
                        raise ValueError(f"正式投影平面 {tag} 与计划不符")
            pixels = ds.pixel_array
            if (
                pixels.ndim != 2
                or pixels.dtype != np.uint8
                or ds.PhotometricInterpretation != "MONOCHROME2"
                or ds.BitsStored != 8
                or ds.HighBit != 7
            ):
                raise ValueError("像素不是单帧 8 位灰度图")
            if is_localizer:
                with Image.open(directory / "Localizer.png") as native:
                    if native.mode != "L" or not np.array_equal(native, pixels):
                        raise ValueError("Localizer.png 与定位图像素不符")
            else:
                if view_shape is not None and pixels.shape != view_shape:
                    raise ValueError("旋转视图的像素矩阵大小不一致")
                view_shape = pixels.shape
                pixel_digest.update(pixels)
        except (
            InvalidDicomError,
            OSError,
            KeyError,
            IndexError,
            AttributeError,
            ValueError,
            TypeError,
            RuntimeError,
        ) as exc:
            errors.append(f"{plan_id}/{window_name}/{path.name}: {exc}")
    preview_series = preview_sop = ""
    try:
        preview_series, preview_sop = read_checked_preview(
            directory, output, pixel_digest.digest(), _series_description(output, "rotation"),
        )
    except (InvalidDicomError, OSError, KeyError, AttributeError, ValueError, TypeError, IndexError, RuntimeError) as exc:
        errors.append(f"{plan_id}/{window_name}/{PREVIEW_PATH}: {exc}")
    return {
        "plan_id": plan_id,
        "window": window_name,
        "directory": str(directory),
        "expected_count": count,
        "actual_count": len(actual - {localizer}),
        "valid": not errors,
        "errors": errors,
        "warnings": [],
        "_identity": {
            "preview_series_uid": preview_series,
            "preview_sop_uid": preview_sop,
            "formal_series_uids": sorted(series_uids),
            "formal_sop_uids": sop_uids,
            "study_uids": sorted(study_uids),
            "localizer_series_uid": localizer_series,
            "localizer_sop_uid": localizer_sop,
            "localizer_study_uid": localizer_study,
        },
    }
