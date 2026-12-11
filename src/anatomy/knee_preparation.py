"""膝关节试点的刚性解剖坐标与同侧软组织清理。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.anatomy.knee import femorotibial_axis, patellar_reference, select_knee
from src.models import (
    AnatomicalBounds, AnatomicalFrame, AnatomicalGeometryResult, AxisBounds, Point3D,
)


def _distal_femoral_reference(femur, si, diagnostics):
    """取股骨远端面上方 10 mm 带，按其横向宽轴估计旋转。截面近圆时采用患者后向投影。"""
    heights = femur @ si
    # 从下侧 1% 分位起算，减轻孤立远端体素的影响；nearest 保证至少有一个实测高度。
    low = np.percentile(heights, 1, method="nearest")
    # 同一物理层经过轴序变换后可能只有浮点末位不同，仍完整纳入带边界。
    section = femur[(heights >= low - 1e-6) & (heights <= low + 10.0 + 1e-6)]
    diagnostics["distal_femur_si_interval_mm"] = [float(low), float(low + 10.0)]
    center = section.mean(axis=0)
    centered = section - center
    transverse = centered - np.outer(centered @ si, si)
    variance, axes = np.linalg.eigh(transverse.T @ transverse / len(section))
    # 横截面要有二维物理厚度、可分辨的宽轴，且候选后向的患者坐标符号要可靠。
    ratio = float(variance[-1] / variance[-2]) if variance[-2] > 1e-6 else None
    diagnostics["condylar_transverse_variance_ratio"] = ratio
    posterior = np.cross(si, axes[:, -1])
    if len(section) >= 8 and ratio is not None and ratio >= 1.5 and abs(posterior[1]) >= 0.25:
        posterior *= np.sign(posterior[1])
        return posterior / np.linalg.norm(posterior), center, "knee_femorotibial_condylar", 0.8
    # SI 已通过向头分量门槛，LPS 后向不会与之平行。只能近似前后方向时显式标记。
    diagnostics["fallback_reason"] += "；股骨远端宽轴或其后向符号不明确，采用患者后向投影"
    posterior = np.array([0.0, 1.0, 0.0]) - si[1] * si
    return posterior / np.linalg.norm(posterior), center, "knee_femorotibial_patient_posterior", 0.5


def estimate_knee_frame(target_mask, image, label_indices_zyx):
    """在患者物理空间用同侧股胫骨定头向；依次用髌股、股骨远端宽轴和患者参考定后向。"""
    if tuple(target_mask.shape[::-1]) != image.GetSize():
        raise ValueError("膝关节掩膜与原图尺寸不一致")
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    origin = np.asarray(image.GetOrigin())
    indices = label_indices_zyx or {}

    def points(name, *, optional=False):
        values = np.asarray(indices.get(name, []))
        if values.ndim != 2 or values.shape[1] != 3 or len(values) < 8:
            if optional:
                return None
            raise ValueError(f"膝关节回正缺少可靠的 {name} 骨标志")
        return values[:, ::-1] @ matrix.T + origin

    sides = [name for name in ('femur_left', 'femur_right') if name in indices]
    if len(sides) != 1:
        raise ValueError("膝关节回正需要唯一同侧股骨")
    femur, tibia = points(sides[0]), points('tibia')

    si, distal, proximal, half_band = femorotibial_axis(femur, tibia, matrix)
    diagnostics = {
        "patella_center_lps": None, "patella_to_femur_transverse_mm": None,
        "long_axis_landmarks_lps": [distal.tolist(), proximal.tolist()],
    }
    reference = patellar_reference(points('patella', optional=True), femur, si, half_band, diagnostics)
    if reference is not None:
        ap, femoral_center = reference
        method, confidence = "knee_patella_femorotibial", 1.0
        diagnostics["origin_source"] = "femur_at_patella_level"
    else:
        ap, femoral_center, method, confidence = _distal_femoral_reference(femur, si, diagnostics)
        diagnostics["origin_source"] = "distal_femur"
    diagnostics["femur_section_center_lps"] = femoral_center.tolist()
    lr = np.cross(ap, si)
    axes = (lr, ap, si)
    physical = np.argwhere(target_mask)[:, ::-1] @ matrix.T + origin
    bounds = []
    for unit in axes:
        projected = physical @ unit
        bounds.append(AxisBounds(float(projected.min()), float(projected.max())))
    frame = AnatomicalFrame(
        origin=Point3D(*femoral_center.tolist()),
        left_right_axis=Point3D(*lr.tolist()), anterior_posterior_axis=Point3D(*ap.tolist()),
        superior_inferior_axis=Point3D(*si.tolist()), bounds=AnatomicalBounds(*bounds),
        method=method, confidence=confidence, applied=True,
        warnings=[diagnostics["fallback_reason"]] if reference is None else [],
    )
    return AnatomicalGeometryResult(global_frame=frame), diagnostics


def _body_outline(components, seeds, previous):
    """本层优先按骨标志取完整组织连通区，无骨层由邻层轮廓传播。"""
    if np.any(seeds):
        owned = np.unique(components[seeds])
    elif previous is not None:
        overlaps = np.bincount(components[previous])
        owned = [1 + np.argmax(overlaps[1:])] if len(overlaps) > 1 else []
    else:
        owned = []
    if not len(owned):
        return np.zeros(components.shape, dtype=bool)
    return ndimage.binary_fill_holes(np.isin(components, owned))


def clean_knee_ct(raw_image, selected_seg_image, full_seg_image=None, label_map=None):
    return clean_seeded_limb_ct(raw_image, selected_seg_image, full_seg_image, label_map, part_name="膝关节")


def clean_seeded_limb_ct(raw_image, selected_seg_image, full_seg_image=None, label_map=None, *, part_name):
    """保留与同侧骨连通的整层肢体、体内低密度空间及皮肤外缘。

    仅在内存交换轴顺序进行轴向连通性分析；恢复源网格并保留体内原始 HU。
    存在原始分割时，若两侧体轮廓连通，明确失败以避免混侧。
    """
    images = [selected_seg_image] + ([full_seg_image] if full_seg_image is not None else [])
    for other_image in images:
        if (raw_image.GetSize() != other_image.GetSize()
                or not np.allclose(raw_image.GetOrigin(), other_image.GetOrigin(), rtol=0, atol=1e-4)
                or not np.allclose(raw_image.GetSpacing(), other_image.GetSpacing(), rtol=0, atol=1e-6)
                or not np.allclose(raw_image.GetDirection(), other_image.GetDirection(), rtol=0, atol=1e-6)):
            raise ValueError(f"{part_name}清理所需原图与分割的物理几何不一致")
    oriented = sitk.DICOMOrient(raw_image, 'LPS')
    source = sitk.GetArrayViewFromImage(oriented)
    selected = sitk.DICOMOrient(selected_seg_image, 'LPS')
    bone = sitk.GetArrayViewFromImage(selected)
    other = None
    if full_seg_image is not None:
        full = sitk.DICOMOrient(full_seg_image, 'LPS')
        labels = sitk.GetArrayViewFromImage(full)
        if not label_map:
            raise ValueError("膝关节对侧检查需要模型运行时标签映射")
        # 使用同一解剖选侧规则，仅真实对侧的骨主体触发混侧失败；
        # 未入选的同膝小碎片、伪阳性以及患者体内材料仍由人体轮廓保护。
        left_id, = label_map['femur_left']
        opposite_part = "右膝关节" if np.any(bone == left_id) else "左膝关节"
        opposite = select_knee(labels, full, label_map, opposite_part, allow_absent=True)
        if opposite is not None:
            other = opposite != 0
    populated = np.flatnonzero(np.any(bone, axis=(1, 2)))
    if not len(populated):
        raise ValueError(f"同侧{part_name}分割为空，无法清理")
    # 扩展约 2 mm 保留低密度皮肤边界，不闭合跨越大空气隙的床板。
    dx, dy = oriented.GetSpacing()[:2]
    nx, ny = int(np.ceil(2 / dx)), int(np.ceil(2 / dy))
    y, x = np.ogrid[-ny:ny+1, -nx:nx+1]
    rim = (x * dx)**2 + (y * dy)**2 <= 2.0**2
    dtype = np.result_type(source.dtype, np.int16)
    cleaned = np.full(source.shape, -1000, dtype=dtype)
    removed = 0
    # 从有骨层向头脚各推进一次。无骨的关节间隙及截断层沿相邻人体轮廓延续。
    shared_levels = populated if other is None else np.intersect1d(
        populated, np.flatnonzero(np.any(other, axis=(1, 2)))
    )
    if not len(shared_levels):
        raise ValueError("双膝缺少共同有骨层，无法可靠区分同侧软组织")
    anchor = int(shared_levels[len(shared_levels) // 2])
    anchor_outline = anchor_other_outline = None
    for span in (range(anchor, len(source)), range(anchor-1, -1, -1)):
        previous, previous_other = anchor_outline, anchor_other_outline
        for z in span:
            target = bone[z] != 0
            tissue = source[z] > -350
            supported = tissue | target
            if other is not None:
                supported |= other[z]
            components, _ = ndimage.label(supported, structure=np.ones((3, 3), bool))
            outline = _body_outline(components, target, previous)
            if other is not None:
                # 关节间隙可能有软组织而没有骨标签。两侧各传播轮廓，
                # 此层两个轮廓归入同一连通区时，即使无任何骨标签也拒绝。
                previous_other = _body_outline(components, other[z], previous_other)
            if outline.any():
                extended = ndimage.binary_dilation(outline, structure=rim)
                if previous_other is not None and np.any(previous_other & extended):
                    raise ValueError("双膝体表连通，无法可靠分离同侧软组织")
                cleaned[z, extended] = source[z, extended]
                removed += int(np.count_nonzero(tissue & ~extended))
            else:
                removed += int(np.count_nonzero(tissue))
            previous = outline
            if z == anchor:
                anchor_outline, anchor_other_outline = outline, previous_other
    result = sitk.GetImageFromArray(cleaned)
    result.CopyInformation(oriented)
    storage = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(raw_image.GetDirection())
    result = sitk.DICOMOrient(result, storage)
    result.CopyInformation(raw_image)
    return result, {
        "method": "knee_seeded_body_contour", "air_threshold_hu": -350,
        "unseeded_slices": int(len(source) - len(populated)),
        "unseeded_policy": "双侧分别跟踪；无骨层沿相邻轮廓最大交叠连通区延续，无交叠则留空，两侧相交则拒绝。",
        "attached_material_policy": "保留与同侧人体相连或位于皮肤余量内的材料，未鉴别其材质。",
        "contralateral_bones_checked": other is not None,
        "skin_margin_mm": 2.0, "removed_voxels_above_air_threshold": removed,
    }
