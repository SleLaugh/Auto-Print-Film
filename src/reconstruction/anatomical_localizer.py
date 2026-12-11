"""在部位标准解剖轴上从源 CT 采样一张有真实患者空间几何的定位底图。"""

from itertools import product

import numpy as np
import SimpleITK as sitk

from src.models.enums import LIMB_SLICE_PARTS, SHOULDER_SLICE_PARTS
from src.reconstruction.dicom import AnatomicalDisplayFrame
from src.reconstruction.localizer_grid import refined_display_grid


def _plane_bounds(image, reference, horizontal, vertical, normal):
    """取切面与源图首末体素中心组成的盒子的交点，得到完整的显示范围。"""
    indices = product(*[(0, size - 1) for size in image.GetSize()])
    corners = np.array([image.TransformIndexToPhysicalPoint(idx) for idx in indices]) - reference
    depths = corners @ normal
    vertices = list(corners[np.abs(depths) <= 1e-7])
    for i in range(8):
        # 二进制角点编号中恰好一位不同的两点共享一条盒边。
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j and depths[i] * depths[j] < 0:
                fraction = depths[i] / (depths[i] - depths[j])
                vertices.append(corners[i] + fraction * (corners[j] - corners[i]))
    if not vertices:
        raise ValueError("部位解剖定位面未穿过源 CT 范围")
    coordinates = np.array(vertices) @ np.column_stack((horizontal, vertical))
    return coordinates.min(axis=0), coordinates.max(axis=0)


def uses_patient_coronal_localizer(plan):
    """肩部普通横切的定位层由患者坐标决定，独立于交付 DICOM 的参考系。"""
    return (plan.get("slice_part") in SHOULDER_SLICE_PARTS and plan.get("plane") == "横状位"
            and plan.get("slice_type") == "MPR" and plan.get("localizer_plane") == "冠状位")


def sample_anatomical_localizer(image, plan):
    """通过取景前的同侧参考点，按配置状位在原 LPS 空间线性采样单层 CT。"""
    # 此处只使用方向和原点；派生参考系的 UID 在各窗写盘前统一分配。
    frame = AnatomicalDisplayFrame.from_plan(plan, uid="")
    if uses_patient_coronal_localizer(plan):
        left, posterior, superior = np.eye(3)
    else:
        left, posterior, superior = frame.axes
    horizontal, vertical = {
        "横状位": (left, posterior),
        "冠状位": (left, -superior),
        "矢状位": (posterior, -superior),
    }[plan["localizer_plane"]]
    normal = np.cross(horizontal, vertical)
    if plan.get("localizer_reference") is not None:
        reference = np.array([plan["localizer_reference"][axis] for axis in "xyz"])
    elif frame is not None:
        reference = frame.origin
    else:
        reference = np.median([[item["center"][k] for k in "xyz"] for item in plan["slices"]], axis=0)
    lower, upper = _plane_bounds(image, reference, horizontal, vertical, normal)
    source_axes = np.asarray(image.GetDirection()).reshape(3, 3)
    # 取沿屏幕轴走一单位源连续索引所对应的毫米数。置换或斜放的源图
    # 不可直接把源第一、第二轴的间距套在新画布上。
    directions = np.stack((horizontal, vertical))
    spacing = 1 / np.linalg.norm((directions @ source_axes) / image.GetSpacing(), axis=1)
    span = upper - lower
    intervals = np.maximum(0, np.ceil(span / spacing - 1e-9)).astype(int)
    # 适配整像素矩阵，保留首末像素的物理范围；退化轴仅保留一个像素。
    np.divide(span, intervals, out=spacing, where=intervals > 0)
    origin = reference + lower[0] * horizontal + lower[1] * vertical
    direction = np.column_stack((horizontal, vertical, normal))
    size, spacing = refined_display_grid(
        [int(intervals[0]) + 1, int(intervals[1]) + 1, 1], [*spacing, 1.0], fixed_axis=2,
    )
    if plan.get("slice_part") in LIMB_SLICE_PARTS:
        # 参考点选层，本侧关节在配置定位面上的投影决定画框中心。
        center = reference if frame is None else frame.origin - normal * ((frame.origin - reference) @ normal)
        pixel_spacing = np.asarray(spacing[:2])
        half_extent = (np.array(size[:2]) - 1) * pixel_spacing / 2
        required_extent = half_extent.copy()
        diagonal = np.linalg.norm(span)
        for plane in plan["slices"]:
            axis = np.array([plane["normal"][key] for key in "xyz"])
            point = np.array([plane["center"][key] for key in "xyz"])
            components = directions @ axis
            screen_axis = int(np.argmax(np.abs(components)))
            projection = components[screen_axis]
            # 沿面内法向分量较大的轴容纳首末切层；近乎平行、交点远离源视野时不外推。
            normal_length = np.linalg.norm(axis)
            if abs(projection) <= 1e-6 * normal_length:
                continue
            distance = abs((point - center) @ axis)
            extent = distance / abs(projection)
            if extent <= diagonal + distance / normal_length:
                required_extent[screen_axis] = max(required_extent[screen_axis], extent)
        extra = np.maximum(0, np.ceil((required_extent - half_extent) / pixel_spacing - 1e-9)).astype(int)
        size[:2] = (np.array(size[:2]) + 2 * extra).tolist()
        half_width, half_height = half_extent + extra * pixel_spacing
        # 保持原冠状定位图沿两个屏幕轴的平移顺序，避免舍入差异改变定位线的亚像素采样。
        origin = center - half_width * horizontal - half_height * vertical
    return sitk.Resample(
        image, size,
        sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear,
        origin, spacing, direction.ravel(), -1024.0, sitk.sitkFloat32,
    )
