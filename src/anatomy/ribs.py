"""用同名肋骨对和中段肋骨走向确定胸廓基础坐标与横状位斜切坐标。"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import SimpleITK as sitk

from src.anatomy.orientation import patient_reference_axes
from src.anatomy.symmetry import build_symmetry_frame_axes
from src.models import (
    AnatomicalBounds, AnatomicalFrame, AnatomicalGeometryResult, AxisBounds, Point3D,
)


def _paired_axes(centers, reference):
    """从右侧到左侧的质心连线逐对等权，至少两对且过半方向一致时更新 LR。"""
    vectors = []
    for number in range(1, 13):
        left = centers.get(f"rib_left_{number}")
        right = centers.get(f"rib_right_{number}")
        if left is None or right is None:
            continue
        delta = left - right
        if delta @ reference[:, 0] > 1e-6:
            vectors.append(delta / np.linalg.norm(delta))
    if len(vectors) >= 2:
        median = np.median(vectors, axis=0)
        median /= np.linalg.norm(median)
        # 限制单对与共识方向的偏差，不限制整组相对输入的旋转或侧倾。
        inliers = np.asarray(vectors) @ median >= np.cos(np.radians(8.0))
        count = int(inliers.sum())
        if count > len(vectors) / 2:
            axes = build_symmetry_frame_axes(np.mean(np.asarray(vectors)[inliers], axis=0), reference)
            if axes[2, 2] > 0:
                return axes, count
    return reference, 0


def _rib_centerline(ap_si):
    """前后等距分段，取段内中位点，由相距至少四段的点对斜率中位数估计倾角。"""
    low, high = np.percentile(ap_si[:, 0], (2, 98))
    if high - low < 20.0:
        return None
    # 去掉前后极端点，避开端部少量误标。缺段过多的短碎片只用于范围。
    bins = np.floor((ap_si[:, 0] - low) * 16 / (high - low))
    line = np.array([
        np.median(segment, axis=0)
        for index in range(16)
        if len(segment := ap_si[bins == index])
    ])
    if len(line) < 12:
        return None
    first, last = np.triu_indices(len(line), k=4)
    delta = line[last] - line[first]
    angle = np.degrees(np.median(np.arctan2(delta[:, 1], delta[:, 0])))
    return line, float(angle)


def _select_pitch_degrees(initial_degrees, centerlines, supports) -> float:
    """在中位角附近比较连续肋段的离面程度，兼顾整组肋骨投影之间的空隙。

    第五阶段尚无输出层间距，以肋段在法向上的跨度和空隙占比作连续代理量，
    不预设最终切片数，也不在排层时删除空片。
    """
    offsets = np.arange(-3.0, 3.1, 0.5)
    radians = np.radians(initial_degrees + offsets)
    normals = np.array([-np.sin(radians), np.cos(radians)])
    continuity = []
    for line in centerlines:
        heights = line @ normals
        # 从每个分段往后延伸，统计整段最大高差。走向折返也不能跳过中间断开的部分。
        spans = []
        for start in range(len(line) - 1):
            tail = heights[start:]
            spans.append((np.maximum.accumulate(tail) - np.minimum.accumulate(tail))[1:])
        # 以 5 mm 高差作平滑尺度，长段内各个子段都连续时得分更高。
        continuity.append(np.mean(1 / (1 + (np.vstack(spans) / 5.0) ** 2), axis=0))

    intervals = []
    for points in supports:
        heights = points @ normals
        intervals.append((heights.min(axis=0), heights.max(axis=0)))
    lower, upper = np.asarray(intervals).transpose(1, 0, 2)
    order = np.argsort(lower, axis=0)
    lower = np.take_along_axis(lower, order, axis=0)
    upper = np.maximum.accumulate(np.take_along_axis(upper, order, axis=0))
    gaps = np.maximum(0, lower[1:] - upper[:-1]).sum(axis=0)
    gap_fraction = gaps / np.maximum(upper[-1] - lower[0], 1e-6)
    score = np.mean(continuity, axis=0) - 0.2 * gap_fraction
    return float(initial_degrees + offsets[np.argmax(score)])


def _pitch_axes(base, supports):
    """仅以 3～9 肋定向，过半且至少三根走向一致时才绕 LR 旋转。"""
    candidates = {}
    for name, points in supports.items():
        if 3 <= int(name.rsplit("_", 1)[1]) <= 9:
            fit = _rib_centerline(points)
            if fit is not None:
                candidates[name] = fit
    details = {
        "angle_degrees": 0.0, "accepted": False, "reason": "",
        "rib_angles_degrees": {name: fit[1] for name, fit in candidates.items()},
    }
    if candidates:
        median = np.median(list(details["rib_angles_degrees"].values()))
        reliable = {
            name: fit for name, fit in candidates.items() if abs(fit[1] - median) <= 8.0
        }
        details["accepted_labels"] = list(reliable)
        if len(reliable) >= 3 and len(reliable) > len(candidates) / 2:
            lines, angles = zip(*reliable.values())
            initial = float(np.median(angles))
            angle = _select_pitch_degrees(initial, lines, supports.values())
            details["initial_angle_degrees"] = initial
            theta = np.radians(angle)
            # AP 指向背侧。后高前低对应 AP 向头侧抬起，法向仍由 LR×AP 指向头侧。
            ap = np.cos(theta) * base[:, 1] + np.sin(theta) * base[:, 2]
            si = np.cross(base[:, 0], ap)
            if ap[2] >= 0 and si[2] > 0:
                details.update(angle_degrees=angle, accepted=True)
                return np.column_stack((base[:, 0], ap, si)), details
            details["reason"] = "肋骨走向与患者后高前低方向冲突，保留基础前后轴"
            return base, details
    details["reason"] = "第 3～9 肋缺少一致走向，保留基础前后轴"
    return base, details


def estimate_rib_frame(
    image: sitk.Image, label_indices_zyx: Mapping[str, np.ndarray],
) -> tuple[AnatomicalGeometryResult, dict[str, Any]]:
    """从实际存在的逐肋 zyx 快照估计基础坐标和斜切坐标，所有可见肋骨参与外缘覆盖。"""
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    reference = patient_reference_axes(direction)
    voxel_axes = direction * image.GetSpacing()
    origin = np.asarray(image.GetOrigin())
    indices = {name: points for name, points in (label_indices_zyx or {}).items() if len(points)}
    if not indices:
        raise ValueError("肋骨回正缺少可用的肋骨标签")
    centers = {
        name: points.mean(axis=0)[::-1] @ voxel_axes.T + origin for name, points in indices.items()
    }
    base, pair_count = _paired_axes(centers, reference)
    transform = voxel_axes.T @ base[:, 1:]
    supports = {name: points[:, ::-1] @ transform for name, points in indices.items()}
    axes, pitch = _pitch_axes(base, supports)
    warnings = []
    if not pair_count:
        warnings.append("同名肋骨对不足或方向分歧，保留患者参考左右轴")

    def make_frame(axes, method, confidence):
        # 全量投影与角度拟合分开。半个体素沿每个斜轴的支撑量等价于投影八个角点。
        transform = voxel_axes.T @ axes
        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        for points in indices.values():
            projected = points[:, ::-1] @ transform
            lower = np.minimum(lower, projected.min(axis=0))
            upper = np.maximum(upper, projected.max(axis=0))
        radius = 0.5 * np.abs(transform).sum(axis=0)
        lower += origin @ axes - radius
        upper += origin @ axes + radius
        center = axes @ ((lower + upper) * 0.5)
        return AnatomicalFrame(
            origin=Point3D(*center),
            left_right_axis=Point3D(*axes[:, 0]),
            anterior_posterior_axis=Point3D(*axes[:, 1]),
            superior_inferior_axis=Point3D(*axes[:, 2]),
            bounds=AnatomicalBounds(*(AxisBounds(float(a), float(b)) for a, b in zip(lower, upper))),
            method=method,
            confidence=confidence,
            applied=not np.allclose(axes, reference, rtol=0, atol=1e-8),
            warnings=warnings.copy(),
        )

    # 冠、矢共享胸廓坐标。只有横切绕左右轴俯仰，各坐标独立计算外缘和中心。
    thorax = make_frame(base, "rib_pairs", float(pair_count > 0))
    if not pitch["accepted"]:
        warnings.append(pitch["reason"])
    confidence = 0.5 * (int(pair_count > 0) + int(pitch["accepted"]))
    axial = make_frame(axes, "rib_pairs_and_centerlines", confidence)
    geometry = AnatomicalGeometryResult(global_frame=thorax, local_frames={"axial_mpr": axial})
    return geometry, {"lr_pair_count": pair_count, "pitch": pitch}
