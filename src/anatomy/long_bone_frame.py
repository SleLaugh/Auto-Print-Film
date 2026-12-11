"""肱骨和股骨共用的单侧骨干长轴、刚性显示坐标与可见骨段范围。"""

import numpy as np

from src.models import (
    AnatomicalBounds,
    AnatomicalFrame,
    AnatomicalGeometryResult,
    AxisBounds,
    Point3D,
)


def _shaft_line(points):
    """用整骨主轴初定截面，再拟合中段等距截面中心，避免偏斜、膨大的骨端主导方向。"""
    variance, vectors = np.linalg.eigh(np.cov(points.T))
    if variance[0] <= 1e-6 or variance[2] < 4 * variance[1]:
        raise ValueError("长骨缺少三维支撑或无法分辨骨干长轴")
    initial = vectors[:, 2]
    depths = points @ initial
    lower, upper = np.percentile(depths, [0.5, 99.5])
    span = upper - lower
    if span < 20:
        raise ValueError("可见骨干长度不足 20 mm，无法可靠定轴")

    # 按物理长度取中间一半，避免按体素数取分位时偏向粗大的骨端。
    # 每带只贡献一个中心，拒绝把中间大片缺失的两个孤立骨块连成轴。
    position = (depths - lower) / span
    mid = (position >= 0.25) & (position < 0.75)
    bands = ((position[mid] - 0.25) * 16).astype(int)
    counts = np.bincount(bands, minlength=8)
    supported = counts >= 8
    if supported.sum() < 5:
        raise ValueError("长骨中段缺少足够的骨干截面")
    sums = np.column_stack(
        [np.bincount(bands, weights=coord[mid], minlength=8) for coord in points.T]
    )
    centers = sums[supported] / counts[supported, None]
    # 中段边缘可能仍包含部分骨端。用各截面中心对的斜率中位数估计方向，
    # 使少数偏心截面对方向和轴线位置的影响受限。
    i, j = np.triu_indices(len(centers), 1)
    delta = centers[j] - centers[i]
    si = np.median(delta / (delta @ initial)[:, None], axis=0)
    si /= np.linalg.norm(si)
    center = np.median(centers, axis=0)
    offsets = centers - center
    # 单根骨干不能区分近远端。以患者头向统一符号，近平放时拒绝用微小分量决定翻转。
    if abs(si[2]) < 0.15:
        raise ValueError("骨干长轴头脚投影不足，无法稳定判断头向")
    si = si if si[2] > 0 else -si
    residual = offsets - np.outer(offsets @ si, si)
    rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    if abs(si @ initial) < 0.9 or rms > 0.1 * np.ptp(offsets @ si):
        raise ValueError("骨干截面中心偏离长轴，无法可靠定轴")
    return (
        si,
        center,
        {
            "shaft_axis_lps": si.tolist(),
            "shaft_section_count": len(centers),
            "shaft_rms_mm": float(rms),
            "long_axis_reference": "patient_superior",
        },
    )


def estimate_long_bone_frame(target_mask, image, label_indices_zyx):
    """由唯一同侧肱骨或股骨的 zyx 快照生成 MPR、VRT 共用帧；定轴证据不足时停止。"""
    labels = label_indices_zyx or {}
    if len(labels) != 1 or next(iter(labels)) not in {
        "humerus_left",
        "humerus_right",
        "femur_left",
        "femur_right",
    }:
        raise ValueError("长骨回正需要唯一同侧肱骨或股骨")
    label, indices = next(iter(labels.items()))
    indices = np.asarray(indices)
    if (
        target_mask.shape[::-1] != image.GetSize()
        or indices.ndim != 2
        or indices.shape[1] != 3
        or len(indices) < 8
        or len(indices) != np.count_nonzero(target_mask)
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= target_mask.shape)
        or not np.all(target_mask[tuple(indices.T)])
    ):
        raise ValueError("长骨回正缺少有效骨干索引或与目标掩膜不一致")
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    points = indices[:, ::-1] @ matrix.T + image.GetOrigin()
    si, shaft_center, diagnostics = _shaft_line(points)

    # 后向在横切面内的投影只近似内外旋。头向门槛保证投影长度至少为 0.15。
    ap = np.array([0.0, 1.0, 0.0]) - si[1] * si
    ap /= np.linalg.norm(ap)
    lr = np.cross(ap, si)
    bounds = []
    for axis in (lr, ap, si):
        projection = points @ axis
        radius = 0.5 * np.sum(np.abs(axis @ matrix))
        bounds.append(
            AxisBounds(float(projection.min() - radius), float(projection.max() + radius))
        )
    # 原点落在拟合骨干线上、可见段头脚范围的中间，避免偏心的骨端带偏冠状参考面。
    midpoint = (bounds[2].minimum + bounds[2].maximum) / 2
    center = shaft_center + (midpoint - shaft_center @ si) * si
    diagnostics.update(
        side=label.split("_")[1],
        label=label,
        in_plane_reference="patient_posterior",
        origin_source="shaft_midpoint",
    )
    frame = AnatomicalFrame(
        origin=Point3D(*center.tolist()),
        left_right_axis=Point3D(*lr.tolist()),
        anterior_posterior_axis=Point3D(*ap.tolist()),
        superior_inferior_axis=Point3D(*si.tolist()),
        bounds=AnatomicalBounds(*bounds),
        method="long_bone_shaft_patient_posterior",
        confidence=0.5,
        applied=True,
        warnings=[
            "单骨按患者头向确定长轴正向，用患者后向投影近似内外旋，不能据此确认骨近端和实际旋转"
        ],
    )
    return AnatomicalGeometryResult(global_frame=frame), diagnostics
