"""尺桡骨和胫腓骨的共同纵轴、面内方向及物理覆盖范围。"""

import numpy as np
from scipy.spatial import cKDTree

from src.models.enums import PAIRED_BONE_LABELS
from src.models import (
    AnatomicalBounds,
    AnatomicalFrame,
    AnatomicalGeometryResult,
    AxisBounds,
    Point3D,
)


def _major_axis(points):
    variance, axes = np.linalg.eigh(np.cov(points.T))
    if variance[0] < 1e-6 or variance[-1] < 4 * variance[-2]:
        raise ValueError("缺少可辨认的三维骨干长轴")
    return axes[:, -1]


def _paired_sections(points):
    """先用各自长轴找共同高度，再把两骨同高截面的中点等权拟合成一条线。"""
    a, b = (_major_axis(p) for p in points)
    if abs(a @ b) < 0.8:
        raise ValueError("两骨干方向分歧，无法确定共同长轴")
    axis = a + np.copysign(1.0, a @ b) * b
    axis /= np.linalg.norm(axis)
    depths = [p @ axis for p in points]
    limits = np.array([np.percentile(t, [0.5, 99.5]) for t in depths])
    low, high = limits[:, 0].max(), limits[:, 1].min()
    span = high - low
    if span < max(25.0, 0.4 * np.ptp(limits, axis=1).max()):
        raise ValueError("两骨缺少足够的共同骨干范围")
    sections = []
    for p, t in zip(points, depths):
        pos = (t - low) / span
        # 取重叠段中间 60%，避开宽大的骨端和最后一层截断。
        mask = (pos >= 0.2) & (pos < 0.8)
        bins = np.minimum(((pos[mask] - 0.2) * (8 / 0.6)).astype(int), 7)
        count = np.bincount(bins, minlength=8)
        sums = np.column_stack(
            [np.bincount(bins, weights=coord[mask], minlength=8) for coord in p.T]
        )
        sections.append((sums / count.clip(1)[:, None], count, mask, bins))
    valid = (sections[0][1] >= 8) & (sections[1][1] >= 8)
    if valid.sum() < 5:
        raise ValueError("两骨相同高度的骨干截面不足")
    first, second = (section[0] for section in sections)
    mids = 0.5 * (first + second)
    # 同段两标签若各跨两条平行骨干，两质心仍可能分开。用垂直于骨间连线的
    # 中分面核验两类体素确实各处一侧，避免把混合标签误认为可信内外旋。
    lateral = second - first
    lateral -= np.outer(lateral @ axis, axis)
    for sign, p, (_, count, mask, bins) in zip((-1, 1), points, sections):
        distance = np.einsum("ij,ij->i", p[mask] - mids[bins], lateral[bins])
        own_side = np.bincount(bins, weights=sign * distance > 0, minlength=8)
        valid &= own_side >= 0.8 * count
    if valid.sum() < 5:
        raise ValueError("两骨横向标签混合，无法可靠区分骨干")
    mids = mids[valid]
    center = mids.mean(axis=0)
    offsets = mids - center
    _, _, vectors = np.linalg.svd(offsets, full_matrices=False)
    si = vectors[0]
    residual = offsets - np.outer(offsets @ si, si)
    rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    extent = np.ptp(offsets @ si)
    if abs(si @ axis) < 0.9 or extent < 0.35 * span or rms > 0.1 * extent:
        raise ValueError("两骨截面中点偏离共同长轴")
    return si, center, (second - first)[valid], len(mids), float(rms)


def _end_landmarks(auxiliary, points, depths, low, high):
    """复核邻近骨端的可选标志。仅距离局部骨面 8 mm 内的标志参与判定。"""
    evidence = []
    for end, limit in [(-1, low), (1, high)]:
        # 只取最外 10% 的真实两骨体素。搜索范围随本段骨的位置移动。
        tips = np.concatenate(
            [p[(t - limit) * end > -0.1 * (high - low)] for p, t in zip(points, depths)]
        )
        if not len(tips):
            continue
        tree = cKDTree(tips[:: max(1, len(tips) // 12000)])
        lower, upper = tips.min(axis=0) - 8.0, tips.max(axis=0) + 8.0
        for name, candidate in auxiliary.items():
            near = candidate[((candidate >= lower) & (candidate <= upper)).all(axis=1)]
            if len(near) >= 8:
                hit = tree.query(near, distance_upper_bound=8.0)[0]
                if np.count_nonzero(np.isfinite(hit)) >= 8:
                    evidence.append((end if name.startswith("humerus") else -end, name))
    return evidence


def _forearm_sign(points, depths, auxiliary, si, reference):
    """尺骨在肘侧较粗、桡骨在腕侧较粗。辅助骨只定符号，不参与长轴拟合或取景。"""
    limits = np.array([np.percentile(t, [0.5, 99.5]) for t in depths])
    spans = np.ptp(limits, axis=1)
    evidence = []
    # 两根骨须大体共同覆盖两端，才能比较近/远端形态。截断到仅见骨干时不猜近端。
    ratios = None
    if spans.min() >= 50 and np.max(np.ptp(limits, axis=0)) < max(18.0, 0.12 * spans.max()):
        density = []
        for t, interval, span in zip(depths, limits, spans):
            position = (t - interval[0]) / span
            density.append(
                [
                    np.count_nonzero((position >= lo) & (position <= hi)) / span
                    for lo, hi in [(0.05, 0.2), (0.8, 0.95)]
                ]
            )
        ulna, radius = np.asarray(density)
        if ulna.min() > 0 and radius.min() > 0:
            ratios = radius / ulna
            if ratios.min() < 0.82 and ratios.max() > 1.22 and ratios.max() / ratios.min() > 2:
                evidence.append((-1 if ratios[0] < ratios[1] else 1, "forearm_end_shape"))
    if auxiliary:
        evidence += _end_landmarks(
            auxiliary, points, depths, limits[:, 0].min(), limits[:, 1].max()
        )
    source = None
    if reference is not None:
        if not isinstance(reference, dict):
            raise ValueError("前臂独立近端参考需要来源与患者 LPS 方向")
        source = reference.get("source")
        axis = np.asarray(reference.get("axis_lps"), dtype=float)
        if (
            not isinstance(source, str)
            or not source.strip()
            or axis.shape != (3,)
            or not np.isfinite(axis).all()
            or np.linalg.norm(axis) < 1e-6
        ):
            raise ValueError("前臂独立近端参考缺少来源或有效的 LPS 方向")
        agreement = si @ (axis / np.linalg.norm(axis))
        if abs(agreement) < 0.8:
            raise ValueError("前臂独立近端参考与实测双骨轴不一致")
        evidence.append((1 if agreement > 0 else -1, source))
    if len({sign for sign, _ in evidence}) != 1:
        raise ValueError("前臂肘端与腕端的标志缺失或方向冲突，无法可靠判断近端")
    sign = evidence[0][0]
    names = [name for _, name in evidence]
    reference = "forearm_end_shape" if names == ["forearm_end_shape"] else "forearm_end_landmarks"
    return (
        sign,
        reference,
        {
            "proximal_evidence": names,
            "proximal_reference_source": source,
            "end_area_ratios_radius_over_ulna": ratios.tolist() if ratios is not None else None,
        },
    )


def estimate_paired_bone_frame(
    target_mask, image, label_indices_zyx, part, *, proximal_reference=None
):
    """根据本侧工作分割的 zyx 快照返回 MPR 和 VRT 共用坐标、方向依据与两骨外缘。"""
    part = getattr(part, "value", part)
    if not isinstance(part, str) or part not in PAIRED_BONE_LABELS:
        raise ValueError("双骨回正缺少明确的部位和侧别")
    side = "left" if part[0] == "左" else "right"
    first, second = PAIRED_BONE_LABELS[part]
    labels = label_indices_zyx or {}
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    if target_mask.shape[::-1] != image.GetSize():
        raise ValueError("回正目标与标签图尺寸不一致")

    def physical(name, *, required):
        indices = np.asarray(labels.get(name, []))
        if not required and (not indices.size or len(indices) < 8):
            return np.empty((0, 3))
        if (
            indices.ndim != 2
            or indices.shape[1] != 3
            or len(indices) < 8
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or np.any(indices >= target_mask.shape)
        ):
            raise ValueError(f"{part}缺少可靠的 {name} 骨标志")
        if required and not np.all(target_mask[tuple(indices.T)]):
            raise ValueError("双骨标签索引与回正目标不一致")
        return indices[:, ::-1] @ matrix.T + image.GetOrigin()

    points = [physical(name, required=True) for name in (first, second)]
    if sum(map(len, points)) != np.count_nonzero(target_mask):
        raise ValueError("双骨标签索引未覆盖完整回正目标")
    si, center, lateral_vectors, section_count, rms = _paired_sections(points)
    depths = [p @ si for p in points]
    diagnostics = {"side": side, "shaft_rms_mm": rms}
    if first == "ulna":
        auxiliary = {
            name: physical(name, required=False)
            for name in ("humerus_" + side, "carpal")
            if name in labels
        }
        sign, reference, details = _forearm_sign(points, depths, auxiliary, si, proximal_reference)
        diagnostics.update(details)
    else:
        if abs(si[2]) < 0.15:
            raise ValueError("小腿长轴头脚投影不足，无法稳定判断近端")
        sign = np.sign(si[2])
        reference = "patient_superior"
    si = sign * si
    # 用同一组截面评估外侧骨的相对方向。前臂旋前旋后时近端和远端可不同，
    # 取骨干中段的实测方向，跳过两骨投影几乎重合或朝向分散的情况。
    lateral_vectors -= np.outer(lateral_vectors @ si, si)
    lengths = np.linalg.norm(lateral_vectors, axis=1)
    valid = lengths >= 4.0
    if valid.sum() < 4:
        raise ValueError("两骨横向距离不足，无法可靠定向")
    lateral = np.mean(lateral_vectors[valid] / lengths[valid, None], axis=0)
    if np.linalg.norm(lateral) < 0.75:
        raise ValueError("两骨中段横向关系分歧，无法可靠定向")
    lr = lateral / np.linalg.norm(lateral) * (1 if side == "left" else -1)
    ap = np.cross(si, lr)
    bounds = []
    for unit in (lr, ap, si):
        projected = [p @ unit for p in points]
        radius = 0.5 * np.abs(unit @ matrix).sum()
        bounds.append(
            AxisBounds(
                float(min(p.min() for p in projected) - radius),
                float(max(p.max() for p in projected) + radius),
            )
        )
    center += ((bounds[2].minimum + bounds[2].maximum) / 2 - center @ si) * si
    diagnostics.update(
        shaft_axis_lps=si.tolist(),
        long_axis_reference=reference,
        in_plane_reference=f"{first}_to_{second}",
        shaft_section_count=section_count,
    )
    warnings = ["面内旋转以共同骨干中段的两骨连线近似"]
    frame = AnatomicalFrame(
        origin=Point3D(*center),
        left_right_axis=Point3D(*lr),
        anterior_posterior_axis=Point3D(*ap),
        superior_inferior_axis=Point3D(*si),
        bounds=AnatomicalBounds(*bounds),
        method="paired_bone_shaft",
        applied=True,
        confidence=0.75,
        warnings=warnings,
    )
    return AnatomicalGeometryResult(global_frame=frame), diagnostics
