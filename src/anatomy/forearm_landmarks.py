"""以同次全上肢模型和原 CT 验证局部腕、肘标志，供前臂皮质恢复使用。"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from src.anatomy.shoulder import _bone_components


@dataclass(frozen=True)
class ForearmLandmarks:
    """轴是朝肘端的 LPS 单位向量，两处标志是原网格连续 zyx 索引，排除掩膜与 CT 同格。"""

    proximal_axis: np.ndarray
    wrist_zyx: np.ndarray
    elbow_zyx: np.ndarray | None
    excluded_mask: np.ndarray


@dataclass(frozen=True)
class _ForearmGeometry:
    """相对图像原点的 LPS 毫米点、骨干无符号方向与同侧肱骨标签。"""

    matrix: np.ndarray
    volume: float
    shaft: np.ndarray
    axis: np.ndarray
    center: np.ndarray
    span: float
    humerus_ids: list[int]


def _supported_components(source, labels, ids, volume, minimum_mm3):
    """对每个连通块独立核实骨密度，丢弃局部金属误标、零星预测与无原 CT 支撑的候选。"""
    if not ids:
        return
    indices = np.argwhere(np.isin(labels, ids))
    minimum = max(8, int(np.ceil(minimum_mm3 / volume)))
    if len(indices) < minimum:
        return
    for piece in _bone_components(indices, min_extra_voxels=minimum):
        if len(piece) < minimum or not np.all(np.ptp(piece, axis=0)):
            continue
        hu = source[tuple(piece.T)]
        if np.mean((hu >= 170) & (hu < 2500)) >= 0.3:
            yield piece


def _wrist_group(pieces, geometry):
    """筛选处在骨干一端且邻近骨干延长线的腕骨群，两个可信位置冲突时放弃。"""
    axis, span = geometry.axis, geometry.span
    tree = cKDTree(geometry.shaft)
    candidates = []
    for piece in pieces:
        xyz = piece @ geometry.matrix.T
        offset = xyz.mean(axis=0) - geometry.center
        along = offset @ axis
        if not 0.23 * span <= abs(along) <= 0.95 * span:
            continue
        if np.linalg.norm(offset - along * axis) > 55:
            continue
        # 手术钢板、错分的长段皮质在长轴上可远长于腕骨。
        if np.ptp(np.percentile(xyz @ axis, [1, 99])) > 55:
            continue
        # 腕骨必须与实际尺桡骨相邻。单凭沿轴位置会接受悬在前臂旁的游离骨块。
        distance = tree.query(xyz, distance_upper_bound=8.0)[0]
        if np.count_nonzero(np.isfinite(distance)) < max(8, 30 / geometry.volume):
            continue
        candidates.append((piece, offset))
    if not candidates:
        return None
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    anchor, position = candidates[0]
    nearby = []
    for piece, offset in candidates:
        if np.linalg.norm(offset - position) <= 30:
            nearby.append(piece)
        elif len(piece) >= 0.25 * len(anchor):
            return None
    return np.concatenate(nearby)


def _elbow(pieces, geometry, proximal, excluded=None):
    """近端肱骨标志须有独立体量与接触证据。短段仅在明确接边且位于骨干外时阻止皮质生长。"""
    shaft = geometry.shaft
    depth = shaft @ proximal
    limit = np.percentile(depth, 98)
    tree = cKDTree(shaft[depth >= limit - 30.0])
    candidates = []
    for piece in pieces:
        xyz = piece @ geometry.matrix.T
        along = xyz @ proximal
        if np.median(along) < limit - 20.0 or np.percentile(along, 5) < limit - 45.0:
            continue
        distance = tree.query(xyz, distance_upper_bound=8.0)[0]
        contact = distance < 6.0
        if contact.sum() < max(8, 30 / geometry.volume):
            continue
        if len(piece) * geometry.volume >= 5000:
            candidates.append((piece, distance, contact))
        if excluded is not None:
            # 截断肱骨与尺骨可直接相接，必须连同接触层一起挡住。
            # 钢板或骨干误标会与尺桡骨长距离重叠，保留在原图内。
            touches_edge = np.any(piece == 0) or np.any(piece == np.asarray(excluded.shape) - 1)
            if touches_edge and np.mean(along > depth.max()) >= 0.8:
                excluded[tuple(piece.T)] = True
    if len(candidates) != 1:
        return None
    piece, distance, contact = candidates[0]
    if excluded is not None:
        # 留出关节面交叠处，不把肘部相邻的尺骨鹰嘴一起剔除。
        excluded[tuple(piece[distance > 3.0].T)] = True
    return piece[contact].mean(axis=0)


def _forearm_geometry(source, labels, label_map, matrix, part):
    """由两骨联合支撑建立无符号轴，供腕、肘各自独立判定近端。"""
    if source.shape != labels.shape or source.ndim != 3:
        raise ValueError("前臂定位需要同格三维 CT 和分割")
    part = getattr(part, "value", part)
    if part not in ("左尺桡骨", "右尺桡骨"):
        raise ValueError("前臂标志需要明确的尺桡骨侧别")
    if not all(label_map.get(name) for name in ("ulna", "radius")):
        return None
    matrix = np.asarray(matrix, dtype=float)
    volume = abs(np.linalg.det(matrix))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("无效的前臂物理步长")
    indices = np.argwhere(np.isin(labels, [*label_map["ulna"], *label_map["radius"]]))
    if len(indices) < 32:
        return None
    shaft = indices[:: max(1, len(indices) // 40000)] @ matrix.T
    variance, axes = np.linalg.eigh(np.cov(shaft.T))
    if variance[-1] < 4 * variance[-2]:
        return None
    axis = axes[:, -1]
    low, high = np.percentile(shaft @ axis, [2, 98])
    span = high - low
    if span < 50:
        return None
    center = shaft.mean(axis=0)
    center += (0.5 * (low + high) - center @ axis) * axis
    humerus = "humerus_left" if part == "左尺桡骨" else "humerus_right"
    return _ForearmGeometry(matrix, volume, shaft, axis, center, span, label_map.get(humerus, []))


def verified_humerus_reference(source, labels, label_map, matrix, *, part):
    """从唯一同侧肱骨的末端接触确定朝肘的 LPS 方向，无可靠证据时返回 None。"""
    geometry = _forearm_geometry(source, labels, label_map, matrix, part)
    if geometry is None:
        return None
    pieces = list(
        _supported_components(source, labels, geometry.humerus_ids, geometry.volume, 5000)
    )
    if not pieces:
        return None
    directions = [
        v for v in (geometry.axis, -geometry.axis) if _elbow(pieces, geometry, v) is not None
    ]
    if len(directions) != 1:
        return None
    return {"source": "verified_humerus", "axis_lps": directions[0].tolist()}


def resolve_forearm_landmarks(source, labels, label_map, matrix, *, part):
    """在一组前臂的同格 CT、原始全类分割上找腕肘，腕端不唯一时返回 None。

    matrix 的列依次为 z/y/x 索引增加 1 时的 LPS 毫米位移，原点在相对位置中抵消。
    腕骨中心仅校验近端方向。局部排除限于腕骨远侧、邻近手骨及有充分证据的同侧肱骨。
    """
    if not label_map.get("carpal"):
        return None
    geometry = _forearm_geometry(source, labels, label_map, matrix, part)
    if geometry is None:
        return None
    matrix, volume, axis = geometry.matrix, geometry.volume, geometry.axis
    wrists = _supported_components(source, labels, label_map["carpal"], volume, 300)
    wrist = _wrist_group(wrists, geometry)
    if wrist is None:
        return None
    wrist_zyx = wrist.mean(axis=0)
    wrist_position = matrix @ wrist_zyx
    proximal = axis * np.sign((geometry.center - wrist_position) @ axis)
    pieces = list(_supported_components(source, labels, geometry.humerus_ids, volume, 1000))
    # 部分模型在肘关节也会给出小块假腕骨。若唯一腕端与同侧肱骨主体重合，拒绝用它定向。
    if any(
        len(piece) * volume >= 5000
        and np.linalg.norm(matrix @ (piece.mean(axis=0) - wrist_zyx)) < 30
        for piece in pieces
    ):
        return None
    excluded = np.zeros(labels.shape, bool)
    # 内固定病例可在骨干中段出现假腕骨，远端桡骨也可能被标为掌骨。
    # 腕骨近侧和腕骨群前臂侧的手骨标签都不能直接作为排除掩膜。
    distal_half = (wrist @ matrix.T - wrist_position) @ proximal < 0
    excluded[tuple(wrist[distal_half].T)] = True
    hand_ids = [*label_map.get("metacarpal", []), *label_map.get("phalanges_hand", [])]
    for piece in _supported_components(source, labels, hand_ids, volume, 100):
        delta = piece @ matrix.T - wrist_position
        projection = delta @ proximal
        if np.median(projection) < -5 and np.min(np.linalg.norm(delta, axis=1)) < 40:
            excluded[tuple(piece[projection < -5].T)] = True
    elbow = _elbow(pieces, geometry, proximal, excluded)
    return ForearmLandmarks(proximal, wrist_zyx, elbow, excluded)
