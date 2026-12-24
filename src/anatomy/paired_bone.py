"""按患者物理位置配对同侧尺桡骨或胫腓骨，生成两骨分割和工作 CT。"""

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.anatomy.forearm_ct import cortical_forearm_pair, identify_forearm_cortices
from src.anatomy.forearm_landmarks import resolve_forearm_landmarks, verified_humerus_reference
from src.anatomy.forearm_surfaces import recover_elbow_surface, recover_wrist_surface
from src.anatomy.shaft_grid import ShaftGrid, on_patient_left, superior_axis
from src.anatomy.shaft_soft_tissue import clean_shaft_ct
from src.anatomy.long_bone import _divider, _image, _require_shaft_grid, _split_ct
from src.anatomy.shoulder import _bone_components
from src.models.enums import PAIRED_BONE_LABELS


@dataclass(eq=False)
class _Piece:
    label: int
    indices: np.ndarray
    xyz: np.ndarray
    center: np.ndarray
    axis: np.ndarray
    length: float


def _pieces(labels, label, matrix):
    indices = np.argwhere(labels == label)
    minimum = max(8, int(np.ceil(100 / abs(np.linalg.det(matrix)))))
    if len(indices) < minimum:
        return []
    result = []
    for piece in _bone_components(indices, min_extra_voxels=minimum):
        if len(piece) < minimum or not np.all(np.ptp(piece, axis=0)):
            continue
        # 仅排序和物理位置比较使用抽样，最终影像始终取完整原始体素。
        xyz = piece[:: max(1, len(piece) // 8000)] @ matrix.T
        center = xyz.mean(0)
        axis = np.linalg.eigh(np.cov(xyz.T))[1][:, -1]
        result.append(_Piece(label, piece, xyz, center, axis, np.ptp(xyz @ axis)))
    return result


def _side_humerus_evidence(labels, label_map, matrix, paired_size, groups):
    """统计可用于核对前臂请求侧的左右肱骨主体体量。

    尺骨和桡骨本身没有左右标签。952 同次分割可能带有左右肱骨标签，
    这些标签只作侧别冲突核验，不纳入前臂目标。小碎片和不具备三维支撑
    的误标由 ``_pieces`` 过滤。
    """
    evidence = {}
    minimum_size = max(100, 0.05 * paired_size)
    forearm_centers = [piece.center for group in groups for piece in group]
    for side in ("left", "right"):
        ids = label_map.get(f"humerus_{side}", [])
        if len(ids) != 1 or ids[0] <= 0:
            continue
        pieces = _pieces(labels, ids[0], matrix)
        qualified = []
        for piece in pieces:
            size = len(piece.indices)
            near_forearm = min(
                np.linalg.norm(piece.center - center) for center in forearm_centers
            )
            if (
                size >= minimum_size and piece.length >= 15.0
            ) or (
                size >= 100 and piece.length >= 8.0 and near_forearm <= 20.0
            ):
                qualified.append(size)
        size = max(qualified, default=0)
        if size:
            evidence[side] = size
    return evidence


def _validate_forearm_request_side(labels, label_map, matrix, groups, part):
    """在有可靠肱骨标签时拒绝与请求相反的前臂侧别。

    单侧扫描经常没有肱骨，不能仅因缺少请求侧肱骨就失败。只有对侧有
    可辨认主体且请求侧没有主体，或对侧主体明显大于请求侧碎片时，才
    认定请求侧与模型侧别冲突。
    """
    paired_size = min(
        max(len(piece.indices) for piece in group)
        for group in groups
    )
    evidence = _side_humerus_evidence(labels, label_map, matrix, paired_size, groups)
    if not evidence:
        return {}
    requested = "left" if part.startswith("左") else "right"
    opposite = "right" if requested == "left" else "left"
    requested_size = evidence.get(requested, 0)
    opposite_size = evidence.get(opposite, 0)
    if opposite_size and (not requested_size or opposite_size >= 5 * requested_size):
        requested_name = "左" if requested == "left" else "右"
        opposite_name = "左" if opposite == "left" else "右"
        raise ValueError(
            f"{part} 请求侧别与模型标签冲突：检测到{opposite_name}肱骨主体，"
            f"未检测到可靠的{requested_name}肱骨主体"
        )
    return evidence


def _relation(piece, anchor):
    """在参考骨的长轴上比较覆盖，同时衡量另一骨段到其轴线的垂距（毫米）。"""
    delta = piece.xyz - anchor.center
    z = delta @ anchor.axis
    ends = (anchor.xyz - anchor.center) @ anchor.axis
    overlap = min(z.max(), ends.max()) - max(z.min(), ends.min())
    radial = np.linalg.norm(delta - z[:, None] * anchor.axis, axis=1)
    return float(overlap), float(np.median(radial))


def _anchors(groups, level_axis):
    # 优先采用两边都可追踪的同名长段。双侧胫骨有一根骨折时，腓骨更适合分组。
    pair = None
    score = 0.0
    longest = max((p for group in groups for p in group), key=lambda p: p.length)
    for group_index, pieces in enumerate(groups):
        ordered = sorted(pieces, key=lambda p: p.length, reverse=True)
        for index, a in enumerate(ordered):
            for b in ordered[index + 1 :]:
                overlap, distance = _relation(b, a)
                short = b.length < 0.3 * longest.length
                divergent = abs(a.axis @ b.axis) < 0.65
                if divergent:
                    # 斜置时跨肢投影不可靠。两块均为连通体，层范围相交才有共同层可分侧。
                    levels_a, levels_b = a.indices[:, level_axis], b.indices[:, level_axis]
                    if levels_a.max() < levels_b.min() or levels_b.max() < levels_a.min():
                        continue
                elif overlap < 0.45 * b.length and distance < 55:
                    # 腕外两段误标的掌骨可能近似平行，但没有共同的骨干截面。
                    continue
                if divergent or distance < 55 or short or overlap < 0.45 * b.length:
                    # 近距离的并行长段也可能是同一前臂的两骨被误赋相同标签。
                    # 只有另一类标签在两个位置均有独立的骨干支持，才建立双侧候选。
                    supported = set()
                    for mate in groups[1 - group_index]:
                        relations = [_relation(mate, candidate) for candidate in (a, b)]
                        ranges, distances = np.array(relations).T
                        nearest = int(np.argmin(distances))
                        shaft = (a, b)[nearest]
                        if (
                            ranges[nearest] >= max(10.0, 0.45 * min(mate.length, shaft.length))
                            and abs(mate.axis @ shaft.axis) >= 0.65
                            and distances[nearest] <= 65
                            and abs(distances[0] - distances[1]) >= 5
                        ):
                            supported.add(nearest)
                    if len(supported) != 2:
                        continue
                if min(a.length, b.length) > score:
                    pair, score = [a, b], min(a.length, b.length)
    if pair:
        # 最终还会在实际双骨同层复核患者左右轴，避免按单个质心误分交叉肢体。
        return sorted(pair, key=lambda p: -p.center[0])
    return [longest]


def _wrist_limit(labels, label_map, matrix, anchor, anchors):
    """腕骨和掌骨在长轴同一端时，用腕骨位置剔除错误归到尺桡骨的游离手骨。"""
    wrist_ids = label_map.get("carpal", [])
    hand_ids = label_map.get("metacarpal", []) + label_map.get("phalanges_hand", [])
    if not wrist_ids or not hand_ids:
        return None
    wrist = np.argwhere(np.isin(labels, wrist_ids))
    hand = np.argwhere(np.isin(labels, hand_ids))
    if len(wrist) < 8 or len(hand) < 8:
        return None
    axis = anchor.axis
    depths = []
    for points in (wrist, hand):
        xyz = points[:: max(1, len(points) // 8000)] @ matrix.T
        # 每个腕、掌部体素按最近前臂轴归属。两手高低不同，不能用双侧混合中位数。
        distances = []
        for reference in anchors:
            delta = xyz - reference.center
            distances.append(
                np.linalg.norm(delta - np.outer(delta @ reference.axis, reference.axis), axis=1)
            )
        owner = np.argmin(distances, axis=0)
        selected = xyz[owner == anchors.index(anchor)]
        if len(selected) < 8:
            return None
        depths.append(np.median((selected - anchor.center) @ axis))
    wrist_z, hand_z = depths
    sign = np.sign(hand_z)
    if sign * wrist_z <= 0.15 * anchor.length or sign * (hand_z - wrist_z) < 3:
        return None
    return sign * axis, sign * wrist_z


def _assign(groups, anchors, wrist_limits, part):
    selected = [[] for _ in anchors]
    for pieces in groups:
        for piece in pieces:
            if piece in anchors:
                selected[anchors.index(piece)].append(piece)
                continue
            candidates = []
            for index, anchor in enumerate(anchors):
                overlap, distance = _relation(piece, anchor)
                if distance > 65 or overlap < -35:
                    continue
                wrist = wrist_limits[index]
                if wrist is not None and (piece.center - anchor.center) @ wrist[0] > wrist[1]:
                    continue
                candidates.append((np.hypot(distance, max(0.0, -overlap)), index))
            candidates.sort()
            if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5:
                if piece.length >= 0.3 * anchors[0].length:
                    raise ValueError(f"{part} 骨干到两侧距离接近，无法唯一配对")
                continue
            if candidates:
                selected[candidates[0][1]].append(piece)
    return selected


def _require_common_limb(source, selected, ids, matrix, part):
    """两根骨应位于同一肢体内。二者分别来自两条腿时，即使骨间距合理也要停止。"""
    indices = [np.argwhere(selected == i) for i in ids]
    spacing = np.linalg.norm(matrix, axis=0)
    a = indices[0]
    axis = int(
        np.argmax(abs(np.linalg.eigh(np.cov((a[:: max(1, len(a) // 8000)] * spacing).T))[1][:, -1]))
    )
    common = np.intersect1d(*(p[:, axis] for p in indices))
    if len(common) < 3:
        raise ValueError(f"{part} 缺少同侧两骨共同截面")
    planes = np.moveaxis(source, axis, 0)
    bone = np.moveaxis(selected, axis, 0)
    # 选择共同纵向内段，在源网格检查同侧的组织连通性；不依赖是否要求 MPR。
    positions = np.unique(np.rint(np.linspace(0.2, 0.8, 9) * (len(common) - 1)).astype(int))
    connected = 0
    for level in common[positions]:
        labels = bone[level]
        components, _ = ndimage.label(
            (planes[level] > -350) | (labels != 0), structure=np.ones((3, 3), bool)
        )
        owners = [np.bincount(components[labels == i]).argmax() for i in ids]
        connected += owners[0] == owners[1]
    if 2 * connected <= len(positions):
        raise ValueError(f"{part} 两骨在原 CT 内处于分离的肢体，无法确认同侧")


def _side_forearm_labels(labels, selected, label_map, matrix, divider, left):
    """只将本侧的腕骨和肱骨加到临时定向标签中，保持工作分割仅含尺桡骨。"""
    axis, boundary = divider
    humerus = "humerus_left" if left else "humerus_right"
    ids = [*label_map.get("carpal", []), *label_map.get(humerus, [])]
    if not ids:
        return selected
    points = np.argwhere(np.isin(labels, ids))
    own = on_patient_left(points @ matrix[0], boundary[points[:, axis]]) == left
    indices = tuple(points[own].T)
    local = selected.copy()
    local[indices] = labels[indices]
    return local


def _select_forearm(raw, labels, label_map, numbers, matrix, part, diagnostics, *, recover):
    """核实本侧腕肘。只有单侧且有独立腕端标志时才尝试从原 CT 恢复骨干。"""
    # 固定候选抽样、等密度分界和方向拟合的遍历顺序，返回时恢复源图的几何。
    grid = ShaftGrid(raw)
    source = grid.view(sitk.GetArrayViewFromImage(raw))
    labels = grid.view(labels)
    matrix = grid.relative_matrix(matrix)
    landmarks = resolve_forearm_landmarks(source, labels, label_map, matrix, part=part)
    if landmarks is None:
        elbow = verified_humerus_reference(source, labels, label_map, matrix, part=part)
        if elbow is not None:
            diagnostics["proximal_reference"] = elbow
        return None
    diagnostics["proximal_reference"] = {
        "source": "verified_carpal",
        "axis_lps": landmarks.proximal_axis.tolist(),
    }
    diagnostics["wrist_center_zyx"] = grid.source_index(landmarks.wrist_zyx).tolist()
    if not recover:
        return None
    cortices = cortical_forearm_pair(
        source, labels, numbers, matrix, excluded=landmarks.excluded_mask
    )
    if cortices is None:
        return None
    # 两骨都有充分同名标签时，保留模型对关节面、松质骨的完整勾画。
    coverage = [float(np.mean(labels[cortices == i] == i)) for i in numbers]
    diagnostics["model_coverage_by_cortex"] = coverage
    if min(coverage) >= 0.8:
        return None
    selected = identify_forearm_cortices(cortices, numbers, matrix, landmarks, diagnostics)
    recover_wrist_surface(selected, source, numbers, matrix, landmarks)
    recover_elbow_surface(selected, source, numbers, matrix, landmarks)
    diagnostics["selection"] = "ct_cortices"
    return grid.restore(selected)


def prepare_paired_bone(
    raw, segmentation, label_map, part, *, need_mpr, need_vrt, diagnostics=None
):
    """在原网格保留本侧两根骨的有效组件；单侧无侧别模型由请求确定侧别。"""
    _require_shaft_grid(raw, segmentation, part)
    names = PAIRED_BONE_LABELS[part]
    ids = [label_map.get(name, []) for name in names]
    if any(len(i) != 1 or i[0] <= 0 for i in ids) or ids[0] == ids[1]:
        raise ValueError(f"{part} 需要唯一且不同的两骨标签")
    labels = sitk.GetArrayViewFromImage(segmentation)
    matrix = (np.array(raw.GetDirection()).reshape(3, 3) * raw.GetSpacing())[:, ::-1]
    groups = [_pieces(labels, i[0], matrix) for i in ids]
    if not all(groups):
        raise ValueError(f"{part} 缺少一根必要骨的有效标签")
    if diagnostics is None:
        diagnostics = {}
    if names[0] == "ulna":
        side_humerus = _validate_forearm_request_side(
            labels, label_map, matrix, groups, part
        )
        if side_humerus:
            diagnostics["side_humerus_evidence"] = side_humerus
    anchors = _anchors(groups, superior_axis(matrix))
    diagnostics["side_source"] = "request_only" if len(anchors) == 1 else "bilateral_lps"
    source = sitk.GetArrayViewFromImage(raw)
    numbers = tuple(item[0] for item in ids)
    left = part.startswith("左")
    selected = other = divider = None
    if names[0] == "ulna" and len(anchors) == 1:
        selected = _select_forearm(
            raw, labels, label_map, numbers, matrix, part, diagnostics, recover=True
        )
    if selected is None:
        limits = [
            _wrist_limit(labels, label_map, matrix, a, anchors) if names[0] == "ulna" else None
            for a in anchors
        ]
        sides = _assign(groups, anchors, limits, part)
        index = 0 if left or len(sides) == 1 else 1
        own = sides[index]
        if len({p.label for p in own}) != 2:
            raise ValueError(f"{part} 缺少同侧两骨的可靠配对")
        selected = np.zeros_like(labels)
        for piece in own:
            selected[tuple(piece.indices.T)] = piece.label
        diagnostics["selection"] = "model_components"
        if len(sides) == 2:
            points = [np.concatenate([p.indices for p in side]) for side in sides]
            divider = _divider(*points, matrix, labels.shape, part)
            other = points[1 - index]
            if names[0] == "ulna":
                local = _side_forearm_labels(labels, selected, label_map, matrix, divider, left)
                _select_forearm(
                    raw, local, label_map, numbers, matrix, part, diagnostics, recover=False
                )
                del local
    _require_common_limb(source, selected, numbers, matrix, part)
    result = _image(selected, raw)
    mpr = vrt = None
    if need_mpr:
        working = raw if divider is None else _split_ct(raw, selected, other, matrix, divider, left)
        mpr, _ = clean_shaft_ct(working, result, part_name=part)
        del working
    if need_vrt:
        values = np.full(labels.shape, -1000, dtype=np.result_type(source.dtype, np.int16))
        np.copyto(values, source, where=selected != 0)
        vrt = _image(values, raw)
    return result, mpr, vrt
