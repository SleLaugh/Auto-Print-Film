"""单套手足标签的原 CT 复核。第二个骨性肢体只用于拒绝歧义请求。"""

import numpy as np
from scipy import ndimage

from src.anatomy.shaft_grid import ShaftGrid


def _bone_spread(mask, spacing):
    """三条主轴上的标准差（毫米），避免用细长金属杆等代替一组骨。"""
    points = np.argwhere(mask) * spacing
    return np.sqrt(np.maximum(0, np.linalg.eigvalsh(np.cov(points.T))))


def _has_unmarked_body(core, source, marked, spacing, *, anchors=None, reference=None, long_axis=None):
    components, count = ndimage.label(core, structure=np.ones((3, 3, 3), bool))
    if not count or (reference is None and count < 2):
        return False
    bone = source >= 250
    # 末节也可能来自另一只手足。只用带腕跗或掌跖骨依据的体表作为本侧参照，
    # 避免两侧趾骨之间的距离扩大参照宽度，使完整对侧看起来过小。
    fixed = np.zeros(count + 1, dtype=bool)
    fixed[np.unique(components[marked if anchors is None else anchors])] = True
    selected_bone = marked & bone & core & fixed[components] if reference is None else reference
    reference_count = np.count_nonzero(selected_bone)
    if reference_count < 4:
        return False

    # 须同时具有软组织与相当体量的骨密度核心。床板外壳和少量高密度噪声不够。
    # 只把尚未被标签解释的骨密度作为对侧证据，游离指趾自身不计入。
    unexplained = bone & ~marked
    bone_counts = np.bincount(components[unexplained], minlength=count + 1)
    tissue_counts = np.bincount(components[(source >= -150) & (source <= 150)], minlength=count + 1)
    min_bone = max(4, 150 / np.prod(spacing), 0.3 * reference_count)
    candidates = (bone_counts >= min_bone) & (tissue_counts >= 0.2 * bone_counts)
    candidates[0] = False
    candidates[fixed] = False
    if not candidates.any():
        return False

    reference_spread = _bone_spread(selected_bone, spacing)
    for owner in np.flatnonzero(candidates):
        candidate = unexplained & (components == owner)
        spread = _bone_spread(candidate, spacing)
        if np.any(spread < np.maximum(1, 0.4 * reference_spread)):
            continue
        if long_axis is not None and not _spans_limb(candidate, selected_bone, long_axis, spacing):
            continue
        return True
    return False


def _spans_limb(candidate, reference, long_axis, spacing):
    """体表相连时，对侧骨簇须具有可比的纵向范围，避免把近端延续的前臂当成另一只手。"""
    projection = spacing * long_axis
    own = np.argwhere(reference) @ projection
    other = np.argwhere(candidate) @ projection
    # 取主体的 90% 范围。可沿长轴错开，但两者须有实际纵向重叠，
    # 且候选骨须贯穿自身近、中、远段。
    low, high = np.percentile(own, (5, 95))
    begin, end = np.percentile(other, (5, 95))
    overlap = min(high, end) - max(low, begin)
    if end - begin < 0.6 * (high - low) or overlap < 0.3 * (high - low) or end <= begin:
        return False
    counts = np.histogram(other, bins=3, range=(begin, end))[0]
    return counts.min() >= 0.05 * len(other)


def _has_lateral_bone_mass(core, source, marked, spacing, long_axis):
    """体表全长相贴时，从已标手足的宽、厚两个方向复核另一团骨性组织。"""
    reference = marked & core & (source >= 250)
    if np.count_nonzero(reference) < 4:
        return False
    # 含低密度模型边缘。投影到长轴的垂面，用本手足的横向主轴检查外侧，
    # 即便长轴恰沿患者左右方向也能验证是否存在第二个主体，无需为其指定左右。
    points = np.argwhere(marked) * spacing
    centered = points - points.mean(axis=0)
    cross_section = centered - np.outer(centered @ long_axis, long_axis)
    _, axes = np.linalg.eigh(cross_section.T @ cross_section)
    indices = np.ogrid[tuple(slice(0, n) for n in core.shape)]
    for axis in axes[:, -2:].T:
        edges = points @ axis
        projection = sum(i * coeff for i, coeff in zip(indices, spacing * axis))
        for half in (projection < edges.min() - 1, projection > edges.max() + 1):
            if _has_unmarked_body(core & half, source, marked, spacing,
                                  reference=reference, long_axis=long_axis):
                return True
    return False


def check_unlabeled_limb(raw, source, labels, ids, part):
    """在标准索引顺序的约 2 mm 网格上，比较独立体表内的实际骨密度及三维跨度。"""
    # 先统一轴顺序与正负，确保反向存储及无插值换轴仍检查相同的原 CT 体素。
    grid = ShaftGrid(raw)
    spacing = np.asarray(raw.GetSpacing())[::-1][list(grid.order)]
    stride = np.maximum(1, np.rint(2 / spacing).astype(int))
    sample = tuple(slice(None, None, step) for step in stride)
    source = grid.view(source)[sample]
    labels = grid.view(labels)[sample]
    spacing = spacing * stride
    marked = np.isin(labels, ids)
    # 内缩 4 mm 削弱床板外缘和薄皮肤搭接，不改动交付分割或 HU。
    radii = np.ceil(4 / spacing).astype(int)
    offsets = np.ogrid[tuple(slice(-r, r + 1) for r in radii)]
    kernel = sum((delta * size) ** 2 for delta, size in zip(offsets, spacing)) <= 16
    core = ndimage.binary_erosion(source > -350, kernel)
    error = f"{part} 原 CT 中另一组骨性组织含未标注骨块，无法确认请求侧"
    anchors = (labels == ids[0]) | (labels == ids[1])
    if _has_unmarked_body(core, source, marked, spacing, anchors=anchors):
        raise ValueError(error)

    # 足跟或近端可连成一块。在已标侧的腕/跗到指/趾主方向上取掌跖中段，
    # 单独检查前足或手掌。中段取三类骨中心的相邻中点之间，不推测视野中线。
    centers = []
    for number in ids:
        points = np.argwhere(labels == number)
        if not len(points):
            return
        centers.append(points.mean(axis=0))
    proximal, middle, distal = centers
    long_axis = (distal - proximal) * spacing
    length = np.linalg.norm(long_axis)
    if length < 1e-6:
        return
    long_axis /= length
    axis = np.argmax(np.abs(long_axis))
    ends = sorted((0.5 * (middle[axis] + proximal[axis]), 0.5 * (middle[axis] + distal[axis])))
    slab = [slice(None)] * 3
    slab[axis] = slice(int(np.ceil(ends[0])), int(np.floor(ends[1])) + 1)
    slab = tuple(slab)
    if _has_unmarked_body(core[slab], source[slab], marked[slab], spacing, anchors=anchors[slab]):
        raise ValueError(error)
    if _has_lateral_bone_mass(core, source, marked, spacing, long_axis):
        raise ValueError(error)
