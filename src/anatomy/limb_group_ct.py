"""用原 CT 的重复横断面核对关节分侧。CT 高密度点只用于分界，不追加模型标签。"""

import numpy as np
from scipy import ndimage

from src.anatomy.shaft_grid import superior_axis
from src.anatomy.shoulder import _bone_components


def _contours(plane, marked, matrix, axis, *, inner=False):
    """同一横断面中，找出含骨、含软组织且有完整皮缘的肢体候选。"""
    spacing = np.linalg.norm(matrix, axis=0)
    skin = plane > -350
    if inner:
        # 在两侧皮肤持续接触时，沿皮缘内缩到含骨主体厚度的一半以上。
        # 只有两套仍含骨的厚实内区都能独立存在时才据此分侧。
        radius = ndimage.distance_transform_edt(skin, sampling=np.delete(spacing, axis))
        depth = np.percentile(radius[tuple(marked.T)], 90)
        skin = radius > max(2.0, 0.6 * depth)
    components, _ = ndimage.label(skin, structure=np.ones((3, 3), bool))
    area = np.prod(np.delete(spacing, axis))
    planar = np.delete(matrix, axis, axis=1)
    boxes = ndimage.find_objects(components)
    counts = np.bincount(components.ravel())
    cortical = np.bincount(components[plane >= 220], minlength=len(counts))
    markings = np.bincount(components[tuple(marked.T)], minlength=len(counts))
    result = []
    for owner in np.flatnonzero((counts * area >= 100) & (cortical * area >= 15)):
        if not owner:
            continue
        box = boxes[owner - 1]
        if any(s.start == 0 or s.stop == size for s, size in zip(box, plane.shape)):
            continue
        # 较薄的床板和近乎全为高密度的支撑物不作为含骨的肢体断面。
        fraction = cortical[owner] / counts[owner]
        extent = np.array([s.stop - s.start for s in box]) * np.delete(spacing, axis)
        if fraction < 0.015 or (not inner and fraction > 0.85) or min(extent) < 8:
            continue
        offset = np.array([s.start for s in box])
        foreground = (components[box] == owner) & (plane[box] >= 220)
        dense = np.argwhere(foreground) + offset
        center = dense.mean(0) @ planar.T
        result.append((counts[owner], dense, center, markings[owner]))
    return result


def _paired_contours(contours, matrix, axis, *, inner=False):
    matches = []
    has_pair = False
    direction = np.delete(matrix[0], axis)
    min_gap = np.abs(matrix[0]).sum() + 1e-6
    for i, (area_a, a, center_a, marked_a) in enumerate(contours):
        for area_b, b, center_b, marked_b in contours[i + 1:]:
            if not (marked_a or marked_b):
                continue
            delta = center_a - center_b
            # 排除与目标体表或骨截面大小明显不符的手指、小块辅具。
            if (min(area_a, area_b) < 0.5 * max(area_a, area_b)
                    or min(len(a), len(b)) < 0.25 * max(len(a), len(b))):
                continue
            has_pair = True
            # 独立皮缘允许前后错位。共享皮缘侵蚀出来的两个内区仍须左右并列。
            if abs(delta[0]) < 15 or (inner and abs(delta[0]) < abs(delta[1])):
                continue
            left, right = (a, b) if delta[0] > 0 else (b, a)
            # 与后续逐层分界一致，只用左右骨面相隔超过一个体素的层作种子。
            if np.min(left @ direction) - np.max(right @ direction) <= min_gap:
                continue
            matches.append((left, right))
    return matches, has_pair


def _unmarked_cortex(contours, plane, marked, matrix, axis, level, limits):
    """在同一完整皮缘内找与标注骨并列的独立骨密度截面，仅用于否决单肘回退。"""
    direction = np.delete(matrix, axis, axis=1)
    spacing = np.linalg.norm(direction, axis=0)
    known = marked[plane[tuple(marked.T)] >= 220]
    if len(known) * np.prod(spacing) < 15:
        return set()
    center = known.mean(0) @ direction.T
    sides = set()
    for _, dense, _, has_marks in contours:
        if not has_marks:
            continue
        low = dense.min(axis=0)
        mask = np.zeros(dense.max(axis=0) - low + 1, dtype=bool)
        mask[tuple((dense - low).T)] = True
        blobs, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
        area = np.bincount(blobs.ravel())
        for owner in np.flatnonzero((area * np.prod(spacing) >= 15) & (area >= 0.25 * len(known))):
            if not owner:
                continue
            pixels = np.argwhere(blobs == owner) + low
            if np.min((np.ptp(pixels, axis=0) + 1) * spacing) < 8:
                continue
            delta = pixels.mean(0) @ direction.T - center
            if abs(delta[0]) < max(15, abs(delta[1])):
                continue
            x = pixels @ direction[0] + level * matrix[0, axis]
            margin = np.abs(matrix[0]).sum()
            if x.max() < limits[0] - margin:
                sides.add(0)
            if x.min() > limits[1] + margin:
                sides.add(1)
    return sides


def ct_limb_pair(source, points, matrix, part, *, elbow_contact=False):
    """在多层中反复见到并列的两套含骨体表时，返回左、右侧的 CT 分界种子。"""
    axis = superior_axis(matrix)
    levels = np.unique(points[:, axis])
    probes = np.unique(levels[np.rint(np.linspace(0, len(levels) - 1, min(len(levels), 25))).astype(int)])
    planes = np.moveaxis(source, axis, 0)
    seeds = [[], []]
    paired_skin_levels = []
    unmarked = [[], []]
    if elbow_contact:
        x = points @ matrix[0]
        limits = x.min(), x.max()
    for level in probes:
        marked = np.delete(points[points[:, axis] == level], axis, axis=1)
        contours = _contours(planes[level], marked, matrix, axis)
        matches, paired_skin = _paired_contours(contours, matrix, axis)
        if paired_skin:
            paired_skin_levels.append(level)
        elif elbow_contact and any(c[-1] for c in contours):
            inner_contours = _contours(planes[level], marked, matrix, axis, inner=True)
            matches, _ = _paired_contours(inner_contours, matrix, axis, inner=True)
            if not matches:
                for side in _unmarked_cortex(contours, planes[level], marked, matrix, axis, level, limits):
                    unmarked[side].append(level)
        if len(matches) > 1:
            raise ValueError(f"{part} 原 CT 存在多组可能的含骨肢体，无法唯一确认侧别")
        if matches:
            for side, pixels in enumerate(matches[0]):
                seeds[side].append(np.insert(pixels, axis, level, axis=1))
    # 少数相邻切片上的游离物不足以构成第二个关节。皮肤局部接触可使部分层面无证据。
    minimum = max(3, int(np.ceil(0.24 * len(probes))))
    step = np.linalg.norm(matrix[:, axis])

    def sustained(sampled_levels):
        return len(sampled_levels) >= minimum and np.ptp(sampled_levels) * step >= 8

    if not sustained([p[0, axis] for p in seeds[0]]):
        if sustained(paired_skin_levels):
            raise ValueError(f"{part} 原 CT 可见两套含骨体表，无法可靠确认左右侧别")
        if any(sustained(levels) for levels in unmarked):
            raise ValueError(f"{part} 共享体表内还有独立未标注长段骨，无法可靠判断请求侧")
        return None
    return [np.concatenate(items) for items in seeds]


def _elbow_body_ids(groups, source, axis):
    """核对断段在原片的完整横断面上是否处于同一体表。"""
    points = np.concatenate(groups)
    low = max(0, points[:, axis].min() - 1)
    box = [slice(None)] * 3
    box[axis] = slice(low, points[:, axis].max() + 2)
    offset = np.zeros(3, dtype=int)
    offset[axis] = low
    tissue = source[tuple(box)] > -350
    tissue[tuple((points - offset).T)] = True
    bodies, _ = ndimage.label(tissue, structure=np.ones((3, 3, 3), bool))
    return [bodies[tuple(g[0] - offset)] for g in groups]


def _repeated_elbow_profile(left, right, axis):
    """比较沿长轴平移后的截面积分布。左右骨粗细有别时再比较相对分布和跨度。"""
    a, b = (np.bincount(p[:, axis] - p[:, axis].min()) for p in (left, right))
    length = min(len(a), len(b))

    def overlap(a, b):
        # 分别对齐两端，取较大的交集以消除存储反向造成的差异。
        return max(np.minimum(a[:length], b[:length]).sum(),
                   np.minimum(a[-length:], b[-length:]).sum())

    if overlap(a, b) >= 0.75 * max(len(left), len(right)):
        return True
    if min(len(left), len(right)) < 0.25 * max(len(left), len(right)):
        return False
    similarity = overlap(a / len(left), b / len(right))
    return similarity * length / max(len(a), len(b)) >= 0.75


def _offset_skin_ends(left, right, source, axis, step):
    """两骨组上下错位时，检查同一原卷内是否各有一段皮缘只覆盖其中一侧。"""
    planes = np.moveaxis(source, axis, 0)
    coverage = []
    for group in (left, right):
        footprint = np.unique(np.delete(group, axis, axis=1), axis=0)
        # 用接近投影中心的半数骨柱追踪组织，避免外缘个别体素出入皮肤。
        distance = np.linalg.norm(footprint - np.median(footprint, axis=0), axis=1)
        core = footprint[distance <= np.median(distance)]
        coverage.append(np.mean(planes[:, core[:, 0], core[:, 1]] > -350, axis=1))
    for own, other, group in zip(coverage, reversed(coverage), (left, right)):
        # 只承认与有骨层连续的组织柱，避免把远处另一段偶然进入视野的体表当作肘。
        runs, _ = ndimage.label(own >= 0.75)
        supported = np.unique(runs[group[:, axis]])
        alone = np.isin(runs, supported[supported > 0]) & (other <= 0.25)
        stretches = ndimage.find_objects(ndimage.label(alone)[0])
        if not any((box[0].stop - box[0].start - 1) * step >= 8 for box in stretches):
            return False
    return True


def elbow_tissue_groups(groups, source, matrix, minimum, part):
    """单套体表内保留断开的肘周骨。重复并列的骨群必须另有可核对的双侧证据。"""
    points = np.concatenate(groups)
    pieces = _bone_components(points, min_extra_voxels=minimum)
    if len(pieces) == 1:
        return groups
    axis = superior_axis(matrix)
    owners = _elbow_body_ids(groups, source, axis)
    if len(set(owners)) > 1:
        return [np.concatenate([g for g, k in zip(groups, owners) if k == owner])
                for owner in np.unique(owners)]
    pieces.sort(key=lambda p: float((p @ matrix[0]).min()))
    bounds = np.array([(x.min(), x.max()) for x in (p @ matrix[0] for p in pieces)])
    # 即使骨面间只有数毫米，也须在合并之前检查是否有两套同高的肘。
    gaps = bounds[1:, 0] - np.maximum.accumulate(bounds[:-1, 1])
    for split in np.flatnonzero(gaps > np.abs(matrix[0]).sum()) + 1:
        right, left = np.concatenate(pieces[:split]), np.concatenate(pieces[split:])
        levels_a, levels_b = (np.unique(p[:, axis]) for p in (left, right))
        common = np.intersect1d(levels_a, levels_b)
        balanced = min(len(left), len(right)) >= 0.5 * max(len(left), len(right))
        if balanced and len(common) >= 0.75 * max(len(levels_a), len(levels_b)):
            raise ValueError(f"{part} 体表内有两套同高肘周骨，无法唯一确认侧别")
        repeated = _repeated_elbow_profile(left, right, axis)
        if not repeated and not _offset_skin_ends(left, right, source, axis, np.linalg.norm(matrix[:, axis])):
            continue
        if len(common) >= 3:
            # 按实际双侧有骨的区间重查，以免全长均匀抽层漏掉可靠的共同截面。
            paired = ct_limb_pair(source, points[np.isin(points[:, axis], common)],
                                  matrix, part, elbow_contact=True)
            if paired is not None:
                cut = 0.5 * ((right @ matrix[0]).max() + (left @ matrix[0]).min())
                if (paired[0] @ matrix[0]).min() > cut > (paired[1] @ matrix[0]).max():
                    return [left, right]
        raise ValueError(f"{part} 体表内有错位的重复肘周骨，无法唯一确认侧别")
    return [points]
