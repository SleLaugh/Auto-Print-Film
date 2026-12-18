"""按腕/跗、掌/跖、指/趾三类骨群分侧，保留分散小骨及源 CT 灰度。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from src.anatomy.hand_foot_unlabeled_limb import check_unlabeled_limb
from src.anatomy.long_bone import _divider, _image, _require_shaft_grid, _split_ct
from src.anatomy.shaft_grid import on_patient_left
from src.anatomy.shoulder import _bone_components
from src.models.enums import HAND_FOOT_LABELS


def _piece_distances(pieces, spacing, limit, *, anchored=None):
    """以骨块间最近体素的毫米距离连边。只在包围盒足够近时计算实际间距。"""
    gaps = np.full((len(pieces), len(pieces)), np.inf)
    bounds = [(p.min(0), p.max(0)) for p in pieces]
    for i, a in enumerate(pieces):
        tree = None
        for j in range(i + 1, len(pieces)):
            if anchored is not None and anchored[i] and anchored[j]:
                continue
            lo = np.maximum(bounds[i][0], bounds[j][0])
            hi = np.minimum(bounds[i][1], bounds[j][1])
            if np.linalg.norm(np.maximum(0, lo - hi) * spacing) > limit:
                continue
            if tree is None:
                tree = cKDTree(a * spacing)
            distances, _ = tree.query(pieces[j] * spacing, distance_upper_bound=limit + 1e-6)
            gaps[i, j] = gaps[j, i] = distances.min()
    return gaps


def _proximal_groups(pieces, labels, number, spacing, part):
    """用腕骨或跗骨判断近端候选，防止相邻的指趾把两侧连成一侧。"""
    roots, owners = [], []
    for i, piece in enumerate(pieces):
        points = piece[labels[tuple(piece.T)] == number]
        if not len(points):
            continue
        # 共用连通块工具要求主体至少有八个体素。独立的小骨直接保留。
        fragments = _bone_components(points, min_extra_voxels=1) if len(points) >= 8 else [points]
        roots.extend(fragments)
        owners.extend([i] * len(fragments))
    # 同侧分散的腕骨/跗骨之间允许跨越小关节间隙。
    gaps = _piece_distances(roots, spacing, 8.0)
    count, groups = connected_components(np.isfinite(gaps), directed=False)
    if count > 2:
        raise ValueError(f"{part} 近端骨群过多，无法可靠分侧")
    anchors = [np.unique(np.array(owners)[groups == i]) for i in range(count)]
    if count == 2 and np.intersect1d(*anchors).size:
        raise ValueError(f"{part} 两侧骨群相连，无法可靠分侧")
    return anchors


def _tilted_foot_groups(tissue, pieces, present, axis, spacing):
    """沿足长方向在每层独立找皮缘间的空气隙，以整块骨跨层核实同侧归属。"""
    if not (present.sum(axis=0) >= 2).all():
        return [], None
    spans = np.max([p.max(axis=0) for p in pieces], axis=0) - np.min(
        [p.min(axis=0) for p in pieces], axis=0
    )
    depth = max((i for i in range(3) if i != axis), key=lambda i: spans[i] * spacing[i])
    # 两条组织带之间的空气隙确定该层中线。足跟接触层、趾间多个空隙
    # 均不提供方向证据，仅沿相邻已确认层插值，再逐层核算实际接触面积。
    profiles = np.moveaxis(tissue, (depth, axis), (0, 1)).sum(axis=2)
    occupied = profiles > 0
    starts = occupied[:, 1:] & ~occupied[:, :-1]
    ends = occupied[:, :-1] & ~occupied[:, 1:]
    two = (starts.sum(axis=1) + occupied[:, 0]) == 2
    if not two.any():
        return [], None
    inner_low = ends[two].argmax(axis=1)
    inner_high = occupied.shape[1] - 1 - starts[two, ::-1].argmax(axis=1)
    levels = np.arange(len(profiles))
    cut = np.interp(levels, levels[two], 0.5 * (inner_low + inner_high))
    low, high = np.floor(cut).astype(int), np.ceil(cut).astype(int)
    # 中线在两个体素之间时，两邻均须通过，避免换轴翻转时舍入方向改变结果。
    area = np.maximum(profiles[levels, low], profiles[levels, high]).sum()
    total = profiles.sum(axis=0)
    peak = min(total[:low.min()].max(initial=0), total[high.max()+1:].max(initial=0))
    small_contact = area * np.prod(np.delete(spacing, axis)) <= 25 and area <= 0.05 * peak
    # 接触较宽时，仅有一条能穿过软组织的线不足以分侧。每个骨块须有过半
    # 体素位于两条独立皮缘清楚可见的层，且整块骨均须在下面的同一侧。
    if not small_contact and any(two[p[:, depth]].sum() * 2 <= len(p) for p in pieces):
        return [], None
    groups = [[], []]
    for i, p in enumerate(pieces):
        if np.all(p[:, axis] < low[p[:, depth]]):
            groups[0].append(i)
        elif np.all(p[:, axis] > high[p[:, depth]]):
            groups[1].append(i)
        else:
            return [], None
    if not all(members and present[members].any(axis=0).all() for members in groups):
        return [], None
    shape = [1, 1, 1]
    shape[depth] = len(cut)
    return [np.array(members) for members in groups], (axis, cut.reshape(shape))


def _skin_contact_groups(tissue, pieces, present, matrix, part):
    """在靠近患者左右轴的方向查找仅有少量软组织接触的分界面。"""
    spacing = np.linalg.norm(matrix, axis=0)
    axis = int(np.argmax(np.abs(matrix[0]) / spacing))
    area = tissue.sum(axis=tuple(i for i in range(3) if i != axis))
    area_mm2 = area * np.prod(np.delete(spacing, axis))
    # 分界面最多有 25 mm² 组织，且只占两边较小一侧峰值截面的 5%。
    # 候选面不得穿过任何已有骨块，两侧还必须各自含有完整三类标签。
    peaks = np.minimum(np.maximum.accumulate(area), np.maximum.accumulate(area[::-1])[::-1])
    candidates = np.flatnonzero((area_mm2 <= 25) & (area <= 0.05 * peaks))
    ranges = np.array([(p[:, axis].min(), p[:, axis].max()) for p in pieces])
    groups = []
    accepted = []
    for cut in candidates:
        before, after = ranges[:, 1] < cut, ranges[:, 0] > cut
        if not (before | after).all() or not (
            present[before].any(axis=0).all() and present[after].any(axis=0).all()
        ):
            continue
        left_of_cut = np.flatnonzero(before)
        if groups and not np.array_equal(groups[0], left_of_cut):
            raise ValueError(f"{part} 存在多个分配结果不同的皮肤接触分界")
        groups = [left_of_cut, np.flatnonzero(after)]
        accepted.append(cut)
    if not groups and part.endswith("足"):
        return _tilted_foot_groups(tissue, pieces, present, axis, spacing)
    if not groups:
        return [], None
    # 取穿过组织最少的有效截面，平坦谷底优先取中心，等距时按患者方向选取。
    best = np.array(accepted)[area[accepted] == area[accepted].min()]
    distance = np.abs(best - (best[0] + best[-1]) / 2)
    nearest = best[distance == distance.min()]
    cut = nearest[np.argmax(matrix[0, axis] * nearest)]
    return groups, (axis, cut)


def _separate_bodies(points, pieces, present, source, matrix, part):
    """仅以各自含有三类骨的独立体表作为分侧证据，允许骨块间有软组织间隙。"""
    # 掌弓、足底等软组织可以在骨包围盒外连通。须按原 CT 的完整体表判定，
    # 否则裁剪本身能制造两个看似独立的肢体。
    tissue = source > -350
    tissue[tuple(points.T)] = True
    bodies, _ = ndimage.label(tissue, structure=np.ones((3, 3, 3), bool))
    owners = np.array([bodies[tuple(piece[0])] for piece in pieces])
    complete = [
        np.flatnonzero(owners == owner) for owner in np.unique(owners[present[:, 0]])
        if present[owners == owner].any(axis=0).all()
    ]
    if len(complete) == 1 and len(complete[0]) < len(pieces):
        # 完整侧之外，另一独立体表若有至少两类骨且在患者左右方向完全分开，
        # 不能按“单侧”将两者合并。仅一个游离指趾标签不足以作此判断。
        full_owner = owners[complete[0][0]]
        full_points = np.concatenate([pieces[i] for i in complete[0]])
        full_x = full_points @ matrix[0]
        tolerance = np.abs(matrix[0]).sum()
        for owner in np.unique(owners[owners != full_owner]):
            members = np.flatnonzero(owners == owner)
            if present[members].any(axis=0).sum() < 2:
                continue
            other_x = np.concatenate([pieces[i] for i in members]) @ matrix[0]
            if max(other_x.min() - full_x.max(), full_x.min() - other_x.max()) > tolerance:
                raise ValueError(f"{part} 另一独立体表存在不完整骨群，无法确认双侧三类骨")
    if len(complete) == 1 and len(complete[0]) == len(pieces):
        # 两侧脚跟皮肤接触会形成单一体表，查找可核实的小接触面。
        # 接触面积取该体表的完整截面。排除未连接的床板和其他物体。
        np.equal(bodies, owners[0], out=tissue)
        del bodies
        separate, contact_cut = _skin_contact_groups(tissue, pieces, present, matrix, part)
        if separate:
            return separate, contact_cut
    if len(complete) > 2:
        raise ValueError(f"{part} 存在多组独立的完整骨群，无法可靠分侧")
    return complete, None


def _has_extra_metatarsal_shafts(middle, projections, direction):
    """在跖骨近中远三处寻找同时贯穿一段的骨干，兼容前后错位并排除前后碎片。"""
    step = np.abs(direction).sum()  # 26 邻域一步在足长方向的最大投影距离
    near, far = np.percentile(projections, [10, 90])
    # 每段覆盖主体长度的五分之一，至少跨四个邻域步长，避免用单层的散点计数。
    width = max((far - near) / 5, 4 * step)
    for center in np.percentile(projections, [25, 50, 75]):
        lo, hi = center - width / 2, center + width / 2
        band = middle[(projections >= lo) & (projections <= hi)]
        if len(band) < 8 or width == 0:
            continue
        spans = (piece @ direction for piece in _bone_components(band, min_extra_voxels=1))
        if sum(s.min() <= lo + step and s.max() >= hi - step for s in spans) > 5:
            return True
    return False


def _check_single_forefoot(points, labels, ids, source, matrix, part, piece_counts):
    """在回退到单足前，核验跖骨干条数及跖骨近端向趾端的独立体表。"""
    values = labels[tuple(points.T)]
    tarsal, middle, toes = (points[values == number] for number in ids)
    # 跗骨至趾骨的物理方向投回数组坐标。换轴、反向或斜摆时仍沿足长去掉跟部。
    direction = matrix.T @ (matrix @ (toes.mean(0) - tarsal.mean(0)))
    projections = middle @ direction
    # 即使足底或跟骨相贴，多于五条同时穿过中段的跖骨干也无法按普通单足交付。
    if _has_extra_metatarsal_shafts(middle, projections, direction):
        raise ValueError(f"{part} 同一段存在超过五条独立跖骨干，无法可靠分侧")
    if not np.all(piece_counts[1:] >= 2):
        return
    start, center = np.percentile(projections, [10, 50])
    if start >= center:
        return
    tissue = source > -350
    tissue[tuple(points.T)] = True
    y, x = np.ogrid[:tissue.shape[1], :tissue.shape[2]]
    in_plane = y * direction[1] + x * direction[2]
    for z, layer in enumerate(tissue):
        layer &= in_plane + z * direction[0] >= start
    # 只标记剩余组织所在包围盒，保留越出骨缘的足底软组织。
    box = ndimage.find_objects(tissue, max_label=1)[0]
    bodies, _ = ndimage.label(tissue[box], structure=np.ones((3, 3, 3), bool))
    offset = np.array([s.start for s in box])
    # 两处体表都须包含近半段跖骨和趾骨，孤立的末节不能否决整足。
    shafts = middle[(projections <= center) & tissue[tuple(middle.T)]] - offset
    digits = toes[tissue[tuple(toes.T)]] - offset
    if np.intersect1d(bodies[tuple(shafts.T)], bodies[tuple(digits.T)]).size >= 2:
        raise ValueError(f"{part} 足跟相连且存在独立的前足骨群，无法可靠分侧")


def _piece_owners(pieces, present, anchors, matrix, part):
    """已由体表或近端确认的骨块维持原归属，其余按关节间隙距离分配。"""
    # 以完整骨块为单位分配。允许在 25 mm 内跨过关节空隙，逐段追至分散的末节。
    anchored = np.zeros(len(pieces), dtype=bool)
    anchored[np.concatenate(anchors)] = True
    if anchored.all():
        owners = np.empty(len(pieces), dtype=np.intp)
        for side, pieces_on_side in enumerate(anchors):
            owners[pieces_on_side] = side
        return owners
    gaps = _piece_distances(pieces, np.linalg.norm(matrix, axis=0), 25.0, anchored=anchored)
    costs = np.array([
        dijkstra(gaps, directed=False, indices=indices, min_only=True)
        for indices in anchors
    ])
    unreachable = ~np.isfinite(costs.min(axis=0))
    if unreachable.any() and (len(anchors) > 1 or present[unreachable, 1].any()):
        raise ValueError(f"{part} 存在远离近端的独立骨群，无法确认同侧")
    # 双足体表未能固定归属时，游离骨若能沿关节间隙到达两个近端，
    # 前后错位可让整条跖骨更靠近对侧。最短路只衡量距离，不能证明侧别。
    if len(anchors) == 2 and part.endswith("足"):
        contested = np.flatnonzero(~anchored & np.isfinite(costs).all(axis=0))
        if len(contested):
            centers = []
            for group in anchors:
                fixed_middle = [pieces[i] for i in group if present[i, 1]]
                if not fixed_middle:
                    raise ValueError(f"{part} 骨块可达两侧近端，缺少独立跖骨参照")
                centers.append(np.concatenate(fixed_middle).mean(0) @ matrix[0])
            midpoint = np.mean(centers)
            for i in contested:
                # 两侧已确认的跖骨和关节间隙必须给出相同归属。
                side = costs[:, i].argmin()
                if np.any((pieces[i] @ matrix[0] - midpoint) * (centers[side] - midpoint) <= 0):
                    raise ValueError(f"{part} 骨块侧别与已确认跖骨的位置不一致")
    if len(anchors) == 2 and np.any(np.isclose(costs[0], costs[1], atol=1e-6, rtol=0)):
        raise ValueError(f"{part} 存在无法唯一分侧的骨块")
    return costs.argmin(axis=0)


def _sides(labels, ids, matrix, part, source):
    """按完整连通块归属分侧。先分近端，再沿关节间隙追到末节，不设骨块体积下限。"""
    target = labels == ids[0]
    for number in ids[1:]:
        target |= labels == number
    points = np.argwhere(target)
    del target
    if len(points) < 8:
        raise ValueError(f"{part} 缺少可靠的手足骨群")
    pieces = _bone_components(points, min_extra_voxels=1)
    present = np.array([
        [np.any(values == number) for number in ids]
        for values in (labels[tuple(p.T)] for p in pieces)
    ])
    if not present.any(axis=0).all():
        raise ValueError(f"{part} 缺少必要的骨群标签")
    spacing = np.linalg.norm(matrix, axis=0)
    # 体表分开的两套完整骨群优先确定归属。仅按骨间距离会让分离的指趾
    # 跨越空气归入另一侧。另检查同类标签是否分散在另一侧的不完整体表。
    anchors = []
    contact_cut = None
    piece_counts = present.sum(axis=0)
    if piece_counts[0] > 1 or np.count_nonzero(piece_counts > 1) >= 2:
        bodies, contact_cut = _separate_bodies(points, pieces, present, source, matrix, part)
        if len(bodies) == 2:
            anchors = bodies
    if not anchors:
        anchors = _proximal_groups(pieces, labels, ids[0], spacing, part)
    # 体表接触而前足分开时，再用各自连接的掌跖骨判断能否合并。
    attached = np.flatnonzero(present[:, 0] & present[:, 1])
    if len(anchors) == 1 and len(attached) > 1:
        middle = [pieces[i][labels[tuple(pieces[i].T)] == ids[1]] for i in attached]
        gaps = _piece_distances(middle, spacing, 25.0)
        count, groups = connected_components(np.isfinite(gaps), directed=False)
        if count > 2:
            raise ValueError(f"{part} 存在多组独立的掌跖骨，无法可靠分侧")
        if count == 2:
            anchors = [attached[groups == i] for i in range(count)]
    count = len(anchors)
    if count == 1 and part.endswith("足"):
        _check_single_forefoot(points, labels, ids, source, matrix, part, piece_counts)
    # 单一主体之外仅有指趾骨时，不因掌指或跖趾间的长距离漏标丢弃独立末节。
    if count == 1 and np.count_nonzero(present[:, :2].any(axis=1)) == 1:
        return [points], None
    del points
    owners = _piece_owners(pieces, present, anchors, matrix, part)
    sides = []
    for i in range(count):
        if not present[owners == i].any(axis=0).all():
            raise ValueError(f"{part} 缺少同侧三类骨群的可靠配对")
        sides.append(np.concatenate([p for j, p in enumerate(pieces) if owners[j] == i]))
    if count == 2:
        # LPS 的 +X 向患者左。三组骨均须能确认同一左右关系，避免按存储轴或床中心分侧。
        centers = []
        for side in sides:
            x = side @ matrix[0]
            values = labels[tuple(side.T)]
            centers.append(np.array([x[values == number].mean() for number in ids]))
        if centers[0][0] < centers[1][0]:
            centers.reverse()
            sides.reverse()
        if np.any(centers[0] - centers[1] <= np.abs(matrix[0]).sum()):
            raise ValueError(f"{part} 三类骨群的患者左右关系不明确")
    return sides, contact_cut


def _separate_contour_ct(raw, source, sides, matrix, index, need_mpr, part):
    """骨缘投影无法分界时，用全卷独立体表核实两侧，保留本侧原始 HU。"""
    tissue = source > -350
    for points in sides:
        tissue[tuple(points.T)] = True
    components, _ = ndimage.label(tissue, structure=np.ones((3, 3, 3), bool))
    owners = [np.unique(components[tuple(points.T)]) for points in sides]
    if any(len(group) != 1 for group in owners) or owners[0][0] == owners[1][0]:
        raise ValueError(f"{part} 左右骨投影无法分界，体表也无法独立确认两侧")
    if not need_mpr:
        return None
    # 未与骨相连的背景沿两组骨的患者左右中心分开。已确认的完整体表优先。
    split = 0.5 * sum(points.mean(0) @ matrix[0] for points in sides)
    y, x = np.ogrid[:source.shape[1], :source.shape[2]]
    in_plane = y * matrix[0, 1] + x * matrix[0, 2]
    data = source.astype(np.result_type(source.dtype, np.int16), copy=True)
    for level, plane in enumerate(data):
        other_half = on_patient_left(in_plane + level * matrix[0, 0], split) != (index == 0)
        own = components[level] == owners[index][0]
        other = components[level] == owners[1 - index][0]
        plane[other | (other_half & ~own)] = -1000
    return _image(data, raw)


def _contact_ct(raw, source, matrix, contact_cut, own_point):
    """沿已核实的皮肤分界切 CT，避免局部接触影响同层远处的独立组织。"""
    axis, cut = contact_cut
    shape = [1, 1, 1]
    shape[axis] = source.shape[axis]
    coordinate = np.arange(source.shape[axis]).reshape(shape)
    sign = np.sign(matrix[0, axis])
    half = on_patient_left(sign * coordinate, sign * cut)
    # 选骨已核实每一整块都严格位于分界的一侧，用本侧骨点取对应半区。
    if not np.broadcast_to(half, source.shape)[tuple(own_point)]:
        half = ~half
    dtype = np.result_type(source.dtype, np.int16)
    return _image(np.where(half, source.astype(dtype, copy=False), -1000), raw)


def prepare_hand_foot(raw, segmentation, label_map, part, *, need_mpr, need_vrt, diagnostics=None):
    """返回原网格本侧分割、按需生成的 MPR 和 VRT 工作 CT。单侧只能沿用请求侧。"""
    _require_shaft_grid(raw, segmentation, part)
    mapping = [label_map.get(name, []) for name in HAND_FOOT_LABELS[part]]
    if any(len(v) != 1 or v[0] <= 0 for v in mapping) or len({v[0] for v in mapping}) != 3:
        raise ValueError(f"{part} 需要唯一且不同的三类骨群标签")
    labels = sitk.GetArrayViewFromImage(segmentation)
    matrix = (np.array(raw.GetDirection()).reshape(3, 3) * raw.GetSpacing())[:, ::-1]
    source = sitk.GetArrayViewFromImage(raw)
    ids = [v[0] for v in mapping]
    sides, contact_cut = _sides(labels, ids, matrix, part, source)
    if len(sides) == 1:
        check_unlabeled_limb(raw, source, labels, ids, part)
    bilateral = len(sides) == 2
    index = int(bilateral and part.startswith("右"))
    selected = np.zeros_like(labels)
    indices = tuple(sides[index].T)
    selected[indices] = labels[indices]
    if diagnostics is not None:
        diagnostics["side_source"] = "bilateral_lps" if bilateral else "request_only"
        diagnostics["selection"] = "model_components"
    mpr = vrt = None
    if bilateral:
        try:
            divider = _divider(*sides, matrix, labels.shape, part)
        except ValueError:
            # 原始轴位可无共同层，斜摆也可使骨缘投影重叠。仍须独立核实两侧。
            mpr = _separate_contour_ct(raw, source, sides, matrix, index, need_mpr, part)
        else:
            if need_mpr and contact_cut is not None:
                mpr = _contact_ct(raw, source, matrix, contact_cut, sides[index][0])
            elif need_mpr:
                mpr = _split_ct(raw, selected, sides[1 - index], matrix, divider,
                                index == 0, own=sides[index])
    elif need_mpr:
        mpr = sitk.Image(raw)
    if need_vrt:
        values = np.full(labels.shape, -1000, dtype=np.result_type(source.dtype, np.int16))
        values[indices] = source[indices]
        vrt = _image(values, raw)
    return _image(selected, raw), mpr, vrt
