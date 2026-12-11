"""仅从原 CT 骨性结构恢复尺桡骨腕、肘关节面，保持原网格与密度值。"""

import numpy as np
from scipy import ndimage

from src.reconstruction.vrt_framing import BONE_THRESHOLD_HU


def _distal_frame(selected, ids, matrix, landmarks):
    """离腕骨中心 25–60 mm 处的两条骨干决定横向，腕骨本身不参与拟合。"""
    center = landmarks.wrist_zyx
    pts = np.argwhere(selected != 0)
    xyz = (pts - center) @ matrix.T
    axis = np.linalg.eigh(np.cov(xyz.T))[1][:, -1]
    axis *= np.sign(axis @ landmarks.proximal_axis)
    depth = xyz @ axis
    band = (depth > 25) & (depth < 60)
    labels = selected[tuple(pts.T)]
    anchors = [xyz[band & (labels == i)] for i in ids]
    if min(map(len, anchors)) < 32:
        return None
    ulna, radius = [p.mean(axis=0) for p in anchors]
    transverse = ulna - radius
    transverse -= axis * (axis @ transverse)
    width = np.linalg.norm(transverse)
    if width < 10:
        return None
    transverse /= width
    return axis, transverse, 0.5 * (ulna + radius) @ transverse, width


def recover_wrist_surface(selected, raw, ids, matrix, landmarks):
    """只改任务内选骨。已确认有两条皮质且有独立腕端标志时才调用。"""
    frame = _distal_frame(selected, ids, matrix, landmarks)
    if frame is None:
        return
    axis, transverse, mid, _ = frame
    spacing = np.linalg.norm(matrix, axis=0)
    # 取面内采样最细的源层，避免跨厚层的部分容积桥。等间距时优先同时经过两骨的纵断面。
    alignment = abs(np.cross(axis, transverse) @ (matrix / spacing))
    cut = int(np.argmax(np.where(np.isclose(spacing, spacing.max()), alignment, -1)))
    area = np.prod(spacing) / spacing[cut]
    kernel = ndimage.generate_binary_structure(3, 1)
    np.moveaxis(kernel, cut, 0)[[0, 2]] = False
    center = landmarks.wrist_zyx
    margin = np.ceil(55 / spacing).astype(int)
    low = np.maximum(0, np.floor(center).astype(int) - margin)
    region = tuple(slice(a, b) for a, b in zip(low, np.ceil(center).astype(int) + margin))
    hu = raw[region]
    work = selected[region]
    idx = np.nonzero(hu >= BONE_THRESHOLD_HU)
    original = work[idx]
    xyz = (np.column_stack(idx) + low - center) @ matrix.T
    z, x = xyz @ axis, xyz @ transverse - mid
    forbidden = (z < 2) | landmarks.excluded_mask[region][idx]
    seeds = [(original == i) & (z >= 14) & (side * x > 0) for i, side in zip(ids, (1, -1))]
    for threshold in (BONE_THRESHOLD_HU, 220, 260, 300, 350, 400, 475):
        cc, count = ndimage.label(hu >= threshold, structure=kernel)
        part = cc[idx]
        valid = np.ones(count + 1, bool)
        valid[0] = False
        valid[part[forbidden]] = False
        # 只接收真正碰到一根骨干的同层结构，不能由上一档新增的像素继续向外生长。
        support = [np.bincount(part[hit], minlength=count + 1) * area >= 2 for hit in seeds]
        targets = np.zeros(count + 1, work.dtype)
        for i, ok in zip(ids, support):
            targets[valid & (support[0] ^ support[1]) & ok] = i
        new = targets[part]
        keep = (new != 0) & (z < 28)
        work[tuple(p[keep] for p in idx)] = new[keep]
    _correct_crossed_end(work, low, center, matrix, ids, frame)
    _complete_distal_surface(hu, work, ids, idx, forbidden, z, np.prod(spacing))


def _correct_crossed_end(work, low, center, matrix, ids, frame):
    """一侧骨端经薄桥并入另一骨时，只纠正跨入对面骨干且与其连续的局部标签。"""
    axis, transverse, mid, width = frame
    pts = np.argwhere(work != 0)
    xyz = (pts + low - center) @ matrix.T
    z, x = xyz @ axis, xyz @ transverse - mid
    for i, side in zip(ids, (1, -1)):
        own = work == i
        crossed = (z < 25) & (side * x > 0) & ~own[tuple(pts.T)]
        if np.count_nonzero(crossed & (side * x > 0.25 * width)) * abs(np.linalg.det(matrix)) < 100:
            continue
        allowed = own.copy()
        allowed[tuple(pts[crossed].T)] = True
        work[ndimage.binary_propagation(own, mask=allowed)] = i


def _complete_distal_surface(hu, work, ids, idx, forbidden, depth, voxel_volume):
    """在原 CT 上复核独立、短小的高密度端面，修正局部缺口或被邻骨占用的窄边。"""
    existing = work[idx]
    for threshold in (475, 550):
        components, count = ndimage.label(hu >= threshold)
        part = components[idx]
        sizes = np.bincount(part, minlength=count + 1)
        valid = sizes * voxel_volume >= 100
        valid[0] = False
        valid[part[forbidden | (depth >= 28)]] = False
        for label in ids:
            hits = np.bincount(part[existing == label], minlength=count + 1)
            take = (valid & (hits > 0.8 * sizes))[part]
            work[tuple(p[take] for p in idx)] = label


def recover_elbow_surface(selected, raw, ids, matrix, landmarks):
    """只在已有骨干的肘端补连续皮质。跨过间隙或沿高密度桥延伸到上臂的整块都不取。"""
    pts = np.argwhere(selected)
    xyz = pts @ matrix.T
    axis = np.linalg.eigh(np.cov(xyz.T))[1][:, -1]
    axis *= np.sign(axis @ landmarks.proximal_axis)
    labels, z = selected[tuple(pts.T)], xyz @ axis
    ends = [np.max(z[labels == i]) for i in ids]
    tips = [pts[(labels == i) & (z >= end - 15)] for end, i in zip(ends, ids)]
    spacing = np.linalg.norm(matrix, axis=0)
    center = np.mean([p.mean(axis=0) for p in tips], axis=0)
    margin = np.ceil(60 / spacing).astype(int)
    low = np.maximum(0, np.floor(center).astype(int) - margin)
    region = tuple(slice(a, b) for a, b in zip(low, np.ceil(center).astype(int) + margin))
    hu = raw[region]
    work = selected[region]
    idx = np.nonzero(hu >= BONE_THRESHOLD_HU)
    depth = (np.column_stack(idx) + low) @ matrix.T @ axis
    old = work[idx]
    excluded = landmarks.excluded_mask[region][idx]
    volume = np.prod(spacing)
    for threshold in (350, 500, 625, 700, 850):
        cc, count = ndimage.label(hu >= threshold)
        part = cc[idx]
        sizes = np.bincount(part, minlength=count + 1)
        for i, end in zip(ids, ends):
            hits = np.bincount(part[old == i], minlength=count + 1)
            valid = (hits >= 0.75 * sizes) & (sizes * volume >= 100)
            valid[0] = False
            valid[part[excluded | (depth > end + 9) | ((old != 0) & (old != i))]] = False
            keep = valid[part] & (depth >= end - 35)
            work[tuple(p[keep] for p in idx)] = i
    # 厚层中的桡骨头可能只在一张原始断面内显出关节面。必须接触桡骨，且整块在端面附近。
    radius = ids[1]
    cut = int(np.argmax(spacing))
    if spacing[cut] < 1.5 * np.min(spacing) or abs(axis @ matrix[:, cut]) < 0.8 * spacing[cut]:
        return
    kernel = ndimage.generate_binary_structure(3, 1)
    np.moveaxis(kernel, cut, 0)[[0, 2]] = False
    cc, count = ndimage.label(hu >= BONE_THRESHOLD_HU, structure=kernel)
    part = cc[idx]
    area = volume / spacing[cut]
    hits = np.bincount(part[old == radius], minlength=count + 1)
    # 层内只有一小条边接触且主体已越过桡骨头时，大片高密度区可属于肱骨小头。
    sizes = np.bincount(part, minlength=count + 1)
    inside = np.bincount(part[depth <= ends[1] + 1e-6], minlength=count + 1)
    valid = (hits * area >= 5) & (sizes * area < 500) & (2 * inside >= sizes)
    valid[0] = False
    valid[part[excluded | (abs(depth - ends[1]) > 9) | (old == ids[0])]] = False
    work[tuple(p[valid[part]] for p in idx)] = radius
