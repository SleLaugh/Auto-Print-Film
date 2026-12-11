"""仅在肱骨或股骨模型出现内部空段时，保护 VRT 中实际连通的原 CT 高密度骨干。"""

import numpy as np
from scipy import ndimage

from src.anatomy.shaft_grid import on_patient_left, superior_axis
from src.reconstruction.vrt_framing import BONE_THRESHOLD_HU


def _exclude_side_mass(keep, own, lo, hi, voxel_volume):
    """细桥断开后，只有仍能从两端追踪到同一根骨干时才排除无标签的大块旁支。"""
    neighbors = np.ones((3, 3, 3), bool)
    core, count = ndimage.label(ndimage.binary_erosion(keep), structure=neighbors)
    if count < 2:
        return keep
    before = core[: lo + 1][own[: lo + 1]]
    after = core[hi:][own[hi:]]
    shared = np.intersect1d(before, after)
    if not np.any(shared):
        return keep
    volume = np.bincount(core.ravel()) * voxel_volume
    volume[0] = 0
    volume[core[own]] = 0
    if volume.max() < 100:
        return keep
    # 只排除有独立内核的旁支及其表面。细皮质和原标签不因腐蚀而丢失。
    detached = ndimage.binary_dilation((volume >= 100)[core], structure=neighbors)
    allowed = keep & (~detached | own)
    return ndimage.binary_propagation(own & allowed, mask=allowed, structure=neighbors)


def preserve_shaft_hu(rendered, source, selected, labels, matrix, divider, is_left):
    """在任务私有的 VRT 数组中保留原值。只插值搜索中心，不插值 HU 或分割。

    matrix 的列对应 z、y、x 三个索引步长的 LPS 毫米向量。按最接近头脚的轴
    找内部缺口，两端各保留一段标签作证据，外部截断、单端连接和对侧均不扩展。
    """
    axis = superior_axis(matrix)
    mask = np.moveaxis(selected, axis, 0)
    levels = np.flatnonzero(mask.any(axis=(1, 2)))
    spacing = np.linalg.norm(matrix, axis=0)
    dz = spacing[axis]
    dy, dx = np.delete(spacing, axis)
    # 仅处理超过 8 mm 的空段，避开小骨块间的正常间隙。
    for i in np.flatnonzero((np.diff(levels) - 1) * dz > 8):
        lo, hi = levels[i : i + 2]
        flank = int(np.ceil(45 / dz))
        start, end = max(0, lo - flank), min(len(mask), hi + flank + 1)
        band = mask[start:end]
        # 以两侧骨段内的截面中心约束局部搜索，避免尖端少量误分拉偏整段。
        z, y, x = np.nonzero(band)
        counts = np.bincount(z, minlength=len(band))
        anchors = np.flatnonzero(counts >= 8)
        if not np.any(anchors <= lo - start) or not np.any(anchors >= hi - start):
            continue
        centers = []
        for coord in (y, x):
            means = np.bincount(z, weights=coord, minlength=len(band))[anchors] / counts[anchors]
            centers.append(np.interp(np.arange(len(band)), anchors, means))
        cy, cx = centers

        # 只在局部计算三维连通性，避免整卷分配浮点坐标和连通域数组。
        def extent(center, step, size):
            return slice(
                max(0, int(center.min() - 35 / step)), min(size, int(center.max() + 35 / step) + 1)
            )

        rows, cols = extent(cy, dy, band.shape[1]), extent(cx, dx, band.shape[2])
        region = (slice(start, end), rows, cols)
        raw = np.moveaxis(source, axis, 0)[region]
        own = mask[region] != 0
        usable = (raw > BONE_THRESHOLD_HU) & ((np.moveaxis(labels, axis, 0)[region] == 0) | own)
        row, col = np.ogrid[rows, cols]
        dr, dc = np.delete(matrix[0], axis)
        for k, plane in enumerate(usable):
            plane &= ((row - cy[k]) * dy) ** 2 + ((col - cx[k]) * dx) ** 2 <= 35**2
            if divider is not None:
                left = on_patient_left(
                    row * dr + col * dc + (start + k) * matrix[0, axis], divider[1][start + k]
                )
                plane &= left == is_left
        components, _ = ndimage.label(usable, structure=np.ones((3, 3, 3), bool))
        before = components[: lo - start + 1][own[: lo - start + 1]]
        after = components[hi - start :][own[hi - start :]]
        shared = np.intersect1d(before, after)
        shared = shared[shared != 0]
        if len(shared):
            keep = np.isin(components, shared)
            keep = _exclude_side_mass(keep, own, lo - start, hi - start, dz * dy * dx)
            # 两端标注完整的层只作证据。仅沿连续漏标区扩至截面首次恢复大部分支撑的位置。
            missing = (keep & ~own).sum(axis=(1, 2))
            partial = missing > 0.25 * keep.sum(axis=(1, 2))
            for first, step in ((lo - start, -1), (hi - start, 1)):
                level = first
                while 0 <= level < len(keep) and partial[level]:
                    level += step
                if step < 0:
                    keep[: level + 1] = False
                else:
                    keep[level:] = False
            np.moveaxis(rendered, axis, 0)[region][keep] = raw[keep]
