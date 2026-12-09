"""从本侧工作 CT 的骨骼灰度支持域计算整圈正交投影范围。"""

from itertools import product
from math import ulp

import numpy as np
import SimpleITK as sitk
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist

from src.models.request import parse_fill_percent
from src.reconstruction.vrt_localizer import localizer_axes


BONE_THRESHOLD_HU = 170


def vrt_matrix_size(base_field_mm):
    """沿用原相机的 32～256 方形矩阵，改变占比只调整面内像素间距。"""
    return min(256, max(32, int(np.ceil(base_field_mm)) + 1))


def ray_sampling_step(image, base_field_mm):
    """射线间距上限为原网格半步与源最细体素半步的较小值。"""
    return min(base_field_mm / (vrt_matrix_size(base_field_mm) - 1), min(image.GetSpacing())) / 2


def _support_corner_batches(image):
    """按源索引返回可能参与线性内插的体素盒角点，每次仅展开几层的行端。"""
    voxels = sitk.GetArrayViewFromImage(image)
    limits = np.asarray(image.GetSize()) - 0.5
    for start in range(0, len(voxels), 8):
        visible = voxels[start:start + 8] > BONE_THRESHOLD_HU
        z, y = np.nonzero(visible.any(axis=2))
        if not len(z):
            continue
        first = np.argmax(visible, axis=2)[z, y]
        last = voxels.shape[2] - 1 - np.argmax(visible[:, :, ::-1], axis=2)[z, y]
        # 同行空隙不影响线性投影的极值。源内扩至相邻采样中心，影像外缘截至半体素。
        low = np.maximum(np.column_stack((first, y, z + start)) - 1, -0.5)
        high = np.minimum(np.column_stack((last, y, z + start)) + 1, limits)
        yield np.concatenate([np.where(which, high, low) for which in product((False, True), repeat=3)])


def _measure_orbit(image, plan):
    """垂轴平面的凸包直径是连续整圈的最大宽度，距固定中心的最远点决定防裁边界。"""
    axes = localizer_axes(plan)
    # 轴向端点统一沿正式旋转轴的正向度量，独立于定位图从哪端观察。
    axes[:, 2] = plan["axis_lps"]
    direction = np.reshape(image.GetDirection(), (3, 3))
    basis = (direction * image.GetSpacing()).T @ axes
    origin = (np.array(image.GetOrigin()) - plan["center_lps"]) @ axes
    axial_low, axial_high = np.inf, -np.inf
    hull = np.empty((0, 2))
    for indices in _support_corner_batches(image):
        projected = indices @ basis + origin
        axial_low = min(axial_low, projected[:, 2].min())
        axial_high = max(axial_high, projected[:, 2].max())
        points = np.concatenate((hull, projected[:, :2]))
        hull = points[ConvexHull(points).vertices]
    if not len(hull):
        return None
    # 分块求凸包顶点最远对，工作内存随顶点数线性增长。
    diameter = np.sqrt(max(cdist(hull[i:i + 32], hull, metric="sqeuclidean").max()
                           for i in range(0, len(hull), 32)))
    target = max(diameter, axial_high - axial_low)
    radial_reach = np.linalg.norm(hull, axis=1).max()
    localizer_reach = np.max(np.abs(hull))
    return float(target), float(radial_reach), float(axial_low), float(axial_high), float(localizer_reach)


def prepare_vrt_framing(image, plan):
    """按工作 CT 支持域统一正式图的上下中心；解剖原点独立供轴端定位图使用。"""
    prepared = dict(plan)
    percent = parse_fill_percent(plan.get("fill_percent"))
    base = plan["field_mm"]
    target = axial_low = axial_high = 0.0
    field = safety = depth = localizer_field = localizer_depth = base
    measured = _measure_orbit(image, plan)
    if measured is not None:
        target, radial_reach, axial_low, axial_high, localizer_reach = measured
        safety = max(2 * radial_reach, axial_high - axial_low) + 10
        depth = 2 * radial_reach + 10
        # 轴端定位图始终以解剖中心覆盖完整支持域，各档共用同一投影。
        localizer_field = max(base, 2 * localizer_reach + 10)
        localizer_depth = max(base, 2 * max(-axial_low, axial_high) + 10)
        if percent:
            field = max(safety, target * 100 / percent)
            # 极大场宽即使有限，也可能因物理坐标的双精度舍入而丢失整段射线或中心体素。
            if not np.isfinite(field) or ulp(field) > ray_sampling_step(image, base):
                raise ValueError("FillPercent 对应的 VRT 物理视野超出可表示范围，请调整百分比")
        else:
            field = max(base, safety)
            depth = max(base, depth)
    midpoint = (axial_low + axial_high) / 2
    view_center = np.asarray(plan["center_lps"]) + np.asarray(plan["axis_lps"]) * midpoint
    prepared.update(
        fill_percent=percent, base_field_mm=base, field_mm=field, safety_field_mm=safety,
        depth_mm=depth, localizer_field_mm=localizer_field, localizer_depth_mm=localizer_depth,
        view_center_lps=view_center.tolist(), axial_bounds_mm=[axial_low, axial_high],
        target_extent_mm=target, actual_fill_percent=100 * target / field,
    )
    return prepared
