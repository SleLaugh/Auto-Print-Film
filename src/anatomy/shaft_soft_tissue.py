"""沿独立或成对长骨的骨干方向跟踪本侧体表，按源网格保留体内 HU。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.anatomy.shaft_grid import ShaftGrid
from src.anatomy.knee_preparation import _body_outline, clean_seeded_limb_ct


def _section_axis(mask, spacing):
    """取最接近物理骨干主轴的存储轴，横放的前臂也沿肘腕方向传播。"""
    points = np.argwhere(mask)
    if len(points) < 8:
        raise ValueError("长骨清理缺少可靠的本侧标签")
    sample = points[:: max(1, len(points) // 16000)] * spacing
    axis = np.linalg.eigh(np.cov(sample.T))[1][:, -1]
    return int(np.argmax(abs(axis)))


def _ray_lengths(outline, center, directions, spacing):
    step = max(0.75, min(spacing))
    depth = np.arange(0, np.linalg.norm(np.array(outline.shape) * spacing) + step, step)
    coords = np.rint(
        center[:, None, None] + directions.T[:, :, None] * depth / spacing[:, None, None]
    ).astype(int)
    y, x = coords
    inside = (y >= 0) & (y < outline.shape[0]) & (x >= 0) & (x < outline.shape[1])
    hit = inside.copy()
    hit[inside] = outline[y[inside], x[inside]]
    first = np.argmax(~hit, axis=1)
    # 扫描边缘属于截断，不能作为真实皮肤拟合“接触面”。
    return first * step, ~inside[np.arange(len(first)), first]


def _separate_attached(outline, target, center, spacing, directions):
    """匹配可见皮肤射线。轮廓突然伸入邻近躯干时，用接触两端的本侧皮缘估计界面。"""
    center = np.rint(center).astype(int)
    if not outline[tuple(center)]:
        return outline
    radii, border = _ray_lengths(outline, center, directions, spacing)
    visible = ~border
    if visible.sum() < 30:
        return outline
    typical = np.percentile(radii[visible], 45)
    # 持续的圆滑长弧（长椭圆或骨位于截面一侧）保留原轮廓。突然接上的第二个
    # 大组织或薄床板会同时产生狭窄的角度过渡和超出普通肢体厚度的远缘。
    advance = np.roll(radii, -3) - np.roll(radii, 3)
    short = np.minimum(np.roll(radii, -3), np.roll(radii, 3))
    jump = abs(advance) > 0.55 * short + 3
    # 细接触桥还可能将另一个体轮廓接在第一段空气后；只量射线首个体表
    # 会完全漏掉这类远端组织，所以同时量整个连通区的体量。
    full_area = np.count_nonzero(outline) * np.prod(spacing)
    visible_area = np.pi * np.mean(radii**2)
    excess_area = full_area > min(3.5 * np.pi * typical**2, 1.3 * visible_area)
    if not excess_area and (np.max(radii) < 1.9 * typical or not jump.any()):
        return outline
    reliable = radii < 1.50 * typical
    if np.count_nonzero(reliable) < 30:
        return outline
    angles = np.arange(len(radii))
    # 用接触弧两端仍可见的皮缘插值。分开床板和躯干时保护同侧两骨之间的组织。
    estimate = np.interp(angles, angles[reliable], radii[reliable], period=len(radii))
    excessive = radii > 1.8 * typical
    if not excess_area and not np.any(
        excessive & ndimage.maximum_filter1d(jump, size=15, mode="wrap")
    ):
        return outline
    limit = estimate + 2.0
    if target.any():
        # 两骨宽度可能超过由单侧皮缘估计的半径。完整容纳两骨、其间组织和紧邻的肌肉。
        radius = np.linalg.norm((np.argwhere(target) - center) * spacing, axis=1).max()
        limit = np.maximum(limit, radius + 8.0)
    y, x = np.nonzero(outline)
    dy, dx = (y - center[0]) * spacing[0], (x - center[1]) * spacing[1]
    angle = np.rint(np.arctan2(dy, dx) * len(radii) / (2 * np.pi)).astype(int) % len(radii)
    keep = np.hypot(dy, dx) <= limit[angle]
    result = np.zeros_like(outline)
    result[y[keep], x[keep]] = True
    result |= target
    return result


def clean_shaft_ct(raw_image, selected_seg_image, *, part_name):
    """沿骨干截面跟踪本侧组织。只修改工作图，输出保持原 CT 尺寸、物理网格和 HU。"""
    # 下肢已经过左右分界。股骨可极偏心，后群肌肉厚度远大于前方，
    # 不宜用上肢与胸腹接触的形态假设裁剪，沿用整层组织连通区。
    if part_name.endswith(("股骨", "胫腓骨")):
        return clean_seeded_limb_ct(raw_image, selected_seg_image, part_name=part_name)
    if raw_image.GetSize() != selected_seg_image.GetSize() or any(
        not np.allclose(a, b, rtol=0, atol=1e-5)
        for a, b in (
            (raw_image.GetOrigin(), selected_seg_image.GetOrigin()),
            (raw_image.GetDirection(), selected_seg_image.GetDirection()),
            (raw_image.GetSpacing(), selected_seg_image.GetSpacing()),
        )
    ):
        raise ValueError(f"{part_name} 清理所需工作 CT 与分割的物理网格不一致")
    # 先把内存视图统一到 LPS。反向存储会改变偶数层的起始层及半体素取整，
    # 也会改变主轴抽样与射线次序。这里只置换、翻转索引，不做物理重采样。
    grid = ShaftGrid(raw_image)
    mask = grid.view(sitk.GetArrayViewFromImage(selected_seg_image))
    original = sitk.GetArrayViewFromImage(raw_image)
    raw = grid.view(original)
    spacing = np.array(raw_image.GetSpacing()[::-1])[list(grid.order)]
    axis = _section_axis(mask, spacing)
    source, seeds = [np.moveaxis(a, axis, 0) for a in (raw, mask)]
    step = spacing[axis]
    spacing = np.delete(spacing, axis)
    extension = 2 * np.ceil(2 * step / spacing).astype(int) + 1
    levels = np.flatnonzero(seeds.any(axis=(1, 2)))
    centers = np.array([np.mean(np.nonzero(seeds[z]), axis=1) for z in levels])
    centers = np.column_stack([np.interp(np.arange(len(seeds)), levels, c) for c in centers.T])
    angles = np.arange(144) * 2 * np.pi / 144
    directions = np.column_stack((np.sin(angles), np.cos(angles)))
    ry, rx = np.ceil(2 / spacing).astype(int)
    yy, xx = np.ogrid[-ry : ry + 1, -rx : rx + 1]
    rim = (yy * spacing[0]) ** 2 + (xx * spacing[1]) ** 2 <= 4
    # 在原存储顺序分配输出，通过同一 LPS 视图回填原 HU，写盘时无需再次翻转。
    values = np.full(original.shape, -1000, dtype=np.result_type(raw.dtype, np.int16))
    cleaned = np.moveaxis(grid.view(values), axis, 0)
    anchor = levels[len(levels) // 2]
    anchor_outline = None
    for span in (range(anchor, len(seeds)), range(anchor - 1, -1, -1)):
        previous = anchor_outline
        for z in span:
            target = seeds[z] != 0
            tissue, _ = ndimage.label((source[z] > -350) | target, structure=np.ones((3, 3), bool))
            outline = _body_outline(tissue, target, previous)
            outside = z < levels[0] or z > levels[-1]
            if outside and not outline.any():
                break
            if outline.any():
                if outside and previous is not None:
                    # 骨端外只能沿实际已跟踪的软组织缓慢延续，禁止因一点接触跳到整片躯干。
                    outline &= ndimage.maximum_filter(previous, size=extension)
                # 腕端只剩偏心短段时，以邻层的实测皮缘补充骨中心。若本层
                # 突然接入大片躯干，仍保护上一层轮廓与本层真实组织的交集。
                area = np.count_nonzero(outline)
                prior = np.count_nonzero(previous) if previous is not None else 0
                shared = np.count_nonzero(outline & previous) if prior else 0
                if shared < 0.85 * max(area, prior):
                    center = centers[z]
                    joining = prior and area > 2 * prior and shared >= 0.85 * prior
                    if joining:
                        center = np.mean(np.nonzero(previous), axis=1)
                    separated = _separate_attached(outline, target, center, spacing, directions)
                    if joining:
                        separated |= previous & outline
                    outline = separated
                keep = ndimage.binary_dilation(outline, structure=rim)
                cleaned[z, keep] = source[z, keep]
            previous = outline
            if z == anchor:
                anchor_outline = outline
    result = sitk.GetImageFromArray(values)
    result.CopyInformation(raw_image)
    return result, {
        "method": "shaft_seeded_body_contour",
        "section_axis_zyx": grid.order[axis],
        "skin_margin_mm": 2.0,
    }
