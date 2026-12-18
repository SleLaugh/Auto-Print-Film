"""931 肱骨与 936 股骨：在原 CT 网格上分侧，分别准备 MPR 与 VRT。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree

from src.anatomy.shaft_grid import on_patient_left, superior_axis
from src.anatomy.shaft_soft_tissue import clean_shaft_ct
from src.anatomy.long_bone_gap import preserve_shaft_hu
from src.anatomy.shoulder import _bone_components, _bone_surface
from src.models.enums import LONG_BONE_LABELS


def _continues_shaft(main, piece, matrix):
    """模型漏分较长时，只允许沿主体长轴延续且投影分离的第二大段。"""
    points = main[:, ::-1] @ matrix.T
    extra = piece[:, ::-1] @ matrix.T
    direction = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    delta = extra.mean(axis=0) - points.mean(axis=0)
    if direction @ delta < 0:
        direction = -direction
    gap = (extra @ direction).min() - (points @ direction).max()
    # 斜摆股骨的厚层分割可缺失超过 100 mm。只保护原有两段，不按连线补造标签。
    return 0 < gap <= 150 and direction @ delta >= 0.95 * np.linalg.norm(delta)


def _parallel_shafts(main, extra, matrix):
    """两个同级长段沿主轴重叠，不能因表面接近就当作同一根骨的断端。"""
    a, b = (points[:, ::-1] @ matrix.T for points in (main, extra))
    va, axes_a = np.linalg.eigh(np.cov(a.T))
    vb, axes_b = np.linalg.eigh(np.cov(b.T))
    axis = axes_a[:, -1]
    if min(va[-1] / max(va[-2], 1e-6), vb[-1] / max(vb[-2], 1e-6)) < 4:
        return False
    if abs(axis @ axes_b[:, -1]) < 0.9:
        return False
    da, db = a @ axis, b @ axis
    overlap = min(da.max(), db.max()) - max(da.min(), db.min())
    return overlap > 0.5 * max(np.ptp(da), np.ptp(db))


def _single_humerus(points, matrix):
    """931 可能给一根肱骨的短段赋异侧值。只有一根明显长干且短块确实与之接面时纠正。"""
    a, b = (indices @ matrix.T for indices in points)
    direction = np.linalg.eigh(np.cov(np.vstack((a, b)).T))[1][:, -1]
    projections = [coords @ direction for coords in (a, b)]
    length = np.ptp(np.concatenate(projections))
    main = int(np.argmax([np.ptp(v) for v in projections]))
    minor = 1 - main
    if np.ptp(projections[main]) < 0.75 * length or np.ptp(projections[minor]) > 0.25 * length:
        return None
    for index, xyz in enumerate((a, b)):
        variance = np.linalg.eigvalsh(np.cov(xyz.T))
        if (variance[-1] >= 4 * variance[-2]) != (index == main):
            return None
    # 只在短段附近检查六邻域，排除擦边的单个体素、第二个游离的对侧骨块。
    short = points[minor]
    low, high = short.min(0) - 1, short.max(0) + 1
    nearby = points[main]
    nearby = nearby[np.all((nearby >= low) & (nearby <= high), axis=1)]
    if not len(nearby):
        return None
    mask = np.zeros(high - low + 1, bool)
    mask[tuple((short - low).T)] = True
    if ndimage.label(mask, structure=np.ones((3, 3, 3), bool))[1] != 1:
        return None
    if np.count_nonzero(ndimage.binary_dilation(mask)[tuple((nearby - low).T)]) < 8:
        return None
    return main


def _bridged_shafts(main, matrix, minimum):
    """在紧包围盒内去除单体素细桥后，只检测仍有足够体积且长轴重叠的并行骨干。"""
    low = main.min(axis=0)
    mask = np.zeros(main.max(axis=0) - low + 1, bool)
    mask[tuple((main - low).T)] = True
    groups, count = ndimage.label(ndimage.binary_erosion(mask), structure=np.ones((3, 3, 3), bool))
    if count < 2:
        return False
    sizes = np.bincount(groups.ravel())[1:]
    large = np.flatnonzero(sizes >= max(minimum, 0.1 * sizes.max())) + 1
    if len(large) < 2:
        return False
    first = sizes.argmax() + 1
    shaft = np.argwhere(groups == first)
    return any(
        _parallel_shafts(shaft, np.argwhere(groups == k), matrix) for k in large if k != first
    )


def _supported_points(labels, label, matrix, part):
    """保留主体与邻近的分离骨块。两条相距较远的同名主体不能视为同一侧。"""
    points = np.argwhere(labels == label)
    if len(points) < 8:
        return None
    # 沿用肩部的 26 邻域、100 mm³ 分离骨块门槛与 30 mm 邻近判定。
    minimum = max(8, int(np.ceil(100 / abs(np.linalg.det(matrix)))))
    pieces = _bone_components(points, min_extra_voxels=minimum)
    main = pieces[0]
    if len(main) < minimum or not np.all(np.ptp(main, axis=0)):
        return None
    if _bridged_shafts(main, matrix, minimum):
        raise ValueError(f"{part} 同一标签的细桥连接了两根并行骨干")
    if len(pieces) == 1:
        return main
    # 只比较骨表面，患者原点不影响距离。
    surfaces = [cKDTree(_bone_surface(main, matrix, np.zeros(3)))]
    retained = [main]
    # 先判定大段，再核对小块是否紧邻任一大段，避免用一串小误标向远处传递。
    for piece in sorted(pieces[1:], key=len, reverse=True):
        surface = _bone_surface(piece, matrix, np.zeros(3))
        near = any(
            np.isfinite(tree.query(surface, distance_upper_bound=30.0)[0]).any()
            for tree in surfaces
        )
        if len(piece) >= 0.1 * len(main):
            if near and _parallel_shafts(main, piece, matrix):
                raise ValueError(f"{part} 同一标签包含两根并行骨干，侧别不明确")
            if not near and not _continues_shaft(main, piece, matrix):
                raise ValueError(f"{part} 存在多个远离的同侧骨主体，侧别不明确")
            surfaces.append(cKDTree(surface))
        elif not near:
            continue
        retained.append(piece)
    return np.concatenate(retained)


def _divider(left, right, matrix, shape, part):
    """以最接近患者头脚方向的存储轴分层，用患者 LPS 左右坐标核对并分开双骨。"""
    axis = superior_axis(matrix)
    levels = np.arange(shape[axis])

    def medial(points, sign):
        # LPS 的 +X 指向患者左侧。左右骨分别取最靠内侧的边缘。
        edge = np.full(len(levels), np.inf)
        np.minimum.at(edge, points[:, axis], sign * (points @ matrix[0]))
        return sign * edge

    left_edge, right_edge = medial(left, 1), medial(right, -1)
    common = np.isfinite(left_edge) & np.isfinite(right_edge)
    # 两骨至少要有一个体素以外的间隔。相接的左右标签可能来自同一根混标的骨。
    if not common.any() or np.any(
        left_edge[common] - right_edge[common] <= np.abs(matrix[0]).sum() + 1e-6
    ):
        raise ValueError(f"{part} 左右骨标签混杂或与患者坐标冲突")
    # 骨折间隙及只扫到单侧骨端的层沿用邻近双侧层的分界。
    boundary = np.interp(levels, levels[common], (left_edge[common] + right_edge[common]) / 2)
    # 共同层内部缺标可插值。共同层外不可固定外推分界，否则斜置肢体会被削去软组织。
    outside = (levels < levels[common][0]) | (levels > levels[common][-1])
    # 只有一侧可见时跟随其内缘，沿用最近双侧层的半间隔；共同层过少时只用体表清理。
    half_gap = np.interp(levels, levels[common], (left_edge[common] - right_edge[common]) / 2)
    for edge, sign in ((left_edge, 1), (right_edge, -1)):
        one_side = outside & np.isfinite(edge)
        boundary[one_side] = (
            edge[one_side] - sign * half_gap[one_side] if common.sum() >= 3 else -sign * np.inf
        )
    return axis, boundary


def _image(values, reference):
    result = sitk.GetImageFromArray(values)
    result.CopyInformation(reference)
    return result


def _split_ct(raw, selected, other, matrix, divider, is_left, *, own=None):
    """先将连通的双侧组织按层分开。对截断层显式保护本侧骨并排除对侧骨。"""
    axis, boundary = divider
    source = sitk.GetArrayViewFromImage(raw)
    data = source.astype(np.result_type(source.dtype, np.int16), copy=True)
    planes = np.moveaxis(data, axis, 0)
    protected = np.moveaxis(selected, axis, 0)
    if own is not None:
        # 关节截取前的双侧骨段均可用作体表种子。原长骨调用沿用后续独立清理策略。
        seeds = np.zeros(selected.shape, np.uint8)
        seeds[tuple(own.T)] = 1
        seeds[tuple(other.T)] = 2
        seeds = np.moveaxis(seeds, axis, 0)
        levels = [np.unique(points[:, axis]) for points in (own, other)]
        step = np.linalg.norm(matrix[:, axis])
    row, col = np.ogrid[: planes.shape[1], : planes.shape[2]]
    dr, dc = np.delete(matrix[0], axis)
    in_plane = row * dr + col * dc
    for level, plane in enumerate(planes):
        x = in_plane + level * matrix[0, axis]
        exclude = on_patient_left(x, boundary[level]) != is_left
        if own is not None:
            # 仅有一侧种子的独立体表归整侧。两侧接触或无种子时沿用物理中线。
            seed = seeds[level]
            components, count = ndimage.label((plane > -350) | (seed > 0), structure=np.ones((3, 3), bool))
            owners = np.zeros(count + 1, np.uint8)
            # 骨间隙层投影最近的骨段，最远 12 mm。两端等距时同时参考，不依赖层序。
            for tag, occupied in enumerate(levels, 1):
                distances = np.abs(occupied - level)
                nearest = distances.min()
                if nearest * step <= 12.0:
                    for z in occupied[distances == nearest]:
                        owners[components[seeds[z] == tag]] |= tag
            owners[0] = 0
            assignment = owners[components]
            exclude[assignment == 1] = False
            exclude[assignment == 2] = True
        plane[exclude & (protected[level] == 0)] = -1000
    data[tuple(other.T)] = -1000
    return _image(data, raw)


def _require_shaft_grid(raw, segmentation, part):
    """反向存储时 float32 层距的舍入会累积到原点。允许亚微米误差，不校正真实位移。"""
    if (
        raw.GetSize() != segmentation.GetSize()
        or not np.allclose(raw.GetOrigin(), segmentation.GetOrigin(), rtol=0, atol=1e-4)
        or not np.allclose(raw.GetSpacing(), segmentation.GetSpacing(), rtol=0, atol=1e-6)
        or not np.allclose(raw.GetDirection(), segmentation.GetDirection(), rtol=0, atol=1e-6)
    ):
        raise ValueError(f"{part} 原 CT 与分割的物理网格不一致")


def prepare_long_bone(raw, segmentation, label_map, part, *, need_mpr, need_vrt, diagnostics=None):
    """返回保留原模型 ID 的本侧分割及按需创建的两种工作 CT，不修改共享输入。"""
    _require_shaft_grid(raw, segmentation, part)
    bone, side = LONG_BONE_LABELS[part].rsplit("_", 1)
    pair = [label_map.get(f"{bone}_{suffix}", []) for suffix in ("left", "right")]
    if any(len(ids) != 1 or ids[0] <= 0 for ids in pair) or pair[0] == pair[1]:
        raise ValueError(f"{part} 需要互不相同且唯一的左右骨标签值")

    labels = sitk.GetArrayViewFromImage(segmentation)
    # 后续所有索引均为 z,y,x，将体素至患者毫米坐标变换矩阵的列按相同顺序排列。
    matrix = (np.asarray(raw.GetDirection()).reshape(3, 3) * raw.GetSpacing())[:, ::-1]
    points = [_supported_points(labels, ids[0], matrix[:, ::-1], part) for ids in pair]
    index = 0 if side == "left" else 1
    owner = None
    if bone == "humerus" and all(item is not None for item in points):
        owner = _single_humerus(points, matrix)
        if owner is not None:
            points[owner] = np.concatenate(points)
            points[1 - owner] = None
    target, other = points[index], points[1 - index]
    if target is None:
        raise ValueError(f"{part} 缺少请求侧可靠的骨主体")
    divider = _divider(*points, matrix, labels.shape, part) if other is not None else None
    if diagnostics is not None:
        diagnostics["side_source"] = "bilateral_lps" if divider is not None else "model_label"
        diagnostics["selection"] = (
            "attached_humerus_end" if owner is not None else "model_components"
        )
    selected = np.zeros_like(labels)
    selected[tuple(target.T)] = pair[index][0]
    result = _image(selected, raw)
    mpr = vrt = None
    if need_mpr:
        working = (
            raw if divider is None else _split_ct(raw, selected, other, matrix, divider, index == 0)
        )
        mpr, _ = clean_shaft_ct(working, result, part_name=part)
        del working
    if need_vrt:
        source = sitk.GetArrayViewFromImage(raw)
        values = np.full(labels.shape, -1000, dtype=np.result_type(source.dtype, np.int16))
        values[tuple(target.T)] = source[tuple(target.T)]
        preserve_shaft_hu(values, source, selected, labels, matrix, divider, index == 0)
        vrt = _image(values, raw)
    return result, mpr, vrt
