"""在尺桡骨模型漏分时，从原 CT 的两条连续皮质取得受模型标志支持的骨干。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage
import SimpleITK as sitk


@dataclass
class _Cortex:
    number: int
    support: np.ndarray
    center: np.ndarray
    length: float
    axis: np.ndarray
    interval: np.ndarray
    width: float


def _candidates(components, model, ids, objects, matrix, long_axis):
    """只搜索与模型标签交叠且具有细长三维支撑的真实连通域。"""
    n = len(objects) + 1
    supports = np.array([np.bincount(components[model == i], minlength=n) for i in ids]).T
    volume = abs(np.linalg.det(matrix))
    result = []
    for k in np.flatnonzero(supports.sum(axis=1) * volume >= 60):
        if not k:
            continue
        region = objects[k - 1]
        if region is None:
            continue
        bounds = np.array([[s.start, s.stop] for s in region])
        if np.linalg.norm(matrix @ np.diff(bounds, axis=1)) < 45:
            continue
        indices = np.argwhere(components[region] == k)
        if len(indices) * volume < 450:
            continue
        xyz = (indices[:: max(1, len(indices) // 10000)] + bounds[:, 0]) @ matrix.T
        center = np.mean(xyz, axis=0)
        variance, axes = np.linalg.eigh(np.cov(xyz.T))
        axis = axes[:, -1]
        if abs(axis @ long_axis) < 0.8 or variance[-1] < 7 * variance[-2]:
            continue
        depth = xyz @ long_axis
        interval = np.percentile(depth, [1, 99])
        length = np.ptp(interval)
        if length < 45:
            continue
        result.append(
            _Cortex(k, supports[k], center, length, axis, interval, np.sqrt(variance[-2]))
        )
    return result


def _find_pair(candidates, axis):
    """选两段平行且同高的实测骨干。两种模型标签须各自提供可区分的归属证据。"""
    best = None
    for a, b in combinations(candidates, 2):
        d = b.center - a.center
        distance = np.linalg.norm(d - (d @ axis) * axis)
        shared = min(a.interval[1], b.interval[1]) - max(a.interval[0], b.interval[0])
        if (
            not 6 < distance < 62
            or abs(a.axis @ b.axis) < 0.82
            or shared < 0.6 * max(a.length, b.length)
        ):
            continue
        counts = np.array([a.support, b.support], float)
        # 分别在每类支撑内归一化，避免大量误标为同一类的骨干淹没另一类骨端的证据。
        shares = counts / counts.sum(axis=0).clip(1)
        diag = shares.trace() - shares[::-1].trace()
        if abs(diag) < 0.30:
            continue
        pair = (a, b) if diag > 0 else (b, a)
        if min(pair[0].support[0], pair[1].support[1]) < 8:
            continue
        score = (
            shared
            * np.sqrt(min(a.length, b.length) / max(a.length, b.length))
            / (1 + 0.015 * (a.width + b.width))
        )
        if best is None or score > best[0]:
            best = score, pair
    return best


def _separate_oblique_branch(raw, model, ids, excluded, matrix, axis, candidates):
    """厚层关节在低阈值相连时，提高到仍有双骨支持且邻骨刚好分离的密度档。"""
    best_score = max(s for s, _, _ in candidates)
    _, threshold, numbers = max(
        (item for item in candidates if item[0] >= 0.90 * best_score), key=lambda r: r[1]
    )
    components, _ = ndimage.label((raw >= threshold) & ~excluded)
    coarse = np.isin(components, numbers)
    volume = abs(np.linalg.det(matrix))
    for score, level, pair in candidates:
        if level <= threshold or score < 0.7 * best_score:
            continue
        pieces, _ = ndimage.label((raw >= level) & ~excluded)
        # 两根高档骨干必须来自原两骨，防止改选到另一根游离长骨。
        owners = {int(components[pieces == k].flat[0]) for k in pair}
        if owners != set(numbers):
            continue
        sizes = np.bincount(pieces[coarse])
        sizes[[0, *pair]] = 0
        for k in np.flatnonzero(sizes * volume >= 1000):
            fragment = np.argwhere(pieces == k)
            if np.mean(np.isin(model[tuple(fragment.T)], ids)) > 0.10:
                continue
            points = fragment @ matrix.T
            values, axes = np.linalg.eigh(np.cov(points.T))
            if (
                values[-1] >= 2 * values[-2]
                and abs(axes[:, -1] @ axis) < 0.8
                and np.ptp(points @ axes[:, -1]) > 30
            ):
                return pieces, pair, components
    return components, numbers, None


def cortical_forearm_pair(source, labels, ids, matrix, *, excluded=None):
    """返回本侧新工作标签或证据不足时的 None。矩阵列为 zyx 的 LPS 毫米步长。

    仅在两种模型标签都支持连续、可区分的皮质骨干时处理；共享模型分割不变。
    """
    target = np.isin(labels, ids)
    points = np.argwhere(target)
    if len(points) < 32 or any(np.count_nonzero(labels == i) < 8 for i in ids):
        return None
    xyz = points[:: max(1, len(points) // 16000)] @ matrix.T
    variance, axes = np.linalg.eigh(np.cov(xyz.T))
    long_axis = axes[:, -1]
    if variance[-1] < 4 * variance[-2]:
        return None
    spacing = np.linalg.norm(matrix, axis=0)
    # 漏标可延伸至肘端。沿骨干继续在源网格查找，避免把模型包围盒当作真实关节面。
    margin = np.ceil((27 + 90 * abs(long_axis @ (matrix / spacing))) / spacing).astype(int)
    lower = np.maximum(0, np.min(points, axis=0) - margin)
    upper = np.minimum(labels.shape, np.max(points, axis=0) + margin + 1)
    region = tuple(slice(i, j) for i, j in zip(lower, upper))
    raw, model = source[region], labels[region]
    excluded = np.zeros(raw.shape, bool) if excluded is None else excluded[region]
    candidates = []
    for threshold in (400, 550, 700, 850, 1000):
        cc, _ = ndimage.label((raw >= threshold) & ~excluded)
        objects = ndimage.find_objects(cc)
        candidate = _find_pair(_candidates(cc, model, ids, objects, matrix, long_axis), long_axis)
        if candidate is not None:
            score, pair = candidate
            candidates.append((score, threshold, [p.number for p in pair]))
    if not candidates:
        return None
    # 取仍保有大部分共同骨干的高密度内核。较低阈值下腕骨或肱骨易在关节处并入。
    cc, numbers, coarse = _separate_oblique_branch(
        raw, model, ids, excluded, matrix, long_axis, candidates
    )
    core = [cc == number for number in numbers]
    # 关节间隙内可因部分容积仍有较高 HU。相邻骨的独立高密度结构作为竞争种子，
    # 在真实密度低谷分开；省略没有周边支持的细小噪声。
    counts = np.bincount(cc.ravel()) * abs(np.linalg.det(matrix))
    counts[0] = 0
    markers = np.where(counts > 35, np.uint8(3), np.uint8(0))[cc]
    # 对低于皮质阈值的组织再查一次连接。一条细桥不足以把无标签的独立大块并入骨干。
    interior = ndimage.binary_erosion((raw >= 170) & ~excluded)
    parts, _ = ndimage.label(interior)
    volume = np.bincount(parts.ravel()) * abs(np.linalg.det(matrix))
    volume[0] = 0
    volume[parts[core[0] | core[1] | target[region]]] = 0
    detached = (volume >= 100)[parts]
    if detached.any():
        markers[ndimage.binary_dilation(detached)] = 3
    del interior, parts, detached
    # 仅当剥离斜行邻骨需要提高阈值时，才补回原低档同一连通域中的同名标签。
    # 仅凭内核标签正确，无法排除模型沿低密度细桥横跨两骨。
    trustworthy = coarse is not None and all(
        np.mean(model[c] == i) >= 0.85 for c, i in zip(core, ids)
    )
    for index, (seed, label) in enumerate(zip(core, ids), 1):
        if trustworthy:
            owner = coarse[seed].flat[0]
            allowed = (model == label) & (coarse == owner) & (markers == 0)
            seed = ndimage.binary_propagation(seed, mask=allowed)
        markers[seed] = index
    markers[excluded | (raw < 160)] = 3
    landscape = np.uint16(1800 - np.clip(raw, 0, 1800))
    water = sitk.MorphologicalWatershedFromMarkers(
        sitk.GetImageFromArray(landscape),
        sitk.GetImageFromArray(markers),
        markWatershedLine=False,
        fullyConnected=False,
    )
    parts = sitk.GetArrayViewFromImage(water)
    axis = int(np.argmax(abs(long_axis @ (matrix / spacing))))
    planes = np.moveaxis(parts, axis, 0)
    densities = np.moveaxis(raw, axis, 0)
    forbidden = np.moveaxis(excluded, axis, 0)
    out = np.zeros_like(labels)
    working = np.moveaxis(out[region], axis, 0)
    for level, plane in enumerate(planes):
        for i, bone in enumerate(ids, 1):
            shell = plane == i
            if shell.any():
                filled = ndimage.binary_fill_holes(shell)
                # 被低密度髓腔环绕的邻骨标志不能因填孔操作重新进入工作标签。
                marrow = (plane == 3) & (densities[level] < 160) & ~forbidden[level]
                working[level][shell | (filled & marrow)] = bone
    return out


def identify_forearm_cortices(selected, ids, matrix, landmarks, diagnostics):
    """以独立腕端和两根实测骨干的相对粗细复核名称，不改变任何入选体素。"""
    axis = landmarks.proximal_axis
    # 中段局部拟合的方向不受手部误标偏置。腕端只确定符号。
    points = [np.argwhere(selected == i) @ matrix.T for i in ids]
    axes = [np.linalg.eigh(np.cov(p.T))[1][:, -1] for p in points]
    if any(abs(v @ axis) < 0.8 for v in axes):
        raise ValueError("前臂骨干与腕端方向不一致")
    direction = sum(v * np.sign(v @ axis) for v in axes)
    direction /= np.linalg.norm(direction)
    areas = []
    for bone in points:
        depth = bone @ direction
        lo, hi = np.percentile(depth, [0.5, 99.5])
        pos = (depth - lo) / (hi - lo)
        # 去掉端面及关节周围的最外一成。比较等长比例的腕侧和肘侧截面积。
        areas.append(
            [np.count_nonzero((pos >= u) & (pos < u + 0.1)) / (hi - lo) for u in (0.1, 0.8)]
        )
    if np.min(areas) <= 0:
        raise ValueError("前臂骨端缺少有效皮质截面")
    distal, proximal = np.divide(areas[1], areas[0])
    diagnostics["distal_proximal_area_ratio"] = [float(distal), float(proximal)]
    if distal < 0.9 and proximal > 1.1 and proximal / distal > 1.6:
        diagnostics["cortex_labels_reassigned"] = True
        # 只在两端的独立粗细证据一致时交换，保留模型运行时的非连续编号。
        first, second = (selected == i for i in ids)
        selected[first], selected[second] = ids[1], ids[0]
    elif not (distal > 1.1 and proximal < 0.9 and distal / proximal > 1.6):
        raise ValueError("前臂腕、肘侧骨干形态不能可靠区分尺桡骨")
    return selected
