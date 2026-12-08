"""从 947 分割中按患者 LPS 坐标提取请求侧的完整骨标签。"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class _Bone:
    region: tuple[slice, ...]
    mask: np.ndarray
    center: np.ndarray


def _components(mask, image, label):
    """仅在标签包围盒做连通域，中心转换为毫米单位的患者坐标。"""
    box = ndimage.find_objects(mask, max_label=1)[0]
    if box is None:
        raise ValueError(f"膝关节缺少选侧所需的 {label} 骨标签")
    labeled, count = ndimage.label(mask[box])
    sizes = np.bincount(labeled.ravel(), minlength=count + 1)[1:]
    boxes = ndimage.find_objects(labeled)
    bones = []
    # 首批单侧和双侧序列各骨主体完整。忽略小碎点，保留较大碎块作歧义检查。
    for index in np.flatnonzero(sizes >= 0.1 * sizes.max()):
        local = boxes[index]
        region = tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(box, local))
        selected = labeled[local] == index + 1
        center = np.array(ndimage.center_of_mass(selected)) + [s.start for s in region]
        physical = np.array(image.TransformContinuousIndexToPhysicalPoint(center[::-1].tolist()))
        bones.append(_Bone(region, selected, physical))
    return bones


def _sample_bone(bone, image):
    """均匀抽取主体体素的患者物理坐标，以局部截面检验跨骨配对。"""
    indices = np.flatnonzero(bone.mask)
    samples = indices[::max(1, int(np.ceil(indices.size / 16000)))]
    zyx = np.column_stack(np.unravel_index(samples, bone.mask.shape))
    zyx += [s.start for s in bone.region]
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    return zyx[:, ::-1] @ matrix.T + image.GetOrigin()


def _check_local_pairs(components, side, image):
    points = {name: _sample_bone(bone, image) for name, bone in components.items()}
    femur = f"femur_{side}"

    def section(name, height):
        pts = points[name]
        levels = pts[:, 2]
        height = np.clip(height, levels.min(), levels.max())
        return pts[np.abs(levels - height) <= max(3.0, max(image.GetSpacing()))]

    # 胫腓骨和髌股骨使用同高截面；股胫骨使用关节两端相邻的截面。
    # 五个成功侧的距离/参考截面对角线：胫腓 0.53–0.72，髌股 0.41–0.46，股胫 0.12–0.39。
    # 给截断骨及个体差异保留宽限，另留 3 mm 容纳粗层采样误差。
    for target, anchor, height, max_ratio in (
        ("fibula", "tibia", np.median(points["fibula"][:, 2]), 1.35),
        ("patella", femur, np.median(points["patella"][:, 2]), 0.95),
        (femur, "tibia", np.percentile(points["tibia"][:, 2], 93), 0.95),
    ):
        a = section(anchor, height)
        b = section(target, height)
        if not a.size or not b.size:
            raise ValueError(f"膝关节 {target} 与 {anchor} 缺少局部配对截面")
        delta = b.mean(axis=0) - a.mean(axis=0)
        width = np.linalg.norm(np.ptp(a[:, :2], axis=0))
        if np.linalg.norm(delta) > max_ratio * width + 3.0:
            raise ValueError(f"膝关节 {target} 与 {anchor} 的截面距离超出局部配对范围")


def select_knee(seg, image, label_map, part, *, allow_absent=False):
    """用胫腓骨的左右关系判侧，组合最近的同侧髌骨、股骨，保留原始空间。

    左右股骨先合并以定位物理主体，再检查模型类别与胫腓骨判侧是否一致。
    只保留请求侧股骨的原始类别，分割缓存始终保留原始模型输出。
    """
    side = {"左膝关节": "left", "右膝关节": "right"}[part]
    names = ("femur_left", "femur_right", "patella", "tibia", "fibula")
    for name in names:
        if len(label_map.get(name, [])) != 1:
            raise ValueError(f"膝关节模型缺少唯一的 {name} 标签值")
    ids = {name: label_map[name][0] for name in names}
    tibias = _components(seg == ids["tibia"], image, "tibia")
    if len(tibias) > 2:
        raise ValueError(f"{part} 胫骨主体数超过两侧，无法可靠定位")

    def match(label, mask):
        bones = _components(mask, image, label)
        # 使用横断面物理距离；股骨与胫骨位于关节上下两端。
        assignment = [[] for _ in tibias]
        for bone in bones:
            distances = [np.linalg.norm(bone.center[:2] - tibia.center[:2]) for tibia in tibias]
            if len(distances) == 2 and abs(distances[0] - distances[1]) <= max(3.0, 0.15 * min(distances)):
                raise ValueError(f"{part} {label} 到双侧胫骨距离接近，侧别归属不明确")
            assignment[int(np.argmin(distances))].append(bone)
        return assignment

    fibulas = match("fibula", seg == ids["fibula"])
    target_indices = []
    for i, (tibia, candidates) in enumerate(zip(tibias, fibulas)):
        if len(candidates) != 1:
            raise ValueError(f"{part} 胫骨与 fibula 未能唯一配对")
        delta = candidates[0].center[:2] - tibia.center[:2]
        # 腓骨位于胫骨外侧。左右投影过小（接近前后重叠）时不猜测侧别。
        if abs(delta[0]) < max(5.0, 0.2 * np.linalg.norm(delta)):
            raise ValueError(f"{part} 胫腓骨左右投影不足，无法可靠判侧")
        if (delta[0] > 0) == (side == "left"):
            target_indices.append(i)
    if allow_absent and len(tibias) == 1 and not target_indices:
        return None
    if len(target_indices) != 1:
        raise ValueError(f"{part} 缺少唯一可信的同侧胫腓骨")
    index = target_indices[0]
    if len(tibias) == 2:
        leftward = tibias[index].center[0] > tibias[1 - index].center[0]
        if leftward != (side == "left"):
            raise ValueError(f"{part} 双侧胫骨位置与腓骨侧别冲突")
    components = {"tibia": tibias[index], "fibula": fibulas[index][0]}
    for name, mask in (
        ("patella", seg == ids["patella"]),
        (f"femur_{side}", (seg == ids["femur_left"]) | (seg == ids["femur_right"])),
    ):
        candidates = match(name, mask)[index]
        if len(candidates) != 1:
            raise ValueError(f"{part} 未找到唯一同侧 {name} 主体")
        components[name] = candidates[0]
    _check_local_pairs(components, side, image)
    result = np.zeros_like(seg)
    for name, bone in components.items():
        selected = bone.mask
        if name.startswith("femur_"):
            selected = selected & (seg[bone.region] == ids[name])
            if np.count_nonzero(selected) < 0.9 * np.count_nonzero(bone.mask):
                raise ValueError(f"{part} 股骨模型标签与胫腓骨推定侧别冲突")
        result[bone.region][selected] = ids[name]
    return result
