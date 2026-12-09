"""从 947 分割中按患者 LPS 坐标提取请求侧的完整骨标签。"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class _Bone:
    region: tuple[slice, ...]
    mask: np.ndarray
    center: np.ndarray


def _components(mask, image, *, accessory=False):
    """仅在标签包围盒做连通域，中心转换为毫米单位的患者坐标。"""
    box = ndimage.find_objects(mask, max_label=1)[0]
    if box is None:
        return []
    labeled, count = ndimage.label(mask[box])
    sizes = np.bincount(labeled.ravel(), minlength=count + 1)[1:]
    boxes = ndimage.find_objects(labeled)
    bones = []
    # 股胫骨按主体体量排除碎点。辅助骨须逐候选验证，远处的大误标或
    # 对侧主体不能抬高本侧候选的最低体量。
    minimum = 8 if accessory else 0.1 * sizes.max()
    for index in np.flatnonzero(sizes >= minimum):
        local = boxes[index]
        region = tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(box, local))
        selected = labeled[local] == index + 1
        center = np.array(ndimage.center_of_mass(selected)) + [s.start for s in region]
        physical = np.array(image.TransformContinuousIndexToPhysicalPoint(center[::-1].tolist()))
        bones.append(_Bone(region, selected, physical))
    return bones


def _bone_points(bone, image, max_points=16000):
    """将主体体素转换到患者坐标。局部距离允许抽样；回正标志核验使用全部体素。"""
    indices = np.flatnonzero(bone.mask)
    if max_points is not None:
        step = max(1, int(np.ceil(indices.size / max_points)))
        indices = indices[::step]
    zyx = np.column_stack(np.unravel_index(indices, bone.mask.shape))
    zyx += [s.start for s in bone.region]
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    return zyx[:, ::-1] @ matrix.T + image.GetOrigin()


def _local_pair(target, anchor, image, *, max_ratio, femorotibial=False):
    """在相邻关节端或小骨同高截面上复核归属，距离单位为毫米。"""
    a, b = _bone_points(anchor, image), _bone_points(target, image)
    height = np.percentile(a[:, 2], 93) if femorotibial else np.median(b[:, 2])
    band = max(3.0, max(image.GetSpacing()))

    def section(points):
        levels = points[:, 2]
        center = np.clip(height, levels.min(), levels.max())
        return points[np.abs(levels - center) <= band]

    a, b = section(a), section(b)
    if not len(a) or not len(b):
        return False
    distance = np.linalg.norm(b.mean(axis=0) - a.mean(axis=0))
    # 腓骨可偏离胫骨中心较远。延续试点的局部配对限值。
    return distance <= max_ratio * np.linalg.norm(np.ptp(a[:, :2], axis=0)) + 3.0


def femorotibial_axis(femur, tibia, matrix):
    """选侧和第五阶段共用股胫纵轴、骨段中心与同高截面半宽，输入点单位为患者 LPS 毫米。"""
    # 分别取上股骨、下胫骨的横截面带质心。屏蔽单层噪点，不改变扫描中的屈伸。
    def section_center(bone, percentiles):
        if np.ptp(bone[:, 2]) < 15.0:
            raise ValueError("膝关节股骨或胫骨头脚覆盖不足 15 mm")
        low, high = np.percentile(bone[:, 2], percentiles)
        return bone[(bone[:, 2] >= low) & (bone[:, 2] <= high)].mean(axis=0)

    proximal = section_center(femur, (70, 90))
    distal = section_center(tibia, (10, 30))
    axis = proximal - distal
    if axis[2] < 20.0 or axis[2] < 0.5 * np.linalg.norm(axis):
        raise ValueError("膝关节纵轴的头脚投影不足")
    si = axis / np.linalg.norm(axis)
    # 对于粗层或斜扫输入，物理截面带宽至少容纳一个体素的轴向投影。
    half_band = max(2.0, float(np.max(np.abs(si @ matrix))))
    return si, distal, proximal, half_band


def patellar_reference(patella, femur, si, half_band, diagnostics):
    """以髌股同高截面定后向。返回实测轴和原点；缺失或投影不足时记录原因。"""
    if patella is None:
        diagnostics["fallback_reason"] = "缺少可靠的同侧髌骨标志"
        return None
    center = patella.mean(axis=0)
    diagnostics["patella_center_lps"] = center.tolist()
    diagnostics["femur_section_half_width_mm"] = half_band
    same_level = femur[np.abs((femur - center) @ si) <= half_band]
    if len(same_level) < 8:
        diagnostics["fallback_reason"] = "髌骨同高处股骨截面不足"
        return None
    femoral_center = same_level.mean(axis=0)
    posterior = femoral_center - center
    posterior -= np.dot(posterior, si) * si
    distance = float(np.linalg.norm(posterior))
    diagnostics["patella_to_femur_transverse_mm"] = distance
    if distance < 8.0 or posterior[1] < 0.25 * distance:
        diagnostics["fallback_reason"] = "髌骨前向投影不足"
        return None
    return posterior / distance, femoral_center


def _select_accessory_bone(name, candidates, femur, tibia, image):
    """对每个候选先核对体量、局部配对和髌股方向，再从合格候选判定唯一性。"""
    anchor, ratio = (femur, 0.95) if name == "patella" else (tibia, 1.35)
    reliable = []
    rejected = []
    for bone in candidates:
        if min(bone.mask.shape) < 2:
            rejected.append("辅助骨三维体素支撑不足")
        elif not _local_pair(bone, anchor, image, max_ratio=ratio):
            rejected.append("超出局部配对范围")
        else:
            reliable.append(bone)
    if reliable and name == "patella":
        # 多个髌骨候选以同一组股胫骨实测点、纵轴及同高带宽独立核对。
        femur_points = _bone_points(femur, image, max_points=None)
        tibia_points = _bone_points(tibia, image, max_points=None)
        matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
        try:
            si, _, _, half_band = femorotibial_axis(femur_points, tibia_points, matrix)
        except ValueError as exc:
            # 对侧可能只扫到短骨段，仍须用该侧股胫骨检查皮肤连通。请求侧在回正时核验纵轴。
            return None, str(exc)
        anterior = []
        for bone in reliable:
            diagnostics = {}
            points = _bone_points(bone, image, max_points=None)
            if patellar_reference(points, femur_points, si, half_band, diagnostics) is None:
                rejected.append(diagnostics["fallback_reason"])
            else:
                anterior.append(bone)
        reliable = anterior
    if len(reliable) > 1:
        # 保留原有 10% 主体门槛，但只在通过全部解剖核验的同侧候选间比较。
        counts = [np.count_nonzero(bone.mask) for bone in reliable]
        minimum = 0.1 * max(counts)
        reliable = [bone for bone, count in zip(reliable, counts) if count >= minimum]
    if len(reliable) == 1:
        return reliable[0], None
    if len(reliable) > 1:
        return None, "多个合格的同侧候选"
    return None, "；".join(dict.fromkeys(rejected)) or "缺少同侧候选"


def select_knee(seg, image, label_map, part, *, allow_absent=False, omitted_landmarks=None):
    """以唯一的同侧股胫骨对选侧。可靠的辅助骨参与取景与交叉核对。"""
    side = {"左膝关节": "left", "右膝关节": "right"}[part]
    names = ("femur_left", "femur_right", "patella", "tibia", "fibula")
    for name in names:
        if len(label_map.get(name, [])) != 1:
            raise ValueError(f"膝关节模型缺少唯一的 {name} 标签值")
    ids = {name: label_map[name][0] for name in names}
    tibias = _components(seg == ids["tibia"], image)
    if not 1 <= len(tibias) <= 2:
        raise ValueError(f"{part} 胫骨主体数应为一或二，无法可靠定位")

    def assign(mask, *, optional=False):
        groups = [[] for _ in tibias]
        for bone in _components(mask, image, accessory=optional):
            distances = [np.linalg.norm(bone.center[:2] - tibia.center[:2]) for tibia in tibias]
            if len(distances) == 2 and abs(distances[0] - distances[1]) <= max(3.0, 0.15 * min(distances)):
                if optional:
                    continue
                raise ValueError(f"{part} 股骨到双侧胫骨距离接近，侧别归属不明确")
            groups[int(np.argmin(distances))].append(bone)
        return groups

    femurs = assign((seg == ids["femur_left"]) | (seg == ids["femur_right"]))
    if any(len(group) != 1 for group in femurs):
        raise ValueError(f"{part} 无法唯一配对股骨与胫骨")
    # 一条腿用股骨模型类别识别，双膝还要求类别与患者左右位置一致。
    pairs = {}
    for index, (tibia, (femur,)) in enumerate(zip(tibias, femurs)):
        voxels = seg[femur.region][femur.mask]
        left_fraction = np.count_nonzero(voxels == ids["femur_left"]) / len(voxels)
        if 0.1 < left_fraction < 0.9:
            raise ValueError(f"{part} 股骨模型侧别不明确")
        actual = "left" if left_fraction >= 0.9 else "right"
        if len(tibias) == 2:
            dx = tibia.center[0] - tibias[1 - index].center[0]
            if abs(dx) < 5.0 or (dx > 0) != (actual == "left"):
                raise ValueError(f"{part} 股骨侧别与双侧胫骨位置冲突")
        if not _local_pair(femur, tibia, image, max_ratio=0.95, femorotibial=True):
            raise ValueError(f"{part} 股骨与胫骨超出局部配对范围")
        pairs[actual] = index
    selected_side = side if side in pairs else next(iter(pairs))
    index = pairs[selected_side]
    tibia, femur = tibias[index], femurs[index][0]
    femur_name = f"femur_{selected_side}"
    # 第五阶段仅使用选侧分割中与请求侧 ID 相符的股骨体素；此处采用同一标志。
    femur = _Bone(femur.region, femur.mask & (seg[femur.region] == ids[femur_name]), femur.center)
    components = {"tibia": tibia, femur_name: femur}
    omitted = omitted_landmarks if omitted_landmarks is not None else {}
    for name in ("fibula", "patella"):
        candidates = assign(seg == ids[name], optional=True)[index]
        bone, reason = _select_accessory_bone(name, candidates, femur, tibia, image)
        if bone is None:
            omitted[name] = reason
            continue
        if name == "fibula":
            delta = bone.center[:2] - tibia.center[:2]
            if abs(delta[0]) >= max(5.0, 0.2 * np.linalg.norm(delta)) and (delta[0] > 0) != (selected_side == "left"):
                raise ValueError(f"{part} 股骨模型标签与胫腓骨推定侧别冲突")
        components[name] = bone

    if selected_side != side:
        if allow_absent and len(tibias) == 1:
            return None
        raise ValueError(f"{part} 缺少请求侧股骨与胫骨的可靠配对")

    result = np.zeros_like(seg)
    for name, bone in components.items():
        result[bone.region][bone.mask] = ids[name]
    return result
