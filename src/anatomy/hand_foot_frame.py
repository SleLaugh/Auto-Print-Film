"""手足同侧骨群的局部正交坐标及三类骨体素的完整物理包络。"""

import numpy as np

from src.models import (
    AnatomicalBounds,
    AnatomicalFrame,
    AnatomicalGeometryResult,
    AxisBounds,
    Point3D,
)
from src.models.enums import HAND_FOOT_LABELS


def _transverse_axis(groups, si, part):
    """去掉各骨群的纵向变化和组间偏移，用横断面内较宽的方向估计横轴。"""
    projection = np.eye(3) - np.outer(si, si)
    covariance = sum(np.cov(group.T) * (len(group) - 1) for group in groups)
    variance, axes = np.linalg.eigh(projection @ covariance @ projection)
    if variance[1] <= 1e-6 or variance[2] < 2 * variance[1]:
        raise ValueError(f"{part} 骨群横宽与厚度无法可靠区分")
    return axes[:, -1]


def _width_position(points, transverse, part):
    """以横向投影的 1% 至 99% 跨度归一化，减少单个离群体素的影响。"""
    x = points @ transverse
    low, high = np.percentile(x, [1, 99])
    if high - low < 1e-6:
        raise ValueError(f"{part} 掌指横向跨度不足")
    return (x - low) / (high - low)


def _low_arch_thumb(palm_ends, finger_ends, si, normal, digit_delta, part):
    """用掌骨两端区分骨身长短和整骨侧移。掌指相互矛盾时再核实屈曲方向。"""
    low, high = palm_ends
    distal, base = np.percentile(high @ si, [5, 95]) - np.percentile(low @ si, [5, 95])
    shorter = distal - base
    short_ray = abs(shorter) >= 2.0 and abs(distal) >= 2.0 and shorter * distal > 0
    if short_ray and abs(base) < 2.0:
        return distal
    if abs(digit_delta) >= 2.0 and abs(distal) >= 2.0 and distal * digit_delta > 0:
        return None
    # 两侧指骨分别相对本侧掌骨测法向偏移。中间半数的合计都偏向同一面，
    # 才能用该屈曲面确认掌侧，排除伸直指的厚度变化和离群指尖。
    bend = sum(
        np.percentile(fingers @ normal, [25, 75]) - np.median(palm @ normal)
        for fingers, palm in zip(finger_ends, palm_ends)
    )
    if bend[1] < -2.0:
        thumb_sign = 1
    elif bend[0] > 2.0:
        thumb_sign = -1
    else:
        raise ValueError(f"{part} 低掌弓的屈曲方向不足，无法可靠判断掌面")
    if short_ray and thumb_sign * distal > 0:
        return distal
    if abs(digit_delta) >= 2.0 and thumb_sign * digit_delta > 0:
        return None
    raise ValueError(f"{part} 低掌弓的掌指依据不足，无法可靠判断掌面")


def _hand_axis(middle, digits, si, transverse, part):
    """以指骨和掌骨共同判断拇指侧，左手拇指在局部左方，右手相反。"""
    position = _width_position(digits, transverse, part)
    # 取两侧各 15% 宽度内的指骨群，避免用个别屈曲的末节或分散小块定向。
    ends = [digits[position <= 0.15], digits[position >= 0.85]]
    if min(map(len, ends)) < 8:
        raise ValueError(f"{part} 两侧指骨支撑不足")
    delta = (ends[1].mean(0) - ends[0].mean(0)) @ si
    # 拇指对掌时指骨外缘会变成食指。掌骨中央通常向手背隆起，若掌弓的
    # 朝向与指骨矛盾，须由同侧较短的第一掌骨交叉确认，否则不猜测正反面。
    side = 1 if part.startswith("左") else -1
    width = _width_position(middle, transverse, part)
    regions = [middle[width <= 0.15], middle[(width >= 0.35) & (width <= 0.65)],
               middle[width >= 0.85]]
    if min(map(len, regions)) < 8:
        raise ValueError(f"{part} 两侧掌骨与中央掌弓支撑不足")
    stable_palm = False
    low, center, high = (region.mean(0) for region in regions)
    normal = np.cross(si, transverse) * side
    arch = (center - 0.5 * (low + high)) @ normal
    if abs(arch) < 2.0:
        palm = _low_arch_thumb(
            [regions[0], regions[2]], ends, si, normal, delta, part
        )
        if palm is not None:
            stable_palm = True
            delta = palm
    elif abs(delta) < 2.0 or arch * delta < 0:
        palm_delta = (high - low) @ si
        if abs(palm_delta) < 2.0 or palm_delta * arch <= 0:
            raise ValueError(f"{part} 掌弓与掌指方向冲突，无法可靠判断掌面")
        delta = palm_delta
    if abs(delta) < 2.0:
        raise ValueError(f"{part} 无法可靠区分拇指侧")
    # 拇指对掌时偏向掌面，去掉拇指侧最外四分之一的宽度再拟合其余指列。
    fingers = digits[position < 0.75] if delta > 0 else digits[position > 0.25]
    axis = _transverse_axis([middle if stable_palm else fingers], si, part)
    alignment = axis @ transverse
    if abs(alignment) < 0.7:
        raise ValueError(f"{part} 掌指横向关系分歧")
    thumb = axis * np.sign(alignment * delta)
    return thumb * side


def _axes(groups, part):
    proximal, middle, digits = groups
    root, mid, tip = (group.mean(0) for group in groups)
    # 用腕/跗至指趾群中心初定长轴。整组中心减小单根指趾屈伸的影响。
    si = root - tip
    length = np.linalg.norm(si)
    if length < 1e-6 or not 0 < (mid - tip) @ si < length ** 2:
        raise ValueError(f"{part} 近端、中段和末端位置不足以确定长轴")
    si /= length
    hand = part.endswith("手")
    if not hand:
        # 跗骨主体包含踝下方隆起，改用最后 15% 跗骨的中心近似跟端。
        depth = proximal @ si
        heel = proximal[depth >= np.percentile(depth, 85)].mean(0)
        si = heel - tip
        si /= np.linalg.norm(si)
    lr = _transverse_axis([middle, digits], si, part)
    if hand:
        lr = _hand_axis(middle, digits, si, lr, part)
    else:
        # 跟端与趾骨的连线相对跗骨主体偏向足底。使 +AP 指向该侧。
        offset = (heel - root) @ np.cross(si, lr)
        if abs(offset) < 2.0:
            raise ValueError(f"{part} 足跟相对跗骨主体的偏移不足以区分足底")
        lr *= np.sign(offset)
    return np.array([lr, np.cross(si, lr), si])


def estimate_hand_foot_frame(target_mask, image, label_indices_zyx, part):
    """输入已分侧三类骨群的 zyx 快照，返回 MPR/VRT 共用的 LPS 坐标及定向依据。"""
    part = getattr(part, "value", part)
    if not isinstance(part, str) or part not in HAND_FOOT_LABELS:
        raise ValueError("手足定向需要明确的部位和侧别")
    if target_mask.shape[::-1] != image.GetSize():
        raise ValueError(f"{part} 回正目标与标签图尺寸不一致")
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    labels = label_indices_zyx or {}
    groups = []
    for name in HAND_FOOT_LABELS[part]:
        indices = np.asarray(labels.get(name, []))
        if (
            indices.ndim != 2 or indices.shape[1] != 3 or len(indices) < 8
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= target_mask.shape)
            or not np.all(target_mask[tuple(indices.T)])
        ):
            raise ValueError(f"{part} 缺少可靠的 {name} 骨群索引")
        groups.append(indices[:, ::-1] @ matrix.T + image.GetOrigin())
    if sum(map(len, groups)) != np.count_nonzero(target_mask):
        raise ValueError(f"{part} 三类标签未覆盖完整目标")
    axes = _axes(groups, part)
    # 仅定向时选局部证据。取景逐轴投影全部骨群，补足斜体素八角点的支撑半径。
    bounds = []
    for axis in axes:
        projected = [group @ axis for group in groups]
        radius = 0.5 * np.abs(axis @ matrix).sum()
        bounds.append(AxisBounds(
            float(min(p.min() for p in projected) - radius),
            float(max(p.max() for p in projected) + radius),
        ))
    center = np.array([(b.minimum + b.maximum) / 2 for b in bounds]) @ axes
    hand = part.endswith("手")
    frame = AnatomicalFrame(
        origin=Point3D(*center),
        left_right_axis=Point3D(*axes[0]),
        anterior_posterior_axis=Point3D(*axes[1]),
        superior_inferior_axis=Point3D(*axes[2]),
        bounds=AnatomicalBounds(*bounds),
        method="hand_foot_frame",
        applied=True,
        confidence=0.75,
        warnings=["按掌指骨形态和请求侧别近似判断掌面" if hand
                  else "按跟端相对跗骨主体的偏移近似判断足底"],
    )
    return AnatomicalGeometryResult(global_frame=frame), {
        "side": "left" if part.startswith("左") else "right",
        "long_axis_reference": "digits_to_wrist" if hand else "toes_to_heel",
        "in_plane_reference": "thumb_side" if hand else "plantar_heel_offset",
    }
