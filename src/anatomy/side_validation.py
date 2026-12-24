"""在进入选骨与重建前核对带侧别模型标签。"""

from math import ceil

import numpy as np


_SIDE_NAMES = ("left", "right")


def _reliable_count(segmentation, ids, voxel_volume):
    """忽略小于既有骨主体体积门槛的孤立误标。"""

    if isinstance(ids, (int, np.integer)):
        ids = [ids]
    values = [int(value) for value in ids if isinstance(value, (int, np.integer)) and value > 0]
    if not values:
        return 0
    count = int(np.count_nonzero(np.isin(segmentation, values)))
    return count if count >= max(8, ceil(100.0 / voxel_volume)) else 0


def _side_pairs(label_map, target_labels):
    """返回本次目标直接使用的侧别标签及其同名对侧标签。"""

    pairs = {}
    for name in target_labels:
        for side in _SIDE_NAMES:
            suffix = f"_{side}"
            if name.endswith(suffix):
                base = name[: -len(suffix)]
                pairs[base] = (
                    name if side == "left" else f"{base}_left",
                    name if side == "right" else f"{base}_right",
                )
                break
    return pairs


def _auxiliary_pairs(label_map, target_labels):
    """为无侧别的配对标签寻找同一肢体的侧别近端锚点。"""

    names = set(target_labels)
    if names & {"ulna", "radius", "carpal", "metacarpal", "phalanges_hand"}:
        families = ("humerus",)
    elif names & {"tibia", "fibula", "tarsal", "metatarsal", "phalanges_feet"}:
        families = ("femur",)
    else:
        families = ()
    return {
        family: (f"{family}_left", f"{family}_right")
        for family in families
        if f"{family}_left" in label_map or f"{family}_right" in label_map
    }


def validate_requested_side(segmentation, image, label_map, part, target_labels):
    """拒绝请求侧缺失而对侧有可靠主体的双侧分割。

    侧别明确的模型直接比较同名左右标签。尺桡骨、手足、腕踝等无侧别
    标签则只在同一模型提供可靠的肱骨或股骨侧别锚点时核对，避免把没有
    侧标的局部专扫错误地按坐标原点猜侧别。
    """

    if not isinstance(part, str) or part[:1] not in ("左", "右"):
        return {}
    requested = "left" if part.startswith("左") else "right"
    opposite = "right" if requested == "left" else "left"
    pairs = _side_pairs(label_map, target_labels)
    if not pairs:
        pairs = _auxiliary_pairs(label_map, target_labels)
    if not pairs:
        return {}

    spacing = np.asarray(image.GetSpacing(), dtype=float)
    voxel_volume = float(np.prod(spacing))
    evidence = {}
    requested_total = 0
    opposite_total = 0
    for family, (left_name, right_name) in pairs.items():
        requested_name = left_name if requested == "left" else right_name
        opposite_name = right_name if requested == "left" else left_name
        requested_count = _reliable_count(
            segmentation, label_map.get(requested_name, []), voxel_volume
        )
        opposite_count = _reliable_count(
            segmentation, label_map.get(opposite_name, []), voxel_volume
        )
        requested_total += requested_count
        opposite_total += opposite_count
        if requested_count or opposite_count:
            evidence[family] = {
                requested: requested_count,
                opposite: opposite_count,
            }

    if opposite_total and not requested_total:
        requested_name = "左" if requested == "left" else "右"
        opposite_name = "左" if opposite == "left" else "右"
        raise ValueError(
            f"{part} 请求侧别与模型标签冲突：检测到{opposite_name}侧可靠主体，"
            f"未检测到可靠的{requested_name}侧主体"
        )
    return evidence
