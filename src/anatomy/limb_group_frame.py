"""腕肘踝及整肢选侧后的局部坐标，所有方向、距离及边界均在患者 LPS 中计算。"""

import numpy as np

from src.models import (
    AnatomicalBounds, AnatomicalFrame, AnatomicalGeometryResult, AxisBounds, Point3D,
)
from src.models.enums import LIMB_GROUP_LABELS


def joint_proximal_axis(first_xyz, second_xyz, distal_xyz, part):
    """用两骨各自的物理主轴定纵向，用腕/跗骨定远端。局部截取前后共用此方向规则。"""
    shafts = []
    for bone in (first_xyz, second_xyz):
        variance, axes = np.linalg.eigh(np.cov(bone.T))
        if variance[0] <= 1e-6:
            raise ValueError(f"{part} 骨干缺少三维支撑")
        # 短段胫骨远端偏宽。方向不明显时仅让另一根细长的骨干参与拟合。
        if variance[2] >= 2 * variance[1]:
            shafts.append(axes[:, 2])
    if not shafts:
        raise ValueError(f"{part} 缺少可辨认的骨干长轴")
    axis = shafts[0]
    if len(shafts) == 2:
        alignment = axis @ shafts[1]
        if abs(alignment) < 0.7:
            raise ValueError(f"{part} 两骨长轴方向分歧")
        axis = axis + np.sign(alignment) * shafts[1]
        axis /= np.linalg.norm(axis)
    # 腕部可能举过头顶，踝下跗骨常向前突出。不能按患者头向翻转或直接连向跗骨。
    distal = distal_xyz.mean(axis=0)
    offsets = [(p.mean(axis=0) - distal) @ axis for p in (first_xyz, second_xyz)]
    if min(abs(v) for v in offsets) < 2.0 or offsets[0] * offsets[1] <= 0:
        raise ValueError(f"{part} 无法由末端骨群确认近端方向")
    return axis * np.sign(offsets[0])


def _paired_orientation(groups, part):
    """在共同高度取两骨的相对方向。整肢另用近、中段中心连线估计整体轴。"""
    first, second, distal = (
        ("ulna", "radius", "carpal") if "ulna" in groups else ("tibia", "fibula", "tarsal")
    )
    pair = groups[first], groups[second]
    si = joint_proximal_axis(*pair, groups[distal], part)
    depths = [p @ si for p in pair]
    limits = np.asarray([np.percentile(t, [1, 99]) for t in depths])
    low, high = limits[:, 0].max(), limits[:, 1].min()
    span = high - low
    if span + 1e-6 < max(8.0, 0.3 * np.ptp(limits, axis=1).max()):
        raise ValueError(f"{part} 两骨缺少共同纵向范围")
    sections = []
    for bone, depth in zip(pair, depths):
        # 端面正好经过体素中心时，消除存储换轴引入的亚微米投影误差。
        section = bone[(depth >= low + 0.2 * span - 1e-6) & (depth <= high - 0.2 * span + 1e-6)]
        if len(section) < 8:
            raise ValueError(f"{part} 两骨共同截面支撑不足")
        sections.append(section)
    centers = [section.mean(axis=0) for section in sections]
    midpoint = np.mean(centers, axis=0)
    # 两标签混在同一条骨干时，均值仍可能分开。沿用双骨横向中分面的 80% 支撑要求。
    # 在中段自身的垂直截面核对，避免整肢弯曲使近端的骨偏移影响判定。
    lateral = centers[1] - centers[0]
    lateral -= (lateral @ si) * si
    support = [
        np.mean(sign * ((section - midpoint) @ lateral) > 0)
        for sign, section in zip((-1, 1), sections)
    ]
    if min(support) < 0.8:
        raise ValueError(f"{part} 两骨横向归属不可靠")
    reference = f"{distal}_to_shaft"
    if "全" in part:
        # 整段保持刚性，脚趾、屈指和髌骨仅影响取景。两根中段骨各占一半权重。
        proximal = LIMB_GROUP_LABELS[part][0]
        delta = groups[proximal].mean(axis=0) - midpoint
        length = np.linalg.norm(delta)
        if length < 1e-6 or delta @ si <= 0.2 * length:
            raise ValueError(f"{part} 近端大骨与中段骨群的纵向关系不可靠")
        si = delta / length
        reference = f"paired_shaft_to_{proximal}"
        lateral -= (lateral @ si) * si
    # 桡骨与腓骨均在外侧。投到垂直整段轴的平面后再按请求侧别确定局部左向。
    separation = np.linalg.norm(lateral)
    if separation < 3.0:
        raise ValueError(f"{part} 两骨横向间距不足，无法可靠定向")
    lr = lateral / separation * (1 if part.startswith("左") else -1)
    return np.array([lr, np.cross(si, lr), si]), {
        "long_axis_reference": reference,
        "in_plane_reference": f"{first}_to_{second}",
        "common_span_mm": float(span),
        "paired_transverse_support": [float(v) for v in support],
        "transverse_separation_mm": float(separation),
    }


def estimate_limb_group_frame(target_mask, image, label_indices_zyx, part):
    """消费已选侧的工作标签 zyx 快照，返回横状位 MPR 与 VRT 共享的几何和诊断。"""
    part = getattr(part, "value", part)
    if not isinstance(part, str) or part not in LIMB_GROUP_LABELS:
        raise ValueError("骨群回正需要明确的部位和侧别")
    if target_mask.shape[::-1] != image.GetSize():
        raise ValueError(f"{part} 回正目标与标签图尺寸不一致")
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) * image.GetSpacing()
    groups = {}
    for name in LIMB_GROUP_LABELS[part]:
        indices = np.asarray((label_indices_zyx or {}).get(name, []))
        if (
            indices.ndim != 2 or indices.shape[1] != 3 or len(indices) < 8
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= target_mask.shape)
            or not np.all(target_mask[tuple(indices.T)])
        ):
            raise ValueError(f"{part} 缺少可靠的 {name} 骨群索引")
        points = indices[:, ::-1] @ matrix.T + image.GetOrigin()
        if np.linalg.eigvalsh(np.cov(points.T))[0] <= 1e-6:
            raise ValueError(f"{part} 的 {name} 缺少三维支撑")
        groups[name] = points
    if sum(map(len, groups.values())) != np.count_nonzero(target_mask):
        raise ValueError(f"{part} 骨群索引未覆盖完整回正目标")

    # 统一模型用同侧肱骨与无侧别尺桡骨表示肘关节，仍沿用患者参考轴作为
    # 骨标志不足时的近似回正，不把三根短段误当作腕关节三元组。
    elbow = part.endswith("肘关节")
    if elbow:
        # 肘关节不从存储层序推断近端，直接按物理 LPS 三轴。
        axes = np.eye(3)
        details = {"long_axis_reference": "patient_superior", "in_plane_reference": "patient_left"}
        warning = "肘周三类骨按患者方向近似，无法独立核对屈肘近远端"
    else:
        axes, details = _paired_orientation(groups, part)
        warning = "按两骨共同中段的相对位置近似面内旋转"
    # 各轴范围包括离散指趾和斜体素的八角点，原点为整体投影包络中心。
    bounds = []
    for axis in axes:
        radius = 0.5 * np.abs(axis @ matrix).sum()
        intervals = []
        for points in groups.values():
            depth = points @ axis
            intervals.append((depth.min(), depth.max()))
        bounds.append(AxisBounds(
            float(min(a for a, _ in intervals) - radius),
            float(max(b for _, b in intervals) + radius),
        ))
    center = np.array([(b.minimum + b.maximum) / 2 for b in bounds]) @ axes
    frame = AnatomicalFrame(
        origin=Point3D(*center),
        left_right_axis=Point3D(*axes[0]),
        anterior_posterior_axis=Point3D(*axes[1]),
        superior_inferior_axis=Point3D(*axes[2]),
        bounds=AnatomicalBounds(*bounds),
        method="limb_group_frame",
        applied=True,
        confidence=0.5 if elbow else 0.75,
        warnings=[warning],
    )
    details.update(side="left" if part.startswith("左") else "right", shaft_axis_lps=axes[2].tolist())
    return AnatomicalGeometryResult(global_frame=frame), details
