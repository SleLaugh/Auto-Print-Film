"""将标准解剖坐标、目标中心和区域投影范围转为固定取景的旋转相机。"""

import numpy as np

from src.models import AnatomicalFrame, VRTRenderMode
from src.models.reconstruction import VolumeRenderPlan, uniform_vrt_angles
from src.planning.base import PlanningResult


# 解剖坐标轴按向左、向后、向头编号。每个状位指定旋转轴、首图射线轴、
# 射线符号和绕轴转向。改变转向只改变角度序列，首图与画面上方向保持固定。
_LR, _AP, _SI = range(3)
_ORBIT_PRESETS = {
    "横状位": (_SI, _AP, 1, 1),
    "冠状位": (_AP, _SI, -1, 1),
    "矢状位": (_LR, _SI, -1, 1),
}


class VolumeRenderPlanner:
    planner_name = "VRT"

    def build_plans(self, request, localization_result):
        plans = []
        for config in request.plane_configs:
            rule = localization_result["slice_rules"][config.plane.value]["VRT"]
            region = localization_result["anatomical_regions"][rule["regions"][0]]
            plans.append(build_vrt_plan(request.slice_part.value, config, region))
        return PlanningResult(plans=plans, planner_name=self.planner_name)


def build_vrt_plan(slice_part, config, region):
    """按状位在标准解剖坐标中放置相机，部位只提供本轮目标几何。"""
    frame = AnatomicalFrame.from_dict(region["global_frame"])
    axes = np.array([[a.x, a.y, a.z] for a in (
        frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis,
    )])
    bounds = np.array([[b.minimum, b.maximum] for b in (
        frame.bounds.left_right, frame.bounds.anterior_posterior, frame.bounds.superior_inferior,
    )])
    widths = bounds[:, 1] - bounds[:, 0]
    if np.any(widths <= 0):
        raise ValueError("VRT 目标缺少有效的三维范围")
    orbit_axis, ray_axis, ray_sign, rotation_sign = _ORBIT_PRESETS[config.plane.value]
    center_projection = bounds.mean(axis=1)
    if region.get("vrt_center", "region_midpoint") == "frame_origin":
        center = np.array([frame.origin.x, frame.origin.y, frame.origin.z])
        center_projection = axes @ center
        if np.any(center_projection < bounds[:, 0] - 1e-5) or np.any(center_projection > bounds[:, 1] + 1e-5):
            raise ValueError("VRT 解剖中心落在目标区域之外")
    else:
        center = center_projection @ axes
    # 偏心相机两侧分别取最远边界。垂轴平面用外接圆覆盖任意转角，轴向覆盖全长。
    reach = np.max(np.abs(bounds - center_projection[:, None]), axis=1)
    radius = np.linalg.norm(np.delete(reach, orbit_axis))
    field = 2 * max(radius, reach[orbit_axis]) + 10
    count = config.slice_image_count
    if type(count) is not int or count <= 0:
        raise ValueError("VRT 需要正整数数量")
    return VolumeRenderPlan(
        plan_id=f"{slice_part}_VRT_{config.plane.value}", config_id=config.config_id,
        slice_part=slice_part, plane=config.plane.value,
        output_plane=config.output_plane or config.plane.value, render_mode=VRTRenderMode.require_available(config.render_mode).value,
        center_lps=center.tolist(),
        axis_lps=axes[orbit_axis].tolist(), initial_direction_lps=(ray_sign * axes[ray_axis]).tolist(),
        field_mm=float(field), angles_deg=[rotation_sign * i * 360.0 / count for i in range(count)],
    )


def validate_vrt_plan(plan):
    """拒绝不完整相机或非均匀视角，以免错误几何进入交付输出。"""
    VRTRenderMode.require_available(plan.get("render_mode"))
    angles = np.asarray(plan.get("angles_deg"), dtype=float)
    if not uniform_vrt_angles(angles):
        raise ValueError("VRT 角度必须从 0 度均匀旋转一周")
    center, axis, direction = [
        np.asarray(plan.get(key), dtype=float)
        for key in ("center_lps", "axis_lps", "initial_direction_lps")
    ]
    if (any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (center, axis, direction))
            or not np.allclose([axis @ axis, direction @ direction, axis @ direction], [1, 1, 0])
            or not np.isfinite(plan["field_mm"]) or plan["field_mm"] <= 0
            or plan.get("slice_type") != "VRT"):
        raise ValueError("VRT 相机几何或切片方式无效")
