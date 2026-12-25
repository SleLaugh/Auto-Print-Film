"""将标准解剖坐标、目标中心和区域投影范围转为固定取景的旋转相机。"""

import numpy as np

from src.config.vrt import camera_settings, localizer_ray_sign, validate_vrt_resolution
from src.models import AnatomicalFrame, VRTRenderMode
from src.models.reconstruction import VolumeRenderPlan, uniform_vrt_angles
from src.models.request import parse_fill_percent
from src.planning.base import PlanningResult


class VolumeRenderPlanner:
    planner_name = "VRT"

    def build_plans(self, request, localization_result):
        plans = []
        for config in request.plane_configs:
            rule = localization_result["slice_rules"][config.plane.value]["VRT"]
            region = localization_result["anatomical_regions"][rule["regions"][0]]
            plans.append(build_vrt_plan(request.slice_part.value, config, region, rule))
        return PlanningResult(plans=plans, planner_name=self.planner_name)


def build_vrt_plan(slice_part, config, region, rule=None):
    """按状位在标准解剖坐标中放置相机，VRT 使用胸廓标准三轴。"""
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
    rule = rule or {}
    orbit_axis, (ray_axis, observer_sign), rotation_sign, entry = camera_settings(config.plane.value, rule)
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
    if "vrt_resolution" in rule:
        validate_vrt_resolution(rule["vrt_resolution"], count)
    return VolumeRenderPlan(
        plan_id=f"{slice_part}_VRT_{config.plane.value}", config_id=config.config_id,
        slice_part=slice_part, plane=config.plane.value,
        output_plane=config.output_plane or config.plane.value, render_mode=VRTRenderMode.require_available(config.render_mode).value,
        center_lps=center.tolist(),
        axis_lps=axes[orbit_axis].tolist(), initial_direction_lps=(-observer_sign * axes[ray_axis]).tolist(),
        localizer_entry=entry, anatomical_axes_lps=axes.tolist(),
        fill_percent=config.fill_percent, field_mm=float(field),
        vrt_resolution=rule.get("vrt_resolution"),
        angles_deg=[rotation_sign * i * 360.0 / count for i in range(count)],
    )


def validate_vrt_plan(plan):
    """拒绝不完整相机或非均匀视角，以免错误几何进入交付输出。"""
    parse_fill_percent(plan.get("fill_percent"))
    VRTRenderMode.require_available(plan.get("render_mode"))
    localizer_ray_sign(plan)
    if plan.get("anatomical_axes_lps") is not None:
        frame = np.asarray(plan["anatomical_axes_lps"], dtype=float)
        if (frame.shape != (3, 3) or not np.allclose(frame @ frame.T, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(frame), 1, atol=1e-5)):
            raise ValueError("VRT 部位解剖帧必须是右手正交坐标系")
    angles = np.asarray(plan.get("angles_deg"), dtype=float)
    if not uniform_vrt_angles(angles):
        raise ValueError("VRT 角度必须从 0 度均匀旋转一周")
    if "vrt_resolution" in plan:
        validate_vrt_resolution(plan["vrt_resolution"], len(angles))
    center, axis, direction = [
        np.asarray(plan.get(key), dtype=float)
        for key in ("center_lps", "axis_lps", "initial_direction_lps")
    ]
    if (any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (center, axis, direction))
            or not np.allclose([axis @ axis, direction @ direction, axis @ direction], [1, 1, 0])
            or not np.isfinite(plan["field_mm"]) or plan["field_mm"] <= 0
            or plan.get("slice_type") != "VRT"):
        raise ValueError("VRT 相机几何或切片方式无效")
