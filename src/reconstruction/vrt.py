"""无头正交体渲染。在患者物理空间采样，共同网格保持各视角的大小与中心。"""

import numpy as np
import SimpleITK as sitk

from src.config.vrt import localizer_ray_sign
from src.reconstruction.vrt_framing import (
    BONE_THRESHOLD_HU, prepare_vrt_framing, ray_sampling_step, vrt_matrix_size,
)
from src.reconstruction.vrt_localizer import draw_orbit, localizer_axes, localizer_label_axes


__all__ = ["camera_axes", "prepare_vrt_framing", "render_localizer", "render_views"]


def _sample(image, plan, axes, center):
    # 原型的最大矩阵限制每个视角的内存，短视野保持约 1 mm 采样。
    field = plan["field_mm"]
    size = vrt_matrix_size(field)
    step = field / (size - 1)
    # 沿深度半步采样，减轻高密度皮质边缘随视角出现的阶梯纹。
    dimensions = np.array([size, size, 2 * size - 1])
    spacing = np.array([step, step, step / 2])
    origin = center - axes @ ((dimensions - 1) * spacing / 2)
    grid = sitk.Resample(
        image, dimensions.tolist(), sitk.Transform(), sitk.sitkLinear,
        origin.tolist(), spacing.tolist(), axes.ravel().tolist(), -1024, sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(grid), spacing[2]


def _depth_layers(image, plan, axes, center, size, step_xy, intervals, step_z):
    """分段沿射线采样。段首尾各重叠一层，使跨段表面着色连续。"""
    extent = (plan["field_mm"], plan["field_mm"], plan["depth_mm"])
    origin = center - axes @ (np.asarray(extent) / 2)
    for start in range(0, intervals + 1, 32):
        end = min(intervals + 1, start + 32)
        first = max(0, start - 1)
        last = min(intervals, end)
        grid = sitk.Resample(
            image, [size, size, last - first + 1], sitk.Transform(), sitk.sitkLinear,
            (origin + axes[:, 2] * (first * step_z)).tolist(), [step_xy, step_xy, step_z],
            axes.ravel().tolist(), -1024, sitk.sitkFloat32,
        )
        layers = sitk.GetArrayViewFromImage(grid)
        for i in range(start, end):
            gz = layers[min(last, i + 1) - first] - layers[max(first, i - 1) - first]
            yield layers[i - first], gz


def camera_axes(plan, angle_deg):
    """返回当前视角的画面向右、向下和射线方向，供采样与投影参考平面共用。"""
    up = np.asarray(plan["axis_lps"])
    forward = np.asarray(plan["initial_direction_lps"])
    angle = np.deg2rad(angle_deg)
    ray = np.cos(angle) * forward + np.sin(angle) * np.cross(up, forward)
    return np.column_stack([np.cross(ray, up), -up, ray])


def _render_projection(image, plan, axes, center_lps):
    """从指定的相机网格沿射线合成单张骨骼灰度 VRT。"""
    center = np.asarray(center_lps)
    if "depth_mm" in plan:
        size = vrt_matrix_size(plan["base_field_mm"])
        step_xy = plan["field_mm"] / (size - 1)
        desired_step = ray_sampling_step(image, plan["base_field_mm"])
        intervals = max(1, int(np.ceil(plan["depth_mm"] / desired_step)))
        step = plan["depth_mm"] / intervals
        layers = _depth_layers(image, plan, axes, center, size, step_xy, intervals, step)
        gradient_scale = 2 * step / step_xy
    else:
        hu, step = _sample(image, plan, axes, center)
        size = hu.shape[1]
        layers = ((layer, hu[min(i + 1, len(hu) - 1)] - hu[max(i - 1, 0)])
                  for i, layer in enumerate(hu))
        gradient_scale = 1
    remaining = np.ones((size, size), dtype=np.float32)
    intensity = np.zeros_like(remaining)
    for layer, gz in layers:
        # HU 到吸收系数按毫米定义；更改采样步长时保持光学厚度。
        density = np.clip((layer - BONE_THRESHOLD_HU) / 430, 0, 1)
        alpha = -np.expm1(-density * 1.6 * step)
        # 中心差分近似表面法线，按横向像素和深度间隔还原方向。
        gy, gx = np.gradient(layer)
        if gradient_scale != 1:
            gx *= gradient_scale
            gy *= gradient_scale
        norm = np.sqrt(gx * gx + gy * gy + gz * gz + 1)
        diffuse = np.clip((0.35 * gx + 0.45 * gy + 0.82 * gz) / norm, 0, 1)
        shade = (115 + 120 * diffuse) * (0.76 + 0.24 * density)
        intensity += remaining * alpha * shade
        remaining *= 1 - alpha
    return np.clip(np.rint(intensity), 0, 255).astype(np.uint8)


def render_views(image, plan):
    """依照计划的角度顺序逐张渲染正式视图。"""
    center = plan.get("view_center_lps", plan["center_lps"])
    formal = plan
    if (not plan.get("fill_percent") and "base_field_mm" in plan
            and plan["field_mm"] == plan["depth_mm"] == plan["base_field_mm"]):
        # 仅需上下平移时，默认倍率沿用原立方采样网格和着色步长。
        formal = dict(plan)
        del formal["depth_mm"]
    for angle in plan["angles_deg"]:
        yield _render_projection(image, formal, camera_axes(plan, angle), center)


def render_localizer(image, plan):
    """从配置的轴端投射独立的完整定位视野，首张相机位于图上方，各视角箭头指向中心。"""
    axes = localizer_axes(plan)
    localizer = plan
    if "localizer_field_mm" in plan:
        localizer = dict(plan, field_mm=plan["localizer_field_mm"], depth_mm=plan["localizer_depth_mm"])
        if localizer["depth_mm"] == localizer["field_mm"] == localizer["base_field_mm"]:
            # 原画框完整容纳轴端投影时复用原采样，保留定位图逐像素兼容。
            del localizer["depth_mm"]
    projection = _render_projection(image, localizer, axes, plan["center_lps"])
    return draw_orbit(projection, plan["angles_deg"], axes=localizer_label_axes(plan, axes),
                      ray_sign=localizer_ray_sign(plan))
