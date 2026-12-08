"""无头正交体渲染。在患者物理空间采样，共同网格保持各视角的大小与中心。"""

import numpy as np
import SimpleITK as sitk


def _sample(image, plan, axes, *, localizer=False):
    # 原型的最大矩阵限制每个视角的内存，短视野保持约 1 mm 采样。
    field = plan["field_mm"]
    size = min(256, max(32, int(np.ceil(field)) + 1))
    step = field / (size - 1)
    # 沿深度半步采样，减轻高密度皮质边缘随视角出现的阶梯纹。
    dimensions = np.array([size, size, 1 if localizer else 2 * size - 1])
    spacing = np.array([step, step, step / 2])
    center = np.asarray(plan["center_lps"])
    origin = center - axes @ ((dimensions - 1) * spacing / 2)
    grid = sitk.Resample(
        image, dimensions.tolist(), sitk.Transform(), sitk.sitkLinear,
        origin.tolist(), spacing.tolist(), axes.ravel().tolist(), -1024, sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(grid), spacing[2]


def render_views(image, plan):
    """逐视角按从前到后透明度累积，入射梯度给骨表面提供明暗。"""
    up = np.asarray(plan["axis_lps"])
    forward = np.asarray(plan["initial_direction_lps"])
    for angle in np.deg2rad(plan["angles_deg"]):
        ray = np.cos(angle) * forward + np.sin(angle) * np.cross(up, forward)
        right = np.cross(ray, up)
        hu, step = _sample(image, plan, np.column_stack([right, -up, ray]))
        remaining = np.ones(hu.shape[1:], dtype=np.float32)
        intensity = np.zeros_like(remaining)
        for i, layer in enumerate(hu):
            # HU 到吸收系数按毫米定义；更改采样步长时保持光学厚度。
            density = np.clip((layer - 170) / 430, 0, 1)
            alpha = -np.expm1(-density * 1.6 * step)
            # 中心差分近似表面法线，光源固定在相机的左上方。
            gy, gx = np.gradient(layer)
            gz = hu[min(i + 1, len(hu) - 1)] - hu[max(i - 1, 0)]
            norm = np.sqrt(gx * gx + gy * gy + gz * gz + 1)
            diffuse = np.clip((0.35 * gx + 0.45 * gy + 0.82 * gz) / norm, 0, 1)
            shade = (115 + 120 * diffuse) * (0.76 + 0.24 * density)
            intensity += remaining * alpha * shade
            remaining *= 1 - alpha
        yield np.clip(np.rint(intensity), 0, 255).astype(np.uint8)


def render_localizer(image, plan):
    """经过中心、垂直于旋转轴的骨窗定位图；十字标记为旋转轴与该面的交点。"""
    up = np.asarray(plan["axis_lps"])
    forward = np.asarray(plan["initial_direction_lps"])
    right = np.cross(forward, up)
    hu, _ = _sample(image, plan, np.column_stack([right, forward, up]), localizer=True)
    pixels = np.clip((hu[0] + 300) * (255 / 1500), 0, 255).astype(np.uint8)
    cy, cx = (n // 2 for n in pixels.shape)
    pixels[cy, cx-4:cx+5] = 255
    pixels[cy-4:cy+5, cx] = 255
    return pixels
