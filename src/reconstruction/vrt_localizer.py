"""在沿旋转轴观察的 VRT 灰度投影上标出相机位置、观察方向和翻页转向。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import maximum_filter, zoom

from src.config.vrt import localizer_ray_sign
from src.reconstruction.localizer_orientation import orientation_labels


def localizer_axes(plan):
    """列向量依次为屏幕向右、向下和由观察者射入的方向，均在患者 LPS 坐标中。"""
    ray = localizer_ray_sign(plan) * np.asarray(plan["axis_lps"])
    down = np.asarray(plan["initial_direction_lps"])
    return np.column_stack([np.cross(down, ray), down, ray])


def localizer_label_axes(plan, axes_lps):
    """屏幕轴向量转到本侧回正帧，以免扫描摆位改变图上字母。旧计划沿用扫描坐标。"""
    frame = plan.get("anatomical_axes_lps")
    return axes_lps if frame is None else np.asarray(frame) @ axes_lps


def orbit_sign(angles):
    """返回绕解剖轴翻页的物理角度符号；单帧为 0，屏幕转向还取决于观察端。"""
    return int(np.sign(angles[1] - angles[0])) if len(angles) > 1 else 0


def _stroke(x, y, start, end):
    """以像素中心到有限线段的距离计算亚像素覆盖率。"""
    dx, dy = end[0] - start[0], end[1] - start[1]
    x, y = x - start[0], y - start[1]
    t = np.clip((x * dx + y * dy) / (dx * dx + dy * dy), 0, 1)
    return np.clip(1.3 - np.hypot(x - t * dx, y - t * dy), 0, 1)


def draw_orbit(projection, angles, *, axes, ray_sign):
    """合成单张定位图。所有视角均绘观察箭头，密集视角的数字按间隔标注。"""
    # 小视野只放大二维显示图，给文字和弧线留出空间，不增加体渲染的采样量。
    size = projection.shape[0]
    if size < 192:
        projection = zoom(projection, 192 / size, order=1)
        size = projection.shape[0]
    center = (size - 1) / 2
    y, x = np.ogrid[:size, :size]
    x, y = x - center, y - center
    _, (top, right, bottom, left) = orientation_labels(axes)
    # 使用 Pillow 自带的可缩放字体，现场无需安装字体文件。
    labels = Image.new("L", (size, size))
    pen = ImageDraw.Draw(labels)
    edge_font = ImageFont.load_default(size=max(16, round(size * 0.075)))
    angle_font = ImageFont.load_default(size=max(9, round(size * 0.042)))
    # 保留两侧的方向字母、角度数字和两者间的间隔，小矩阵或复合方向时收紧圆圈。
    side_margin = 24 + max(edge_font.getlength(left), edge_font.getlength(right))
    radius = min(0.36 * size, center - side_margin)
    distance = np.hypot(x, y)
    theta = np.arctan2(x, -y)  # 屏幕上方为首张的相机位置，向右为正角。
    mask = np.clip(1.3 - np.abs(distance - radius), 0, 1)

    # 所有相机按计划等角分布。用最近视角的局部坐标一次栅格化整圈，
    # 避免逐视角遍历整幅图；反向出图的观察位置相同，仅顺序和角度标注改变。
    step = 2 * np.pi / len(angles)
    delta = theta - np.rint(theta / step) * step
    along, across = distance * np.cos(delta), np.abs(distance * np.sin(delta))
    mask = np.maximum(mask, _stroke(along, across, (3, 0), (radius, 0)))
    tip = radius * 0.62
    mask = np.maximum(mask, _stroke(along, across, (tip, 0), (tip + 5, 2.5)))

    stride = max(1, int(np.ceil(len(angles) * 32 / (2 * np.pi * radius))))
    # 均分整圈后取对应视角序号，末个标注与 0° 之间也至少相隔 stride 个视角。
    label_count = len(angles) // stride
    for i in range(label_count):
        angle = angles[i * len(angles) // label_count]
        a = ray_sign * np.deg2rad(angle)
        angle_text = f"{angle:.1f}".removesuffix(".0") + "°"
        position = (center + (radius + 10) * np.sin(a), center - (radius + 10) * np.cos(a))
        pen.text(position, angle_text, font=angle_font, fill=255, anchor="mm")

    sign = ray_sign * orbit_sign(angles)
    if sign:
        # 左右镜像同一段弧和切向箭头，箭尖位于翻页前进的一端。
        arc_radius = radius + 18
        start, end = np.deg2rad([12, 45])
        arc = (theta * sign >= start) & (theta * sign <= end)
        mask = np.maximum(mask, arc * np.clip(1.6 - np.abs(distance - arc_radius), 0, 1))
        radial = np.array([np.sin(end), -np.cos(end)])
        tangent = np.array([np.cos(end), np.sin(end)])
        head = arc_radius * radial
        for side in (-1, 1):
            tail = head - 5 * tangent + side * 2.5 * radial
            mask = np.maximum(mask, _stroke(x * sign, y, head, tail))

    pen.text((center, 3), top, font=edge_font, fill=255, anchor="mt")
    pen.text((center, size - 3), bottom, font=edge_font, fill=255, anchor="mb")
    pen.text((3, center), left, font=edge_font, fill=255, anchor="lm")
    pen.text((size - 3, center), right, font=edge_font, fill=255, anchor="rm")
    mask = np.maximum(mask, np.asarray(labels) / 255.0)

    # 白色角度字和箭头可能压在高亮骨面上，用一像素暗边保留可读性。
    background = projection * (1 - 0.65 * maximum_filter(mask, size=3))
    return np.rint(background * (1 - mask) + 255 * mask).astype(np.uint8)
