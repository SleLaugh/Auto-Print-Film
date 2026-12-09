"""普通定位图按最终 DICOM 空间方向绘制四边字母，VRT 共用患者方向命名。"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


MIN_LABELED_SIDE = 12


def _patient_direction(vector):
    """按 L/P/H 正向命名主分量；数值相等的主分量按坐标轴顺序并列。"""
    magnitude = np.abs(vector)
    dominant = np.isclose(magnitude, magnitude.max(), rtol=0, atol=1e-8)
    return "".join(
        (positive if value > 0 else negative)
        for value, use, positive, negative in zip(vector, dominant, "LPH", "RAF", strict=True)
        if use
    )


def edge_labels(right, down):
    """按每条边向外的实际方向命名，顺序为上、右、下、左。"""
    return tuple(_patient_direction(v) for v in (-down, right, down, -right))


def orientation_labels(axes):
    """返回视线起止方向，以及上、右、下、左边缘向外所指的患者方向。"""
    right, down, ray = axes.T
    view = f"{_patient_direction(-ray)}→{_patient_direction(ray)}"
    return view, edge_labels(right, down)


def _edge_glyph(letter, font, width_scale, max_width, max_height):
    """以实际像素间距补偿字宽，使字形在等物理比例显示时直立。"""
    bounds = font.getbbox(letter, stroke_width=1)
    size = (bounds[2] - bounds[0], bounds[3] - bounds[1])
    fill = Image.new("L", size)
    outline = Image.new("L", size)
    origin = (-bounds[0], -bounds[1])
    ImageDraw.Draw(fill).text(origin, letter, font=font, fill=255)
    ImageDraw.Draw(outline).text(origin, letter, font=font, fill=255, stroke_width=1)
    # 复合方向或极窄画幅仍须在本边内完整显示。
    target = (max(1, min(max_width, round(size[0] * width_scale))),
              max(1, min(max_height, size[1])))
    return [np.asarray(mask.resize(target, Image.Resampling.LANCZOS), dtype=np.float32) / 255
            for mask in (fill, outline)]


def standard_view_edges(axes):
    """返回标准阅片四边及所需的二维转置和翻转，仅改变观看方式。"""
    normal_axis = np.argmax(np.abs(np.cross(*axes)))
    # 最接近的矢、冠、横状位，向右/向下分别为 P/F、L/F、L/P。
    horizontal, vertical = ((1, 2), (0, 2), (0, 1))[normal_axis]
    swapped = (abs(axes[1, horizontal]) + abs(axes[0, vertical])
               > abs(axes[0, horizontal]) + abs(axes[1, vertical]))
    right, down = axes[::-1] if swapped else axes
    x_step = -1 if right[horizontal] < 0 else 1
    down_target = -1 if vertical == 2 else 1
    y_step = -1 if down[vertical] * down_target < 0 else 1
    return edge_labels(right * x_step, down * y_step), (swapped, y_step, x_step)


def annotate_localizer(pixels, orientation, spacing_xy, *, upright=False):
    """在标准阅片视图绘字，再按原索引返回 DICOM 像素；PNG 可直接取正向视图。"""
    axes = np.array(orientation.split("\\"), dtype=float).reshape(2, 3)
    edges, (swapped, y_step, x_step) = standard_view_edges(axes)
    result = pixels.copy()
    screen = result
    if swapped:
        screen = screen.swapaxes(0, 1)
        spacing_xy = spacing_xy[::-1]
    screen = screen[::y_step, ::x_step]

    height, width = screen.shape[:2]
    # 短边不足 12 像素时四个可辨字形无法分开；DICOM 派生描述仍给出四边方向。
    if min(height, width) >= MIN_LABELED_SIDE:
        dx, dy = spacing_xy
        short_side_mm = min(width * dx, height * dy)
        font = ImageFont.load_default(size=max(6, round(short_side_mm * 0.075 / dy)))
        pad_x = max(1, round(short_side_mm * 0.012 / dx))
        pad_y = max(1, round(short_side_mm * 0.012 / dy))
        maximum = np.iinfo(screen.dtype).max
        for edge, letter in enumerate(edges):
            fill, outline = _edge_glyph(letter, font, dy / dx, width // 3, height // 3)
            h, w = fill.shape
            x, y = ((width - w) // 2, (height - h) // 2)
            if edge == 0:
                y = pad_y
            elif edge == 1:
                x = width - w - pad_x
            elif edge == 2:
                y = height - h - pad_y
            else:
                x = pad_x
            patch = screen[y:y+h, x:x+w]
            if screen.ndim == 3:
                fill, outline = fill[..., None], outline[..., None]
            shadowed = patch * (1 - 0.75 * outline)
            patch[...] = np.rint(shadowed * (1 - fill) + maximum * fill)
    return screen if upright else result
