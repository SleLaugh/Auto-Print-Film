"""定位图单层显示网格，正交底图、曲面背景及解剖斜面共用。"""

import math


def refined_display_grid(size, spacing, fixed_axis):
    """保留首末像素的物理位置，仅细化大于最细显示轴两倍或 2 mm 的粗轴。"""
    size, spacing = list(size), list(spacing)
    axes = [axis for axis in range(3) if axis != fixed_axis and size[axis] > 1]
    if axes:
        finest = min(spacing[axis] for axis in axes)
        for axis in axes:
            if spacing[axis] > 2.0 * finest or spacing[axis] > 2.0:
                span = (size[axis] - 1) * spacing[axis]
                intervals = math.ceil(span / min(finest, 1.0))
                size[axis] = intervals + 1
                spacing[axis] = span / intervals
    return size, spacing
