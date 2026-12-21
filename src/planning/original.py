"""按源片物理层位规划 ORIGINAL，不依赖部位或解剖坐标。"""

from dataclasses import dataclass
import math

import numpy as np
import pydicom
import SimpleITK as sitk

from src.planning.sampling import RANGE_TOLERANCE_MM as EPS, resolve_sampling


@dataclass(frozen=True)
class SourceStack:
    headers: list
    positions: np.ndarray  # 首层中心为零，沿翻页方向的距离，单位 mm
    direction: np.ndarray
    thickness: float
    spacing: float

    @property
    def length(self):
        return float(self.positions[-1]) + self.thickness


def read_stack(directory, scan_thickness):
    """用法向投影排序，原始实例号只指定翻页正负方向，文件名不决定层序。"""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory))
    if not files:
        raise ValueError("原图目录中未找到 DICOM 序列")
    headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in files]
    first = headers[0]
    if any(int(ds.get("NumberOfFrames", 1)) != 1 or ds.PhotometricInterpretation not in
           {"MONOCHROME1", "MONOCHROME2"} for ds in headers):
        raise ValueError("ORIGINAL 需要单帧灰阶 DICOM 序列")
    axes = np.asarray(first.ImageOrientationPatient, dtype=float).reshape(2, 3)
    normal = np.cross(*axes)
    normal /= np.linalg.norm(normal)
    projections = np.array([np.dot(ds.ImagePositionPatient, normal) for ds in headers])
    order = np.argsort(projections)
    first_id, last_id = (headers[i].get("InstanceNumber") for i in (order[0], order[-1]))
    if first_id is not None and last_id is not None and first_id > last_id:
        normal = -normal
        order = order[::-1]
        projections = -projections
    headers = [headers[i] for i in order]
    positions = projections[order] - projections[order[0]]
    thickness = float(first.get("SliceThickness") or scan_thickness)
    spacing = (float(positions[-1]) / (len(headers) - 1) if len(headers) > 1
               else abs(float(first.get("SpacingBetweenSlices") or thickness)))
    if not (0 < thickness < math.inf and 0 < spacing < math.inf) or np.any(np.diff(positions) <= 0):
        raise ValueError("原图需要有效的层厚和可区分的空间层位")
    return SourceStack(headers, positions, normal, thickness, spacing)


def plan_original(stack, cfg):
    """按厚层外缘与每张源片的重合长度赋权，首层外缘作为默认起点。"""
    t, s, count = cfg.slice_thickness, cfg.slice_spacing, cfg.slice_image_count
    start = 0.
    native = t is None and s is None and count is None
    if count is not None:
        params = resolve_sampling(stack.length, t, s, count)
        t, s = params.slice_thickness, params.slice_spacing
        start = -params.start_extension_mm
    elif t is None and s is None:
        t, s, count = stack.thickness, stack.spacing, len(stack.headers)
    else:
        t, s = t or s, s or t
        # 跳层不能为了首尾覆盖再补一张完全落在源片之外的图。
        count = 1 + math.ceil(max(0., stack.length - t - EPS) / s)
        if count > 1 and (count - 1) * s >= stack.length - EPS:
            count -= 1
    if t < stack.thickness - EPS:
        raise ValueError(f"ORIGINAL 不能从 {stack.thickness:g} mm 原图生成 {t:g} mm 薄层")
    slices = []
    for i in range(count):
        if native:
            slices.append({"index": i + 1, "center_mm": float(stack.positions[i]), "weights": [(i, 1.)]})
            continue
        left = start + i * s
        center = left + (t - stack.thickness) / 2
        # 同层厚精确命中时直接取原片，重叠扫描的邻层不能再次参与平均。
        nearest = int(np.argmin(np.abs(stack.positions - center)))
        if abs(t - stack.thickness) <= EPS and abs(stack.positions[nearest] - center) <= EPS:
            weights = [(nearest, 1.)]
            center = float(stack.positions[nearest])
        else:
            overlap = np.minimum(stack.positions + stack.thickness, left + t) - np.maximum(stack.positions, left)
            # 投影与 DS 小数舍入会在整层边界引入微米级误差，完整层必须等权。
            overlap[np.abs(overlap - stack.thickness) <= EPS] = stack.thickness
            indices = np.flatnonzero(overlap > EPS)
            if not len(indices):
                raise ValueError(f"ORIGINAL 第 {i + 1} 张没有相交的原始层面")
            total = overlap[indices].sum()
            weights = [(int(j), float(overlap[j] / total)) for j in indices]
        slices.append({"index": i + 1, "center_mm": center, "weights": weights})
    return {
        "plan_id": f"ORIGINAL_{cfg.config_id}", "config_id": cfg.config_id,
        "plane": cfg.plane.value, "output_plane": cfg.output_plane,
        "slice_type": "ORIGINAL", "geometry_type": "plane_stack",
        "slice_thickness": t, "slice_spacing": s, "slices": slices,
        "window_presets": cfg.window_presets, "fill_percent": cfg.fill_percent,
    }
