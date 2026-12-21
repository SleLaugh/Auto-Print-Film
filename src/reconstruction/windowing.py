"""第七阶段窗宽窗位解析。"""

from typing import Iterable, List, Mapping

import numpy as np
import SimpleITK as sitk

from src.models import WindowPreset, get_window_preset


def unique_window_presets(
    names: Iterable[str],
    custom_presets: (
        Iterable[WindowPreset] | Mapping[str, WindowPreset] | None
    ) = None,
) -> List[WindowPreset]:
    """按请求顺序去重，并按本次覆盖列表优先、默认配置回退的规则解析。"""

    result = []
    seen = set()
    for name in names:
        preset = get_window_preset(name, custom_presets)
        if preset.name in seen:
            continue
        seen.add(preset.name)
        result.append(preset)
    return result


def apply_window_to_image(
    image: sitk.Image,
    preset: WindowPreset | str,
) -> sitk.Image:
    """直接按所选窗宽窗位把重建 HU 映射为 uint16 出片显示灰度。"""

    window = preset if isinstance(preset, WindowPreset) else get_window_preset(preset)
    grayscale = window_pixels(sitk.GetArrayViewFromImage(image), window)
    output = sitk.GetImageFromArray(grayscale)
    output.CopyInformation(image)
    return output


def window_pixels(pixels, window):
    """所有灰阶出片共用线性映射，必须先完成源窗解析。"""
    if window.window_width <= 0:
        raise ValueError("尚未解析原图窗")
    # 使用双精度执行窗口算术，避免高窗位/窄窗宽时把调用方参数先降为
    # float32；即使输入 HU 为 float32，窗口的下界和宽度也应保留精度。
    array = np.asarray(pixels, dtype=np.float64)
    lower = float(window.window_center) - float(window.window_width) / 2.0
    scaled = (
        (array - lower)
        / float(window.window_width)
        * 65535.0
    )
    return np.rint(np.clip(scaled, 0.0, 65535.0)).astype(np.uint16)


def source_window(headers):
    """多值窗宽和窗位按索引配对，取原序列首个有效值。"""
    from pydicom.multival import MultiValue

    for ds in headers:
        widths, centers = ds.get("WindowWidth"), ds.get("WindowCenter")
        widths = widths if isinstance(widths, MultiValue) else [widths]
        centers = centers if isinstance(centers, MultiValue) else [centers]
        for width, center in zip(widths, centers):
            try:
                width, center = float(width), float(center)
            except (TypeError, ValueError):
                continue
            if width > 0 and np.isfinite(width) and np.isfinite(center):
                return width, center
    raise ValueError("原图窗需要源 DICOM 中有效的 WindowWidth 和 WindowCenter")


def _window_headers(directory):
    """按原片翻页方向惰性读取窗值，通常只需检查空间排序后的两端。"""
    import pydicom

    def read(path):
        return pydicom.dcmread(path, stop_before_pixels=True,
                               specific_tags=["InstanceNumber", "WindowWidth", "WindowCenter"])

    paths = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory))
    if not paths:
        return
    first = read(paths[0])
    if len(paths) == 1:
        yield first
        return
    last = read(paths[-1])
    first_id, last_id = first.get("InstanceNumber"), last.get("InstanceNumber")
    if first_id is not None and last_id is not None and first_id > last_id:
        paths = paths[::-1]
        first, last = last, first
    yield first
    for path in paths[1:-1]:
        yield read(path)
    yield last


def resolve_request_windows(request, headers=None):
    """按当前输入解析源窗标记，保留自定义窗名，普通任务不增加 DICOM 读取。"""
    presets = getattr(request, "window_presets", None)
    names = dict.fromkeys(
        name for cfg in getattr(request, "plane_configs", ()) for name in cfg.window_presets
    )
    dynamic = [name for name in names if get_window_preset(name, presets).uses_source_window]
    if not dynamic:
        return presets
    if headers is None:
        headers = _window_headers(request.dicom_dir)
    width, center = source_window(headers)
    return [w for w in (presets or ()) if w.name not in dynamic] + [
        WindowPreset(name, width, center) for name in dynamic
    ]
