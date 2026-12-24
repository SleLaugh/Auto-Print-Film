"""肋骨采样兼容层。

肋骨分割只用于定位、回正和切片方向。正式重建必须保留原始 CT 的全部
组织，因此本模块不再把图像掩膜成肋骨-only。主流程已经直接使用通用
``PlaneStackResampler``，本类仅保留旧调用方的透明兼容入口。
"""

import numpy as np
import SimpleITK as sitk

from src.anatomy.orientation import patient_reference_axes
from src.anatomy.symmetry import build_symmetry_frame_axes
from src.reconstruction.localizer_grid import refined_display_grid
from src.reconstruction.plane_stack import PlaneStackResampler


# 旧调用方可能仍导入该常量。主流程不再使用骨外黑底。
RIB_BACKGROUND = -32768.0

def _rib_projection(image: sitk.Image, mask: np.ndarray, lr: dict, fixed_axis: int) -> sitk.Image:
    """沿胸廓左右轴或前后轴投影，保留切片法向上的位置。"""
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    axes = build_symmetry_frame_axes(
        np.array([lr[k] for k in "xyz"]), patient_reference_axes(direction),
    )
    # 保留两个显示轴上的源采样密度。投影整个源网格的边界，
    # 原图轴翻转、旋转和侧倾时用同一个变换计算底图左上角和各肋骨的落点。
    spacing = np.asarray(image.GetSpacing())
    display = [1 - fixed_axis, 2]
    display_axes = axes[:, display]
    display_spacing = spacing[display]
    transform = (direction * spacing).T @ display_axes / display_spacing
    span = (np.array(image.GetSize()) - 1) @ np.abs(transform)
    size = np.ceil(span).astype(int) + 1
    center = np.asarray(image.TransformContinuousIndexToPhysicalPoint(
        tuple((np.array(image.GetSize()) - 1) / 2),
    ))
    offset = (size - 1) / 2
    origin = center - display_axes @ (offset * display_spacing)
    z, y, x = np.nonzero(mask)
    uv = np.column_stack((x, y, z)) @ transform
    uv += (np.asarray(image.GetOrigin()) - origin) @ display_axes / display_spacing
    u, v = np.rint(uv).astype(int).T
    pixels = np.full((size[1], size[0]), RIB_BACKGROUND, dtype=np.float32)
    np.maximum.at(pixels, (v, u), sitk.GetArrayViewFromImage(image)[z, y, x])
    result = sitk.GetImageFromArray(np.expand_dims(pixels, axis=2 - fixed_axis))
    result.SetOrigin(tuple(origin))
    result.SetSpacing(tuple(spacing))
    result.SetDirection(tuple(axes.ravel()))
    # 只细化定位图的粗显示轴。最近邻避免背景值混入投影边缘。
    refined, step = refined_display_grid(result.GetSize(), result.GetSpacing(), fixed_axis)
    if tuple(refined) != result.GetSize():
        result = sitk.Resample(result, refined, sitk.Transform(), sitk.sitkNearestNeighbor,
                               result.GetOrigin(), step, result.GetDirection(), RIB_BACKGROUND)
    return result


class RibSampling:
    """按当前 dataset 校验肋骨标签，但透明传递完整原始 CT。"""

    def __init__(self, image: sitk.Image, segmentation: sitk.Image, coords: dict, lr: dict):
        if image.GetSize() != segmentation.GetSize() or any(
            not np.allclose(a, b, rtol=0, atol=1e-5)
            for a, b in (
                (image.GetSpacing(), segmentation.GetSpacing()),
                (image.GetOrigin(), segmentation.GetOrigin()),
                (image.GetDirection(), segmentation.GetDirection()),
            )
        ):
            raise ValueError("肋骨分割与原 CT 空间不一致")
        ids = {int(i) for name, coord in coords.items() if name.startswith(("rib_left_", "rib_right_"))
               for i in coord["label_ids"] if int(i) > 0}
        if not ids:
            raise ValueError("缺少肋骨分割标签")
        self.image = image
        self._lr = lr
        self._projections: dict[str, sitk.Image] = {}

    def projection_for(self, localizer_plane: str) -> sitk.Image:
        """同一定位面仅投影一次，横状位和冠状位共用侧面底图，按各自计划画线。"""
        if localizer_plane not in self._projections:
            fixed_axis = {"矢状位": 0, "冠状位": 1}[localizer_plane]
            # 兼容旧调用方时也投影完整 CT，不能再把软组织清成黑底。
            self._projections[localizer_plane] = _rib_projection(
                self.image,
                np.ones(sitk.GetArrayViewFromImage(self.image).shape, dtype=np.uint8),
                self._lr,
                fixed_axis,
            )
        return self._projections[localizer_plane]

    def sample_slice(self, resampler: PlaneStackResampler, plan: dict, item: dict) -> sitk.Image:
        """在当前计划的肋骨方向采样完整原始 CT，不做肋骨掩膜。"""
        return resampler.sample_slice(self.image, plan, item)
