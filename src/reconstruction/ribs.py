"""仅在肋骨请求内保存选骨权重、骨内 CT 和定位投影。"""

import numpy as np
import SimpleITK as sitk

from src.anatomy.orientation import patient_reference_axes
from src.anatomy.symmetry import build_symmetry_frame_axes
from src.reconstruction.localizer_grid import refined_display_grid
from src.reconstruction.plane_stack import PlaneStackResampler


# 与真实空气分开，确保骨窗、肺窗和原图窗下骨外区域均为黑色。
RIB_BACKGROUND = -32768.0

# 轴对齐厚层采样从 -1024 起累加。用 uint8 能表示的二次幂放大权重，
# 减小骨边缘小权重与背景相加时的舍入误差，斜切插值仍可精确缩放回原量级。
_WEIGHT_SCALE = 128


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
    """按当前 dataset 解析的肋骨 ID 选骨，原 CT 和分割均只读。"""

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
        mask = np.isin(sitk.GetArrayViewFromImage(segmentation), sorted(ids))
        self.weights = sitk.GetImageFromArray(mask.view(np.uint8) * _WEIGHT_SCALE)
        self.weights.CopyInformation(image)
        self.weighted_ct = sitk.Mask(image, self.weights, outsideValue=0)
        self._lr = lr
        self._projections: dict[str, sitk.Image] = {}

    def projection_for(self, localizer_plane: str) -> sitk.Image:
        """同一定位面仅投影一次，横状位和冠状位共用侧面底图，按各自计划画线。"""
        if localizer_plane not in self._projections:
            fixed_axis = {"矢状位": 0, "冠状位": 1}[localizer_plane]
            self._projections[localizer_plane] = _rib_projection(
                self.weighted_ct, sitk.GetArrayViewFromImage(self.weights), self._lr, fixed_axis,
            )
        return self._projections[localizer_plane]

    def sample_slice(self, resampler: PlaneStackResampler, plan: dict, item: dict) -> sitk.Image:
        """同一采样网格分别融合 HU×掩膜与掩膜，归一后排除骨外组织及越界补值。"""
        weighted = resampler.sample_slice(self.weighted_ct, plan, item)
        coverage = resampler.sample_slice(self.weights, plan, item)
        fraction = sitk.GetArrayFromImage(coverage)
        fraction /= _WEIGHT_SCALE
        values = sitk.GetArrayFromImage(weighted)
        # 忽略插值尾迹，避免极小权重被归一放大成整颗亮点。厚层最多要求
        # 0.25 mm 有效支持，薄层只要求四分之一层，避免层厚越大骨边越薄。
        visible = fraction >= min(0.25, 0.25 / plan["slice_thickness"])
        np.divide(values, fraction, out=values, where=visible)
        values[~visible] = RIB_BACKGROUND
        result = sitk.GetImageFromArray(values)
        result.CopyInformation(weighted)
        return result
