#!/src/planning/whole_range.py
# -*- coding: utf-8 -*-

"""整切 planner 的公共方法。"""

from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import permutations, product
from typing import Any, Dict, List, Optional

import numpy as np

from src.models import (
    AnatomicalBounds,
    AnatomicalFrame,
    AnatomicalGeometryResult,
    AxisBounds,
    ExtentMM,
    Point3D,
    SlicePlan,
)
from src.models.enums import (
    HAND_FOOT_LABELS, PlaneTypeEnum, SHAFT_SLICE_PARTS, SHOULDER_SLICE_PARTS, SlicePartEnum, SliceType,
)
from src.anatomy.orientation import patient_reference_axes
from src.planning.geometry import (
    build_plane_stack_slices,
    image_direction_matrix,
    voxel_index_to_physical,
)
from src.planning.straight import (
    anatomical_straight_frame,
    bbox_physical_corners,
    image_physical_corners,
    project_region_extent,
    CutSegment,
    build_straight_slice_plan,
    cover_segment_range,
    default_straight_frame,
    recenter_point_in_plane,
    resolve_localizer_plane,
    resolve_segment_sampling,
    resolve_projected_extent,
)
from src.planning.face_extension import (
    expand_anatomical_bounds,
    resolve_face_extension,
)
from src.planning.regions import mpr_region_for_plane


@dataclass(frozen=True)
class _PlaneAxes:
    """描述一个默认直线状位对应的输入图像堆叠轴及路径方向。"""

    stack_axis: int
    """切片中心依次移动的输入图像轴，0/1/2 对应 x/y/z。"""

    path_sign: float
    """切片序列在对应患者物理坐标轴上的方向，只允许 1 或 -1。"""

_AXIS_NAMES = ("x", "y", "z")
"""体素轴序号到 bbox 字段前缀的固定映射。"""

_PLANE_AXES = {
    # 横状位从患者物理 z 高端向低端输出。
    PlaneTypeEnum.横状位: _PlaneAxes(2, -1.0),
    # 矢状位沿患者物理 x 高端向低端输出。
    PlaneTypeEnum.矢状位: _PlaneAxes(0, -1.0),
    # 冠状位沿患者物理 y 低端向高端输出。
    PlaneTypeEnum.冠状位: _PlaneAxes(1, 1.0),
}
"""三个默认直线状位的堆叠轴和路径顺序定义。"""


def _plane_axes(plane: PlaneTypeEnum) -> _PlaneAxes:
    """返回指定状位的默认直线轴定义。"""

    try:
        return _PLANE_AXES[plane]
    except KeyError as error:
        raise ValueError(f"不支持的切割平面: {plane}") from error


def bbox_target_points(
    localization_result: Dict[str, Any],
    plane: PlaneTypeEnum,
) -> tuple[Point3D, Point3D]:
    """
    把目标 bbox 在指定堆叠轴上的体素外边界转换成物理坐标。

    另外两个轴固定在 bbox 中心。每个状位的起止顺序由 path_sign 独立控制，
    不会因为调整序列顺序而改变单张图像的法向或行列方向。
    """

    bbox = localization_result.get("correction_scope_bbox")
    if not bbox:
        raise ValueError("定位结果缺少 correction_scope_bbox")

    axes = _plane_axes(plane)
    index_values = [
        (float(bbox[f"{axis_name}_min"]) + float(bbox[f"{axis_name}_max"]))
        / 2.0
        for axis_name in _AXIS_NAMES
    ]
    stack_name = _AXIS_NAMES[axes.stack_axis]
    minimum_boundary = float(bbox[f"{stack_name}_min"]) - 0.5
    maximum_boundary = float(bbox[f"{stack_name}_max"]) + 0.5

    image_info = localization_result["image"]
    minimum_index = list(index_values)
    maximum_index = list(index_values)
    minimum_index[axes.stack_axis] = minimum_boundary
    maximum_index[axes.stack_axis] = maximum_boundary
    minimum_point = voxel_index_to_physical(Point3D(*minimum_index), image_info)
    maximum_point = voxel_index_to_physical(Point3D(*maximum_index), image_info)

    # 路径顺序按患者物理坐标判断，避免输入图像轴反向时再次输出反序。
    physical_axis_name = _AXIS_NAMES[axes.stack_axis]
    minimum_coordinate = getattr(minimum_point, physical_axis_name)
    maximum_coordinate = getattr(maximum_point, physical_axis_name)
    lower_point, upper_point = (
        (minimum_point, maximum_point)
        if minimum_coordinate <= maximum_coordinate
        else (maximum_point, minimum_point)
    )
    if axes.path_sign > 0:
        return lower_point, upper_point
    return upper_point, lower_point


def bbox_axial_target_points(
    localization_result: Dict[str, Any],
) -> tuple[Point3D, Point3D]:
    """返回横状位 bbox 的物理外边界。"""

    return bbox_target_points(localization_result, PlaneTypeEnum.横状位)


def bbox_range_points(
    localization_result: Dict[str, Any],
    slice_thickness: float,
    plane: PlaneTypeEnum,
    slice_spacing: Optional[float] = None,
) -> tuple[Point3D, Point3D]:
    """
    在指定堆叠轴上生成首末厚层外缘覆盖 bbox 边界的切片中心范围。

    未传层间距时按公开接口默认令层间距等于层厚；正式规划入口会传入实际
    配置值。只有坐标容差内的零长度目标使用单个中心。
    """

    target_start, target_end = bbox_target_points(localization_result, plane)
    return cover_segment_range(
        target_start,
        target_end,
        slice_thickness,
        slice_thickness if slice_spacing is None else slice_spacing,
    )


def bbox_axial_range_points(
    localization_result: Dict[str, Any],
    slice_thickness: float,
    slice_spacing: Optional[float] = None,
) -> tuple[Point3D, Point3D]:
    """
    用整体目标 bbox 的最外侧 z 范围生成完整覆盖边界的横状位中心范围。

    未传层间距时按层厚作为公开接口的默认间距。
    """

    return bbox_range_points(
        localization_result,
        slice_thickness,
        PlaneTypeEnum.横状位,
        slice_spacing,
    )


def bbox_extent_mm(bbox: Dict[str, float], image_info: Dict[str, Any]) -> ExtentMM:
    """从整体 bbox 估算单张重建图像的覆盖范围。"""

    spacing = image_info["spacing_xyz"]
    return ExtentMM(
        width=(bbox["x_max"] - bbox["x_min"]) * spacing[0],
        height=(bbox["y_max"] - bbox["y_min"]) * spacing[1],
    )


def plane_bbox_extent_mm(
    bbox: Dict[str, float],
    image_info: Dict[str, Any],
    plane: PlaneTypeEnum,
) -> ExtentMM:
    """从目标 bbox 计算指定状位平面内的物理宽度和高度。"""

    frame = default_straight_frame(plane, image_info)
    return project_region_extent(bbox_physical_corners(bbox, image_info), frame).extent_mm


def plane_extent_mm(
    bbox: Dict[str, float],
    image_info: Dict[str, Any],
    plane: PlaneTypeEnum,
) -> ExtentMM:
    """计算切割线所在平面的横向/纵向物理范围。"""

    frame = default_straight_frame(plane, image_info)
    return resolve_projected_extent(
        {"image": image_info},
        bbox,
        frame,
    ).extent_mm


def build_whole_range_plan_from_bbox(
    request: Any,
    plane_config: Any,
    localization_result: Dict[str, Any],
    source_labels: Optional[List[str]] = None,
    target_region_bbox: Optional[Dict[str, float]] = None,
) -> SlicePlan:
    """
    根据整体 bbox 构建指定状位的默认直线整切计划。

    颈椎和肩关节横状位 MPR 使用长轴局部坐标，肋骨横状位使用统一斜切坐标。
    颈椎旧结果缺少局部坐标时沿用整体坐标。
    """

    region_id, region = (
        mpr_region_for_plane(localization_result, plane_config.plane)
        if plane_config.slice_type is SliceType.MPR else ("", None)
    )
    geometry = None
    if region is not None:
        geometry = AnatomicalGeometryResult.from_dict(region)
        source_labels = list(region["target_labels"])
        if region.get("constrained"):
            # 旧的部位 bbox 不能覆盖已经独立定义的组合边界。
            target_region_bbox = None
    elif localization_result.get("anatomical_geometry"):
        geometry = AnatomicalGeometryResult.from_dict(
            localization_result["anatomical_geometry"]
        )
    if geometry is not None:
        anatomical_frame = geometry.global_frame
        if (
            plane_config.plane == PlaneTypeEnum.横状位
            and plane_config.slice_type is SliceType.MPR
            and (request.slice_part.value in {"颈椎", "肋骨"} or request.slice_part.value in SHOULDER_SLICE_PARTS)
        ):
            if request.slice_part.value in SHOULDER_SLICE_PARTS and "axial_mpr" not in geometry.local_frames:
                raise ValueError("肩关节横状位 MPR 缺少肱骨干专用坐标")
            if request.slice_part.value == "肋骨" and "axial_mpr" not in geometry.local_frames:
                raise ValueError("肋骨横状位 MPR 缺少斜切坐标")
            anatomical_frame = geometry.local_frames.get("axial_mpr", anatomical_frame)
        plan = _build_whole_range_plan_from_anatomical_frame(
            request=request,
            plane_config=plane_config,
            localization_result=localization_result,
            anatomical_frame=anatomical_frame,
            source_labels=source_labels,
            target_region_bbox=target_region_bbox,
            region_id=region_id,
            region=region,
        )
        if (request.slice_part.value in SHOULDER_SLICE_PARTS and plane_config.slice_type is SliceType.MPR
                and plane_config.plane == PlaneTypeEnum.横状位 and plan.localizer_plane == "冠状位"):
            selection = localization_result.get("anatomical_geometry_diagnostics", {}).get("coronal_localizer")
            if selection:
                plan.localizer_reference = Point3D(*selection["reference_lps"])
        return _apply_localizer_preferences(
            plan,
            request.slice_part.value,
            geometry,
        )

    bbox = target_region_bbox or localization_result.get("correction_scope_bbox")
    if not bbox:
        raise ValueError("定位结果缺少 correction_scope_bbox")

    face_extension = resolve_face_extension(
        localization_result,
        plane_config.slice_type.value,
        plane_config.plane,
    )
    if face_extension is not None:
        fallback_frame = _fallback_anatomical_frame_from_bbox(
            bbox,
            localization_result["image"],
        )
        return _apply_localizer_preferences(
            _build_whole_range_plan_from_anatomical_frame(
                request=request,
                plane_config=plane_config,
                localization_result=localization_result,
                anatomical_frame=fallback_frame,
                source_labels=source_labels,
                target_region_bbox=target_region_bbox,
            ),
            request.slice_part.value,
            None,
        )

    target_start, target_end = bbox_target_points(
        localization_result,
        plane_config.plane,
    )
    segment = CutSegment(
        group_name="whole_range",
        target_start=target_start,
        target_end=target_end,
        target_region_bbox=bbox,
        source_labels=tuple(source_labels or ["correction_scope_bbox"]),
    )
    frame = default_straight_frame(
        plane_config.plane,
        localization_result["image"],
    )
    plan = build_straight_slice_plan(
        request=request,
        slice_type=plane_config.slice_type.value,
        plane_config=plane_config,
        localization_result=localization_result,
        segment=segment,
        frame=frame,
    )
    return _apply_localizer_preferences(
        plan,
        request.slice_part.value,
        geometry,
    )


def _apply_localizer_preferences(
    plan: SlicePlan,
    slice_part: str,
    geometry: AnatomicalGeometryResult | None,
) -> SlicePlan:
    """把部位中心写入通用切片计划，定位图状位由统一配置决定。

    该字段只描述第六阶段已经决定好的展示几何；第七阶段按字段执行，不需要
    识别髋骨或其他具体部位。
    """

    if (geometry is None or (plan.region_geometry or {}).get("constrained")
            or (slice_part != "髋骨" and slice_part not in SHAFT_SLICE_PARTS)):
        return plan
    plan.localizer_reference = geometry.global_frame.origin
    return plan


def _axis_midpoint(bounds) -> float:
    """返回目标在某一解剖轴投影范围上的物理中点。"""

    return (bounds.minimum + bounds.maximum) / 2.0


def _physical_point_from_projections(
    anatomical_frame: AnatomicalFrame,
    left_right: float,
    anterior_posterior: float,
    superior_inferior: float,
) -> Point3D:
    """由正交解剖轴上的三个绝对投影坐标还原患者物理点。"""

    lr = anatomical_frame.left_right_axis
    ap = anatomical_frame.anterior_posterior_axis
    si = anatomical_frame.superior_inferior_axis
    return Point3D(
        lr.x * left_right + ap.x * anterior_posterior + si.x * superior_inferior,
        lr.y * left_right + ap.y * anterior_posterior + si.y * superior_inferior,
        lr.z * left_right + ap.z * anterior_posterior + si.z * superior_inferior,
    )


def _build_whole_range_plan_from_anatomical_frame(
    request: Any,
    plane_config: Any,
    localization_result: Dict[str, Any],
    anatomical_frame: AnatomicalFrame,
    source_labels: Optional[List[str]],
    target_region_bbox: Optional[Dict[str, float]] = None,
    region_id: str = "",
    region: Optional[Dict[str, Any]] = None,
) -> SlicePlan:
    """用第五阶段给出的中心、方向和投影边界构造居中的平行整切计划。"""

    bounds = (
        _anatomical_bounds_from_bbox(
            target_region_bbox,
            localization_result["image"],
            anatomical_frame,
        )
        if target_region_bbox is not None
        else anatomical_frame.bounds
    )
    base_bounds = bounds
    face_extension = resolve_face_extension(
        localization_result,
        plane_config.slice_type.value,
        plane_config.plane,
    )
    if face_extension is not None:
        bounds = expand_anatomical_bounds(bounds, face_extension)
    lr_center = _axis_midpoint(bounds.left_right)
    ap_center = _axis_midpoint(bounds.anterior_posterior)
    si_center = _axis_midpoint(bounds.superior_inferior)
    plane = plane_config.plane
    # 起止点始终穿过目标的解剖中心，仅在当前状位的法向轴上取两端边界。
    if plane == PlaneTypeEnum.横状位:
        # 默认由局部正纵轴端向负端排层。足的局部正向朝跟，横切要从趾端开始。
        target_start = _physical_point_from_projections(
            anatomical_frame, lr_center, ap_center, bounds.superior_inferior.maximum
        )
        target_end = _physical_point_from_projections(
            anatomical_frame, lr_center, ap_center, bounds.superior_inferior.minimum
        )
        if plane_config.slice_type is SliceType.MPR and request.slice_part in (SlicePartEnum.左足, SlicePartEnum.右足):
            # 只换实际采样路径的两端，保留足背朝上、原有左右手性和独立 VRT 相机。
            target_start, target_end = target_end, target_start
        target_extent = ExtentMM(
            bounds.left_right.maximum - bounds.left_right.minimum,
            bounds.anterior_posterior.maximum - bounds.anterior_posterior.minimum,
        )
    elif plane == PlaneTypeEnum.矢状位:
        target_start = _physical_point_from_projections(
            anatomical_frame, bounds.left_right.maximum, ap_center, si_center
        )
        target_end = _physical_point_from_projections(
            anatomical_frame, bounds.left_right.minimum, ap_center, si_center
        )
        target_extent = ExtentMM(
            bounds.anterior_posterior.maximum - bounds.anterior_posterior.minimum,
            bounds.superior_inferior.maximum - bounds.superior_inferior.minimum,
        )
    elif plane == PlaneTypeEnum.冠状位:
        target_start = _physical_point_from_projections(
            anatomical_frame, lr_center, bounds.anterior_posterior.minimum, si_center
        )
        target_end = _physical_point_from_projections(
            anatomical_frame, lr_center, bounds.anterior_posterior.maximum, si_center
        )
        target_extent = ExtentMM(
            bounds.left_right.maximum - bounds.left_right.minimum,
            bounds.superior_inferior.maximum - bounds.superior_inferior.minimum,
        )
    else:
        raise ValueError(f"不支持的切割平面: {plane}")

    # 保存显示居中前的目标中心，供定位图的原始正交层或曲面参考网格使用；
    # 不能让正式切片的面内取景移动带偏定位背景。脊柱曲面深度另由主体几何确定。
    localizer_reference = Point3D(
        (target_start.x + target_end.x) / 2.0,
        (target_start.y + target_end.y) / 2.0,
        (target_start.z + target_end.z) / 2.0,
    )

    straight_frame = anatomical_straight_frame(
        plane,
        anatomical_frame,
        localization_result["image"],
    )
    if target_region_bbox is not None or (region or {}).get("constrained"):
        centered_target_start = target_start
        centered_target_end = target_end
        extent = target_extent
    else:
        target_bbox = localization_result.get("correction_scope_bbox")
        if not target_bbox:
            raise ValueError("定位结果缺少 correction_scope_bbox")
        projected_extent = (
            project_region_extent(
                (
                    image_physical_corners(localization_result["image"])
                    if localization_result["image"].get("size_xyz")
                    else []
                ) + _anatomical_bounds_physical_corners(anatomical_frame, bounds),
                straight_frame,
            )
            if face_extension is not None
            else resolve_projected_extent(
                localization_result,
                target_bbox,
                straight_frame,
            )
        )
        # 只沿切片平面移动画面中心，不改变目标起止点所在的实际切片层面。
        centered_target_start = recenter_point_in_plane(
            target_start,
            projected_extent,
            straight_frame,
        )
        centered_target_end = recenter_point_in_plane(
            target_end,
            projected_extent,
            straight_frame,
        )
        extent = projected_extent.extent_mm

    # 六面扩展已经并入 bounds；采样范围直接覆盖扩展后的首末边界。
    range_start, range_end, sampling = resolve_segment_sampling(
        centered_target_start,
        centered_target_end,
        plane_config.slice_thickness,
        plane_config.slice_spacing,
        slice_image_count=plane_config.slice_image_count,
    )
    path_points = [range_start, range_end]
    slices = build_plane_stack_slices(
        path_points=path_points,
        slice_spacing=sampling.slice_spacing,
        normal=straight_frame.normal,
        row_dir=straight_frame.row_dir,
        col_dir=straight_frame.col_dir,
        slice_image_count=sampling.slice_image_count,
    )
    image_info = localization_result["image"]
    if (request.slice_part.value in HAND_FOOT_LABELS and plane is PlaneTypeEnum.横状位
            and plane_config.slice_type is SliceType.MPR):
        # 沿实际切面的左右、上下各走 1 mm，投影到源图的连续体素索引。
        # 索引步长的倒数就是该方向的毫米间距；源轴置换或翻转均不改变它。
        screen_axes = np.array([[v.x, v.y, v.z] for v in (straight_frame.row_dir, straight_frame.col_dir)])
        source_spacing = image_info["spacing_xyz"]
        index_steps = (screen_axes @ image_direction_matrix(image_info)) / source_spacing
        directional_spacing = 1.0 / np.linalg.norm(index_steps, axis=1)
        # 斜摆手足的切面可能跨越粗层轴。以两条细轴中的较大间距限制输出
        # 像素大小，保留原 CT 的面内取样密度，最终厚层直接从源体素插值。
        dx, dy = np.minimum(directional_spacing, sorted(source_spacing)[1])
        output_spacing = Point3D(float(dx), float(dy), 0.0)
    else:
        output_spacing = _default_output_spacing_for_anatomical_plane(
            plane, image_info, keep_source_axes=request.slice_part.value in SHAFT_SLICE_PARTS,
        )
    plan = SlicePlan(
        plan_id=(
            f"{request.slice_part.value}_{plane_config.slice_type.value}_{plane.value}"
        ),
        slice_part=request.slice_part.value,
        slice_type=plane_config.slice_type.value,
        plane=plane.value,
        group_name="whole_range",
        geometry_type="plane_stack",
        range_start=range_start,
        range_end=range_end,
        path_points=path_points,
        slices=slices,
        extent_mm=extent,
        output_spacing_mm=output_spacing,
        slice_thickness=sampling.slice_thickness,
        slice_spacing=sampling.slice_spacing,
        window_presets=list(plane_config.window_presets),
        source_labels=list(source_labels or ["anatomical_geometry.global_frame"]),
        fill_percent=plane_config.fill_percent,
        target_start=centered_target_start,
        target_end=centered_target_end,
        localizer_reference=localizer_reference,
        localizer_plane=resolve_localizer_plane(
            localization_result,
            plane_config.slice_type.value,
            plane,
        ),
        warnings=list(anatomical_frame.warnings),
        confidence=anatomical_frame.confidence,
        config_id=plane_config.config_id,
        output_plane=plane_config.output_plane,
        sampling_details=sampling.to_dict(),
        region_id=region_id,
        target_id=request.slice_part.value if region is not None else "",
    )
    if region is not None:
        plan.region_geometry = {
            "frame": replace(anatomical_frame, bounds=bounds).to_dict(),
            "base_bounds": base_bounds.to_dict(),
            "constrained": bool(region.get("constrained")),
            "target_labels": list(region["target_labels"]),
        }
    rule = localization_result.get("slice_rules", {}).get(plane.value, {}).get("MPR", {})
    if plane_config.slice_type is SliceType.MPR and "framing_policy" in rule:
        plan.framing_policy = deepcopy(rule["framing_policy"])
    return plan


def _anatomical_bounds_from_bbox(
    bbox: Dict[str, float],
    image_info: Dict[str, Any],
    anatomical_frame: AnatomicalFrame,
) -> AnatomicalBounds:
    """把目标 bbox 投影到既有解剖坐标轴上，得到局部输出范围。"""

    corners = bbox_physical_corners(bbox, image_info)

    def bounds_for_axis(axis: Point3D) -> AxisBounds:
        values = [
            corner.x * axis.x + corner.y * axis.y + corner.z * axis.z
            for corner in corners
        ]
        return AxisBounds(min(values), max(values))

    return AnatomicalBounds(
        left_right=bounds_for_axis(anatomical_frame.left_right_axis),
        anterior_posterior=bounds_for_axis(anatomical_frame.anterior_posterior_axis),
        superior_inferior=bounds_for_axis(anatomical_frame.superior_inferior_axis),
    )


def _anatomical_bounds_physical_corners(
    anatomical_frame: AnatomicalFrame,
    bounds: AnatomicalBounds,
) -> list[Point3D]:
    """把解剖三轴范围还原为可投影的八个物理角点。"""

    return [
        _physical_point_from_projections(anatomical_frame, lr, ap, si)
        for lr, ap, si in product(
            (bounds.left_right.minimum, bounds.left_right.maximum),
            (bounds.anterior_posterior.minimum, bounds.anterior_posterior.maximum),
            (bounds.superior_inferior.minimum, bounds.superior_inferior.maximum),
        )
    ]


def _fallback_anatomical_frame_from_bbox(
    bbox: Dict[str, float],
    image_info: Dict[str, Any],
) -> AnatomicalFrame:
    """在缺少第五阶段结果时，用患者参考轴从 bbox 构造兼容范围框。"""

    axes = patient_reference_axes(image_direction_matrix(image_info))
    left_right_axis = Point3D(*map(float, axes[:, 0]))
    anterior_posterior_axis = Point3D(*map(float, axes[:, 1]))
    superior_inferior_axis = Point3D(*map(float, axes[:, 2]))
    corners = bbox_physical_corners(bbox, image_info)

    def axis_bounds(axis: Point3D) -> AxisBounds:
        values = [
            point.x * axis.x + point.y * axis.y + point.z * axis.z
            for point in corners
        ]
        return AxisBounds(min(values), max(values))

    bounds = AnatomicalBounds(
        left_right=axis_bounds(left_right_axis),
        anterior_posterior=axis_bounds(anterior_posterior_axis),
        superior_inferior=axis_bounds(superior_inferior_axis),
    )
    origin = _physical_point_from_projections(
        AnatomicalFrame(
            origin=Point3D(0.0, 0.0, 0.0),
            left_right_axis=left_right_axis,
            anterior_posterior_axis=anterior_posterior_axis,
            superior_inferior_axis=superior_inferior_axis,
            bounds=bounds,
            method="fallback",
            confidence=0.0,
            applied=False,
        ),
        _axis_midpoint(bounds.left_right),
        _axis_midpoint(bounds.anterior_posterior),
        _axis_midpoint(bounds.superior_inferior),
    )
    return AnatomicalFrame(
        origin=origin,
        left_right_axis=left_right_axis,
        anterior_posterior_axis=anterior_posterior_axis,
        superior_inferior_axis=superior_inferior_axis,
        bounds=bounds,
        method="fallback",
        confidence=0.0,
        applied=False,
    )


def _default_output_spacing_for_anatomical_plane(
    plane: PlaneTypeEnum,
    image_info: Dict[str, Any],
    *,
    keep_source_axes: bool = False,
) -> Point3D:
    """斜切仍沿用对应标准状位的原始行列像素间距。"""

    spacing = image_info["spacing_xyz"]
    # 四个已验收长骨协议沿用原存储面内间距，维持正式片既有的采样密度。
    patient_axes = (0, 1, 2)
    if not keep_source_axes:
        direction = image_direction_matrix(image_info)
        # 将三条源轴一一对应到最接近的患者 LR/AP/SI 轴，保留实际采样间距。
        # 恰好等角时按物理间距取舍，使存储顺序和轴符号均不影响结果。
        patient_axes = max(
            permutations(range(3)),
            key=lambda order: (
                sum(abs(direction[axis][source]) for axis, source in enumerate(order)),
                tuple(-spacing[source] for source in order),
            ),
        )
    if plane == PlaneTypeEnum.横状位:
        row_axis, col_axis = 0, 1
    elif plane == PlaneTypeEnum.矢状位:
        row_axis, col_axis = 1, 2
    else:
        row_axis, col_axis = 0, 2
    dx, dy = (float(spacing[patient_axes[i]]) for i in (row_axis, col_axis))
    if plane == PlaneTypeEnum.横状位:
        # 冠状或矢状采集也要保留普通横切的细网格，避免把唯一的粗层距用作显示像素。
        in_plane_limit = sorted(spacing)[1]
        dx, dy = min(dx, in_plane_limit), min(dy, in_plane_limit)
    return Point3D(dx, dy, 0.0)


def build_axial_whole_range_plan_from_bbox(
    request: Any,
    plane_config: Any,
    localization_result: Dict[str, Any],
    source_labels: Optional[List[str]] = None,
) -> SlicePlan:
    """
    将 axial 便捷入口转发到通用整切构造器。

    函数允许传入三种状位；新规划代码优先直接调用
    build_whole_range_plan_from_bbox。
    """

    return build_whole_range_plan_from_bbox(
        request=request,
        plane_config=plane_config,
        localization_result=localization_result,
        source_labels=source_labels,
    )
