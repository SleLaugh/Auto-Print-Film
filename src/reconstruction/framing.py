"""按计划统一比例，按选定部位的目标取景，不依赖窗宽窗位。"""

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

from src.core.label_index import SparseLabelIndex
from src.models.request import parse_fill_percent
from src.reconstruction.body_framing import BodyFramingSupport
from src.reconstruction.framing_context import FramingContext
from src.reconstruction.region_framing import RegionFramingBounds
from src.reconstruction.source_framing import BodyImageSupport, SourceImageSupport
from src.reconstruction.symmetry_framing import SymmetryFramingPlane


@dataclass(frozen=True)
class InterspaceFramingGeometry:
    """同一椎间隙配置共用的裁空前采样矩阵、物理比例及其计算依据。"""

    size_xy: tuple[int, int]
    spacing_xy: tuple[float, float]
    scale: float
    target_size_mm: tuple[float, float]
    plan_ids: tuple[str, ...]
    reference_plan_ids: tuple[str, ...] = ()
    extension_lower_pixels: tuple[int, int] = (0, 0)
    extension_upper_pixels: tuple[int, int] = (0, 0)


def _target_label_ids(coords: dict, plan: dict) -> set[int]:
    names = plan.get("source_labels") or []
    # 旧 planner 的这两个名称表示整个目标范围，并非模型标签名。
    if not names or any(name in {
        "correction_scope_bbox", "anatomical_geometry.global_frame"
    } for name in names):
        names = list(coords)
    return {
        int(value)
        for name in names
        for value in coords.get(name, {}).get("label_ids", [])
        if int(value) != 0
    }


class FramingLabelIndex:
    """同一重建阶段内共享目标索引，所持分割图在此作用域内必须不可变。

    SimpleITK 每次返回的 ndarray view 身份不同，因此绑定原图对象和持有的
    view，不以另一次 GetArrayViewFromImage 的 ndarray 身份判断是否可复用。
    不保留各计划的完整点云，也不跨请求或回正前后分割快照使用。
    """

    def __init__(self, segmentation: sitk.Image, label_ids):
        self._segmentation = segmentation
        self._array = sitk.GetArrayViewFromImage(segmentation)
        self._index = SparseLabelIndex(self._array, label_ids)

    @classmethod
    def for_plans(
        cls, segmentation: sitk.Image, coords: dict, plans: list[dict], *,
        context: FramingContext | None = None,
        merge_context_into_target: bool = False,
    ) -> "FramingLabelIndex | None":
        """仅为需要三维点云的计划收集标签；纯 CPR 请求保持仅掩膜路径。"""

        point_plans = [plan for plan in plans if plan.get("geometry_type") not in {"curved_stack", "volume_render"}]
        if len(point_plans) < 2:
            return None
        ids = set()
        for plan in point_plans:
            ids.update(_target_label_ids(coords, plan))
            if context is not None and selected_region_framing(plan) is None and (
                merge_context_into_target or (parse_fill_percent(plan.get("fill_percent")) or 0) > 0
            ):
                ids.update(int(value) for value in context.label_ids if int(value) != 0)
        return cls(segmentation, ids) if ids else None

    def indices(self, segmentation: sitk.Image, ids: set[int]) -> np.ndarray | None:
        """不属于原图或未包含全部标签时回退扫描，不能返回不完整的点集。"""

        if segmentation is not self._segmentation or not self._index.contains_ids(ids):
            return None
        return self._index.indices(ids)


def _merge_ordered_indices(first: np.ndarray, second: np.ndarray, shape: tuple) -> np.ndarray:
    """合并不同标签体素，保持 argwhere 的 C-order 行序及列连续内存布局。"""

    flat = np.sort(np.concatenate([
        np.ravel_multi_index(first.T, shape), np.ravel_multi_index(second.T, shape),
    ]))
    return np.asarray(np.unravel_index(flat, shape)).T


class TargetFramer:
    """按配置选择整组解剖区域取景，或用完整人体约束肺/髋的共同画布。"""

    def __init__(
        self,
        segmentation: sitk.Image,
        coords: dict,
        plan: dict,
        *,
        shared_geometry: InterspaceFramingGeometry | None = None,
        context: FramingContext | None = None,
        symmetry_plane: SymmetryFramingPlane | None = None,
        merge_context_into_target: bool = False,
        body_support: BodyFramingSupport | None = None,
        source_image: sitk.Image | None = None,
        source_support: SourceImageSupport | None = None,
        label_index: FramingLabelIndex | None = None,
    ):
        self.shared_geometry = shared_geometry
        self._region_bounds = RegionFramingBounds.from_plan(plan)
        self.symmetry_plane = symmetry_plane
        self._selected_region = selected_region_framing(plan) if body_support is None else None
        percent = parse_fill_percent(plan.get("fill_percent"))
        self._source_support = None
        if body_support is None and uses_source_preserving_canvas(plan):
            if source_support is not None:
                self._source_support = source_support
            elif source_image is not None:
                self._source_support = (
                    BodyImageSupport(source_image) if (percent or 0) > 0
                    else SourceImageSupport(source_image)
                )
        self._source_required_size = None
        ids = _target_label_ids(coords, plan)
        if not ids:
            raise ValueError(f"plan={plan.get('plan_id')} 缺少用于居中的目标 label_ids")
        array = sitk.GetArrayViewFromImage(segmentation)
        curved = plan.get("geometry_type") == "curved_stack"

        def indices_for(selected_ids):
            cached = label_index.indices(segmentation, selected_ids) if label_index is not None else None
            return cached if cached is not None else np.argwhere(np.isin(array, list(selected_ids)))

        # MPR 构造内上下文裁剪和物理点云共用同一份目标索引。CPR 继续
        # 只生成掩膜；即使同请求含 MPR，也不为 CPR 展开整个目标点云。
        selected = np.isin(array, list(ids)) if curved else None
        target_indices = None if curved else indices_for(ids)
        if not (np.any(selected) if curved else len(target_indices)):
            raise ValueError(f"plan={plan.get('plan_id')} 分割图中未找到目标标签 {sorted(ids)}")
        direction = np.asarray(segmentation.GetDirection()).reshape(3, 3)
        self.voxel_axes = direction * np.asarray(segmentation.GetSpacing())
        self.context_label_ids = ()
        self._context_points = None
        if context is not None and self._selected_region is None and (
            merge_context_into_target or (percent is not None and percent > 0)
        ):
            extra_ids = set(context.label_ids) - ids - {0}
            if extra_ids:
                axis = np.asarray(context.axis_xyz, dtype=float)
                if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) <= 0:
                    raise ValueError("显示支持范围的纵向轴必须是有限非零向量")
                axis /= np.linalg.norm(axis)
                upper_extension = float(context.upper_extension_mm)
                if not np.isfinite(upper_extension) or upper_extension < 0:
                    raise ValueError("显示支持范围的上端余量必须是有限非负距离")
                # 限定在原目标的物理纵向支撑范围内，不能按数组 z 裁斜切。
                # 相邻标签仅补充显示，不延长切片层组。颅脑的骨性支持也须
                # 剔除脑底以外的面部/下颌；上端只增加计划明确允许的颅顶余量。
                # 零 FillPercent 同样受限，不能因保留原像素间距而漏掉颅顶取景。
                if target_indices is None:
                    target_indices = np.argwhere(selected)
                axis_steps = self.voxel_axes.T @ axis
                # 两组体素共用原点，范围比较可省去相同的原点投影。
                target_depths = target_indices[:, ::-1] @ axis_steps
                half_support = float(np.abs(axis_steps).sum() / 2)
                lower = float(target_depths.min() - half_support)
                upper = float(target_depths.max() + half_support + upper_extension)
                extra_indices = (
                    np.argwhere(np.isin(array, list(extra_ids))) if curved else indices_for(extra_ids)
                )
                extra_depths = extra_indices[:, ::-1] @ axis_steps
                keep = (extra_depths + half_support > lower + 1e-7) & (
                    extra_depths - half_support < upper - 1e-7
                )
                extra_indices = extra_indices[keep]
                if len(extra_indices):
                    self.context_label_ids = tuple(sorted(map(int, np.unique(array[tuple(extra_indices.T)]))))
                    if curved:
                        selected[tuple(extra_indices.T)] = True
                    elif merge_context_into_target:
                        target_indices = _merge_ordered_indices(target_indices, extra_indices, array.shape)
                    else:
                        self._context_points = (
                            extra_indices[:, ::-1] @ self.voxel_axes.T + segmentation.GetOrigin()
                        )
        self.mask = None
        if curved:
            # CPR 只使用展开后的掩膜并集，无需展开全体目标体素的三维坐标。
            self.mask = sitk.GetImageFromArray(selected.astype(np.uint8))
            self.mask.CopyInformation(segmentation)
        else:
            self.points = target_indices[:, ::-1] @ self.voxel_axes.T + segmentation.GetOrigin()
        self._body_points = None
        self._body_voxel_axes = None
        self._body_region = None
        if (
            body_support is not None
            and plan.get("slice_part") in {"肺部", "髋骨"}
            and plan.get("slice_type") == "MPR"
            and plan.get("geometry_type") == "plane_stack"
            and percent is not None and percent > 0
        ):
            # 只作显示支持，不扩大切片层组或修改原始目标标签。
            axis = np.asarray(body_support.longitudinal_axis_xyz, dtype=float)
            if plan.get("plane") == "横状位":
                # 横状切面可能相对源轴斜切，整幅身体边缘的 SI 会随面内
                # 位置变化。须沿实际法向裁支持，不能用中心的 SI 截断体表。
                axis = self._vector(plan["slices"][0]["normal"])
            axis /= np.linalg.norm(axis)
            body_axes = np.asarray(body_support.voxel_axes, dtype=float)
            points = np.asarray(body_support.points_xyz, dtype=float)
            target_depths = self.points @ axis
            half_target = float(np.abs(self.voxel_axes.T @ axis).sum() / 2)
            lower_depth = float(target_depths.min() - half_target)
            upper_depth = float(target_depths.max() + half_target)
            if plan.get("plane") == "横状位":
                # 数量/间距计算可能向肺尖、肺底外多出空目标厚层，这些层
                # 仍应显示同层身体，不能跳回少量肺组织的整组中心。
                half_slab = float(plan.get("slice_thickness", 1.0)) / 2
                depths = [float(self._vector(item["center"]) @ axis) for item in plan["slices"]]
                lower_depth = min(lower_depth, min(depths) - half_slab)
                upper_depth = max(upper_depth, max(depths) + half_slab)
            half_body = float(np.abs(body_axes.T @ axis).sum() / 2)
            body_depths = points @ axis
            keep = (body_depths + half_body > lower_depth + 1e-7) & (
                body_depths - half_body < upper_depth - 1e-7
            )
            if np.any(keep):
                self._body_points = points[keep]
                self._body_voxel_axes = body_axes
                self._body_region = body_support.region
        if self._region_bounds is not None and not curved:
            self.points = self._region_bounds.select_points(self.points, self.voxel_axes)
            self._context_points = self._region_bounds.select_points(self._context_points, self.voxel_axes)
            if self._body_points is not None:
                self._body_points = self._region_bounds.select_points(self._body_points, self._body_voxel_axes)
                if not len(self._body_points):
                    self._body_points = None
        self._projection_key = None
        self._bounds = None
        self._projection_axes = None
        self._half_voxel = None
        self._normal_depths = None
        self._context_normal_depths = None
        self._body_normal_depths = None
        self._body_half_voxel = None
        self._body_group_bounds = None
        self._slab_bounds_cache = {}
        self._framing_target_size = None
        self._reference_framing = None
        self._skin_edge_geometry = None

    @staticmethod
    def _vector(point: dict) -> np.ndarray:
        return np.array([point[axis] for axis in "xyz"], dtype=float)

    @staticmethod
    def _point(vector: np.ndarray) -> dict:
        return dict(zip("xyz", map(float, vector)))

    def plane_target_bounds(self, planned_slice: dict) -> tuple[np.ndarray, np.ndarray]:
        """当前计划全部目标标签在给定切面上的投影外边界。"""
        axes = np.column_stack([
            self._vector(planned_slice[key])
            for key in ("row_dir", "col_dir", "normal")
        ])
        axes /= np.linalg.norm(axes, axis=0)
        key = tuple(axes.ravel())
        if key != self._projection_key:
            half_voxel = np.abs(self.voxel_axes.T @ axes).sum(axis=0) / 2
            if self._region_bounds is not None:
                self._bounds = self._region_bounds.projected_bounds(axes)
            else:
                projected = self.points @ axes[:, :2]
                self._bounds = (
                    projected.min(axis=0) - half_voxel[:2],
                    projected.max(axis=0) + half_voxel[:2],
                )
            self._projection_axes = axes
            self._half_voxel = half_voxel
            self._normal_depths = None
            self._context_normal_depths = None
            self._body_normal_depths = None
            self._body_half_voxel = None
            self._body_group_bounds = None
            self._slab_bounds_cache = {}
            if self._body_points is not None:
                self._body_half_voxel = np.abs(self._body_voxel_axes.T @ axes).sum(axis=0) / 2
                projected_body = self._body_points @ axes[:, :2]
                self._body_group_bounds = (
                    projected_body.min(axis=0) - self._body_half_voxel[:2],
                    projected_body.max(axis=0) + self._body_half_voxel[:2],
                )
                if self._region_bounds is not None:
                    self._body_group_bounds = self._region_bounds.clip_bounds(self._body_group_bounds, axes)
            self._framing_target_size = None
            self._reference_framing = None
            self._source_required_size = None
            self._skin_edge_geometry = None
            self._projection_key = key
        return self._bounds

    def _slab_target_bounds(
        self, plan: dict, center: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """求原目标、有界上下文及身体轮廓与当前厚层正重叠的外边界。"""

        axes = self._projection_axes
        center_depth = float(center @ axes[:, 2])
        thickness = float(plan.get("slice_thickness", 1.0))
        key = (center_depth, thickness)
        if key in self._slab_bounds_cache:
            return self._slab_bounds_cache[key]
        if self._normal_depths is None:
            self._normal_depths = self.points @ axes[:, 2]
        if self._context_points is not None and self._context_normal_depths is None:
            self._context_normal_depths = self._context_points @ axes[:, 2]
        if self._body_points is not None and self._body_normal_depths is None:
            self._body_normal_depths = self._body_points @ axes[:, 2]
        # 只接触厚层边界的体素没有采样厚度，不能让相邻层的目标拉偏中心。
        # 容差为亚纳米级毫米数；额外覆盖大物理坐标投影的浮点舍入误差。
        bounds = []
        for points, depths, half_voxel in (
            (self.points, self._normal_depths, self._half_voxel),
            (self._context_points, self._context_normal_depths, self._half_voxel),
            (self._body_points, self._body_normal_depths, self._body_half_voxel),
        ):
            if points is None:
                continue
            half_support = thickness / 2 + half_voxel[2]
            tolerance = max(1e-7, np.finfo(float).eps * max(abs(center_depth), half_support, 1.0) * 32)
            selected = np.abs(depths - center_depth) < half_support - tolerance
            if np.any(selected):
                projected = points[selected] @ axes[:, :2]
                bounds.append((projected.min(axis=0) - half_voxel[:2],
                               projected.max(axis=0) + half_voxel[:2]))
        result = None if not bounds else (
            np.min([item[0] for item in bounds], axis=0),
            np.max([item[1] for item in bounds], axis=0),
        )
        if self._region_bounds is not None:
            result = self._region_bounds.clip_bounds(result, axes)
        self._slab_bounds_cache[key] = result
        return result

    def _slab_has_body_support(self, plan: dict, center: np.ndarray) -> bool:
        """本层确实存在身体边界时才标记身体轮廓居中。"""

        if self._body_points is None:
            return False
        depth = float(center @ self._projection_axes[:, 2])
        half_support = float(plan.get("slice_thickness", 1.0)) / 2 + self._body_half_voxel[2]
        tolerance = max(1e-7, np.finfo(float).eps * max(abs(depth), half_support, 1.0) * 32)
        return bool(np.any(np.abs(self._body_normal_depths - depth) < half_support - tolerance))

    def framing_target_size(self, plan: dict, planned_slice: dict) -> np.ndarray:
        """预先容纳每层的完整显示支持范围，倍率仍对整组固定。"""

        lower, upper = self.plane_target_bounds(planned_slice)
        if self._framing_target_size is None:
            if self._selected_region is not None:
                # 按配置的中心容纳整组标签，再加每侧物理余量。尺寸与占比无关，
                # 不能随末层小标签缩放，也不由外围体表撑大画布。
                target_size = self._selected_region_target_size(plan, lower, upper)
                self._framing_target_size = self._region_protected_target_size(
                    plan, target_size + 2 * self._selected_region["margin_mm"], lower, upper,
                )
                return self._framing_target_size
            target_size = upper - lower
            target_canvas = self._body_points is None and uses_target_centered_canvas(plan)
            if target_canvas and plan.get("slice_part") == "肺部":
                self._reference_framing = self._reference_slice_geometry(plan)
                if self._reference_framing is not None:
                    target_size = self._reference_framing["required_size"]
                self._framing_target_size = self._region_protected_target_size(
                    plan, target_size, lower, upper,
                )
                return self._framing_target_size
            if target_canvas:
                # 各层已经独立居中，跨层的位置漂移不能再撑大共同视野。
                # 只用实际计划厚层的目标尺寸定倍率，避免部位始终达不到 Fill。
                target_size = np.zeros(2, dtype=float)
            if self._body_group_bounds is not None:
                body_lower, body_upper = self._body_group_bounds
                # 各层已分别居中，位置漂移不能再撑大共同视野。
                # 身体支持按真实厚层的最大联合尺寸定倍率，使最宽层达到设定占比。
                target_size = np.zeros(2, dtype=float)
            percent = parse_fill_percent(plan.get("fill_percent"))
            use_symmetry = self.symmetry_plane is not None and percent is not None and percent > 0
            if self._context_points is not None or use_symmetry or self._body_points is not None or target_canvas:
                # 计划内通常方向一致；有不同方向时各方向使用自己的投影缓存。
                normal = self._projection_axes[:, 2]
                for item in plan["slices"]:
                    item_axes = np.column_stack([
                        self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
                    ])
                    item_axes /= np.linalg.norm(item_axes, axis=0)
                    if not np.allclose(item_axes, self._projection_axes, rtol=0, atol=1e-12):
                        continue
                    center = self._vector(item["center"])
                    # 只读取层中心的法向位置，不使用规划时的面内偏移。
                    bounds = self._slab_target_bounds(plan, normal * float(center @ normal))
                    if bounds is not None:
                        lower_slice, upper_slice = bounds
                        required_size = upper_slice - lower_slice
                        if use_symmetry:
                            target_center, _ = self.symmetry_plane.centered_projection(
                                self._projection_axes, float(center @ normal), lower_slice, upper_slice,
                            )
                            if target_center is not None:
                                # 以镜像中心容纳左右两侧完整边界，Fill100 也不能裁掉长侧。
                                required_size = 2 * np.maximum(
                                    upper_slice - target_center, target_center - lower_slice,
                                )
                        target_size = np.maximum(target_size, required_size)
            if self._body_group_bounds is not None and not np.any(target_size > 0):
                # 所有计划层均无交集时沿用整组回退中心的范围，避免零尺寸倍率。
                target_size = np.maximum(upper, body_upper) - np.minimum(lower, body_lower)
            elif target_canvas and not np.any(target_size > 0):
                target_size = upper - lower
            self._framing_target_size = self._region_protected_target_size(
                plan, target_size, lower, upper,
            )
        return self._framing_target_size

    def _region_protected_target_size(
        self, plan: dict, target_size: np.ndarray, lower: np.ndarray, upper: np.ndarray,
    ) -> np.ndarray:
        """一次容纳所有计划层居中后的显式区域，继续共用整组倍率。"""

        if self._region_bounds is None:
            return target_size
        required = np.maximum(target_size, upper - lower)
        if (parse_fill_percent(plan.get("fill_percent")) or 0) <= 0 or (
            self._selected_region is not None
            and self._selected_region.get("centering", "group") == "group"
        ):
            return required
        for item in plan["slices"]:
            axes = np.column_stack([
                self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
            ])
            axes /= np.linalg.norm(axes, axis=0)
            if not np.allclose(axes, self._projection_axes, rtol=0, atol=1e-12):
                continue
            # 复用已有厚层投影缓存及同一中心策略，不再次展开或投影全标签点云。
            target_center, _, _, _ = self._slice_framing_center(plan, item, lower, upper)
            required = np.maximum(
                required, 2 * np.maximum(upper - target_center, target_center - lower),
            )
        return required

    def _selected_region_target_size(
        self, plan: dict, lower: np.ndarray, upper: np.ndarray,
    ) -> np.ndarray:
        """在各层既定目标中心下求共同视野，不把跨层位置漂移当成组织大小。"""

        mode = self._selected_region.get("centering", "group")
        if mode == "group":
            return upper - lower
        if mode == "reference_slice":
            self._reference_framing = self._reference_slice_geometry(plan)
            return (
                self._reference_framing["required_size"]
                if self._reference_framing is not None else upper - lower
            )
        target_size = np.zeros(2, dtype=float)
        for item in plan["slices"]:
            item_axes = np.column_stack([
                self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
            ])
            item_axes /= np.linalg.norm(item_axes, axis=0)
            if not np.allclose(item_axes, self._projection_axes, rtol=0, atol=1e-12):
                continue
            bounds = self._slab_target_bounds(plan, self._vector(item["center"]))
            if bounds is not None:
                target_size = np.maximum(target_size, bounds[1] - bounds[0])
        return target_size if np.any(target_size > 0) else upper - lower

    def _reference_slice_geometry(self, plan: dict) -> dict | None:
        """以最大实际目标厚层固定面内平移，并一次容纳其他层的完整目标。"""

        axes = self._projection_axes
        slabs = []
        reference = None
        reference_area = -1.0
        for item in plan["slices"]:
            item_axes = np.column_stack([
                self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
            ])
            item_axes /= np.linalg.norm(item_axes, axis=0)
            if not np.allclose(item_axes, axes, rtol=0, atol=1e-12):
                continue
            center = self._vector(item["center"])
            bounds = self._slab_target_bounds(plan, center)
            if bounds is None:
                continue
            lower, upper = bounds
            slabs.append((center, lower, upper))
            area = float(np.prod(upper - lower))
            # 相同截面的浮点投影舍入不改变参考层；面积并列时取计划中最先一层。
            tolerance = max(1e-9, np.finfo(float).eps * max(area, reference_area, 1.0) * 64)
            if area > reference_area + tolerance:
                reference = (item, center, lower, upper)
                reference_area = area
        if reference is None:
            return None
        item, center, lower, upper = reference
        shift = (lower + upper) / 2 - center @ axes[:, :2]
        required_size = upper - lower
        for planned_center, slab_lower, slab_upper in slabs:
            fixed_center = planned_center @ axes[:, :2] + shift
            required_size = np.maximum(required_size, 2 * np.maximum(
                slab_upper - fixed_center, fixed_center - slab_lower,
            ))
        return {
            "slice_index": item["index"], "shift": shift,
            "target_size": upper - lower, "required_size": required_size,
        }

    @staticmethod
    def _slice_key(item: dict) -> tuple:
        return item.get("index"), tuple(item["center"][axis] for axis in "xyz")

    def _skin_edge_canvas(self, plan: dict, lower: np.ndarray, upper: np.ndarray) -> dict | None:
        """100% 用皮肤与目标的最紧共同画布，消除偏心中心造成的空气。

        肺只增加一次整组共同平移；髋先求各层最大宽高，再把部位中心限制
        在能完整容纳本层人体的区间内，避免为逐层 SI 偏移撑高冠状位画布。
        其他比例及显式身体工具保持原规则。
        """

        if (parse_fill_percent(plan.get("fill_percent")) != 100
                or not isinstance(self._source_support, BodyImageSupport)
                or self.shared_geometry is not None):
            return None
        if self._skin_edge_geometry is not None:
            return self._skin_edge_geometry
        axes = self._projection_axes
        records = []
        for item in plan["slices"]:
            item_axes = np.column_stack([
                self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
            ])
            item_axes /= np.linalg.norm(item_axes, axis=0)
            if not np.allclose(item_axes, axes, rtol=0, atol=1e-12):
                continue
            center = self._vector(item["center"])
            target_bounds = self._slab_target_bounds(plan, center)
            body_bounds = self._source_support.slab_bounds(plan, center, axes)
            bounds = [value for value in (body_bounds, target_bounds) if value is not None]
            if not bounds:
                continue
            supported_lower = np.min([value[0] for value in bounds], axis=0)
            supported_upper = np.max([value[1] for value in bounds], axis=0)
            target_center = (lower + upper) / 2
            if self._reference_framing is not None:
                target_center = center @ axes[:, :2] + self._reference_framing["shift"]
            elif target_bounds is not None:
                target_center = (target_bounds[0] + target_bounds[1]) / 2
                if self.symmetry_plane is not None:
                    symmetry_center, _ = self.symmetry_plane.centered_projection(
                        axes, float(center @ axes[:, 2]), *target_bounds,
                    )
                    if symmetry_center is not None:
                        target_center = symmetry_center
            records.append((self._slice_key(item), target_center, supported_lower, supported_upper))
        if not records:
            return None
        centers = {}
        adjustment = None
        if plan.get("slice_part") == "肺部":
            residual_lower = np.min([lo - center for _, center, lo, _ in records], axis=0)
            residual_upper = np.max([hi - center for _, center, _, hi in records], axis=0)
            adjustment = (residual_lower + residual_upper) / 2
            field_of_view = residual_upper - residual_lower
            centers = {key: center + adjustment for key, center, _, _ in records}
        else:
            field_of_view = np.max([hi - lo for _, _, lo, hi in records], axis=0)
            for key, center, lo, hi in records:
                centers[key] = np.clip(center, hi - field_of_view / 2, lo + field_of_view / 2)
        self._skin_edge_geometry = {
            "field_of_view": field_of_view, "centers": centers,
            "group_adjustment": adjustment,
        }
        return self._skin_edge_geometry

    def _slice_framing_center(
        self, plan: dict, planned_slice: dict, lower: np.ndarray, upper: np.ndarray,
    ) -> tuple[np.ndarray, str, list[float] | None, dict | None]:
        """计划厚层的居中策略，供共同视野预计算及实际出图复用。"""

        axes = self._projection_axes
        center = self._vector(planned_slice["center"])
        center_local = center @ axes
        target_center = (lower + upper) / 2
        center_source = "group_selected_region" if self._selected_region is not None else "group_target"
        slice_target_size = None
        symmetry_details = None
        percent = parse_fill_percent(plan.get("fill_percent"))
        if self._selected_region is not None:
            slice_bounds = self._slab_target_bounds(plan, center)
            if slice_bounds is not None:
                slice_target_size = list(map(float, slice_bounds[1] - slice_bounds[0]))
            centering = self._selected_region.get("centering", "group")
            if centering == "reference_slice" and self._reference_framing is not None:
                target_center = center_local[:2] + self._reference_framing["shift"]
                center_source = "group_reference_slice"
            elif centering != "group":
                if slice_bounds is None:
                    center_source = "group_fallback"
                else:
                    target_center = (slice_bounds[0] + slice_bounds[1]) / 2
                    center_source = "slice_target"
        if percent is not None and percent > 0 and self._selected_region is None:
            slice_bounds = self._slab_target_bounds(plan, center)
            if self._reference_framing is not None:
                target_center = center_local[:2] + self._reference_framing["shift"]
                center_source = "group_reference_slice"
                if slice_bounds is not None:
                    slice_target_size = list(map(float, slice_bounds[1] - slice_bounds[0]))
            elif slice_bounds is None:
                center_source = "group_fallback"
                if self._body_group_bounds is not None:
                    body_lower, body_upper = self._body_group_bounds
                    target_center = (np.minimum(lower, body_lower) + np.maximum(upper, body_upper)) / 2
                    center_source = "group_body_fallback"
            else:
                slice_lower, slice_upper = slice_bounds
                target_center = (slice_lower + slice_upper) / 2
                slice_target_size = list(map(float, slice_upper - slice_lower))
                center_source = "slice_target"
                if self._slab_has_body_support(plan, center):
                    center_source = "slice_body_contour"
                if self.symmetry_plane is not None:
                    symmetry_center, symmetry_status = self.symmetry_plane.centered_projection(
                        axes, float(center_local[2]), slice_lower, slice_upper,
                    )
                    symmetry_details = {
                        "status": symmetry_status,
                        "source_labels": list(self.symmetry_plane.source_labels),
                        "normal_xyz": list(self.symmetry_plane.normal_xyz),
                        "point_xyz": list(self.symmetry_plane.point_xyz),
                    }
                    if symmetry_center is not None:
                        symmetry_details["shift_in_plane_mm"] = list(map(
                            float, symmetry_center - target_center,
                        ))
                        target_center = symmetry_center
                        center_source = "slice_symmetry_plane"
        return target_center, center_source, slice_target_size, symmetry_details

    def plane_geometry(self, plan: dict, planned_slice: dict) -> tuple[dict, dict]:
        """整组共用比例，按配置选择整组、参考层或逐层目标居中。

        显式 selected_region 对正数占比启用：以原选定标签的整组包络和物理
        余量为基准，按占比同时扩大宽高，始终从完整原 CT 采样。整组共用
        倍率；居中可选整组包络、参考厚层固定偏移或逐层目标中心，均不随
        占比变化，不先裁目标图再缩小。100% 时允许外围非目标组织越框。
        默认肺/髋使用整组中心与 original 画框，保留第六阶段原矩阵的物理
        宽高比；参考层、逐层目标与紧致 target 画框仅为显式兼容模式。
        未启用该配置的肺/髋正数 MPR 用完整人体约束倍率，排除外部空气和可
        分离的薄床板，不能为目标占比裁掉皮肤、肋骨或骶尾骨。肺部以最大
        目标厚层的面内偏移取景，所有层沿用该偏移，一次放宽视野保护其他层。
        髋骨正数 MPR 仍按各实际厚层目标居中、以最大尺寸确定共同间距。
        100% 改用人体与目标的紧包络：肺追加整组相同平移；髋将部位中心
        限制在能完整容纳人体的区间内，整组保持相同倍率和矩阵。
        独立调用显式提供身体支持时，才按实际厚层联合尺寸及轮廓中心取景。
        椎间隙配置可共用矩阵及比例；逐层只移动面内中心，不改变切平面。
        可靠镜像面只约束面内左右中心，其余方向继续使用当前厚层 bbox 中心。
        肺部没有实际参考层时、其余计划当前层没有目标时回退整组中心；
        FillPercent 未设置/为零时保留原有整组目标中心和间距，完整源保护
        只扩画布。肺/髋两种保护画布均不再单侧裁空；其余平面 HU 采样后的
        上下裁边按实际网格选择整组并集或逐张 ROI，详见 vertical_support。
        """

        lower, upper = self.plane_target_bounds(planned_slice)
        framing_target_size = self.framing_target_size(plan, planned_slice)
        axes = self._projection_axes
        center = self._vector(planned_slice["center"])
        center_local = center @ axes
        target_center, center_source, slice_target_size, symmetry_details = (
            self._slice_framing_center(plan, planned_slice, lower, upper)
        )
        percent = parse_fill_percent(plan.get("fill_percent"))
        target_center_before_skin_edge = None
        target_center_source = None
        center_adjustment = None
        skin_edge = self._skin_edge_canvas(plan, lower, upper)
        if skin_edge is not None:
            target_center_source = center_source
            target_center_before_skin_edge = center + axes[:, :2] @ (target_center - center_local[:2])
            skin_center = skin_edge["centers"].get(self._slice_key(planned_slice))
            if skin_center is None:
                # 全空层仍沿肺部的共同平移，不能在末层突然跳回原中心。
                skin_center = target_center.copy()
                if skin_edge["group_adjustment"] is not None:
                    skin_center += skin_edge["group_adjustment"]
            center_adjustment = skin_center - target_center
            target_center = skin_center
            center_source = "group_skin_edge" if plan.get("slice_part") == "肺部" else "slice_skin_edge"
        new_center = center + axes[:, :2] @ (target_center - center_local[:2])
        source_preservation = None
        if self.shared_geometry is None:
            size, spacing = _plane_matrix(plan)
            new_spacing, scale = fitted_spacing(size, spacing, framing_target_size, plan.get("fill_percent"))
            required_field_of_view = None
            if self._source_support is not None:
                source_size = (
                    skin_edge["field_of_view"] if skin_edge is not None
                    else self._source_preserving_size(plan, lower, upper)
                )
                requested_field_of_view = (
                    framing_target_size / (percent / 100.0)
                    if percent is not None and percent > 0 else size * spacing
                )
                required_field_of_view = np.maximum(requested_field_of_view, source_size)
                if skin_edge is not None:
                    # 已围绕新中心完整容纳人体与目标，不能再用旧偏心中心的
                    # 对称目标尺寸把空气加回去。
                    required_field_of_view = source_size
                original_spacing = new_spacing.copy()
                if percent is not None and percent > 0:
                    # 中心策略已在上方确定；此处整组统一保护完整人体。
                    new_spacing, scale = fitted_spacing(size, spacing, required_field_of_view, 100)
                else:
                    # 0/null 不缩放；只扩大共同画布，避免整组居中后截掉源内容。
                    required_pixels = required_field_of_view / spacing
                    tolerance = np.maximum(1e-9, np.abs(required_pixels) * np.finfo(float).eps * 32)
                    expanded_size = np.maximum(size, np.ceil(required_pixels - tolerance).astype(int))
                    expanded_size += (size - expanded_size) % 2
                    size = expanded_size
                source_preservation = {
                    "mode": (
                        "complete_body_slab" if isinstance(self._source_support, BodyImageSupport)
                        else "complete_source_slab"
                    ),
                    "required_size_mm": list(map(float, source_size)),
                    "zoom_limited": bool(np.any(new_spacing > original_spacing * (1 + 1e-12))),
                }
                if isinstance(self._source_support, BodyImageSupport):
                    source_preservation.update(
                        body_margin_mm=self._source_support.margin_mm,
                        fallback_source_slice_count=self._source_support.fallback_slice_count,
                    )
                if skin_edge is not None:
                    source_preservation.update(
                        canvas_mode="skin_edge",
                        centering_policy=(
                            "group_offset" if plan.get("slice_part") == "肺部"
                            else "nearest_body_fitting_center"
                        ),
                        center_adjustment_mm=list(map(float, center_adjustment)),
                    )
            # original 保留第六阶段完整源图投影画框的矩阵与像素比例，只改变
            # 两轴共同的间距倍率；不能再按目标宽高裁成扁长框。
            if (
                (self._body_points is None and uses_target_centered_canvas(plan))
                or (
                    self._body_points is not None
                    and plan.get("slice_part") == "肺部"
                    and plan.get("plane") == "横状位"
                    and percent is not None and percent > 0
                )
            ) and not (
                self._selected_region is not None
                and self._selected_region.get("canvas", "target") == "original"
            ):
                # 保留已确定的中心和共同间距，对称收紧最终所需视野外的画布。
                # selected_region 只保选定区域，其余保护路径还包含完整人体。
                if required_field_of_view is None:
                    required_field_of_view = framing_target_size / (percent / 100.0)
                required_pixels = required_field_of_view / new_spacing
                tolerance = np.maximum(1e-9, np.abs(required_pixels) * np.finfo(float).eps * 32)
                compact_size = np.maximum(1, np.ceil(required_pixels - tolerance).astype(int))
                # 相对已确定的中心，两侧各裁整数像素；中心校正本身可改变
                # 相对原目标的采样相位。最多额外保留一个像素空气。
                compact_size += (size - compact_size) % 2
                size = np.minimum(size, compact_size)
        else:
            size = np.asarray(self.shared_geometry.size_xy)
            new_spacing = np.asarray(self.shared_geometry.spacing_xy)
            scale = self.shared_geometry.scale
        if self.shared_geometry is None:
            extension_lower, extension_upper = _in_plane_extension_pixels(plan, new_spacing)
            size = size + extension_lower + extension_upper
        else:
            extension_lower = np.asarray(self.shared_geometry.extension_lower_pixels)
            extension_upper = np.asarray(self.shared_geometry.extension_upper_pixels)
        # 在共同倍率确定后扩画布，避免余量被 FillPercent 再次缩放。
        # 中心按整数像素余量平移，使原图完整嵌在新画布中，采样相位不变。
        new_center = new_center + axes[:, :2] @ (
            (extension_upper - extension_lower) * new_spacing / 2
        )
        framed_plan = dict(plan)
        framed_plan["extent_mm"] = dict(zip(("width", "height"), (size - 1) * new_spacing))
        framed_plan["output_spacing_mm"] = {"x": float(new_spacing[0]), "y": float(new_spacing[1]), "z": 0.0}
        framed_slice = dict(planned_slice)
        framed_slice["center"] = self._point(new_center)
        framed_slice["framing"] = {
            "source": "group_target", "mode": "group",
            "target_size_mm": list(map(float, upper - lower)),
            "framing_target_size_mm": list(map(float, framing_target_size)),
            "context_label_ids": list(self.context_label_ids),
            "center_source": center_source,
            "slice_target_size_mm": slice_target_size,
            "scale": float(scale),
            "fill_percent": plan.get("fill_percent"),
            "center": framed_slice["center"],
            "extent_mm": framed_plan["extent_mm"],
            "output_spacing_mm": framed_plan["output_spacing_mm"],
            "output_size_xy": list(map(int, size)),
        }
        if self._selected_region is not None:
            framed_slice["framing"]["selected_region"] = {
                "basis": "selected_region",
                "margin_mm": self._selected_region["margin_mm"],
                "centering": self._selected_region.get("centering", "group"),
                "canvas": self._selected_region.get("canvas", "target"),
                "lower_in_plane_mm": list(map(float, lower)),
                "upper_in_plane_mm": list(map(float, upper)),
            }
        if self.shared_geometry is not None:
            framed_slice["framing"].update({
                "output_size_xy": list(self.shared_geometry.size_xy),
                "scale_scope": "interspace_config",
                "shared_target_size_mm": list(self.shared_geometry.target_size_mm),
                "shared_plan_ids": list(self.shared_geometry.plan_ids),
                "canvas_reference_plan_ids": list(self.shared_geometry.reference_plan_ids),
            })
        if np.any(extension_lower) or np.any(extension_upper):
            framed_slice["framing"]["in_plane_extension"] = {
                "requested_mm": dict(plan.get("framing_in_plane_extension_mm") or {}),
                "lower_pixels": list(map(int, extension_lower)),
                "upper_pixels": list(map(int, extension_upper)),
                "lower_mm": list(map(float, extension_lower * new_spacing)),
                "upper_mm": list(map(float, extension_upper * new_spacing)),
            }
        if symmetry_details is not None:
            framed_slice["framing"]["symmetry_centering"] = symmetry_details
        if self._body_points is not None:
            framed_slice["framing"]["body_support_source"] = "ct_body_contour"
            framed_slice["framing"]["body_support_region"] = self._body_region
        if skin_edge is not None:
            framed_slice["framing"].update(
                target_center_source=target_center_source,
                target_center_before_skin_edge=self._point(target_center_before_skin_edge),
            )
        if source_preservation is not None:
            source_preservation["field_of_view_mm"] = list(map(float, size * new_spacing))
            framed_slice["framing"]["source_preservation"] = source_preservation
        if self._reference_framing is not None:
            framed_slice["framing"].update({
                "reference_slice_index": self._reference_framing["slice_index"],
                "reference_shift_mm": list(map(float, self._reference_framing["shift"])),
                "reference_target_size_mm": list(map(float, self._reference_framing["target_size"])),
            })
            if skin_edge is not None:
                framed_slice["framing"]["reference_target_shift_mm"] = list(map(
                    float, self._reference_framing["shift"],
                ))
                framed_slice["framing"]["reference_shift_mm"] = list(map(
                    float, self._reference_framing["shift"] + skin_edge["group_adjustment"],
                ))
        return framed_plan, framed_slice

    def _source_preserving_size(self, plan: dict, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """围绕既定部位中心，预先求全组受保护内容的对称覆盖尺寸。"""

        if self._source_required_size is not None:
            return self._source_required_size
        axes = self._projection_axes
        required = np.zeros(2, dtype=float)
        for item in plan["slices"]:
            item_axes = np.column_stack([
                self._vector(item[key]) for key in ("row_dir", "col_dir", "normal")
            ])
            item_axes /= np.linalg.norm(item_axes, axis=0)
            if not np.allclose(item_axes, axes, rtol=0, atol=1e-12):
                continue
            center = self._vector(item["center"])
            bounds = self._source_support.slab_bounds(plan, center, axes)
            if bounds is None:
                continue
            if self._reference_framing is not None:
                in_plane_center = center @ axes[:, :2] + self._reference_framing["shift"]
            elif not (parse_fill_percent(plan.get("fill_percent")) or 0) > 0:
                in_plane_center = (lower + upper) / 2
            else:
                target_bounds = self._slab_target_bounds(plan, center)
                in_plane_center = (
                    (lower + upper) / 2 if target_bounds is None
                    else (target_bounds[0] + target_bounds[1]) / 2
                )
            required = np.maximum(required, 2 * np.maximum(
                bounds[1] - in_plane_center, in_plane_center - bounds[0],
            ))
        self._source_required_size = required
        return required


class _PreparedInterspaceFramer(TargetFramer):
    """保留椎间隙逐层投影摘要，复用原取景算法，不持有分割或目标点云。"""

    def __init__(self, plan: dict, framer: TargetFramer):
        self._plan = plan
        self._region_bounds = None
        self._slice_projections = {}
        self._prepared_slabs = {}
        self.shared_geometry = None
        self.symmetry_plane = framer.symmetry_plane
        self.context_label_ids = framer.context_label_ids
        self.mask = None
        self._selected_region = None
        self._body_points = None
        self._body_group_bounds = None
        self._source_support = None
        self._reference_framing = None

    @staticmethod
    def _geometry_key(item: dict) -> tuple:
        return tuple(
            item[field][axis]
            for field in ("center", "row_dir", "col_dir", "normal") for axis in "xyz"
        )

    def add_slice(self, framer: TargetFramer, item: dict) -> None:
        # 调用方已计算本切面的 framing_target_size；以下只复制几个小数组。
        axes = framer._projection_axes.copy()
        self._slice_projections[self._geometry_key(item)] = (
            tuple(value.copy() for value in framer._bounds), axes,
            framer._framing_target_size.copy(),
        )
        if (parse_fill_percent(self._plan.get("fill_percent")) or 0) > 0:
            center = self._vector(item["center"])
            key = (tuple(axes.ravel()), float(center @ axes[:, 2]),
                   float(self._plan.get("slice_thickness", 1.0)))
            bounds = framer._slab_target_bounds(self._plan, center)
            self._prepared_slabs[key] = (
                None if bounds is None else tuple(value.copy() for value in bounds)
            )

    def plane_target_bounds(self, planned_slice: dict) -> tuple[np.ndarray, np.ndarray]:
        bounds, axes, target_size = self._slice_projections[self._geometry_key(planned_slice)]
        self._projection_axes = axes
        self._framing_target_size = target_size
        return bounds

    def framing_target_size(self, plan: dict, planned_slice: dict) -> np.ndarray:
        self.plane_target_bounds(planned_slice)
        return self._framing_target_size

    def _slab_target_bounds(self, plan: dict, center: np.ndarray):
        axes = self._projection_axes
        return self._prepared_slabs[(
            tuple(axes.ravel()), float(center @ axes[:, 2]),
            float(plan.get("slice_thickness", 1.0)),
        )]

    def plane_geometry(self, plan: dict, planned_slice: dict) -> tuple[dict, dict]:
        if plan is not self._plan or self.shared_geometry is None:
            raise ValueError("椎间隙投影摘要只能用于已准备共同取景的原计划")
        return super().plane_geometry(plan, planned_slice)


def uses_target_centered_canvas(plan: dict) -> bool:
    """需要共同画布的部位模式，或未配置策略的肺/髋正数兼容计划。"""

    return (
        selected_region_framing(plan) is not None
        or (uses_source_preserving_canvas(plan)
            and (parse_fill_percent(plan.get("fill_percent")) or 0) > 0)
    )


def uses_source_preserving_canvas(plan: dict) -> bool:
    """未启用部位策略的肺/髋 MPR 保护人体；0/null 保留完整源切面。"""

    return (
        plan.get("slice_part") in {"肺部", "髋骨"}
        and plan.get("slice_type") == "MPR"
        and plan.get("geometry_type") == "plane_stack"
        and selected_region_framing(plan) is None
        and not (plan.get("region_geometry") or {}).get("constrained")
    )


def selected_region_framing(plan: dict) -> dict | None:
    """显式配置的正数解剖区域取景；零/省略、曲面及间隙不启用。"""

    policy = plan.get("framing_policy")
    if (policy is None or (parse_fill_percent(plan.get("fill_percent")) or 0) <= 0
            or plan.get("slice_type") != "MPR" or plan.get("geometry_type") != "plane_stack"):
        return None
    if (not isinstance(policy, dict)
            or not {"basis", "margin_mm"} <= set(policy)
            or set(policy) - {"basis", "margin_mm", "centering", "canvas"}
            or policy.get("basis") != "selected_region"):
        raise ValueError("framing_policy 必须指定 selected_region 与 margin_mm")
    margin = policy["margin_mm"]
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        raise ValueError("framing_policy.margin_mm 必须是非负有限数字")
    try:
        margin = float(margin)
    except OverflowError as error:
        raise ValueError("framing_policy.margin_mm 必须是非负有限数字") from error
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("framing_policy.margin_mm 必须是非负有限数字")
    centering = policy.get("centering", "group")
    if not isinstance(centering, str) or centering not in {
        "group", "reference_slice", "slice_target",
    }:
        raise ValueError("framing_policy.centering 仅支持 group/reference_slice/slice_target")
    canvas = policy.get("canvas", "target")
    if not isinstance(canvas, str) or canvas not in {"target", "original"}:
        raise ValueError("framing_policy.canvas 仅支持 target/original")
    return {
        "basis": "selected_region", "margin_mm": margin,
        **({"centering": centering} if "centering" in policy else {}),
        **({"canvas": canvas} if "canvas" in policy else {}),
    }


def _plane_matrix(plan: dict) -> tuple[np.ndarray, np.ndarray]:
    spacing = np.array([plan["output_spacing_mm"][axis] for axis in "xy"], dtype=float)
    extent = np.array([plan["extent_mm"][key] for key in ("width", "height")], dtype=float)
    size = np.maximum(1, np.rint(extent / spacing).astype(int) + 1)
    return size, spacing


def _in_plane_extension_pixels(plan: dict, spacing: np.ndarray) -> np.ndarray:
    """把椎间隙面内余量向外取整到当前采样格，按负侧、正侧排列。"""

    extension = plan.get("framing_in_plane_extension_mm")
    if (extension is None or plan.get("slice_type") != "椎间隙"
            or plan.get("geometry_type") != "plane_stack"):
        return np.zeros((2, 2), dtype=int)
    fields = ("row_min", "col_min", "row_max", "col_max")
    if (not isinstance(extension, dict) or set(extension) != set(fields)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   for value in extension.values())):
        raise ValueError("framing_in_plane_extension_mm 必须指定四个非负有限面内余量")
    try:
        margins = np.array([extension[field] for field in fields], dtype=float).reshape(2, 2)
    except OverflowError as error:
        raise ValueError("framing_in_plane_extension_mm 必须为非负有限数字") from error
    if not np.all(np.isfinite(margins)) or np.any(margins < 0):
        raise ValueError("framing_in_plane_extension_mm 必须为非负有限数字")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        pixels = margins / spacing
    if not np.all(np.isfinite(pixels)) or np.any(pixels >= np.iinfo(np.intp).max // 4):
        raise ValueError("椎间隙面内扩展超出可表示范围，请减小配置余量")
    tolerance = np.maximum(1e-9, np.abs(pixels) * np.finfo(float).eps * 32)
    return np.maximum(0, np.ceil(pixels - tolerance)).astype(int)


def prepare_interspace_framing(
    segmentation: sitk.Image,
    coords: dict,
    plans: list[dict],
    *,
    context: FramingContext | None = None,
    symmetry_planes: dict[str, SymmetryFramingPlane] | None = None,
    prepared_framers: dict[int, TargetFramer] | None = None,
    label_index: FramingLabelIndex | None = None,
) -> InterspaceFramingGeometry:
    """以前面各组画布中位数及全部计划的显示尺寸需求确定共同采样比例。

    显示需求覆盖原目标整组投影及每个厚层的目标与有界上下文联合范围。
    逐计划创建并释放目标点云，只保留尺寸统计和可选的逐层投影摘要，避免
    同时持有多套体素坐标。摘要供本轮执行使用，不跨计划或分割快照缓存。
    各间隙的空间位置不参与范围合并，否则不同高度会错误扩大取景视野。
    最后一个间隙不参与画布参考；只有一组时使用该组自身画布。
    """

    if not plans:
        raise ValueError("椎间隙统一取景至少需要一个计划")
    reference_plans = plans[:-1] or plans
    reference_sizes = []
    target_size = np.zeros(2, dtype=float)
    reference_spacing = None
    reference_percent = None
    plan_ids = []
    for index, plan in enumerate(plans):
        if plan.get("slice_type") != "椎间隙" or plan.get("geometry_type") != "plane_stack":
            raise ValueError("椎间隙统一取景仅支持椎间隙 plane_stack 计划")
        if not plan.get("slices"):
            raise ValueError(f"plan={plan.get('plan_id')} 缺少椎间隙切片")
        spacing = np.array([plan["output_spacing_mm"][axis] for axis in "xy"], dtype=float)
        percent = parse_fill_percent(plan.get("fill_percent")) or 0.0
        if reference_spacing is None:
            reference_spacing = spacing
            reference_percent = percent
        elif not np.array_equal(reference_spacing, spacing) or reference_percent != percent:
            raise ValueError("同一椎间隙配置需要一致的基础像素间距和 FillPercent")
        if index < len(reference_plans):
            reference_sizes.append(_plane_matrix(plan)[0])
        framer = TargetFramer(
            segmentation, coords, plan, context=context,
            symmetry_plane=(symmetry_planes or {}).get(str(plan.get("plan_id", ""))),
            **({"label_index": label_index} if label_index is not None else {}),
        )
        prepared = _PreparedInterspaceFramer(plan, framer) if prepared_framers is not None else None
        for planned_slice in plan["slices"]:
            target_size = np.maximum(target_size, framer.framing_target_size(plan, planned_slice))
            if prepared is not None:
                prepared.add_slice(framer, planned_slice)
        if prepared is not None:
            prepared_framers[id(plan)] = prepared
        del framer
        plan_ids.append(str(plan.get("plan_id", "")))
    shared_size = np.maximum(1, np.rint(np.median(reference_sizes, axis=0)).astype(int))
    new_spacing, scale = fitted_spacing(
        shared_size, reference_spacing, target_size, reference_percent,
    )
    # 所有间隙的四向投影余量都参与共同画布；仍用未扩展的矩阵计算倍率。
    extension_pixels = np.max([
        _in_plane_extension_pixels(plan, new_spacing) for plan in plans
    ], axis=0)
    extension_lower, extension_upper = extension_pixels
    shared_size = shared_size + extension_lower + extension_upper
    geometry = InterspaceFramingGeometry(
        size_xy=tuple(map(int, shared_size)),
        spacing_xy=tuple(map(float, new_spacing)),
        scale=float(scale),
        target_size_mm=tuple(map(float, target_size)),
        plan_ids=tuple(plan_ids),
        reference_plan_ids=tuple(str(plan.get("plan_id", "")) for plan in reference_plans),
        extension_lower_pixels=tuple(map(int, extension_lower)),
        extension_upper_pixels=tuple(map(int, extension_upper)),
    )
    if prepared_framers is not None:
        for plan in plans:
            prepared_framers[id(plan)].shared_geometry = geometry
    return geometry


def fitted_spacing(size, spacing, target_size, fill_percent):
    """按像素外边界定义占比，本步保留采样矩阵和像素纵横比。"""

    percent = parse_fill_percent(fill_percent)
    spacing = np.asarray(spacing, dtype=float)
    if percent is None or percent == 0:
        return spacing, 1.0
    # 极小但有限的百分比也可能使物理视野溢出，不能把 inf/NaN 传给重采样器。
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        factor = np.max(np.asarray(target_size) / (np.asarray(size) * spacing)) / percent * 100
        new_spacing = spacing * factor
        field_of_view = np.asarray(size) * new_spacing
        scale = 1.0 / factor
    if (
        not np.all(np.isfinite(new_spacing))
        or not np.all(np.isfinite(field_of_view))
        or np.any(new_spacing <= 0)
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("FillPercent 对应的物理视野超出可表示范围，请调整百分比")
    return new_spacing, float(scale)


def curved_group_bounds(masks):
    """在共同展开图坐标中求整组标签并集，空白层不改变取景。"""

    bounds = []
    reference = None
    for mask in masks:
        geometry = (mask.GetSize(), mask.GetSpacing())
        if reference is not None and geometry != reference:
            raise ValueError("CPR 整组取景需要一致的展开图矩阵与像素间距")
        reference = geometry
        occupied = np.argwhere(sitk.GetArrayViewFromImage(mask)[0] > 0)
        if len(occupied):
            bounds.append((occupied.min(axis=0)[::-1] - 0.5, occupied.max(axis=0)[::-1] + 0.5))
    if not bounds:
        raise ValueError("CPR 全组切片没有目标标签，无法居中或计算 FillPercent")
    return np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)


def frame_curved_slice(image: sitk.Image, mask: sitk.Image, fill_percent, group_bounds=None):
    """共用展开图比例，正 FillPercent 按本张掩膜居中；保持 CPR 展开空间。"""

    lower, upper = curved_group_bounds([mask]) if group_bounds is None else group_bounds
    center_index = (lower + upper) / 2
    spacing = np.array(image.GetSpacing()[:2])
    size = np.array(image.GetSize()[:2])
    new_spacing, scale = fitted_spacing(size, spacing, (upper - lower) * spacing, fill_percent)
    center_source = "group_target"
    slice_target_size = None
    percent = parse_fill_percent(fill_percent)
    if percent is not None and percent > 0:
        occupied = np.argwhere(sitk.GetArrayViewFromImage(mask)[0] > 0)
        if len(occupied):
            slice_lower = occupied.min(axis=0)[::-1] - 0.5
            slice_upper = occupied.max(axis=0)[::-1] + 0.5
            center_index = (slice_lower + slice_upper) / 2
            slice_target_size = list(map(float, (slice_upper - slice_lower) * spacing))
            center_source = "slice_target"
        else:
            center_source = "group_fallback"
    center = np.array(image.TransformContinuousIndexToPhysicalPoint((*map(float, center_index), 0.0)))
    axes = np.asarray(image.GetDirection()).reshape(3, 3)
    origin = center - axes[:, :2] @ ((size - 1) * new_spacing / 2)
    result = sitk.Resample(
        image, image.GetSize(), sitk.Transform(), sitk.sitkLinear,
        tuple(origin), (*map(float, new_spacing), image.GetSpacing()[2]),
        image.GetDirection(), -1024.0, sitk.sitkFloat32,
    )
    return result, {
        "source": "group_target", "mode": "group",
        "center_source": center_source,
        "slice_target_size_mm": slice_target_size,
        "scale": float(scale), "fill_percent": fill_percent,
        "target_size_mm": list(map(float, (upper - lower) * spacing)),
        "center": TargetFramer._point(center),
        "output_spacing_mm": {"x": float(new_spacing[0]), "y": float(new_spacing[1]), "z": 0.0},
    }
