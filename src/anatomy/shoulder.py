"""930 肩关节的同侧工作影像和盂肱关节解剖坐标。"""

from dataclasses import astuple, replace
from itertools import product

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree

from src.anatomy.knee_preparation import clean_seeded_limb_ct
from src.models import AnatomicalBounds, AnatomicalFrame, AnatomicalGeometryResult, AxisBounds, Point3D
from src.config.slice_parts import validate_shoulder_vrt_labels


def _require_same_grid(raw, segmentation):
    """选侧和按标签抠骨均在原体素网格进行。"""
    for source, target in [(raw.GetSize(), segmentation.GetSize()),
                           (raw.GetSpacing(), segmentation.GetSpacing()),
                           (raw.GetOrigin(), segmentation.GetOrigin()),
                           (raw.GetDirection(), segmentation.GetDirection())]:
        if not np.allclose(source, target, atol=1e-5, rtol=0):
            raise ValueError("肩关节原 CT 与分割的物理网格不一致")


def shoulder_vrt_image(raw, segmentation, label_map, part, visible_labels):
    """把配置中选中的同侧骨原始 HU 送入 VRT；原 CT 仍可同时用于 MPR。"""
    _require_same_grid(raw, segmentation)
    validate_shoulder_vrt_labels(part, visible_labels)
    ids = [label for name in visible_labels for label in label_map[name]]
    source = sitk.GetArrayViewFromImage(raw)
    labels = sitk.GetArrayViewFromImage(segmentation)
    values = np.where(np.isin(labels, ids), source.astype(np.result_type(source.dtype, np.int16), copy=False), -1000)
    result = sitk.GetImageFromArray(values)
    result.CopyInformation(raw)
    return result


def prepare_shoulder_mpr(raw, segmentation, label_map, part):
    """双肩同扫时按两肱骨在患者左右轴上的间隔分侧，保留本侧软组织的原始 HU。"""
    _require_same_grid(raw, segmentation)
    side = "left" if part.startswith("左") else "right"
    ids = [label for bone in ("humerus", "scapula", "clavicula") for label in label_map[f"{bone}_{side}"]]
    labels = sitk.GetArrayViewFromImage(segmentation)
    selected_array = np.isin(labels, ids)
    matrix = np.asarray(raw.GetDirection()).reshape(3, 3) @ np.diag(raw.GetSpacing())
    # 两侧肩的软组织经胸背相连，双侧有肱骨时先在两骨之间分开，再提取同侧人体轮廓。
    mid = None
    for bone in ("humerus", "scapula", "clavicula"):
        # 局部扫描可能仅包含对侧肩胛骨或锁骨。使用首对有支撑且可分开的骨。
        pair = [np.argwhere(np.isin(labels, label_map[f"{bone}_{suffix}"])) for suffix in ("left", "right")]
        if any(len(points) < 8 for points in pair):
            continue
        left, right = _medial_edges(([pair[0]], [pair[1]]), matrix[0])
        if left <= right and bone == "humerus":
            # 仅在原分界冲突时复核，沿用排层采用的 26 邻域和分离骨块体积阈值。
            minimum = max(8, np.ceil(100 / abs(np.linalg.det(matrix))))
            retained = [_bone_components(points, min_extra_voxels=minimum) for points in pair]
            left, right = _medial_edges(retained, matrix[0])
            if any(len(parts[0]) < 8 for parts in retained) or left <= right:
                raise ValueError("双肩肱骨左右标签与患者坐标冲突")
            index = 0 if side == "left" else 1
            points = pair[index]
            # 中线外的小误分块不作本侧种子。真实主体和大骨块仍受同侧标签保护。
            position = points[:, ::-1] @ matrix[0]
            beyond = position < (left + right) / 2 if side == "left" else position > (left + right) / 2
            selected_array[tuple(points[beyond].T)] = False
            for component in retained[index]:
                selected_array[tuple(component.T)] = True
        if left > right:
            mid = (left + right) / 2
            break
    selected = sitk.GetImageFromArray(selected_array.astype(np.uint8))
    selected.CopyInformation(segmentation)
    if mid is not None:
        # 逐层计算患者左右坐标，避免同时展开整卷浮点坐标和布尔掩膜。
        y, x = np.ogrid[:labels.shape[1], :labels.shape[2]]
        in_plane = x * matrix[0, 0] + y * matrix[0, 1]
        source = sitk.GetArrayViewFromImage(raw)
        data = source.astype(np.result_type(source.dtype, np.int16), copy=True)
        for z, plane in enumerate(data):
            position = in_plane + z * matrix[0, 2]
            opposite = position < mid if part.startswith("左") else position > mid
            # 锁骨内端可能越过分界，仍保护已识别的同侧骨。
            plane[opposite & (selected_array[z] == 0)] = -1000
        working = sitk.GetImageFromArray(data)
        working.CopyInformation(raw)
        raw = working
    cleaned, _ = clean_seeded_limb_ct(raw, selected, part_name="肩关节")
    if mid is None:
        # 截断扫描可能只有少量对侧骨。若体表已分离，轮廓清理可独立去除对侧；
        # 若仍有可见对侧骨，不用孤立标签推断穿过胸背的整张分界面。
        opposite_side = "right" if side == "left" else "left"
        opposite_ids = [label for bone in ("humerus", "scapula", "clavicula")
                        for label in label_map[f"{bone}_{opposite_side}"]]
        remaining = sitk.GetArrayViewFromImage(cleaned)
        for level, plane in enumerate(labels):
            if np.any(remaining[level][np.isin(plane, opposite_ids)] != -1000):
                raise ValueError("肩部清理后仍有对侧骨，缺少可靠分界")
    return cleaned


def _medial_edges(pair, left_projection):
    """按患者左右轴求左骨内侧第 1 百分位与右骨内侧第 99 百分位。"""
    left, right = pair
    return (min(np.percentile(p[:, ::-1] @ left_projection, 1) for p in left),
            max(np.percentile(p[:, ::-1] @ left_projection, 99) for p in right))


def _bone_mask(indices):
    """在骨标签的紧包围盒上建立掩膜，同时保留源网格偏移。"""
    if indices is None or len(indices) < 8:
        raise ValueError("肩关节回正缺少可靠的同侧肱骨或肩胛骨")
    lower = indices.min(axis=0)
    mask = np.zeros(indices.max(axis=0) - lower + 1, dtype=bool)
    mask[tuple((indices-lower).T)] = True
    return mask, lower


def _bone_components(indices, *, min_extra_voxels=None):
    """返回 26 邻域主体；按需保留达到物理体积阈值的其他骨块。"""
    mask, lower = _bone_mask(indices)
    components, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    if count == 1:
        return [indices]
    sizes = np.bincount(components.ravel())[1:]
    largest = sizes.argmax()
    ids = [largest]
    if min_extra_voxels is not None:
        ids.extend(i for i in np.flatnonzero(sizes >= min_extra_voxels) if i != largest)
    boxes = ndimage.find_objects(components)
    pieces = []
    for i in ids:
        box = boxes[i]
        offset = lower + [s.start for s in box]
        pieces.append(np.argwhere(components[box] == i + 1) + offset)
    return pieces


def _axial_humerus(indices, matrix, origin, blade_surface):
    """区分骨干与邻近关节的分离骨块，分别用于定向和横切覆盖。"""
    voxel_volume = abs(np.linalg.det(matrix))
    pieces = _bone_components(indices, min_extra_voxels=max(8, np.ceil(100 / voxel_volume)))
    points = [piece[:, ::-1] @ matrix.T + origin for piece in pieces]
    if len(pieces) == 1:
        return pieces[0], points[0], []

    upper_blade = blade_surface[blade_surface[:, 2] >= np.percentile(blade_surface[:, 2], 99.5) - 48]
    support = cKDTree(np.concatenate((points[0], upper_blade)))
    # 按患者头脚方向从近肩到远端试拟合。独立骨块须邻近主体或关节，避免远处误分。
    heights = [np.percentile(part[:, 2], 99.5) for part in points]
    shaft = 0
    for i in sorted(range(len(points)), key=heights.__getitem__, reverse=True):
        part = points[i]
        if i != 0 and not np.isfinite(support.query(part, distance_upper_bound=30)[0]).any():
            continue
        try:
            _humeral_shaft_axis(part)
        except _UncertainShoulderOrientation:
            continue
        shaft = i
        break

    shaft_points = points[shaft]
    tip = shaft_points[shaft_points[:, 2] >= heights[shaft] - 30]
    joint = cKDTree(np.concatenate((tip, upper_blade)))
    fragments = []
    for i, part in enumerate(points):
        if i != shaft and np.median(part[:, 2]) >= heights[shaft] - 30:
            if joint.query(part, distance_upper_bound=30)[0].min() < 30:
                fragments.append(part)
    return pieces[shaft], shaft_points, fragments


def _bone_surface(indices, matrix, origin):
    """仅在标签的紧包围盒取表面，返回患者 LPS 毫米点。"""
    mask, lower = _bone_mask(indices)
    surface = np.argwhere(mask & ~ndimage.binary_erosion(mask)) + lower
    return surface[:, ::-1] @ matrix.T + origin


def _joint_reference_candidates(volume, origin, axes, lower, axial_frame, humerus_ids, scapula_ids):
    """在实际横切范围内比较每张真实冠状层的两骨显示和可见层位数。"""
    pixels = sitk.GetArrayViewFromImage(volume)
    normal = np.array(astuple(axial_frame.superior_inferior_axis))
    coeff = axes @ normal
    base = origin @ normal + lower @ coeff
    bounds = axial_frame.bounds.superior_inferior
    rows = pixels.shape[1]
    joint_area = np.zeros(rows)
    coverage = np.zeros(rows, dtype=int)
    target_ids = [*humerus_ids, *scapula_ids]
    # 每次只展开一张冠状层的坐标。每层独立统计两骨面积和实际法向上的 1 mm 层带。
    for y in range(rows):
        plane = pixels[:, y, :]
        z, x = np.nonzero(np.isin(plane, target_ids))
        depths = base + x * coeff[0] + y * coeff[1] + z * coeff[2]
        keep = (depths >= bounds.minimum) & (depths <= bounds.maximum)
        bones = plane[z[keep], x[keep]]
        hum_area = np.count_nonzero(np.isin(bones, humerus_ids))
        joint_area[y] = np.sqrt(float(hum_area) * (bones.size - hum_area))
        if joint_area[y] > 0:
            bands = np.floor(depths[keep] - bounds.minimum).astype(int)
            coverage[y] = np.count_nonzero(np.bincount(bands) >= 2)
    if joint_area.max() == 0:
        return None
    # 先保留两骨面积几何均值达到最佳层一半的候选，避免为了跨度选到边缘薄片。
    candidates = np.flatnonzero(joint_area >= joint_area.max() / 2)
    candidates = candidates[coverage[candidates] == coverage[candidates].max()]
    return candidates[joint_area[candidates] == joint_area[candidates].max()]


def shoulder_coronal_localizer(segmentation, label_ids, frame, *, axial_frame=None,
                              humerus_ids=(), scapula_ids=()):
    """在患者冠状面上选取能显示关节和横切范围的一层，返回源 LPS 参考点。"""
    mask = np.isin(sitk.GetArrayViewFromImage(segmentation), label_ids)
    box = ndimage.find_objects(mask, max_label=1)[0]
    del mask
    if box is None:
        raise ValueError("肩部冠状定位图缺少同侧肩骨标签")
    # 仅重采样肩骨包围盒。八角取到外半体素，覆盖斜向、非等距源数据。
    corners = product(*[(s.start - .5, s.stop - .5) for s in reversed(box)])
    physical = np.array([segmentation.TransformContinuousIndexToPhysicalPoint(p) for p in corners])
    center = np.array(astuple(frame.origin))
    axes = np.eye(3)  # 原 CT 的患者 LPS 冠状面，与肩部全局回正角度无关。
    projections = (physical - center) @ axes.T
    lower = np.floor(projections.min(axis=0)).astype(int)
    upper = np.ceil(projections.max(axis=0)).astype(int)
    # 以关节中心锚定 1 mm 网格，最近邻保持骨标签。固定面内像素面积为 1 mm²。
    volume = sitk.Resample(segmentation, (upper - lower + 1).tolist(), sitk.Transform(),
                           sitk.sitkNearestNeighbor, center + lower @ axes, (1., 1., 1.),
                           axes.T.ravel(), 0, segmentation.GetPixelID())
    values = sitk.GetArrayViewFromImage(volume)
    best = None
    if axial_frame is not None:
        best = _joint_reference_candidates(volume, center, axes, lower, axial_frame, humerus_ids, scapula_ids)
    if best is None:
        areas = [np.count_nonzero(np.isin(plane, label_ids)) for plane in values.transpose(1, 0, 2)]
        best = np.flatnonzero(np.asarray(areas) == max(areas))
    offsets = best + lower[1]
    depth = int(offsets[np.argmin(np.abs(offsets))])
    return {"reference_lps": (center + depth * axes[1]).tolist(),
            "depth_mm": depth, "area_mm2": int(np.count_nonzero(np.isin(values[:, depth - lower[1], :], label_ids)))}


class _UncertainShoulderOrientation(ValueError):
    """本侧骨已定位，但本项标准体位依据不足。"""


def _humeral_shaft_axis(humerus):
    """从单段肱骨的截面中心拟合头向单位轴，并校验长度、方向与残差。"""
    # 避开近端肱骨头和扫描末端截断层。沿骨干分带取中心，每个截面等权。
    top = np.percentile(humerus[:, 2], 99.5)
    low = max(np.percentile(humerus[:, 2], .5) + 3, top - 120)
    centers = []
    for start in np.arange(low, top - 35 - 5 + 1e-6, 5):
        section = humerus[(humerus[:, 2] >= start) & (humerus[:, 2] < start + 5)]
        if len(section) >= 8:
            centers.append(np.median(section, axis=0))
    centers = np.asarray(centers)
    if len(centers) < 6 or np.ptp(centers[:, 2]) < 24:
        raise _UncertainShoulderOrientation("横状位 MPR 缺少足够长的同侧肱骨干")
    offsets = centers - centers.mean(axis=0)
    _, _, directions = np.linalg.svd(offsets, full_matrices=False)
    si = directions[0] * np.sign(directions[0, 2])
    residual = offsets - np.outer(offsets @ si, si)
    if si[2] < .45 or np.sqrt(np.mean(np.sum(residual**2, axis=1))) > 4:
        raise _UncertainShoulderOrientation("横状位 MPR 的肱骨干方向不可靠")

    return si


def shoulder_axial_geometry(humerus, scapula, side):
    """在患者 LPS 毫米空间估计肱骨干轴及同侧肩峰、下角两个实测表面点。"""
    si = _humeral_shaft_axis(humerus)
    # 肩峰取肩胛上端外侧骨面，下角取肩胛下端；在局部带内选离中位位置最近的表面点。
    superior = scapula[scapula[:, 2] >= np.percentile(scapula[:, 2], 99.5) - 20]
    lateral = superior[:, 0] * (1 if side == "left" else -1)
    acromion = superior[lateral >= np.percentile(lateral, 99.5) - 2]
    inferior = scapula[scapula[:, 2] <= np.percentile(scapula[:, 2], .1) + 2]

    def landmark(patch):
        return patch[np.argmin(np.linalg.norm(patch - np.median(patch, axis=0), axis=1))]

    upper, lower = landmark(acromion), landmark(inferior)
    return si, upper, lower


def _glenoid_orientation(humerus, scapula, side):
    """配对可靠时按盂面拟合标准坐标，返回原点、三轴及配对实测。"""
    # 排除骨干、肩峰及喙突。盂面位于肱骨头内侧，两骨在关节隙两侧相邻。
    top = np.percentile(humerus[:, 2], 99.5)
    proximal = humerus[humerus[:, 2] >= top - 48]
    head = proximal[(proximal[:, 2] < top-4) & (proximal[:, 2] >= top-30)]
    if len(head) < 8:
        raise _UncertainShoulderOrientation("肱骨头扫描覆盖不足")
    middle = np.median(head, axis=0)
    sign = 1 if side == "left" else -1
    width = np.ptp(np.percentile(head[:, 0], [5, 95]))
    medial = (middle[0] - scapula[:, 0]) * sign
    candidates = scapula[(medial > .18 * width) & (scapula[:, 2] <= top-4)
                         & (scapula[:, 2] >= top-46)]
    distances, _ = cKDTree(proximal).query(candidates)
    patch = candidates[distances <= 6.0]
    if len(patch) < 16:
        raise _UncertainShoulderOrientation("同侧肱骨头与肩胛盂之间缺少可配对骨面")
    center = np.median(patch, axis=0)
    # 局部拟合时降低远离主要关节面的肩峰或碎点影响。
    patch = patch[np.linalg.norm(patch-center, axis=1) <= 23]
    if len(patch) < 16:
        raise _UncertainShoulderOrientation("肩胛盂局部配对点不足")
    center = patch.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((patch - center).T))
    lr = vectors[:, 0]
    if values[1] < 4 or values[1] < 1.6 * values[0] or abs(lr[0]) < .35:
        raise _UncertainShoulderOrientation("肩胛盂缺少可辨认的关节面或左右方向")
    lr *= np.sign(lr[0])
    ap = np.cross([0., 0., 1.], lr)
    ap /= np.linalg.norm(ap)
    si = np.cross(lr, ap)
    return center, (lr, ap, si), float(1-values[0]/values[1]), {
        "surface_points": len(patch), "surface_rms_mm": float(np.sqrt(values[0])),
        "joint_surface_center_lps": center.tolist(),
    }


def _approximate_orientation(humerus, blade):
    """近似帧以肱骨近端为中心，肩胛体中段两端的水平连线估计内外走向。"""
    top = np.percentile(humerus[:, 2], 99.5)
    center = np.median(humerus[humerus[:, 2] >= top - 30], axis=0)
    z_low, z_high = np.percentile(blade[:, 2], (35, 75))
    band = blade[(blade[:, 2] >= z_low) & (blade[:, 2] <= z_high)]
    lr, ap, si = np.eye(3)
    method = "shoulder_patient_axes_fallback"
    if len(band) >= 16:
        left, right = np.percentile(band[:, 0], (85, 15))
        delta = np.median(band[band[:, 0] >= left], axis=0) - np.median(band[band[:, 0] <= right], axis=0)
        delta[2] = 0
        # 横向跨度太短或接近前后向时，避免用截断骨片放大方向误差。
        if left - right >= 12 and delta[0] >= .35 * np.linalg.norm(delta):
            lr = delta / np.linalg.norm(delta)
            ap = np.cross(si, lr)
            method = "shoulder_scapular_body_fallback"
    return center, (lr, ap, si), method


def estimate_shoulder_frame(target_mask, image, indices, *, include_axial_frame=False):
    """在肱骨头内侧取与其邻近的肩胛骨面；拟合局部盂面并据此规划三正交方向。"""
    indices = indices or {}
    sides = [s for s in ("left", "right") if f"humerus_{s}" in indices]
    if len(sides) != 1:
        raise ValueError("肩关节回正需要唯一同侧肱骨")
    side = sides[0]
    matrix = np.asarray(image.GetDirection()).reshape(3, 3) @ np.diag(image.GetSpacing())
    origin = np.asarray(image.GetOrigin())
    humerus, scapula = [_bone_surface(indices.get(f"{bone}_{side}"), matrix, origin)
                        for bone in ("humerus", "scapula")]
    method = "shoulder_glenohumeral_surface"
    warnings = []
    try:
        center, axes, confidence, diagnostics = _glenoid_orientation(humerus, scapula, side)
    except _UncertainShoulderOrientation as exc:
        surfaces = [_bone_surface(_bone_components(indices[f"{bone}_{side}"])[0], matrix, origin)
                    for bone in ("humerus", "scapula")]
        center, axes, method = _approximate_orientation(*surfaces)
        confidence = 0.
        diagnostics = {"fallback_reason": str(exc), "reference_center_lps": center.tolist()}
        warnings.append(f"{exc}，采用近似体位 {method}")
    lr, ap, si = axes
    diagnostics.update(side=side, orientation_method=method)
    physical = np.argwhere(target_mask)[:, ::-1] @ matrix.T + origin
    bounds = []
    for axis in axes:
        proj = physical @ axis
        bounds.append(AxisBounds(float(proj.min()), float(proj.max())))
    frame = AnatomicalFrame(origin=Point3D(*center), left_right_axis=Point3D(*lr),
                            anterior_posterior_axis=Point3D(*ap), superior_inferior_axis=Point3D(*si),
                            bounds=AnatomicalBounds(*bounds), method=method,
                            confidence=confidence, applied=True, warnings=warnings)
    local_frames = {}
    if include_axial_frame:
        blade_indices = _bone_components(indices[f"scapula_{side}"])[0]
        # 连通域筛选保留全部体素时，已提取的整骨表面就是主体表面。
        blade_surface = scapula
        if blade_indices is not indices[f"scapula_{side}"]:
            blade_surface = _bone_surface(blade_indices, matrix, origin)
        shaft_indices, shaft_points, head_fragments = _axial_humerus(
            indices[f"humerus_{side}"], matrix, origin, blade_surface,
        )
        axial_method = "shoulder_humeral_shaft_axial"
        try:
            normal, upper, lower = shoulder_axial_geometry(shaft_points, blade_surface, side)
            axial_details = {"shaft_axis_lps": normal.tolist(), "acromion_lps": upper.tolist(),
                             "inferior_angle_lps": lower.tolist()}
            if (upper - lower) @ normal < 20:
                warning = "肩峰与肩胛下角的有效跨度不足，保留实测肱骨干方向"
                axial_details["landmark_warning"] = warning
                warnings.append(warning)
        except _UncertainShoulderOrientation as exc:
            normal = si
            axial_method = "shoulder_frame_axial_fallback"
            warnings.append(f"{exc}，横状位采用本侧体位头脚轴")
            axial_details = {"fallback_reason": str(exc)}

        # 将全局左右轴投影到新切面，保留左右及前后符号。
        horizontal = lr - (lr @ normal) * normal
        length = np.linalg.norm(horizontal)
        if length < .2:
            # 骨干仍可靠，用患者左右方向确定面内朝向。
            horizontal = np.array([1., 0., 0.]) - normal[0] * normal
            length = np.linalg.norm(horizontal)
            axial_details["in_plane_reference"] = "patient_left"
        horizontal /= length
        posterior = np.cross(normal, horizontal)
        extents = []
        for axis in (horizontal, posterior):
            projection = physical @ axis
            extents.append(AxisBounds(float(projection.min()), float(projection.max())))
        # 肩峰和下角只作解剖参照。将可见肩胛骨主体及近端肱骨投影到实际切面法向。
        shaft_surface = humerus
        if shaft_indices is not indices[f"humerus_{side}"]:
            shaft_surface = _bone_surface(shaft_indices, matrix, origin)
        head_top = np.percentile(shaft_surface[:, 2], 99.5)
        proximal_depths = shaft_points[shaft_points[:, 2] >= head_top - 30] @ normal
        if head_fragments:
            axial_details["proximal_fragment_count"] = len(head_fragments)
            proximal_depths = np.concatenate([proximal_depths, *(part @ normal for part in head_fragments)])
        blade_depths = blade_surface @ normal
        # 投影到毫米边界，包含最外层体素的半宽（适配斜轴和非等距网格）。
        voxel_radius = np.sum(np.abs(normal @ matrix)) / 2
        extents.append(AxisBounds(float(min(blade_depths.min(), proximal_depths.min()) - voxel_radius),
                                  float(max(blade_depths.max(), proximal_depths.max()) + voxel_radius)))
        local_frames["axial_mpr"] = replace(
            frame, left_right_axis=Point3D(*horizontal), anterior_posterior_axis=Point3D(*posterior),
            superior_inferior_axis=Point3D(*normal), bounds=AnatomicalBounds(*extents),
            method=axial_method,
        )
        diagnostics["axial_mpr"] = dict(axial_details, method=axial_method)
    return AnatomicalGeometryResult(global_frame=frame, local_frames=local_frames), diagnostics
