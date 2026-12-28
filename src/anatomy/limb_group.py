"""腕肘踝与整肢的本侧选骨和工作 CT。始终使用原图网格与模型标签编号。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.spatial import cKDTree

from src.anatomy.limb_group_ct import ct_limb_pair, elbow_tissue_groups
from src.anatomy.limb_group_frame import joint_proximal_axis
from src.anatomy.long_bone import (
    _divider, _image, _parallel_shafts, _require_shaft_grid, _split_ct, _supported_points,
)
from src.anatomy.paired_bone import _anchors, _assign, _pieces, _require_common_limb
from src.anatomy.shaft_grid import superior_axis
from src.anatomy.shoulder import _bone_components, _bone_surface
from src.models.enums import LIMB_GROUP_LABELS


def _surface(points, matrix):
    """近邻距离只需比较表面。独立小骨可以只有几个体素。"""
    if len(points) < 8:
        return points @ matrix.T
    return _bone_surface(points, matrix[:, ::-1], np.zeros(3))


def _nearby_groups(labels, number, matrix, part, *, gap=12.0, anchors=None, elbow_ct=None):
    """按骨块表面实际毫米距离合并同类小骨，避免只保留最大腕骨、跗骨或指趾。"""
    points = np.argwhere(labels == number)
    if len(points) < 8:
        raise ValueError(f"{part} 缺少必要的骨群标签 {number}")
    pieces = _bone_components(points, min_extra_voxels=1)
    if len(pieces) == 1:
        return pieces
    if elbow_ct is not None:
        # 958 的无侧别肘周标签兼容路径。两个前景即使间距小，也不能跨越原片中明确的空气间隙。
        low = points.min(0)
        box = tuple(slice(a, b + 1) for a, b in zip(low, points.max(0)))
        # 仅在判断体表是否相通时去除单体素细桥，不改变原图及分割。
        body = ndimage.binary_opening(elbow_ct[box] > -350)
        tissue, _ = ndimage.label(body | (labels[box] == number), structure=np.ones((3, 3, 3), bool))
        bodies = [tissue[tuple(piece[0] - low)] for piece in pieces]
        del tissue
    surfaces = [_surface(p, matrix) for p in pieces]
    if anchors is not None:
        # 先核对每个独立骨块与上一组骨面的距离。相邻手指、足趾或腕跗之间的
        # 空隙可能小于同侧骨块的间隙，不能先跨侧合并，再将整块分给某一侧。
        trees = [cKDTree(_surface(anchor, matrix)) for anchor in anchors]
        nearest = []
        for surface in surfaces:
            distances = [tree.query(surface)[0].min() for tree in trees]
            if abs(distances[0] - distances[1]) < 1.0:
                if len(surface) >= 8:
                    raise ValueError(f"{part} 骨块与两侧相邻骨等距，无法唯一分侧")
                nearest.append(None)
            else:
                nearest.append(int(np.argmin(distances)))
    bounds = [(p.min(0), p.max(0)) for p in surfaces]
    owners = np.arange(len(pieces))
    for i, (low, high) in enumerate(bounds):
        tree = None
        for j in range(i + 1, len(pieces)):
            if owners[i] == owners[j] or (anchors is not None and nearest[i] != nearest[j]):
                continue
            if elbow_ct is not None and bodies[i] != bodies[j]:
                continue
            lo, hi = bounds[j]
            if np.linalg.norm(np.maximum(0, np.maximum(low - hi, lo - high))) > gap:
                continue
            if tree is None:
                tree = cKDTree(surfaces[i])
            if tree.query(surfaces[j], distance_upper_bound=gap + 1e-6)[0].min() <= gap:
                owners[owners == owners[j]] = owners[i]
    return [np.concatenate([pieces[i] for i in np.flatnonzero(owners == k)]) for k in np.unique(owners)]


def _continuous_wrist_labels(labels, sides, index, pair, distal, matrix, part):
    """942 两骨中途交换标签时，仅在两根独立骨干和腕端均明确时统一任务内编号。"""
    side = sides[index]
    # 配对会丢弃与同编号主体隔得较远的断块。先取原始两骨并集的连通段，
    # 再凭已配对的骨干确定归属，避免漏掉恰好在混标段另一头的近腕证据。
    points = np.argwhere((labels == pair[0]) | (labels == pair[1]))
    minimum = max(8, int(np.ceil(100 / abs(np.linalg.det(matrix)))))
    shafts = _bone_components(points, min_extra_voxels=minimum)
    if len(sides) == 2:
        seeds = np.zeros_like(labels, dtype=np.uint8)
        for i, candidate in enumerate(sides):
            for number in candidate.keys() & set(pair):
                seeds[tuple(candidate[number].T)] = i + 1
        own = []
        for shaft in shafts:
            values = seeds[tuple(shaft.T)]
            if np.any(values == index + 1):
                if np.any(values == 2 - index):
                    raise ValueError(f"{part} 两侧骨干粘连，无法可靠分侧")
                own.append(shaft)
        shafts = own
    if len(shafts) != 2 or min(map(len, shafts)) < minimum:
        return labels
    # 单一腕群旁须有两条相互分离的长段。粘连、断裂或两根归为同一类均不推断。
    assigned = {}
    wrist_surface = cKDTree(_surface(side[distal], matrix))
    for shaft in shafts:
        xyz = shaft @ matrix.T
        variance, axes = np.linalg.eigh(np.cov(xyz.T))
        if variance[2] < 4 * variance[1] or np.ptp(xyz @ axes[:, 2]) < 30:
            return labels
        near = np.isfinite(wrist_surface.query(xyz, distance_upper_bound=15.0)[0])
        if near.sum() < 8:
            return labels
        values = labels[tuple(shaft.T)]
        first_ratio = np.mean(values == pair[0])
        number = pair[int(first_ratio < 0.5)]
        # 整段和近腕端均有证据时才统一编号。若退回混标后的中段拟合，可能将内外侧颠倒。
        if 0.2 < first_ratio < 0.8 or number in assigned or np.mean(values[near] == number) < 0.9:
            raise ValueError(f"{part} 连续骨干混标，无法可靠确认尺桡侧")
        assigned[number] = shaft
    if all(np.all(labels[tuple(p.T)] == n) for n, p in assigned.items()):
        return labels
    # 仅改副本内已有前景的归属，不外推漏标，不修改原 HU 或共享模型分割。
    working = labels.copy()
    for number, shaft in assigned.items():
        working[tuple(shaft.T)] = number
    side.update(assigned)
    return working


def _paired_sides(labels, pair, matrix, part, source):
    """复用双骨按共同截面和物理距离分组的规则。禁止缺失一根时借用另一肢的长骨。"""
    groups = [_pieces(labels, number, matrix) for number in pair]
    if not all(groups):
        raise ValueError(f"{part} 缺少必要的两骨主体")
    anchors = _anchors(groups, superior_axis(matrix))
    ct_pair = None
    if len(anchors) == 1 and any(len(group) > 1 for group in groups):
        # 另一侧只剩一根近距离平行长骨时，两根同编号的骨不能单凭模型被解释为双侧。
        # 原片若能核实两个体表，就用两侧各自的实际长段作锚。
        pieces = [piece for group in groups for piece in group]
        all_points = np.concatenate([piece.indices for piece in pieces])
        ct_pair = ct_limb_pair(source, all_points, matrix, part)
        if ct_pair is not None:
            axis, boundary = _divider(*ct_pair, matrix, labels.shape, part)
            by_side = [[], []]
            for piece in pieces:
                left = piece.indices @ matrix[0] >= boundary[piece.indices[:, axis]]
                if left.any() and not left.all():
                    raise ValueError(f"{part} 长骨跨过两侧体表分界")
                by_side[int(not left.any())].append(piece)
            if all(by_side):
                anchors = [max(items, key=lambda p: p.length) for items in by_side]
    sides = []
    for i, pieces in enumerate(_assign(groups, anchors, [None] * len(anchors), part)):
        side = {}
        for number in pair:
            segments = [p.indices for p in pieces if p.label == number]
            if not segments:
                if i == int(len(anchors) == 2 and part.startswith("右")):
                    raise ValueError(f"{part} 缺少同侧两骨的可靠配对")
                continue
            main = max(segments, key=len)
            if any(
                p is not main and len(p) >= 0.1 * len(main)
                and _parallel_shafts(main, p, matrix[:, ::-1])
                for p in segments
            ):
                raise ValueError(f"{part} 同一侧存在两条独立骨干，无法配对")
            side[number] = np.concatenate(segments)
        sides.append(side)
    shafts = [np.concatenate(list(side.values())) for side in sides]
    if len(sides) == 2 and any(len(side) != 2 for side in sides):
        # 另一侧一根骨漏标时，腕、跗骨可能到两个已有骨面等距。
        # 在共同骨干层用原 CT 中两侧已经分开的骨面辅助距离比较；这些点不进入工作标签。
        if ct_pair is None:
            ct_pair = ct_limb_pair(source, np.concatenate(shafts), matrix, part)
        if ct_pair is not None:
            shafts = [np.concatenate((shaft, ct)) for shaft, ct in zip(shafts, ct_pair)]
    return sides, shafts


def _attach(sides, pieces, number, anchors, matrix, part, index, *, side_label=False):
    """逐组沿相邻关节分配整块骨。禁止跨越远处的空白或在两侧间平分同一骨块。"""
    trees = [cKDTree(_surface(anchor, matrix)) for anchor in anchors]
    assigned = [[] for _ in sides]
    for piece in pieces:
        surface = _surface(piece, matrix)
        # 相邻骨之间允许关节间隙与少量漏标。远离主体的微小误标不充当配对证据。
        distances = [tree.query(surface)[0].min() for tree in trees]
        nearest = int(np.argmin(distances))
        if distances[nearest] > 30.0 and nearest == int(len(sides) == 2 and part.startswith("右")):
            if len(piece) < 8:
                continue
            raise ValueError(f"{part} 存在远离相邻骨的独立骨群，无法配对")
        if len(sides) == 2 and abs(distances[0] - distances[1]) < 1.0:
            raise ValueError(f"{part} 骨群距离两侧过近，无法唯一分侧")
        if side_label and nearest != index:
            raise ValueError(f"{part} 近端侧标与相邻骨干位置冲突")
        assigned[nearest].append(piece)
    for i, (side, pieces) in enumerate(zip(sides, assigned)):
        if not pieces or sum(map(len, pieces)) < 8:
            if i == index:
                raise ValueError(f"{part} 缺少同侧必要骨群 {number}")
            continue
        side[number] = np.concatenate(pieces)


def _whole_limb(labels, sides, ids, opposite, index, matrix, part, shafts):
    """从同侧两骨分别向肩/髋及指/趾追踪；近端侧标必须在请求侧有实际支撑。"""
    proximal, *patella, first, second, distal, middle, tips = ids
    pair = (first, second)
    own = sides[index]
    root = _supported_points(labels, proximal, matrix[:, ::-1], part)
    if root is None:
        raise ValueError(f"{part} 缺少本侧近端长骨")
    _attach(sides, [root], proximal, shafts, matrix, part, index, side_label=True)
    # 另侧肱骨或股骨也参与软组织分界。上段斜置时，不能沿用肘/膝附近的固定分界。
    other = None
    if opposite:
        other = _supported_points(labels, opposite[0], matrix[:, ::-1], part)
        if other is not None and len(sides) == 2:
            _attach(sides, [other], opposite[0], shafts, matrix, part, 1 - index, side_label=True)
    # 只有关节附近的一点肱骨/股骨或短段双骨时，不能充当整肢检查。
    for n in (proximal, *pair):
        xyz = own[n] @ matrix.T
        axis = np.linalg.eigh(np.cov(xyz.T))[1][:, -1]
        if np.ptp(xyz @ axis) < 80:
            raise ValueError(f"{part} 长骨仅覆盖局部，无法确认整肢")
    if patella:
        n = patella[0]
        groups = _nearby_groups(labels, n, matrix, part, anchors=shafts if len(sides) == 2 else None)
        _attach(sides, groups, n, shafts, matrix, part, index)
    anchors = shafts
    for number, prior in ((middle, distal), (tips, middle)):
        # 对侧中间一组漏标时，仍用该侧上次已确认的骨段作分界证据。
        anchors = [side.get(prior, previous) for side, previous in zip(sides, anchors)]
        groups = _nearby_groups(labels, number, matrix, part, anchors=anchors if len(sides) == 2 else None)
        _attach(sides, groups, number, anchors, matrix, part, index)
    return other if len(sides) == 1 else None


def _joint_selection(side, ids, matrix, part):
    """从腕/跗骨最靠近骨干的边缘向近端截取 50 mm。上举时方向仍指向肘侧。"""
    first, second, distal = ids
    xyz = [side[n] @ matrix.T for n in ids]
    axis = joint_proximal_axis(*xyz, part)
    limit = np.max(xyz[2] @ axis) + 50.0
    selected = [side[distal]]
    for number, bone in zip((first, second), xyz):
        local = side[number][bone @ axis <= limit + 1e-6]
        if len(local) < 8:
            raise ValueError(f"{part} 关节附近缺少必要骨段")
        selected.append(local)
    return np.concatenate(selected)


def _legacy_elbow_sides(labels, number, source, matrix, part):
    """兼容旧测试缓存中的单类肘周标签，生产配置不再引用该标签。"""
    foreground = np.argwhere(labels == number)
    if len(foreground) < 8:
        raise ValueError(f"{part} 缺少必要的肘周骨群")
    ct_pair = ct_limb_pair(source, foreground, matrix, part, elbow_contact=True)
    if ct_pair is not None:
        axis, boundary = _divider(*ct_pair, matrix, labels.shape, part)
        by_side = [[], []]
        for piece in _bone_components(foreground, min_extra_voxels=1):
            left = piece @ matrix[0] >= boundary[piece[:, axis]]
            if left.any() and not left.all():
                raise ValueError(f"{part} 肘周骨块跨过两套体表，无法可靠分侧")
            by_side[int(not left.any())].append(piece)
        groups = [np.concatenate(items) for items in by_side if items]
    else:
        groups = _nearby_groups(labels, number, matrix, part, elbow_ct=source)
    minimum = max(8, int(np.ceil(100 / abs(np.linalg.det(matrix)))))
    groups = [p for p in groups if len(p) >= minimum]
    if groups and ct_pair is None:
        groups = elbow_tissue_groups(groups, source, matrix, minimum, part)
    if len(groups) not in (1, 2):
        raise ValueError(f"{part} 无法可靠区分肘周骨群")
    groups.sort(key=lambda p: -(p.mean(0) @ matrix[0]))
    return [{"elbow_bones": p} for p in groups], ct_pair


def _elbow_sides(labels, names, ids, source, matrix, part, label_map):
    """按 958 的同侧肱骨和无侧别尺桡骨组成左右肘关节骨群。

    958 不再输出旧模型的 ``elbow_bones`` 合并标签。肱骨标签提供优先侧别锚点，
    原 CT 体表分界用于补齐无侧别的尺骨和桡骨，也用于拒绝把两套肘周骨混到同一侧。
    返回的字典始终以实际 dataset 标签名保存体素索引，便于后续工作图保留模型编号。
    """
    minimum = max(8, int(np.ceil(100 / abs(np.linalg.det(matrix)))))
    all_names = ("humerus_left", "humerus_right", "ulna", "radius")
    components = {}
    foreground_parts = []
    for name in all_names:
        label_ids = label_map.get(name, [])
        if len(label_ids) != 1 or label_ids[0] <= 0:
            continue
        points = np.argwhere(labels == label_ids[0])
        if len(points) < 8:
            continue
        pieces = [piece for piece in _bone_components(points, min_extra_voxels=minimum)
                  if len(piece) >= minimum and np.all(np.ptp(piece, axis=0))]
        if pieces:
            components[name] = pieces
            foreground_parts.extend(pieces)

    required = [name for name, number in zip(names, ids) if number > 0]
    missing = [name for name in required if name not in components]
    if missing:
        raise ValueError(f"{part} 缺少必要的肘周骨群: {', '.join(missing)}")
    foreground = np.concatenate(foreground_parts)
    ct_pair = ct_limb_pair(source, foreground, matrix, part, elbow_contact=True)

    # 优先用 958 的左右肱骨建立锚点。只有一侧肱骨可见时，允许局部专扫沿请求侧
    # 继续处理，另一侧若在原 CT 中存在则由体表分界补出并排除。
    anchors = []
    for side in ("left", "right"):
        pieces = components.get(f"humerus_{side}")
        anchors.append(np.concatenate(pieces) if pieces else None)
    if anchors[0] is not None and anchors[1] is not None:
        divider = _divider(anchors[0], anchors[1], matrix, labels.shape, part)
    elif ct_pair is not None:
        divider = _divider(*ct_pair, matrix, labels.shape, part)
    else:
        divider = None

    sides = [{}, {}]
    for name, pieces in components.items():
        if name.startswith("humerus_"):
            side = 0 if name.endswith("left") else 1
            sides[side][name] = np.concatenate(pieces)
            continue
        for piece in pieces:
            if divider is not None:
                axis, boundary = divider
                left = piece @ matrix[0] >= boundary[piece[:, axis]]
                if left.any() and not left.all():
                    raise ValueError(f"{part} 肘周骨块跨过两套体表，无法可靠分侧")
                side = int(not left.any())
            else:
                # 没有双侧体表证据时，局部专扫沿用请求侧，避免按患者原点猜侧。
                side = int(part.startswith("右"))
            current = sides[side].get(name)
            sides[side][name] = piece if current is None else np.concatenate((current, piece))

    requested = int(part.startswith("右"))
    if not sides[requested] or any(name not in sides[requested] for name in required):
        raise ValueError(f"{part} 缺少请求侧完整的肘周骨群")
    # 把缺少同侧肱骨的对侧仅作为体表分界种子，不能把它当成可交付的另一肘。
    ordered = [side for side in sides if side]
    return ordered, ct_pair


def prepare_limb_group(raw, segmentation, label_map, part, *, need_mpr, need_vrt, diagnostics=None):
    """返回本侧分割及按需生成的 MPR、VRT 工作图。单侧无侧标时只沿用请求。"""
    _require_shaft_grid(raw, segmentation, part)
    names = LIMB_GROUP_LABELS[part]
    legacy_elbow = part.endswith("肘关节") and "elbow_bones" in label_map and any(
        name not in label_map for name in names
    )
    mapping = ([label_map.get("elbow_bones", [])] if legacy_elbow
               else [label_map.get(name, []) for name in names])
    if any(len(v) != 1 or v[0] <= 0 for v in mapping) or len({v[0] for v in mapping}) != len(mapping):
        raise ValueError(f"{part} 必需骨群的标签值须唯一且互不相同")
    ids = [v[0] for v in mapping]
    labels = sitk.GetArrayViewFromImage(segmentation)
    # 索引按 zyx 排列。距离、切界及患者左右关系只涉及相对坐标，无需加原点。
    matrix = (np.array(raw.GetDirection()).reshape(3, 3) * raw.GetSpacing())[:, ::-1]
    whole = len(ids) > 3
    selection = "model_components"
    ct_pair = None
    other_points = None
    ct_mpr_seeds = None
    source = sitk.GetArrayViewFromImage(raw)
    if part.endswith("肘关节"):
        if legacy_elbow:
            sides, ct_pair = _legacy_elbow_sides(labels, ids[0], source, matrix, part)
        else:
            sides, ct_pair = _elbow_sides(labels, names, ids, source, matrix, part, label_map)
    else:
        first, second, distal = ids[-5:-2] if whole else ids
        pair = (first, second)
        sides, shafts = _paired_sides(labels, pair, matrix, part, source)
        distal_groups = _nearby_groups(labels, distal, matrix, part, anchors=shafts if len(sides) == 2 else None)
        _attach(sides, distal_groups, distal, shafts, matrix, part, int(len(sides) == 2 and part.startswith("右")))
    bilateral = len(sides) == 2
    index = int(bilateral and part.startswith("右"))
    if part.endswith("腕关节"):
        working = _continuous_wrist_labels(labels, sides, index, pair, distal, matrix, part)
        if working is not labels:
            labels = working
            selection = "continuous_wrist_shafts"
    if whole:
        other_part = ("右" if part.startswith("左") else "左") + part[1:]
        opposite = label_map.get(LIMB_GROUP_LABELS[other_part][0], [])
        if opposite and (len(opposite) != 1 or opposite[0] <= 0 or opposite[0] in ids):
            raise ValueError(f"{part} 对侧近端标签无效或重复")
        other_points = _whole_limb(labels, sides, ids, opposite, index, matrix, part, shafts)
    # 分界用完整骨段，避免把关节局部的分界错误外推到其余层面。
    points = [np.concatenate(list(side.values())) for side in sides]
    target = _joint_selection(sides[index], ids, matrix, part) if len(ids) == 3 and not part.endswith("肘关节") else points[index]
    if not bilateral:
        if len(ids) == 3:
            ct_pair = ct_limb_pair(source, points[0], matrix, part)
        right = int(part.startswith("右"))
        if ct_pair is not None:
            axis, boundary = _divider(*ct_pair, matrix, labels.shape, part)
            left = points[0] @ matrix[0] >= boundary[points[0][:, axis]]
            if np.any(left == bool(right)):
                raise ValueError(f"{part} 原 CT 显示双侧肢体，请求侧缺少可靠骨群")
            other_points = ct_pair[1 - right]
            # 两侧均用同一批 CT 取样层作体表种子。仅一侧有模型种子时，
            # 不能把两侧体表在未取样的接触层上全部判给模型所在的一侧。
            ct_mpr_seeds = ct_pair[right]
        if other_points is not None:
            # 对侧 CT 或具名近端骨仅作 MPR 分界种子，禁止纳入工作分割或 VRT。
            points.insert(1 - right, other_points)
            index = right
            bilateral = True
    divider = _divider(*points, matrix, labels.shape, part) if bilateral else None
    selected = np.zeros_like(labels)
    indices = tuple(target.T)
    selected[indices] = labels[indices]
    if len(ids) > 1 and not part.endswith("肘关节"):
        # 两骨的物理距离合适仍可能来自不同肢体。即使只要 VRT，也须核对原片体表。
        _require_common_limb(source, selected, pair, matrix, part)
    if diagnostics is not None:
        side_source = "model_label" if whole else "request_only"
        diagnostics["side_source"] = "bilateral_lps" if bilateral else side_source
        diagnostics["selection"] = selection
    mpr = vrt = None
    if need_mpr:
        seeds = points[index] if ct_mpr_seeds is None else ct_mpr_seeds
        mpr = (
            _split_ct(raw, selected, points[1 - index], matrix, divider, index == 0, own=seeds)
            if bilateral else sitk.Image(raw)
        )
    if need_vrt:
        values = np.full(labels.shape, -1000, dtype=np.result_type(source.dtype, np.int16))
        values[indices] = source[indices]
        vrt = _image(values, raw)
    return _image(selected, raw), mpr, vrt
