"""CT 普通 MPR 正式片的保守去床板，原片与定位图继续使用原始 CT。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
_FILTER_CROP_AREA_RATIO = 0.8


def _posterior_limit(hu, labels, dy, dx):
    """逐列保护每层厚实组织与全部非零标签。无可信躯干时不清理该层。"""

    # 在填孔前寻找约 10 mm 的实心区，避免中空床架被视作躯干。
    ry, rx = int(np.ceil(5 / dy)), int(np.ceil(5 / dx))
    positive = hu > -500
    rows, cols = hu.shape
    active_rows = positive.any(axis=1)
    active_cols = positive.any(axis=0)
    if not active_rows.any() or not active_cols.any():
        return None

    # 体表通常只占视野的一部分。包络明显较小时限制滤波范围，mode=constant
    # 使裁剪边界外仍按原算法视为空气。接近满幅时保留整层路径，避免包络扫描抵消收益。
    row_indices = np.flatnonzero(active_rows)
    col_indices = np.flatnonzero(active_cols)
    row_start, row_stop = row_indices[0], row_indices[-1] + 1
    col_start, col_stop = col_indices[0], col_indices[-1] + 1
    use_crop = (
        (row_stop - row_start) * (col_stop - col_start)
        < positive.size * _FILTER_CROP_AREA_RATIO
    )
    if use_crop:
        core = ndimage.minimum_filter(
            positive[row_start:row_stop, col_start:col_stop],
            size=(2 * ry + 1, 2 * rx + 1), mode="constant", cval=0,
        )
        present = np.zeros(cols, dtype=bool)
        local_present = core.any(axis=0)
        present[col_start:col_stop] = local_present
        core_area = core.sum()
        back = np.full(cols, -1, dtype=np.int64)
        present_columns = np.flatnonzero(local_present)
        back[col_start + present_columns] = (
            row_stop - 1 - core[::-1][:, present_columns].argmax(axis=0)
        )
    else:
        core = ndimage.minimum_filter(
            positive, size=(2 * ry + 1, 2 * rx + 1), mode="constant", cval=0,
        )
        present = core.any(axis=0)
        core_area = core.sum()
        present_columns = np.flatnonzero(present)
        back = np.full(cols, -1, dtype=np.int64)
        back[present_columns] = rows - 1 - core[::-1][:, present_columns].argmax(axis=0)
    if present.sum() * dx < 100 or core_area * dx * dy < 5000:
        return None
    # 补回腐蚀半径，再向周围保护至少 4 mm。两侧不越过躯干后缘前方 40 mm。
    back = ndimage.maximum_filter1d(back, 2 * (rx + int(np.ceil(4 / dx))) + 1)
    floor = np.maximum(back + ry + int(np.ceil(4 / dy)), np.median(back[present]) - 40 / dy)
    marked = labels != 0
    marked_cols = marked.any(axis=0)
    if marked_cols.any():
        marked_columns = np.flatnonzero(marked_cols)
        last = np.full(cols, -1, dtype=np.int64)
        last[marked_columns] = rows - 1 - marked[::-1][:, marked_columns].argmax(axis=0)
        floor = np.maximum(floor, ndimage.maximum_filter1d(last, 2 * rx + 1) + ry)
    return floor


def _wide_central_components(mask, dx):
    """保留本层跨图像中央且宽度达到 100 mm 的连通部分。"""
    center = (mask.shape[1] - 1) / 2
    if not mask[:, int(center)].any():
        return np.zeros_like(mask)

    # 床面通常只占后方的窄带。先裁到当前掩膜包络，避免每层都在整幅视野
    # 上执行连通域标记和 find_objects。局部中心仍使用原图列坐标，输出再放回原网格。
    active_rows = np.flatnonzero(mask.any(axis=1))
    active_cols = np.flatnonzero(mask.any(axis=0))
    row_start, row_stop = active_rows[0], active_rows[-1] + 1
    col_start, col_stop = active_cols[0], active_cols[-1] + 1
    local = mask[row_start:row_stop, col_start:col_stop]
    local_center = center - col_start
    components, count = ndimage.label(local, _EIGHT_CONNECTED)
    wide = np.zeros(count + 1, dtype=bool)
    for number, (_, cols) in enumerate(ndimage.find_objects(components), 1):
        wide[number] = (
            cols.start <= local_center <= cols.stop - 1
            and (cols.stop - cols.start) * dx >= 100
        )
    result = np.zeros_like(mask)
    result[row_start:row_stop, col_start:col_stop] = wide[components]
    return result


def _preserve_contact(confirmed, slab, limit, table, rim, y, dy, dx, threshold):
    """从本层人体保护区沿床面以外的前景追到接触点，保留其左右各 20 mm。"""

    rim_y, rim_x = rim
    touching = slab[rim_y, rim_x] > threshold
    if not touching.any():
        return
    # 只在可能连接到床面的横断带内追踪。排除候选床面，避免沿床横向传播。
    touch_y, touch_x = rim_y[touching], rim_x[touching]
    start = max(0, min(int(limit.min()), int(touch_y.min())))
    stop = int(rim_y.max()) + 1
    band = slice(start, stop)
    foreground = (slab[band] > threshold) & ~table[band]
    seeds = foreground & (y[band] <= limit)
    connected = ndimage.binary_propagation(seeds, structure=_EIGHT_CONNECTED, mask=foreground)
    attached = connected[touch_y - start, touch_x]
    if not attached.any():
        return

    # 在接触点两侧留出 20 mm，前后覆盖薄床面最大直径 10 mm。
    # 仅沿接触的床面扩展，空气隔开的第二根床架仍可清除。
    touch_y, touch_x = touch_y[attached], touch_x[attached]
    ry, rx = int(np.ceil(10 / dy)), int(np.ceil(20 / dx))
    band = slice(max(0, int(touch_y.min()) - ry), min(len(slab), int(touch_y.max()) + ry + 1))
    contact = np.zeros_like(table[band])
    contact[touch_y - band.start, touch_x] = True
    near = ndimage.maximum_filter(contact, size=(2 * ry + 1, 2 * rx + 1), mode="constant")
    bed = table[band] & (slab[band] > threshold)
    adjacent = ndimage.binary_dilation(contact, structure=_EIGHT_CONNECTED) & bed
    protected = ndimage.binary_propagation(adjacent, structure=_EIGHT_CONNECTED, mask=near & bed)
    confirmed[band] &= ~protected


def table_sampling_image(
    image: sitk.Image, segmentation: sitk.Image, *, spine: bool = False,
) -> sitk.Image:
    """只将多层稳定的后方薄床面置为空气，无法可靠区分时直接返回原图。

    保留原物理网格。三状位和所有窗共用一个采样副本，定位图不使用该副本。
    仅处理接近轴向且有足够源层的有符号 CT，允许面内换轴和存储反向。
    """

    raw = sitk.GetArrayViewFromImage(image)
    if (raw.ndim != 3 or len(raw) < 12 or raw.dtype.kind not in "if" or raw.dtype == np.int8
            or image.GetSize() != segmentation.GetSize()):
        return image
    if any(not np.allclose(a, b, rtol=0, atol=1e-5) for a, b in (
        (image.GetSpacing(), segmentation.GetSpacing()), (image.GetOrigin(), segmentation.GetOrigin()),
        (image.GetDirection(), segmentation.GetDirection()),
    )):
        return image
    axes = np.array(image.GetDirection()).reshape(3, 3)
    lr, ap = np.argmax(np.abs(axes[:2]), axis=1)
    if max(lr, ap) > 1 or lr == ap or min(abs(axes[0, lr]), abs(axes[1, ap])) < 0.98:
        return image
    dx, dy = (image.GetSpacing()[k] for k in (lr, ap))
    y_step = int(np.sign(axes[1, ap]))

    def patient_view(volume):
        return (volume if lr == 0 else volume.swapaxes(1, 2))[:, ::y_step]

    labels = patient_view(sitk.GetArrayViewFromImage(segmentation))
    if labels.ndim != 3 or not labels.any():
        return image
    ct = patient_view(raw)
    y = np.arange(ct.shape[1])[:, None]
    counts = np.zeros(ct.shape[1:], dtype=np.int32)
    # 脊柱薄床中段可能因部分容积效应变淡，仍须在同一连通域两侧找到稳定的高密度窄带。
    dense_counts = np.zeros_like(counts) if spine else None
    threshold = -800 if spine else -500
    limits = []
    for slab, mask in zip(ct, labels):
        limit = _posterior_limit(slab, mask, dy, dx)
        limits.append(limit)
        if limit is not None:
            outside = y > limit
            counts += (slab > threshold) & outside
            if dense_counts is not None:
                dense_counts += (slab > -500) & outside
    # 床面应在多数源层的同一物理位置横跨中央。单层末端、外侧肢体不作床板。
    groups, _ = ndimage.label(counts >= 0.6 * len(ct), _EIGHT_CONNECTED)
    table = np.zeros_like(counts, dtype=bool)
    middle = (table.shape[1] - 1) / 2
    for index, box in enumerate(ndimage.find_objects(groups), 1):
        rows, cols = box
        width = (cols.stop - cols.start) * dx
        if width < 100 or not cols.start <= middle <= cols.stop - 1 or (rows.stop - rows.start) * dy > width / 2:
            continue
        candidate = groups[box] == index
        if dense_counts is not None:
            # 中段较淡时，两翼各至少 20 mm 的列在多数层上仍高于 −500 HU。
            strong = (candidate & (dense_counts[box] >= 0.6 * len(ct))).any(axis=0)
            # 以像素格的物理中线分配宽度；奇数列时中央像素两侧各计半列。
            midpoint = table.shape[1] / 2 - cols.start
            left = strong[:int(midpoint)].sum() + (midpoint % 1) * strong[int(midpoint)]
            if min(left, strong.sum() - left) * dx < 20:
                continue
        if ndimage.distance_transform_edt(np.pad(candidate, 1), sampling=(dy, dx)).max() <= 5:
            table[box] |= candidate
    if not table.any():
        return image
    # 在累计候选内按单层 HU 核对连续床面，再应用本层保护带。
    # 保护带可截断可擦范围，但标签覆盖一小段不会切断原片中的连续结构。
    rim = np.nonzero(ndimage.binary_dilation(table, structure=_EIGHT_CONNECTED) & ~table)
    counts.fill(0)
    result = None
    for z, (slab, limit) in enumerate(zip(ct, limits)):
        if limit is not None:
            confirmed = _wide_central_components(table & (slab > threshold), dx) & (y > limit)
            if confirmed.any():
                counts += confirmed
                _preserve_contact(confirmed, slab, limit, table, rim, y, dy, dx, threshold)
                if not confirmed.any():
                    continue
                if result is None:
                    result = raw.copy()
                patient_view(result)[z][confirmed] = -1024
    stable = counts >= 0.6 * len(ct)
    if result is None or not stable.any():
        return image
    # 仅少数层形成完整床面的坐标恢复原值，排除逐层错位短条的偶然相连。
    rejected = (counts > 0) & ~stable
    if rejected.any():
        for cleaned_slab, source_slab in zip(patient_view(result), ct):
            np.copyto(cleaned_slab, source_slab, where=rejected)
    cleaned = sitk.GetImageFromArray(result)
    cleaned.CopyInformation(image)
    return cleaned
