"""腹部正式片的保守去床板，原片与定位图继续使用原始 CT。"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def _posterior_limit(hu, labels, dy, dx):
    """逐列保护每层厚实组织与全部非零标签。无可信躯干时不清理该层。"""

    # 在填孔前寻找约 10 mm 的实心区，避免中空床架被视作躯干。
    ry, rx = int(np.ceil(5 / dy)), int(np.ceil(5 / dx))
    core = ndimage.minimum_filter(
        hu > -500, size=(2 * ry + 1, 2 * rx + 1), mode="constant", cval=0,
    )
    present = core.any(axis=0)
    if present.sum() * dx < 100 or core.sum() * dx * dy < 5000:
        return None
    rows = hu.shape[0]
    back = np.where(present, rows - 1 - core[::-1].argmax(axis=0), -1)
    # 补回腐蚀半径，再向周围保护至少 4 mm。两侧不越过躯干后缘前方 40 mm。
    back = ndimage.maximum_filter1d(back, 2 * (rx + int(np.ceil(4 / dx))) + 1)
    floor = np.maximum(back + ry + int(np.ceil(4 / dy)), np.median(back[present]) - 40 / dy)
    marked = labels != 0
    if marked.any():
        last = np.where(marked.any(axis=0), rows - 1 - marked[::-1].argmax(axis=0), -1)
        floor = np.maximum(floor, ndimage.maximum_filter1d(last, 2 * rx + 1) + ry)
    return floor


def abdomen_sampling_image(image: sitk.Image, segmentation: sitk.Image) -> sitk.Image:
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
    if not labels.any():
        return image
    ct = patient_view(raw)
    y = np.arange(ct.shape[1])[:, None]
    counts = np.zeros(ct.shape[1:], dtype=np.int32)
    limits = []
    for slab, mask in zip(ct, labels):
        limit = _posterior_limit(slab, mask, dy, dx)
        limits.append(limit)
        if limit is not None:
            counts += (slab > -500) & (y > limit)
    # 床面应在多数源层的同一物理位置横跨中央。单层末端、外侧肢体不作床板。
    groups, _ = ndimage.label(counts >= 0.6 * len(ct), np.ones((3, 3)))
    table = np.zeros_like(counts, dtype=bool)
    middle = table.shape[1] // 2
    for index, box in enumerate(ndimage.find_objects(groups), 1):
        rows, cols = box
        width = (cols.stop - cols.start) * dx
        if width < 100 or not cols.start <= middle < cols.stop or (rows.stop - rows.start) * dy > width / 2:
            continue
        candidate = groups[box] == index
        if ndimage.distance_transform_edt(np.pad(candidate, 1), sampling=(dy, dx)).max() <= 5:
            table[box] |= candidate
    if not table.any():
        return image
    # 只处理反复确认的坐标，逐层再次应用保护带，接触处允许残留。
    result = raw.copy()
    for slab, limit in zip(patient_view(result), limits):
        if limit is not None:
            slab[table & (y > limit) & (slab > -500)] = -1024
    cleaned = sitk.GetImageFromArray(result)
    cleaned.CopyInformation(image)
    return cleaned
