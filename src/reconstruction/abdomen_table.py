"""保留旧腹部去床板入口，实际实现位于通用去床模块。"""

import SimpleITK as sitk

from .table_removal import table_sampling_image


def abdomen_sampling_image(image: sitk.Image, segmentation: sitk.Image) -> sitk.Image:
    """兼容旧调用方的腹部 CT 去床板函数。"""

    return table_sampling_image(image, segmentation)


__all__ = ["abdomen_sampling_image"]
