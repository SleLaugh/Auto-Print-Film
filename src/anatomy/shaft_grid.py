"""长骨工作网格。只改变 NumPy 的索引方向，不重采样 CT、标签或体素坐标。"""

import numpy as np
import SimpleITK as sitk


class ShaftGrid:
    """在最接近患者 LPS 的数组视图上计算，输出仍在原始 z、y、x 网格上。"""

    def __init__(self, image):
        orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(
            image.GetDirection()
        )[::-1]
        self.order = tuple(
            next(i for i, axis in enumerate(orientation) if axis in pair)
            for pair in ("SI", "PA", "LR")
        )
        self.steps = tuple(
            1 if orientation[i] == positive else -1 for i, positive in zip(self.order, "SPL")
        )
        self.slices = tuple(slice(None, None, step) for step in self.steps)
        self.shape = np.array(image.GetSize()[::-1])[list(self.order)]

    def view(self, array):
        return array.transpose(self.order)[self.slices]

    def restore(self, array):
        return array[self.slices].transpose(np.argsort(self.order))

    def source_index(self, point):
        index = np.where(np.array(self.steps) < 0, self.shape - 1 - point, point)
        return index[np.argsort(self.order)]

    def relative_matrix(self, matrix):
        """供相对距离和方向使用，翻转产生的常量平移在两点相减时抵消。"""
        return matrix[:, self.order] * self.steps


def on_patient_left(coordinate, boundary):
    """左右中线经过体素中心时统一归左侧，忽略方向余弦及换轴的浮点尾差（毫米）。"""
    return coordinate >= boundary - 1e-7


def superior_axis(matrix):
    """按每个索引步长的 LPS 单位方向，取最接近头脚方向的存储轴。"""
    return int(np.argmax(abs(matrix[2]) / np.linalg.norm(matrix, axis=0)))
