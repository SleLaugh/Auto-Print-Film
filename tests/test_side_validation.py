"""所有左右部位共用的请求侧冲突保护。"""

import numpy as np
import pytest
import SimpleITK as sitk

from src.anatomy.side_validation import validate_requested_side


@pytest.mark.parametrize(
    ("part", "target", "opposite"),
    [
        ("右肩关节带肱骨", ["humerus_right", "scapula_right"], "humerus_left"),
        ("右肱骨", ["humerus_right"], "humerus_left"),
        ("右股骨", ["femur_right"], "femur_left"),
        ("右膝关节", ["femur_right", "patella", "tibia", "fibula"], "femur_left"),
        ("右全手", ["humerus_right", "ulna", "radius"], "humerus_left"),
        ("右全腿", ["femur_right", "tibia", "fibula"], "femur_left"),
    ],
)
def test_side_label_conflict_fails_before_any_bilateral_output(part, target, opposite):
    seg = np.zeros((30, 30, 30), np.uint8)
    seg[5:20, 8:18, 10:20] = 1
    image = sitk.GetImageFromArray(seg)
    names = {
        name: index + 1
        for index, name in enumerate(dict.fromkeys(target + [opposite]))
    }
    # 把所有目标标签映射到独立 ID，实际体素只属于对侧标签。
    seg.fill(0)
    seg[5:20, 8:18, 10:20] = names[opposite]
    with pytest.raises(ValueError, match="请求侧别与模型标签冲突"):
        validate_requested_side(seg, image, names, part, target)


def test_unlabeled_forearm_uses_reliable_humerus_side_anchor():
    seg = np.zeros((30, 30, 30), np.uint8)
    seg[5:20, 8:18, 10:20] = 1
    image = sitk.GetImageFromArray(seg)
    labels = {"ulna": [3], "radius": [4], "humerus_left": [1], "humerus_right": [2]}
    with pytest.raises(ValueError, match="请求侧别与模型标签冲突"):
        validate_requested_side(seg, image, labels, "右尺桡骨", ["ulna", "radius"])


def test_requested_side_label_is_accepted_when_present():
    seg = np.zeros((30, 30, 30), np.uint8)
    seg[5:20, 8:18, 10:20] = 1
    image = sitk.GetImageFromArray(seg)
    labels = {"humerus_left": [1], "humerus_right": [2]}
    evidence = validate_requested_side(seg, image, labels, "左肱骨", ["humerus_left"])
    assert evidence["humerus"]["left"] > 0
