"""腹部正式片仅尝试清除多层证据充分、远离人体的床板。"""

import numpy as np
import pytest
import SimpleITK as sitk

from src.reconstruction.abdomen_table import abdomen_sampling_image


def _scan():
    a = np.full((24, 224, 300), -1024, dtype=np.int16)
    a[:, 32:146, 50:250] = 35
    a[:, 185:188, 20:280] = 420
    labels = np.zeros_like(a, dtype=np.uint8)
    labels[:, 50:110, 100:200] = 1
    return a, labels


@pytest.mark.parametrize("mode", ["normal", "flip", "swap"])
def test_only_confirmed_table_pixels_change_on_sampling_copy(mode):
    a, labels = _scan()
    a[:, 12:15, 20:280] = 420  # 前侧线状物
    a[2, 145:185, 70:120] = 30  # 局部身体贴床，保留接触带
    labels[3, 186, 180] = 2
    original = a.copy()
    raw, seg = (sitk.GetImageFromArray(v) for v in (a, labels))
    if mode == "flip":
        raw, seg = (sitk.Flip(v, [True, True, False]) for v in (raw, seg))
    if mode == "swap":
        raw, seg = (sitk.PermuteAxes(v, [1, 0, 2]) for v in (raw, seg))
    result = abdomen_sampling_image(raw, seg)
    assert result.IsSameImageGeometryAs(raw)
    assert result.GetPixelID() == raw.GetPixelID()
    if mode == "flip":
        result, raw = (sitk.Flip(v, [True, True, False]) for v in (result, raw))
    if mode == "swap":
        result, raw = (sitk.PermuteAxes(v, [1, 0, 2]) for v in (result, raw))
    cleaned = sitk.GetArrayFromImage(result)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(raw), original)
    assert np.all(cleaned[4:, 185:188, 20:280] <= -1000)
    assert cleaned[2, 186, 90] == cleaned[3, 186, 180] == 420
    np.testing.assert_array_equal(cleaned[:, :185], original[:, :185])


@pytest.mark.parametrize("case", ["moving", "thick", "short", "no_body", "near", "no_labels"])
def test_skip_uncertain_posterior_objects(case):
    a, labels = _scan()
    a[:, 185:188] = -1024
    if case == "moving":
        for z, layer in enumerate(a):
            layer[165 + z:168 + z, 20:280] = 420
    if case == "thick":
        a[:, 180:204, 20:280] = 420
    if case == "short":
        a[:, 185:188, 175:220] = 420
    if case == "near":
        a[:, 147:150, 60:240] = 420
    if case in ("no_body", "no_labels"):
        a[:, 185:188, 20:280] = 420
        if case == "no_body":
            a[:, 32:146] = -1024
        else:
            labels.fill(0)
    image = sitk.GetImageFromArray(a)
    assert abdomen_sampling_image(image, sitk.GetImageFromArray(labels)) is image
