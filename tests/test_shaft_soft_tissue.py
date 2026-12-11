"""独立长骨与成对长骨的同侧体表清理。"""

import numpy as np
import pytest
import SimpleITK as sitk


def _clean(raw, seg, *, permute=False, part="右尺桡骨"):
    from src.anatomy.shaft_soft_tissue import clean_shaft_ct

    images = [sitk.GetImageFromArray(a) for a in (raw, seg)]
    for image in images:
        image.SetDirection((-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0))
        image.SetSpacing((1.0, 1.0, 1.2))
    if permute:
        images = [sitk.PermuteAxes(image, [2, 0, 1]) for image in images]
    ct, details = clean_shaft_ct(*images, part_name=part)
    assert ct.GetDirection() == images[0].GetDirection()
    assert details["method"]
    return sitk.GetArrayFromImage(sitk.PermuteAxes(ct, [1, 2, 0]) if permute else ct)


@pytest.mark.parametrize("permute", [False, True])
def test_horizontal_forearm_touching_torso_preserves_both_bones_and_skin(permute):
    z, y, x = np.ogrid[:170, :260, :100]
    arm = ((z - 51) / 21) ** 2 + ((y - 85) / 31) ** 2 <= 1
    torso = ((z - 124) / 57) ** 2 + ((y - 94) / 83) ** 2 <= 1
    inside = np.broadcast_to(arm | torso, (170, 260, 100))
    raw = np.where(inside, 38, -1000).astype(np.int16)
    raw[:, 235:238] = 300
    seg = np.zeros_like(raw, np.uint8)
    seg[47:54, 65:75, 2:96] = 1
    seg[48:56, 93:102, 2:96] = 2
    seg[:, :, 44:55] = 0
    raw[seg == 1] = 770
    raw[seg == 2] = 820
    ct = _clean(raw, seg, permute=permute)
    np.testing.assert_array_equal(ct[seg != 0], raw[seg != 0])
    # 两骨之间、紧靠皮肤的肌肉和无标签层均保原始 HU。
    np.testing.assert_array_equal(ct[50, 58:113, 5:93], raw[50, 58:113, 5:93])
    assert np.all(ct[33:63, 85, 5:93] == 38)
    assert np.all(ct[105:145, 40:140, 5:93] == -1000)
    assert np.all(ct[:, 235:238] == -1000)


def test_wide_isolated_elliptic_limb_at_image_edge_keeps_soft_tissue_as_scanned():
    z, y, x = np.ogrid[:90, :100, :95]
    skin = np.broadcast_to(((x - 16) / 46) ** 2 + ((y - 58) / 25) ** 2 <= 1, (90, 100, 95))
    raw = np.where(skin, 33, -1000).astype(np.int16)
    # 分割落在体表偏心位置。另一端的厚软组织及截断皮缘均有扫描支持。
    seg = np.zeros(raw.shape, np.uint8)
    seg[3:87, 49:60, 8:16] = 1
    raw[seg > 0] = 670
    ct = _clean(raw, seg)
    np.testing.assert_array_equal(ct[skin], raw[skin])


def test_thin_contact_at_edge_cannot_leave_alternating_trunk_strips():
    z, y, x = np.ogrid[:60, :92, :120]
    arm = (x - 58) ** 2 + (y - 15) ** 2 < 16**2
    trunk = ((x - 58) / 98) ** 2 + ((y - 85) / 60) ** 2 < 1
    # 胸腹壁延出视野；接触处宽度随层波动，肢体软组织贴近上边界。
    tissue = np.broadcast_to(arm | trunk, (60, 92, 120)).copy()
    for i in range(0, 60, 3):
        tissue[i, 24:29, 47:53] = False
    seg = np.zeros(tissue.shape, np.uint8)
    seg[:, 10:16, 54:62] = 1
    raw = np.where(tissue, 46, -1000).astype(np.int16)
    raw[seg > 0] = 750
    ct = _clean(raw, seg)
    assert np.all(ct[:, 71:84, 43:65] == -1000)
    np.testing.assert_array_equal(ct[:, 4:16, 52:64], raw[:, 4:16, 52:64])


@pytest.mark.parametrize("part", ["右肱骨", "左股骨", "右胫腓骨"])
def test_eccentric_bone_does_not_remove_isolated_thick_posterior_muscles(part):
    z, y, x = np.ogrid[:130, :164, :130]
    thigh = np.broadcast_to(((x - 60) / 49) ** 2 + ((y - 78) / 70) ** 2 <= 1, (130, 164, 130))
    raw = np.where(thigh, 34, -1000).astype(np.int16)
    seg = np.zeros(raw.shape, np.uint8)
    seg[3:127, 31:46, 42:54] = 1
    raw[seg > 0] = 820
    ct = _clean(raw, seg, part=part)
    np.testing.assert_array_equal(ct[thigh], raw[thigh])


def test_wrist_skin_continues_when_only_eccentric_bone_tip_is_labeled():
    # 腕端的标签迅速变小，但原 CT 仍连续显示完整的软组织轮廓。
    _, y, x = np.ogrid[:120, :100, :90]
    tissue = np.broadcast_to(((x - 42) / 25) ** 2 + ((y - 48) / 36) ** 2 <= 1, (120, 100, 90))
    raw = np.where(tissue, 42, -1000).astype(np.int16)
    seg = np.zeros(raw.shape, np.uint8)
    seg[3:101, 39:51, 36:46] = 1
    seg[101:114, 73:78, 38:44] = 1
    raw[seg > 0] = 670
    ct = _clean(raw, seg)
    np.testing.assert_array_equal(ct[98:114], raw[98:114])


@pytest.mark.parametrize("part", ["左肱骨", "右尺桡骨", "右股骨", "左胫腓骨"])
def test_oblique_touching_torso_is_voxel_identical_after_storage_flip_or_permutation(part):
    from src.anatomy.shaft_soft_tissue import clean_shaft_ct

    # 体表接触位置随层移动。偶数层和半体素骨中心能暴露传播起层及射线舍入依赖。
    z, y, x = np.ogrid[:68, :120, :114]
    arm = (x - 44 - z // 9) ** 2 + (y - 23) ** 2 <= 19**2
    trunk = ((x - 57) / 53) ** 2 + ((y - 77 - z % 3) / 39) ** 2 <= 1
    seg = np.zeros(arm.shape, np.uint8)
    seg[2:66, 19:27, 41:49] = 1
    raw = np.where(arm | trunk, 240, -1000).astype(np.int16)
    raw[seg > 0] = 790
    images = [sitk.GetImageFromArray(data) for data in (raw, seg)]
    for image in images:
        image.SetSpacing((0.82, 1.1, 1.4))
        image.SetOrigin((11.2, -3.5, 18.4))
        image.SetDirection((0.96, -0.28, 0.0, 0.28, 0.96, 0.0, 0.0, 0.0, 1.0))
    reference, _ = clean_shaft_ct(*images, part_name=part)
    for orientation in ("RAI", "PSL", "ASR"):
        sources = [sitk.DICOMOrient(image, orientation) for image in images]
        ct, _ = clean_shaft_ct(*sources, part_name=part)
        assert ct.GetOrigin() == sources[0].GetOrigin()
        assert ct.GetDirection() == sources[0].GetDirection()
        assert ct.GetSpacing() == sources[0].GetSpacing()
        assert ct.GetSize() == sources[0].GetSize()
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(sitk.DICOMOrient(ct, "LPS")),
            sitk.GetArrayViewFromImage(reference),
        )
