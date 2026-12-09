import numpy as np
import pytest
import SimpleITK as sitk

from src.anatomy.knee_preparation import clean_knee_ct, estimate_knee_frame


def phantom():
    z, y, x = np.ogrid[:80, :76, :104]
    center_x = 30.0 + 0.12 * z
    body = ((x - center_x) / 18) ** 2 + ((y - 36) / 21) ** 2 < 1
    contralateral = (x - 84) ** 2 + (y - 36) ** 2 < 15**2
    seg = np.zeros(body.shape, np.uint8)
    shaft = (x - center_x) ** 2 + (y - 36) ** 2 < 7**2
    seg[shaft & (z > 38)] = 1
    seg[shaft & (z < 37)] = 4
    seg[((x - center_x - 6)**2 + (y - 23)**2 + (z - 43)**2) < 5**2] = 3
    raw = np.where(body | contralateral, 40, -1000).astype(np.int16)
    raw[seg != 0] = 650
    raw[:, 66:69] = 480
    raw[:, 35, 45] = 2800
    return raw, seg, body, contralateral


def test_cleaning_preserves_full_target_original_hu_and_geometry_in_permuted_storage():
    raw, seg, body, opposite = phantom()
    image = sitk.DICOMOrient(sitk.GetImageFromArray(raw), 'PIR')
    mask = sitk.DICOMOrient(sitk.GetImageFromArray(seg), 'PIR')
    cleaned, stats = clean_knee_ct(image, mask)
    assert cleaned.IsSameImageGeometryAs(image)
    array = sitk.GetArrayFromImage(sitk.DICOMOrient(cleaned, 'LPS'))
    np.testing.assert_array_equal(array[body], raw[body])
    assert np.all(array[:, opposite[0]] == -1000)
    assert np.all(array[:, 66:69] == -1000)
    assert np.all(array[:, 35, 45] == 2800)
    assert stats['removed_voxels_above_air_threshold'] > 1000


def test_pose_uses_patient_space_bone_landmarks():
    _, seg, _, _ = phantom()
    mask = sitk.DICOMOrient(sitk.GetImageFromArray(seg), 'PIR')
    mask.SetOrigin(np.array(mask.GetOrigin()) + [20, 75, -900])
    a = sitk.GetArrayFromImage(mask)
    labels = {n: np.argwhere(a == v) for n, v in [('femur_left', 1), ('patella', 3), ('tibia', 4)]}
    geometry, diagnostics = estimate_knee_frame(a > 0, mask, labels)
    frame = geometry.global_frame
    axes = np.array([list(v.to_dict().values()) for v in (
        frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis)])
    assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-6)
    assert np.linalg.det(axes) == pytest.approx(1)
    assert axes[2, 0] > .05
    assert axes[1, 0] < -.2
    assert frame.method == "knee_patella_femorotibial"
    assert diagnostics["patella_to_femur_transverse_mm"] > 8


@pytest.mark.parametrize("patella", ["missing", "fragment", "outside", "overlap"])
def test_unusable_patella_uses_oblique_distal_condylar_width(patella):
    # 左右宽、前后窄的股骨远端随患者物理图像方向旋转 50°。
    z, y, x = np.ogrid[:64, :48, :64]
    seg = np.zeros((64, 48, 64), np.uint8)
    condyles = ((x - 32) / 18) ** 2 + ((y - 24) / 7) ** 2 <= 1
    shaft = (x - 32) ** 2 + (y - 24) ** 2 <= 6**2
    seg[condyles & (z >= 29) & (z < 45)] = 1
    seg[shaft & (z >= 45)] = 1
    seg[shaft & (z <= 26)] = 4
    theta = np.deg2rad(50)
    c, s = np.cos(theta), np.sin(theta)
    direction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    image = sitk.GetImageFromArray(seg)
    image.SetDirection(direction.ravel())
    mask = sitk.DICOMOrient(image, "PIR")
    seg = sitk.GetArrayFromImage(mask)
    labels = {"femur_left": np.argwhere(seg == 1), "tibia": np.argwhere(seg == 4)}
    if patella == "fragment":
        labels["patella"] = labels["femur_left"][:4]
    elif patella == "outside":
        labels["patella"] = labels["tibia"]
    elif patella == "overlap":
        labels["patella"] = labels["femur_left"]

    geometry, diagnostics = estimate_knee_frame(seg != 0, mask, labels)
    frame = geometry.global_frame
    assert frame.method == "knee_femorotibial_condylar"
    axes = [list(axis.to_dict().values()) for axis in (
        frame.left_right_axis, frame.anterior_posterior_axis, frame.superior_inferior_axis)]
    np.testing.assert_allclose(axes, direction.T, atol=1e-5)
    center_index = image.TransformPhysicalPointToContinuousIndex(tuple(frame.origin.to_dict().values()))
    np.testing.assert_allclose(center_index[:2], [32, 24], atol=1e-5)
    assert 29 <= center_index[2] <= 40
    assert diagnostics["fallback_reason"]
    assert frame.confidence < 1.0


def test_round_femoral_section_uses_projected_lps_posterior():
    _, seg, _, _ = phantom()
    seg[seg == 3] = 0
    image = sitk.GetImageFromArray(seg)
    # 绕 LR 轴旋转，检验患者后向确实投影到垂直于股胫轴的平面。
    c, s = np.cos(0.22), np.sin(0.22)
    image.SetDirection((1, 0, 0, 0, c, -s, 0, s, c))
    labels = {"femur_left": np.argwhere(seg == 1), "tibia": np.argwhere(seg == 4)}
    geometry, diagnostics = estimate_knee_frame(seg != 0, image, labels)
    frame = geometry.global_frame
    assert frame.method == "knee_femorotibial_patient_posterior"
    si = np.array(list(frame.superior_inferior_axis.to_dict().values()))
    ap = np.array(list(frame.anterior_posterior_axis.to_dict().values()))
    assert abs(ap @ si) < 1e-6
    assert ap[1] > 0.95
    assert abs(ap[2]) > 0.15
    assert diagnostics["fallback_reason"]
    assert diagnostics["patella_center_lps"] is None
    assert frame.warnings


@pytest.mark.parametrize("contact", ["seeded", "unseeded_both", "unseeded_other"])
def test_bilateral_skin_contact_is_reported_with_runtime_label_ids(contact):
    raw, _, _, _ = phantom()
    z = 47 if contact == "seeded" else 40
    raw[z, 32:39, 35:87] = 32  # 只有这一层的软组织相连。
    full = np.zeros_like(raw, dtype=np.uint8)
    ids = dict(femur_left=[11], femur_right=[12], patella=[13], tibia=[14], fibula=[15])
    for x, fibula_x, femur_id in ((30, 19, 12), (84, 96, 11)):
        full[42:, 32:39, x-3:x+4] = femur_id
        full[:36, 32:39, x-3:x+4] = 14
        full[:36, 36:40, fibula_x-2:fibula_x+2] = 15
        start = 37 if contact == "unseeded_other" and x == 30 else 42
        full[start:48, 24:30, x-2:x+2] = 13
    selected = full.copy()
    selected[:, :, 60:] = 0
    with pytest.raises(ValueError, match='双膝体表连通'):
        clean_knee_ct(*map(sitk.GetImageFromArray, (raw, selected, full)), ids)


def test_without_target_bone_keeps_continuous_tissue_and_attached_high_density_material():
    raw, seg, body, _ = phantom()
    seg[-7:] = 0  # 截断层无骨标注。
    raw[:, 36, 46:56] = 1800
    image, selected = map(sitk.GetImageFromArray, (raw, seg))
    output, diagnostics = clean_knee_ct(image, selected)
    result = sitk.GetArrayFromImage(output)
    np.testing.assert_array_equal(result[body], raw[body])
    assert np.all(result[:, 36, 46:56] == 1800)
    assert diagnostics["unseeded_slices"] >= 7
    assert "保留" in diagnostics["attached_material_policy"]
