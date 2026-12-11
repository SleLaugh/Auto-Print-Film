"""用旋转存储轴与两侧不同的解剖轴核对定位底图、空间标签和切面交线。"""

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk

from src.stages.stage_reconstruction import ReconstructionStage


def xyz(values):
    return dict(zip("xyz", values))


@pytest.mark.parametrize("patient_shoulder", [False, True])
@pytest.mark.parametrize("angle,reference_x,tilt", [(-30, 5.3, 0), (40, -4.7, 13)])
@pytest.mark.parametrize("plane,stack_plane,horizontal,vertical", [
    ("矢状位", "横状位", (0, 1, 0), (0, 0, -1)),
    ("冠状位", "横状位", (1, 0, 0), (0, 0, -1)),
    ("横状位", "冠状位", (1, 0, 0), (0, 1, 0)),
])
def test_localizer_samples_requested_anatomical_plane_and_true_intersection(
        angle, reference_x, tilt, plane, stack_plane, horizontal, vertical, patient_shoulder):
    # 源体的 x/y/z 体素轴分别沿患者头/左/后。三个方向采用不同灰度斜率，
    # 使错误选侧、行列交换、二维镜像均会改变实际采样值。
    k, j, i = np.indices((25, 33, 29))
    image = sitk.GetImageFromArray((100 * (j - 16) + 20 * (k - 12) + i - 14).astype("float32"))
    image.SetOrigin((-16, -24, -14))
    image.SetSpacing((1, 1, 2))
    image.SetDirection((0, 1, 0, 0, 0, 1, 1, 0, 0))
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    axes = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    axes = axes @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    reference = np.array([reference_x, 0.4, 2.3])
    stack_normal = np.array([0.1, 0.23, 1] if stack_plane == "横状位" else [0.1, 1, 0.23]) @ axes
    stack_normal /= np.linalg.norm(stack_normal)
    plan = {
        "plane": stack_plane, "slice_type": "MPR", "localizer_plane": plane,
        "display_anatomical_frame": {
            "origin": xyz([reference_x + 1, -2, 1]),
            **dict(zip(("left_right_axis", "anterior_posterior_axis", "superior_inferior_axis"),
                       map(xyz, axes))),
        },
        "localizer_reference": xyz(reference),
        "slices": [{"center": xyz(reference + [0, 0, 1]), "normal": xyz(stack_normal)}],
    }
    if patient_shoulder:
        plan["slice_part"] = "右肩关节带肱骨"
    render = ReconstructionStage._build_plan_localizer_render(image, plan)
    background = render.background_image
    iop = np.fromstring(background.GetMetaData("0020|0037"), sep="\\").reshape(2, 3)
    origin = np.fromstring(background.GetMetaData("0020|0032"), sep="\\")
    expected = np.array([horizontal, vertical])
    if not (patient_shoulder and plane == "冠状位" and stack_plane == "横状位"):
        expected = expected @ axes
    np.testing.assert_allclose(iop, expected, atol=1e-8)
    plane_normal = np.cross(*iop)
    assert (origin - reference) @ plane_normal == pytest.approx(0, abs=1e-8)

    pixels = sitk.GetArrayFromImage(background)
    rows, cols = np.indices(pixels.shape)
    sx, sy = background.GetSpacing()
    physical = origin + cols[..., None] * sx * iop[0] + rows[..., None] * sy * iop[1]
    # 用同一 DICOM 首像素和 IOP 独立计算每个像素的源 LPS 与预期线性灰度。
    inside = (np.abs(physical) < [15, 11, 13]).all(axis=-1)
    assert inside.sum() > 200
    np.testing.assert_allclose(pixels[inside], physical[inside] @ [100, 10, 1], atol=1e-4)
    line_pixels = physical[render.line_alpha > 0.5]
    assert len(line_pixels) > 15
    assert np.abs((line_pixels - reference - [0, 0, 1]) @ stack_normal).max() < max(sx, sy)


def test_localizer_field_covers_actual_plane_through_selected_side():
    # 斜切方盒时，偏右选层只截出一个窄条；整盒投影会带入宽阔的无源区。
    ct = sitk.Image(21, 21, 11, sitk.sitkFloat32)
    q = 1 / np.sqrt(2)
    frame = {
        "origin": xyz([16, 16, 5]),
        "left_right_axis": xyz([q, q, 0]), "anterior_posterior_axis": xyz([-q, q, 0]),
        "superior_inferior_axis": xyz([0, 0, 1]),
    }
    plan = {
        "plane": "横状位", "localizer_plane": "矢状位", "display_anatomical_frame": frame,
        "slices": [{"center": xyz([15, 15, 6]), "normal": xyz([0, 0, 1])}],
    }
    out = ReconstructionStage._build_plan_localizer_render(ct, plan)
    image = out.background_image
    width, height = image.GetSize()
    sx, sy = image.GetSpacing()
    # 缺参考点时，使用已经选侧的关节中心 (16,16,5)。x+y=32 与源图
    # 首末像素相交于 (20,12) 和 (12,20)，头脚两端正好为 z=10、0。
    origin = np.fromstring(image.GetMetaData("0020|0032"), sep="\\")
    np.testing.assert_allclose(origin, (20, 12, 10), atol=1e-8)
    assert (width - 1) * sx == pytest.approx(np.sqrt(128))
    assert (height - 1) * sy == pytest.approx(10)
    np.testing.assert_allclose(out.line_alpha[4], 1)


def test_thick_oblique_localizer_samples_nonlinear_ct_directly_on_final_grid():
    # z 每隔 4 mm 在 0/1000 HU 之间交替；先取斜面再细化会抹去峰值。
    k = np.indices((12, 21, 31))[0]
    ct = sitk.GetImageFromArray(((k % 2) * 1000).astype("float32"))
    ct.SetSpacing((1, 1, 4))
    c, s = np.cos(np.radians(8)), np.sin(np.radians(8))
    center = xyz([15, 10, 22])
    plan = {
        "plane": "横状位", "localizer_plane": "矢状位",
        "display_anatomical_frame": {
            "origin": center, "left_right_axis": xyz([c, 0, -s]),
            "anterior_posterior_axis": xyz([0, 1, 0]), "superior_inferior_axis": xyz([s, 0, c]),
        },
        "slices": [{"center": center, "normal": xyz([s, 0, c])}],
    }
    image = ReconstructionStage._build_plan_localizer_render(ct, plan).background_image
    sx, sy = image.GetSpacing()
    assert sx == pytest.approx(1)
    assert sy <= 1
    # 首末像素分别在 z=44/0 的源边界；每行从对应源层线性插值。
    rows = image.GetSize()[1]
    assert sy * (rows - 1) == pytest.approx(44 / c)
    indices_z = (44 - sy * np.arange(rows) * c) / 4
    expect = np.interp(indices_z, np.arange(12), (np.arange(12) % 2) * 1000)
    np.testing.assert_allclose(sitk.GetArrayFromImage(image)[:, 10], expect, atol=1e-4)


@pytest.mark.parametrize("slice_part,joint_x", [("右膝关节", 5), ("左膝关节", 25)])
def test_coronal_knee_localizer_centers_joint_and_covers_axial_stack(slice_part, joint_x):
    ct = sitk.Image(31, 21, 21, sitk.sitkFloat32)
    plan = {
        "plane": "横状位", "localizer_plane": "冠状位",
        "slice_part": slice_part, "slice_type": "MPR",
        "localizer_reference": xyz([joint_x + 1, 13, 11]),
        "display_anatomical_frame": {
            "origin": xyz([joint_x, 10, 6]), "left_right_axis": xyz([1, 0, 0]),
            "anterior_posterior_axis": xyz([0, 1, 0]), "superior_inferior_axis": xyz([0, 0, 1]),
        },
        "slices": [{"center": xyz([joint_x, 10, z]), "normal": xyz([0, 0, 1])}
                   for z in (0, 6, 20)],
    }
    render = ReconstructionStage._build_plan_localizer_render(ct, plan)
    image = render.background_image
    ipp = np.fromstring(image.GetMetaData("0020|0032"), sep=chr(92))
    axes = np.fromstring(image.GetMetaData("0020|0037"), sep=chr(92)).reshape(2, 3)
    half_extent = (np.array(image.GetSize()) - 1) * np.array(image.GetSpacing()) / 2
    np.testing.assert_allclose(ipp + half_extent @ axes, [joint_x, 13, 6])
    assert half_extent[0] == pytest.approx(15)
    assert image.GetSpacing() == pytest.approx((1, 1))
    for z in (0, 6, 20):
        row = int(round(ipp[2] - z))
        assert 0 <= row < image.GetHeight()
        assert render.line_alpha[row, image.GetWidth() // 2] > 0.9


@pytest.mark.parametrize("part,plane,expected_center", [
    ("左膝关节", "矢状位", (6, 17, 4)),
    ("右膝关节", "冠状位", (5, 8, 4)),
    ("肺部", "冠状位", (15, 8, 10)),
    ("颈椎", "矢状位", (6, 10, 10)),
])
def test_localizer_center_depends_on_part_even_with_same_anatomical_display_frame(
    tmp_path, part, plane, expected_center,
):
    image = sitk.Image(31, 21, 21, sitk.sitkFloat32)
    joint = [5, 17, 4]
    plan = {
        "plan_id": "偏心目标", "slice_part": part, "slice_type": "MPR",
        "plane": "横状位", "geometry_type": "plane_stack", "localizer_plane": plane,
        "display_anatomical_frame": {
            "origin": xyz(joint), "left_right_axis": xyz([1, 0, 0]),
            "anterior_posterior_axis": xyz([0, 1, 0]), "superior_inferior_axis": xyz([0, 0, 1]),
        },
        "localizer_reference": xyz([6, 8, 9]),
        "window_presets": ["骨窗"], "slice_spacing": 5, "slice_thickness": 1,
        "extent_mm": {"width": 10, "height": 10},
        "output_spacing_mm": {"x": 1, "y": 1, "z": 5},
        "slices": [
            {"index": n, "center": xyz([5, 17, z]), "normal": xyz([0, 0, 1]),
             "row_dir": xyz([1, 0, 0]), "col_dir": xyz([0, 1, 0])}
            for n, z in enumerate((0, 10, 20), 1)
        ],
    }
    ReconstructionStage({"parallel": False})._execute_plan(image, plan, tmp_path, "1.2.3", {})
    ds = pydicom.dcmread(next(tmp_path.rglob("Localizer.dcm")))
    iop = np.array(ds.ImageOrientationPatient).reshape(2, 3)
    half_span = (np.array([ds.Columns, ds.Rows]) - 1) * ds.PixelSpacing[::-1] / 2
    # 派生显示坐标相对 frame.origin；换回源坐标后独立验证参考面的深度和画框中心。
    center = np.array(joint) + ds.ImagePositionPatient + half_span @ iop
    np.testing.assert_allclose(center, expected_center)
    edges = "H/P/F/A" if plane == "矢状位" else "H/L/F/R"
    assert f"Stored pixel edges (top/right/bottom/left): {edges}" in ds.DerivationDescription


def test_limb_canvas_extends_along_strongest_display_axis_for_outside_plane():
    ct = sitk.Image(21, 21, 21, sitk.sitkFloat32)
    frame = {
        "origin": xyz([5, 10, 4]), "left_right_axis": xyz([1, 0, 0]),
        "anterior_posterior_axis": xyz([0, 1, 0]), "superior_inferior_axis": xyz([0, 0, 1]),
    }
    plan = {
        "plane": "横状位", "localizer_plane": "冠状位", "slice_part": "右膝关节",
        "display_anatomical_frame": frame,
        "slices": [
            {"center": xyz([19, 10, 4]), "normal": xyz([1, 0, 0.1])},
            {"center": xyz([5, 11, 4]), "normal": xyz([0, 1, 0.0001])},
        ],
    }
    render = ReconstructionStage._build_plan_localizer_render(ct, plan)
    image = render.background_image
    assert image.GetSize() == (29, 21)
    origin = np.fromstring(image.GetMetaData("0020|0032"), sep=chr(92))
    np.testing.assert_allclose(origin, [-9, 10, 14])
    # 第一层在画面中央行经过 x=19；第二层与冠状面几乎平行，交线远在源视野外。
    assert render.line_alpha[10, 28] > 0.9


def test_source_display_shoulder_uses_same_patient_coronal_pixels_and_intersections():
    k, j, i = np.indices((21, 31, 35))
    image = sitk.GetImageFromArray((i + 10*j + 100*k).astype(np.float32))
    c, s = np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25))
    image.SetDirection((c, -s, 0, s, c, 0, 0, 0, 1))
    origin = np.array(image.TransformIndexToPhysicalPoint((17, 15, 10)))
    reference = origin + [0, 2, 0]
    plan = {"slice_part": "右肩关节带肱骨", "plane": "横状位", "slice_type": "MPR",
            "localizer_plane": "冠状位", "localizer_reference": xyz(reference),
            "slices": [{"center": xyz(origin), "normal": xyz([0, 0, 1])}]}
    source = ReconstructionStage._build_plan_localizer_render(image, plan)
    frame = {"origin": xyz(origin), **dict(zip(
        ("left_right_axis", "anterior_posterior_axis", "superior_inferior_axis"), map(xyz, np.eye(3))))}
    anatomical = ReconstructionStage._build_plan_localizer_render(image, dict(plan, display_anatomical_frame=frame))
    expected = source.background_image
    iop = np.fromstring(expected.GetMetaData("0020|0037"), sep=chr(92))
    np.testing.assert_allclose(iop, [1, 0, 0, 0, 0, -1], atol=1e-8)
    ipp = np.fromstring(expected.GetMetaData("0020|0032"), sep=chr(92))
    assert ipp[1] == pytest.approx(reference[1])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(expected), sitk.GetArrayFromImage(anatomical.background_image))
    np.testing.assert_array_equal(source.line_alpha, anatomical.line_alpha)
