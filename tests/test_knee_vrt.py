import numpy as np
import pytest
import SimpleITK as sitk

from src.models import VRTRenderMode
from src.models.request import PlaneConfig, Request


def config(**kwargs):
    return PlaneConfig.from_dict(dict(
        {"Plane": "横状位", "SliceType": "VRT", "RenderMode": "骨骼灰度", "SliceImageCount": 4},
        **kwargs,
    ))


def test_vrt_round_trip_and_request_validation():
    plane = config()
    assert Request("in", "out", plane_configs=[plane]).validate() == (True, None)
    assert plane.to_dict()["RenderMode"] == "骨骼灰度"
    assert "SliceThickness" not in plane.to_dict()


def test_vrt_ignores_unused_mpr_parameters():
    plane = config(
        SliceThickness=1.0,
        SliceSpacing=1.0,
        WindowPresets=["不存在的窗位"],
    )

    assert Request("in", "out", plane_configs=[plane]).validate() == (True, None)
    assert plane.slice_thickness is None
    assert plane.slice_spacing is None
    assert plane.window_presets == []
    assert plane.requested_slice_thickness == 1.0
    assert plane.requested_slice_spacing == 1.0
    assert "SliceThickness" not in plane.to_dict()
    assert "SliceSpacing" not in plane.to_dict()


@pytest.mark.parametrize("change", [
    {"SliceImageCount": n} for n in (0, -1, 1.5, True, None)
] + [{"RenderMode": "unknown"}])
def test_invalid_vrt_request(change):
    try:
        plane = config(**change)
    except ValueError:
        return
    assert not Request("in", "out", plane_configs=[plane]).validate()[0]


@pytest.mark.parametrize("render_mode", ["__omitted__", None, ""])
def test_vrt_defaults_to_current_supported_render_mode(render_mode):
    payload = {"Plane": "横状位", "SliceType": "VRT", "SliceImageCount": 4}
    if render_mode != "__omitted__":
        payload["RenderMode"] = render_mode

    plane = PlaneConfig.from_dict(payload)

    assert plane.render_mode.value == "骨骼灰度"
    assert plane.to_dict()["RenderMode"] == "骨骼灰度"
    assert Request("in", "out", plane_configs=[plane]).validate() == (True, None)


def test_blank_vrt_render_mode_does_not_abort_mpr_in_same_request():
    request = Request.from_dict({
        "dicom_dir": "in",
        "output_dir": "out",
        "SlicePart": "左肱骨",
        "ScanThickness": 1.0,
        "plane_configs": [
            {
                "Plane": "横状位",
                "SliceType": "MPR",
                "SliceThickness": 3.0,
                "SliceSpacing": 3.0,
                "SliceImageCount": 0,
                "FillPercent": 80,
                "WindowPresets": ["骨窗"],
            },
            {
                "Plane": "横状位",
                "SliceType": "VRT",
                "RenderMode": "",
                "SliceThickness": 0.0,
                "SliceSpacing": 0.0,
                "SliceImageCount": 12,
                "FillPercent": 80,
                "WindowPresets": [],
            },
        ],
    })

    assert request.validate() == (True, None)
    assert request.plane_configs[1].render_mode is VRTRenderMode.骨骼灰度


def region():
    axes = np.eye(3)
    return {"global_frame": {
        **{name: dict(zip("xyz", axis)) for name, axis in zip((
            "left_right_axis", "anterior_posterior_axis", "superior_inferior_axis"), axes)},
        "origin": dict.fromkeys("xyz", 0), "bounds": {
            name: {"minimum": -8, "maximum": 8}
            for name in ("left_right", "anterior_posterior", "superior_inferior")
        }, "confidence": 1, "applied": False, "method": "test",
    }}


@pytest.mark.parametrize("percent", [None, 0, 50, 80.5, 100])
def test_vrt_fill_percent_reaches_rotation_plan_without_changing_reference_field(percent):
    from src.planning.vrt import build_vrt_plan
    plane = config(FillPercent=percent)
    assert Request("in", "out", plane_configs=[plane]).validate() == (True, None)
    plan = build_vrt_plan("右膝关节", plane, region()).to_dict()
    assert plan.get("fill_percent") == (percent or None)
    assert plan["field_mm"] == build_vrt_plan("右膝关节", config(), region()).field_mm


def test_vrt_plan_validation_rejects_unusable_stored_percentage():
    from src.planning.vrt import build_vrt_plan, validate_vrt_plan
    plan = build_vrt_plan("右膝关节", config(), region()).to_dict()
    with pytest.raises(ValueError, match="FillPercent"):
        validate_vrt_plan(dict(plan, fill_percent=125))


@pytest.mark.parametrize("count", [1, 4, 12])
def test_vrt_plan_uses_even_angles_and_region_frame(count):
    from src.planning.vrt import build_vrt_plan
    plan = build_vrt_plan("左膝关节", config(SliceImageCount=count), region()).to_dict()
    assert plan["angles_deg"] == pytest.approx(np.arange(count) * 360 / count)
    assert "slices" not in plan and "slice_spacing" not in plan
    assert plan["center_lps"] == pytest.approx([0, 0, 0])
    assert plan["axis_lps"] == pytest.approx([0, 0, 1])


def test_vrt_renders_asymmetric_hu_volume_in_patient_space():
    from src.planning.vrt import build_vrt_plan
    from src.reconstruction.vrt import render_views, render_localizer
    image_array = np.full((23, 25, 27), -1000, dtype=np.int16)
    image_array[7:17, 8:15, 15:19] = 900
    image = sitk.GetImageFromArray(image_array)
    image.SetOrigin((-13, -12, -11))
    plan = build_vrt_plan("右膝关节", config(), region()).to_dict()
    views = list(render_views(image, plan))
    assert len(views) == 4
    assert all(v.dtype == np.uint8 and v.max() > 20 for v in views)
    x0 = np.where(views[0] > 20)[1].mean()
    x2 = np.where(views[2] > 20)[1].mean()
    assert x0 > views[0].shape[1] / 2 > x2
    assert render_localizer(image, plan).max() > 100


@pytest.mark.parametrize("pose", [{"method": "knee"}, {"method": "knee", "display_frame": "anatomical"}])
def test_planning_stage_uses_vrt_region_and_isolates_duplicate_plane(tmp_path, pose):
    from src.core.context import ProcessingContext
    from src.stages.stage_planning import PlanningStage
    from src.stages.stage_reconstruction import ReconstructionStage
    request = Request("in", str(tmp_path), plane_configs=[config(), config(SliceImageCount=1)])
    context = ProcessingContext(request=request)
    context.results["localization"] = {"slice_rules": {"横状位": {"VRT": {"regions": ["knee"]}}}}
    context.results["anatomical_analysis"] = {
        "anatomical_regions": {"knee": region()}, "anatomical_geometry": region(), "pose_config": pose,
    }
    PlanningStage().execute(context)
    plans = context.get_result("planning")["plans"]
    assert [p["output_plane"] for p in plans] == ["横状位", "横状位1"]
    assert [len(p["angles_deg"]) for p in plans] == [4, 1]
    for plan in plans:
        assert plan["display_anatomical_frame"]["left_right_axis"] == {"x": 1, "y": 0, "z": 0}
        ReconstructionStage._validate_plan(plan)


def test_vrt_dispatches_through_planner_registry():
    from src.planning import select_planner
    assert select_planner("左膝关节", "VRT").planner_name == "VRT"


@pytest.mark.parametrize(("plane", "axis", "ray"), [
    ("横状位", 2, [0, 1, 0]),
    ("冠状位", 1, [0, 0, -1]),
    ("矢状位", 0, [0, 0, -1]),
])
def test_oblique_vrt_orbit_covers_off_center_target(plane, axis, ray):
    from itertools import product
    from src.planning.vrt import build_vrt_plan
    target = region()
    target["vrt_center"] = "frame_origin"
    frame = target["global_frame"]
    # 令解剖横轴偏转，验证旋转约定跟随解剖坐标而不是扫描仪坐标。
    axes = np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1]])
    for key, vec in zip(("left_right_axis", "anterior_posterior_axis", "superior_inferior_axis"), axes):
        frame[key] = dict(zip("xyz", vec))
    center = np.array([6, -3, 7]) @ axes
    frame["origin"] = dict(zip("xyz", center))
    plan = build_vrt_plan("任意已定位部位", config(Plane=plane), target).to_dict()
    np.testing.assert_allclose(plan["center_lps"], center)
    np.testing.assert_allclose(plan["axis_lps"], axes[axis])
    np.testing.assert_allclose(plan["initial_direction_lps"], np.array(ray) @ axes)
    corners = np.array(list(product((-8, 8), repeat=3))) @ axes - center
    axial = corners @ axes[axis]
    radial = np.linalg.norm(corners - np.outer(axial, axes[axis]), axis=1)
    assert plan["field_mm"] == pytest.approx(2 * max(abs(axial).max(), radial.max()) + 10)


def test_knees_enable_all_vrt_orbits_with_anatomical_center():
    from src.config import load_slice_part_config
    for side in ("左", "右"):
        part = load_slice_part_config()["slice_parts"][side + "膝关节"]
        assert part["localization"]["pose"]["display_frame"] == "anatomical"
        for plane in ("横状位", "冠状位", "矢状位"):
            region_name, = part["slice_rules"][plane]["VRT"]["regions"]
            assert part["localization"]["regions"][region_name]["vrt_center"] == "frame_origin"


def test_reversed_orbit_reorders_views_without_mirroring():
    from src.planning import vrt
    from src.reconstruction.vrt import render_views

    voxels = np.full((19, 19, 19), -1000, dtype=np.int16)
    voxels[5:9, 8:12, 10:14] = 800
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-9, -9, -9))
    forward = vrt.build_vrt_plan("右膝关节", config(), region()).to_dict()
    reverse = vrt.build_vrt_plan("右膝关节", config(), region(), {"rotation_direction": "left_hand"}).to_dict()
    assert reverse["angles_deg"] == [0, -90, -180, -270]
    vrt.validate_vrt_plan(reverse)
    reference = list(render_views(image, forward))
    for i, view in enumerate(render_views(image, reverse)):
        np.testing.assert_array_equal(view, reference[-i])


def test_bone_coverage_changes_field_but_not_anchored_center():
    from src.planning.vrt import build_vrt_plan
    target = region()
    target["vrt_center"] = "frame_origin"
    frame = target["global_frame"]
    frame["origin"] = dict(x=1, y=-2, z=3)
    before = build_vrt_plan("右膝关节", config(), target)
    frame["bounds"]["superior_inferior"]["maximum"] = 80
    after = build_vrt_plan("右膝关节", config(), target)
    assert before.center_lps == after.center_lps == [1, -2, 3]
    assert after.field_mm > before.field_mm
    frame["origin"]["z"] = 100
    with pytest.raises(ValueError, match="中心"):
        build_vrt_plan("右膝关节", config(), target)


def test_existing_part_can_enable_standalone_vrt_by_rule(tmp_path):
    from src.config import load_slice_part_config, validate_slice_part_config
    from src.core.capabilities import CapabilityRegistry
    from src.core.context import ProcessingContext
    from src.models import SlicePartEnum
    from src.stages.stage_planning import PlanningStage
    from src.stages.stage_reconstruction import ReconstructionStage
    from tests.test_vrt_dicom import make_output

    settings = load_slice_part_config()
    part = settings["slice_parts"]["颅脑"]
    part["slice_rules"]["横状位"]["VRT"] = {"regions": ["default"]}
    validate_slice_part_config(settings)
    # 用已知合法的 DICOM 头作为源引用；采样使用本轮指定的工作 CT。
    source, _, _ = make_output(tmp_path / "input", count=1)
    from shutil import copyfile
    src_dir = tmp_path / "source"
    src_dir.mkdir()
    copyfile(source["window_outputs"]["骨骼灰度"] + "/1.dcm", src_dir / "1.dcm")
    req = Request(str(src_dir), str(tmp_path / "output"), slice_part=SlicePartEnum.颅脑,
                  plane_configs=[config(SliceImageCount=1)])
    CapabilityRegistry.current(settings).validate(req)
    image = sitk.GetImageFromArray(np.full((17, 17, 17), 500, dtype=np.int16))
    image.SetOrigin((-8, -8, -8))
    ct_path = str(tmp_path / "ct.nii.gz")
    sitk.WriteImage(image, ct_path)
    ctx = ProcessingContext(req)
    ctx.set_result("localization", {"slice_rules": part["slice_rules"], "raw_for_reconstruction_path": ct_path})
    ctx.set_result("anatomical_analysis", {"anatomical_regions": {"default": region()}})
    PlanningStage().execute(ctx)
    ReconstructionStage().execute(ctx)
    assert ctx.get_result("reconstruction")["outputs"][0]["slice_count"] == 1


def test_old_bone_request_is_rejected_during_parsing():
    with pytest.raises(ValueError, match="未知的 VRT RenderMode：bone"):
        config(RenderMode="bone")


def test_vrt_catalog_matches_enum_preflight_and_example_files():
    import json
    from pathlib import Path
    from src.models import VRTRenderMode

    folder = Path(__file__).resolve().parents[1] / "docs/superpowers/modules/viewer/VRT渲染方案"
    catalog = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
    modes = catalog["modes"]
    assert [item["value"] for item in modes] == [mode.name for mode in VRTRenderMode]
    expected_images = set()
    for item in modes + catalog["parameters"]:
        name = item["value"]
        image = folder / item["exampleImage"]
        assert name == item["label"] == image.stem
        assert image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        expected_images.add(image)
    assert expected_images == set((folder / "images").glob("*.png"))
    for item in modes:
        mode = VRTRenderMode(item["value"])
        plane = config(RenderMode=mode.value)
        assert plane.render_mode is mode
        valid, message = Request("in", "out", plane_configs=[plane]).validate()
        assert valid is item["availableInCurrentPipeline"]
        if not valid:
            assert mode.value in message and "尚未实现" in message


@pytest.mark.parametrize("plane", ["横状位", "冠状位", "矢状位"])
def test_localizer_projects_bone_away_from_the_central_slice(plane):
    from src.planning.vrt import build_vrt_plan
    from src.reconstruction.vrt import render_localizer

    plan = build_vrt_plan("左膝关节", config(Plane=plane, SliceImageCount=1), region()).to_dict()
    axis = np.array(plan["axis_lps"])
    down = np.array(plan["initial_direction_lps"])
    right = np.cross(down, -axis)
    # 骨块在中心截面外 8 mm，并偏向定位图右下方。
    z, y, x = np.mgrid[-16:17, -16:17, -16:17]
    point = 8 * axis + 5 * right + 4 * down
    bone = (x - point[0])**2 + (y - point[1])**2 + (z - point[2])**2 < 6
    empty = np.full(bone.shape, -1000, dtype=np.int16)

    def render(voxels):
        image = sitk.GetImageFromArray(voxels)
        image.SetOrigin((-16, -16, -16))
        return render_localizer(image, plan)

    anatomy = render(np.where(bone, np.int16(900), empty)) > render(empty)
    yy, xx = np.where(anatomy)
    assert len(xx) and xx.mean() > anatomy.shape[1] / 2 and yy.mean() > anatomy.shape[0] / 2


def test_localizer_arrow_tracks_signed_frame_order_and_single_view():
    from src.reconstruction.vrt_localizer import draw_orbit

    black = np.zeros((256, 256), dtype=np.uint8)
    forward = draw_orbit(black, [0, 90, 180, 270], axes=np.eye(3), ray_sign=1)
    reverse = draw_orbit(black, [0, -90, -180, -270], axes=np.eye(3), ray_sign=1)
    single = draw_orbit(black, [0], axes=np.eye(3), ray_sign=1)
    # 圆圈外左右上方的两个小区，只可能出现翻页弧箭头。
    for image, left, right in [(forward, False, True), (reverse, True, False), (single, False, False)]:
        assert bool(image[24:34, 78:87].max()) == left
        assert bool(image[24:34, 169:178].max()) == right
        assert image[61:66, 126:130].max() > 127  # 0° 直线始终从上方向内。
    assert single[126:130, 64:70].max() == 0
    assert forward[126:130, 64:70].max() > 127

@pytest.mark.parametrize("count", [7, 72])
def test_vrt_localizer_small_field_and_fractional_or_dense_angles(count):
    from src.reconstruction.vrt_localizer import draw_orbit

    white = np.full((32, 32), 255, dtype=np.uint8)
    angles = -np.arange(count) * 360.0 / count
    result = draw_orbit(white, angles, axes=np.eye(3), ray_sign=1)
    assert result.dtype == np.uint8 and result.shape == (192, 192)
    assert result.min() < 128 and result.max() == 255


@pytest.mark.parametrize("ray_sign", [-1, 1])
@pytest.mark.parametrize("turn", [-1, 1])
def test_dense_localizer_keeps_zero_degree_label_clear_at_wraparound(ray_sign, turn):
    from src.reconstruction.vrt_localizer import draw_orbit

    black = np.zeros((192, 192), dtype=np.uint8)
    single = draw_orbit(black, [0], axes=np.eye(3), ray_sign=ray_sign)
    angles = turn * np.arange(61) * 360 / 61
    dense = draw_orbit(black, angles, axes=np.eye(3), ray_sign=ray_sign)
    # 这块区域只包含 0° 数字。靠近一周末端的角度文字也应与它留有间隔。
    label = np.s_[16:31, 87:104]
    assert single[label].max() > 0
    np.testing.assert_array_equal(dense[label], single[label])


@pytest.mark.parametrize(("axis", "down", "view", "edges"), [
    ([0, 0, 1], [0, 1, 0], "F→H", ("A", "L", "P", "R")),
    ([0, 1, 0], [0, 0, -1], "A→P", ("H", "L", "F", "R")),
    ([1, 0, 0], [0, 0, -1], "R→L", ("H", "A", "F", "P")),
    ([0, 0, -1], [0.6, 0.8, 0], "H→F", ("A", "R", "P", "L")),
    ([0, 0, 1], [2**-0.5, 2**-0.5, 0], "F→H", ("RA", "LA", "LP", "RP")),
])
def test_localizer_view_and_top_right_bottom_left_follow_patient_lps(axis, down, view, edges):
    from src.reconstruction.vrt_localizer import localizer_axes, orientation_labels

    axes = localizer_axes({"axis_lps": axis, "initial_direction_lps": down, "localizer_entry": "from_negative_axis"})
    assert orientation_labels(axes) == (view, edges)


def test_localizer_orientation_is_visible_even_if_only_one_view():
    from src.reconstruction.vrt_localizer import draw_orbit

    black = np.zeros((192, 192), dtype=np.uint8)
    for angles in ([0], [0, -90, -180, -270]):
        image = draw_orbit(black, angles, axes=np.eye(3), ray_sign=1)
        assert not image[:25, :49].any()
        for patch in (image[:16, 86:106], image[-16:, 86:106],
                      image[85:107, :18], image[85:107, -18:]):
            assert patch.max() == 255
            assert np.any((patch > 0) & (patch < 255))


@pytest.mark.parametrize(("entry", "look", "edges"), [
    (None, "H→F", ("A", "R", "P", "L")),
    ("from_positive_axis", "H→F", ("A", "R", "P", "L")),
    ("from_negative_axis", "F→H", ("A", "L", "P", "R")),
])
def test_entry_side_is_independent_of_the_formal_camera(entry, look, edges):
    from types import SimpleNamespace
    from src.planning.vrt import VolumeRenderPlanner
    from src.reconstruction.vrt import camera_axes
    from src.reconstruction.vrt_localizer import localizer_axes, orientation_labels

    rule = {"regions": ["knee"]}
    if entry is not None:
        rule["localizer_entry"] = entry
    target = {"slice_rules": {"横状位": {"VRT": rule}}, "anatomical_regions": {"knee": region()}}
    request = SimpleNamespace(slice_part=SimpleNamespace(value="左膝关节"), plane_configs=[config()])
    plan = VolumeRenderPlanner().build_plans(request, target).plans[0].to_dict()
    assert plan["localizer_entry"] == (entry or "from_positive_axis")
    axes = localizer_axes(plan)
    assert orientation_labels(axes) == (look, edges)
    np.testing.assert_allclose(np.linalg.det(axes), 1)
    # 第一张从髌骨往膝窝看；所有正式视图的画面上方均为头侧。
    np.testing.assert_allclose(camera_axes(plan, 0)[:, 2], [0, 1, 0])
    for angle in plan["angles_deg"]:
        np.testing.assert_allclose(-camera_axes(plan, angle)[:, 1], [0, 0, 1])

def test_changing_entry_mirrors_screen_turn_and_freezes_real_angles():
    from src.reconstruction.vrt_localizer import draw_orbit

    black = np.zeros((256, 256), dtype=np.uint8)
    for rotation in (1, -1):
        angles = [0, 90 * rotation, 180 * rotation, 270 * rotation]
        for entry_sign in (-1, 1):
            image = draw_orbit(black, angles, axes=np.eye(3), ray_sign=entry_sign)
            assert bool(image[24:34, 78:87].max()) == (rotation * entry_sign < 0)
            assert bool(image[24:34, 169:178].max()) == (rotation * entry_sign > 0)


def test_configurable_first_view_changes_only_requested_camera_components():
    from src.planning.vrt import build_vrt_plan
    from src.reconstruction.vrt import camera_axes

    plan = build_vrt_plan("左膝关节", config(), region(), {
        "first_view_from": "left", "rotation_direction": "left_hand",
        "localizer_entry": "from_negative_axis",
    }).to_dict()
    assert plan["angles_deg"] == [0, -90, -180, -270]
    np.testing.assert_allclose(camera_axes(plan, 0)[:, 2], [-1, 0, 0])
    np.testing.assert_allclose(camera_axes(plan, -90)[:, 2], [0, 1, 0], atol=1e-12)
    assert plan["localizer_entry"] == "from_negative_axis"


@pytest.mark.parametrize(("key", "bad_value"), [
    ("first_view_from", "head"), ("first_view_from", "unknown"),
    ("rotation_direction", "clockwise"), ("localizer_entry", "unknown"),
])
def test_body_config_rejects_invalid_vrt_camera(key, bad_value):
    from src.config import load_slice_part_config, validate_slice_part_config

    settings = load_slice_part_config()
    settings["slice_parts"]["左膝关节"]["slice_rules"]["横状位"]["VRT"][key] = bad_value
    with pytest.raises(ValueError, match=key):
        validate_slice_part_config(settings)


@pytest.mark.parametrize("plane", ["横状位", "冠状位", "矢状位"])
@pytest.mark.parametrize("entry", ["from_positive_axis", "from_negative_axis"])
def test_bilateral_localizer_uses_anatomical_letters_across_scan_obliquity(plane, entry):
    from src.planning.vrt import build_vrt_plan
    from src.reconstruction.vrt import render_localizer
    from src.reconstruction.vrt_dicom import _description

    empty = sitk.GetImageFromArray(np.full((23, 23, 23), -1000, dtype=np.int16))
    empty.SetOrigin((-11, -11, -11))
    def make_plan(part, rotation):
        target = region()
        c, s = np.cos(rotation), np.sin(rotation)
        rows = ([c, s, 0], [-s, c, 0], [0, 0, 1])
        for key, row in zip(("left_right_axis", "anterior_posterior_axis", "superior_inferior_axis"), rows):
            target["global_frame"][key] = dict(zip("xyz", row))
        return build_vrt_plan(part, config(Plane=plane), target, {"localizer_entry": entry}).to_dict()

    left = make_plan("左膝关节", np.deg2rad(27))
    right = make_plan("右膝关节", np.deg2rad(-46))
    np.testing.assert_array_equal(render_localizer(empty, left), render_localizer(empty, right))
    for plan in (left, right):
        assert "label frame=anatomical" in _description(plan, None)
        if plane == "横状位" and entry == "from_positive_axis":
            assert "edges(top,right,bottom,left)=A,R,P,L" in _description(plan, None)


def test_part_resolution_reaches_all_vrt_plans():
    from src.config import load_slice_part_config, slice_rules_for, validate_slice_part_config
    from src.planning.vrt import build_vrt_plan, validate_vrt_plan

    settings = load_slice_part_config()
    part = "右膝关节"
    settings["slice_parts"][part]["vrt_resolution"] = 1024
    validate_slice_part_config(settings)
    rules = slice_rules_for(settings, part)
    for plane, types in rules.items():
        rule = types["VRT"]
        plan = build_vrt_plan(part, config(Plane=plane), region(), rule).to_dict()
        assert plan["vrt_resolution"] == 1024
        validate_vrt_plan(plan)
        assert "vrt_resolution" not in types.get("MPR", {})
    for invalid in (None, True, "512", 512.5, 31, 1025):
        settings["slice_parts"][part]["vrt_resolution"] = invalid
        with pytest.raises(ValueError, match="vrt_resolution"):
            validate_slice_part_config(settings)
        with pytest.raises(ValueError, match="vrt_resolution"):
            validate_vrt_plan(dict(plan, vrt_resolution=invalid))


def test_fixed_resolution_preview_must_fit_native_dicom_pixel_data():
    from src.planning.vrt import build_vrt_plan

    rule = {"vrt_resolution": 1024}
    with pytest.raises(ValueError, match="多帧预览"):
        build_vrt_plan("右膝关节", config(SliceImageCount=4096), region(), rule)
    plan = build_vrt_plan("右膝关节", config(SliceImageCount=4095), region(), rule)
    assert len(plan.angles_deg) == 4095
