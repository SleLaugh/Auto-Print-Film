import numpy as np
import pytest
import SimpleITK as sitk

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


@pytest.mark.parametrize("change", [
    {"SliceImageCount": n} for n in (0, -1, 1.5, True, None)
] + [{"RenderMode": "unknown"}, {"RenderMode": None}, {"SliceThickness": 2}])
def test_invalid_vrt_request(change):
    try:
        plane = config(**change)
    except ValueError:
        return
    assert not Request("in", "out", plane_configs=[plane]).validate()[0]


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


def test_planning_stage_uses_vrt_region_and_isolates_duplicate_plane(tmp_path):
    from src.core.context import ProcessingContext
    from src.stages.stage_planning import PlanningStage
    from src.stages.stage_reconstruction import ReconstructionStage
    request = Request("in", str(tmp_path), plane_configs=[config(), config(SliceImageCount=1)])
    context = ProcessingContext(request=request)
    context.results["localization"] = {"slice_rules": {"横状位": {"VRT": {"regions": ["knee"]}}}}
    context.results["anatomical_analysis"] = {"anatomical_regions": {"knee": region()}}
    PlanningStage().execute(context)
    plans = context.get_result("planning")["plans"]
    assert [p["output_plane"] for p in plans] == ["横状位", "横状位1"]
    assert [len(p["angles_deg"]) for p in plans] == [4, 1]
    for plan in plans:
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
        for plane in ("横状位", "冠状位", "矢状位"):
            region_name, = part["slice_rules"][plane]["VRT"]["regions"]
            assert part["localization"]["regions"][region_name]["vrt_center"] == "frame_origin"


def test_reversed_orbit_reorders_views_without_mirroring(monkeypatch):
    from src.planning import vrt
    from src.reconstruction.vrt import render_views

    voxels = np.full((19, 19, 19), -1000, dtype=np.int16)
    voxels[5:9, 8:12, 10:14] = 800
    image = sitk.GetImageFromArray(voxels)
    image.SetOrigin((-9, -9, -9))
    forward = vrt.build_vrt_plan("右膝关节", config(), region()).to_dict()
    monkeypatch.setitem(vrt._ORBIT_PRESETS, "横状位", (2, 1, 1, -1))
    reverse = vrt.build_vrt_plan("右膝关节", config(), region()).to_dict()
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
