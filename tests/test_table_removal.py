"""正式片体素去床由部位配置控制，肋骨骨骼灰度 VRT 也复用清理后的工作 CT。"""

from copy import deepcopy
from unittest.mock import Mock

import pytest

from src.config import AppConfig, load_slice_part_config, validate_slice_part_config
from src.core.pipeline import Pipeline
from src.models import Request, SlicePartEnum
from src.models.enums import StudyTypeEnum
from src.stages.stage_reconstruction import ReconstructionStage


PARTS = {"上腹部", "下腹部", "全腹部", "肺部", "髋骨", "肋骨", "胸椎", "腰椎", "胸腰椎", "全脊柱"}


def test_table_removal_defaults_and_legacy_settings():
    config = load_slice_part_config()
    assert {p for p, v in config["slice_parts"].items() if v.get("remove_table")} == PARTS
    for part in config["slice_parts"].values():
        part.pop("remove_table", None)
    validate_slice_part_config(config)
    stage = ReconstructionStage({"slice_part_config": config})
    for part in SlicePartEnum:
        request = Request("in", "out", slice_part=part)
        assert stage._uses_table_removal(request) == (part.value in PARTS)


@pytest.mark.parametrize("value", [None, 0, 1, "false", {}, []])
def test_table_removal_rejects_non_boolean(value):
    config = load_slice_part_config()
    config["slice_parts"]["腰椎"]["remove_table"] = value
    with pytest.raises(ValueError, match=r"腰椎\.remove_table.*布尔"):
        validate_slice_part_config(config)


def test_table_removal_rejects_unsupported_true():
    config = load_slice_part_config()
    config["slice_parts"]["颅脑"]["remove_table"] = True
    with pytest.raises(ValueError, match=r"颅脑\.remove_table.*不支持"):
        validate_slice_part_config(config)


def test_pipeline_passes_independent_switches_to_reconstruction():
    config = load_slice_part_config()
    config["slice_parts"]["肺部"]["remove_table"] = False
    config["slice_parts"]["上腹部"]["remove_table"] = False
    validate_slice_part_config(config)
    pipeline = Pipeline(config=AppConfig(slice_part_config=config))
    stage = next(s for s in pipeline.stages if isinstance(s, ReconstructionStage))
    assert not stage._uses_table_removal(Request("in", "out", slice_part=SlicePartEnum.肺部))
    assert not stage._uses_table_removal(Request("in", "out", slice_part=SlicePartEnum.上腹部))
    assert stage._uses_table_removal(Request("in", "out", slice_part=SlicePartEnum.髋骨))
    assert not stage._uses_table_removal(Request("in", "out", slice_part=SlicePartEnum.髋骨, study_type=StudyTypeEnum.MR))


@pytest.mark.parametrize("include_mpr, enabled", [(True, True), (False, True), (True, False)])
def test_mixed_plans_clean_only_ct_mpr(tmp_path, monkeypatch, include_mpr, enabled):
    from tests.test_stage7_reconstruction import Stage7ReconstructionTest

    context = Stage7ReconstructionTest._make_context_with_one_plan(str(tmp_path))
    context.set_result("preprocessing", {"source_dicom_metadata": {"0020|000d": "1.2.3.4"}})
    plans = context.get_result("planning")["plans"]
    for kind in ("CPR", "椎间隙"):
        plan = deepcopy(plans[0])
        plan.update(slice_type=kind, plan_id=kind, geometry_type="curved_stack" if kind == "CPR" else "plane_stack")
        if kind == "CPR":
            plan.update(plane="矢状位", curve_points=plan["path_points"], curve_spacing_mm=1.,
                        offset_axis={"x": 1., "y": 0., "z": 0.}, offsets_mm=[0., 1.])
            for index, item in enumerate(plan["slices"]):
                item["offset_mm"] = float(index)
        plans.append(plan)
    if not include_mpr:
        plans.pop(0)
    config = load_slice_part_config()
    config["slice_parts"]["腰椎"]["remove_table"] = enabled
    stage = ReconstructionStage({"slice_part_config": config})
    captured = []
    clean = Mock(return_value=object())
    monkeypatch.setattr("src.stages.stage_reconstruction.table_sampling_image", clean)
    monkeypatch.setattr(stage, "_execute_plan", lambda **kwargs: captured.append(kwargs))
    monkeypatch.setattr(stage, "_build_plan_summary", lambda *args: {})
    stage.execute(context)
    assert clean.call_count == int(include_mpr and enabled)
    assert len(captured) == len(plans)
    for item in captured:
        if enabled and item["plan"]["slice_type"] == "MPR":
            assert item["sampling_image"] is clean.return_value
            assert clean.call_args.kwargs["spine"]
        else:
            assert item["sampling_image"] is item["image"]


def test_default_pipeline_resolves_file_for_both_hu_cache_and_stage():
    """显式空 AppConfig 也要把实际去床配置纳入完整方案缓存键。"""
    original = AppConfig()
    pipeline = Pipeline(config=original)
    stage = next(s for s in pipeline.stages if isinstance(s, ReconstructionStage))
    assert pipeline.config.slice_part_config == load_slice_part_config()
    assert stage.config["slice_part_config"] is pipeline.config.slice_part_config
    assert not original.slice_part_config
