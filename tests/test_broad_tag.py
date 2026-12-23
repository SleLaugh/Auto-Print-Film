"""同一部位按本次 Tag 对照选模，示例权重只在测试内配置。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import main
from src.config import AppConfig, load_slice_part_config, validate_slice_part_config
from src.core.context import ProcessingContext
from src.core.pipeline import Pipeline
from src.core.preflight import PreflightValidator
from src.models import Request
from src.stages.stage_segmentation import SegmentationStage


def _request_data(root):
    return {
        "dicom_dir": str(root / "source"), "output_dir": str(root / "output"),
        "SlicePart": "左足", "StudyType": "CT", "ScanThickness": 1.0,
    }


@pytest.mark.parametrize(("values", "expected"), [
    ([], False), (["false"], False), (["False"], False), (["true"], True), (["True"], True),
])
def test_cli_passes_boolean_to_pipeline(tmp_path, monkeypatch, values, expected):
    argv = ["main.py", "-i", str(tmp_path / "input"), "-o", str(tmp_path / "out"),
            "--slice_part", "左足", "--scan_thickness", "1"]
    if values:
        argv.extend(["--is_broad_tag", *values])
    monkeypatch.setattr(main.sys, "argv", argv)
    monkeypatch.setattr(main, "configure_logging", Mock())
    monkeypatch.setattr(main, "load_app_config", AppConfig)
    pipeline = Mock()
    pipeline.run.return_value.success = True
    monkeypatch.setattr(main, "Pipeline", Mock(return_value=pipeline))
    assert main.main() == 0
    request = pipeline.run.call_args.args[0]
    assert request.is_broad_tag is expected
    assert request.slice_part.value == "左足"


def test_cli_rejects_invalid_flag_with_failure_report(tmp_path, monkeypatch):
    monkeypatch.setattr(main.sys, "argv", [
        "main.py", "-i", str(tmp_path / "input"), "-o", str(tmp_path / "out"),
        "--scan_thickness", "1", "--is_broad_tag", "yes",
    ])
    assert main.main() == 2
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert "--is_broad_tag" in report["Message"]
    assert not report["Success"] and report["PlaneList"] == []


def test_request_roundtrip_and_mixed_model_request(tmp_path):
    data = _request_data(tmp_path)
    old = Request.from_dict(data)
    assert old.is_broad_tag is False
    with pytest.raises(ValueError, match="IsBroadTag"):
        Request.from_dict({**data, "is_broad_tag": True})
    assert "IsBroadTag" not in old.to_dict()
    assert old.to_dict() == Request.from_dict({**data, "IsBroadTag": False}).to_dict()
    original = {"Plane": "横状位", "SliceType": "ORIGINAL", "WindowPresets": ["骨窗"]}
    mixed = Request.from_dict({
        **data, "IsBroadTag": True, "plane_configs": [original, *old.to_dict()["plane_configs"]],
    })
    assert mixed.to_dict()["IsBroadTag"] is True
    assert Request.from_dict(mixed.to_dict()).model_request().is_broad_tag is True
    source = tmp_path / "source"
    source.mkdir()
    pure = Request.from_dict({**data, "IsBroadTag": True, "plane_configs": [original]})
    PreflightValidator().validate(pure, AppConfig())


@pytest.mark.parametrize("value", [None, 0, 1, "true", "false", [], {}])
def test_request_rejects_non_boolean_marker(tmp_path, value):
    with pytest.raises(ValueError, match="IsBroadTag"):
        Request.from_dict({**_request_data(tmp_path), "IsBroadTag": value})
    with pytest.raises(ValueError, match="IsBroadTag"):
        Request("source", "output", is_broad_tag=value)


@pytest.mark.parametrize("omit", [False, True])
def test_missing_broad_model_passes_preflight_and_reuses_specific_cache(tmp_path, omit):
    data = _request_data(tmp_path)
    Path(data["dicom_dir"]).mkdir()
    request = Request.from_dict({**data, "IsBroadTag": True, "cache_dir": str(tmp_path / "cache")})
    config = load_slice_part_config()
    rule = config["slice_parts"]["左足"]["model_rules"]["CT"][0]
    if omit:
        rule.pop("broad_model")
    else:
        assert rule["broad_model"] is None
    PreflightValidator(executable_finder=lambda _: "/test", check_model_directories=False).validate(
        request, AppConfig(slice_part_config=config),
    )
    cached = tmp_path / "cache/955/segmentation/seg.nii.gz"
    cached.parent.mkdir(parents=True)
    cached.touch()
    context = ProcessingContext(request)
    context.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz")})
    stage = SegmentationStage({"slice_part_config": config})
    stage.execute(context)
    result = context.get_result("segmentation")
    assert result["model"]["model_id"] == 955 and Path(result["seg_path"]) == cached


def test_configured_broad_failure_does_not_retry_specific_model(tmp_path, monkeypatch):
    config = load_slice_part_config()
    config["slice_parts"]["左足"]["model_rules"]["CT"][0]["broad_model"] = {"model_id": 12345}
    stage = SegmentationStage({"slice_part_config": config})
    request = Request.from_dict({**_request_data(tmp_path), "IsBroadTag": True})
    context = ProcessingContext(request)
    context.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz")})
    infer = Mock(side_effect=FileNotFoundError("宽泛权重缺失"))
    monkeypatch.setattr(stage, "_run_nnunet_inference", infer)
    with pytest.raises(FileNotFoundError, match="宽泛权重缺失"):
        stage.execute(context)
    infer.assert_called_once()
    assert infer.call_args.kwargs["dataset_id"] == 12345


def test_old_plain_model_rule_preserves_all_effective_options():
    config = load_slice_part_config()
    rule = config["slice_parts"]["上腹部"]["model_rules"]["CT"][0]
    options = {"slice_part_config": config, "_configuration": "3d_lowres", "_fold": "all"}
    expected = SegmentationStage(options)._match_model("上腹部", "CT", 1)
    rule.update(rule.pop("specific_model"))
    rule.pop("broad_model")
    stage = SegmentationStage(options)
    for broad in (True, False):
        assert stage._match_model("上腹部", "CT", 1, is_broad_tag=broad) == expected


@pytest.mark.parametrize("changes", [
    {"specific_model": None}, {"specific_model": {}}, {"specific_model": {"model_id": False}},
    {"specific_model": {"model_id": 955, "broad_model": None}}, {"model_id": 1}, {"fold": 0},
])
def test_reject_invalid_or_mixed_specific_model(changes):
    config = load_slice_part_config()
    config["slice_parts"]["左足"]["model_rules"]["CT"][0].update(changes)
    with pytest.raises(ValueError, match="左足"):
        validate_slice_part_config(config)


@pytest.mark.parametrize("invalid", [
    123, {}, {"model_id": True}, {"model_id": 0}, {"model_id": 123, "other": 1},
    {"model_id": 123, "plans": "../bad"}, {"model_id": 123, "input_orientation": "XYZ"},
    {"model_id": 123, "scan_thickness_range_mm": {"min": 0, "max": 2}},
])
def test_broad_model_has_strict_schema(invalid):
    config = load_slice_part_config()
    config["slice_parts"]["左足"]["model_rules"]["CT"][0]["broad_model"] = invalid
    with pytest.raises(ValueError, match="broad_model"):
        validate_slice_part_config(config)


def test_broad_model_only_uses_the_matched_range_and_its_own_options():
    config = load_slice_part_config()
    rules = config["slice_parts"]["左足"]["model_rules"]["CT"]
    rules[:] = [
        {"scan_thickness_range_mm": {"min": 0.1, "max": 1.5},
         "specific_model": {"model_id": 955, "configuration": "3d_lowres", "fold": "all",
                            "plans": "Specific", "input_orientation": "RAS"},
         "broad_model": {"model_id": 12345}},
        {"scan_thickness_range_mm": {"min": 1.6, "max": 3}, "specific_model": {"model_id": 955},
         "broad_model": {"model_id": 12346, "configuration": "3d_lowres", "fold": 2,
                         "plans": "Broad", "input_orientation": "LPS"}},
        {"scan_thickness_range_mm": {"min": 3.1, "max": 5}, "specific_model": {"model_id": 955}},
    ]
    stage = SegmentationStage({"slice_part_config": config})
    first = stage._match_model("左足", "CT", 1.5, is_broad_tag=True)
    assert first["dataset_id"] == first["model_id"] == 12345
    assert (first["configuration"], first["fold"], first["plans"]) == ("3d_fullres", "0", "nnUNetPlans")
    assert "input_orientation" not in first
    second = stage._match_model("左足", "CT", 1.6, is_broad_tag=True)
    assert (second["model_id"], second["configuration"], second["fold"],
            second["plans"], second["input_orientation"]) == (12346, "3d_lowres", "2", "Broad", "LPS")
    assert stage._match_model("左足", "CT", 1.5)["model_id"] == 955
    with pytest.raises(ValueError, match="未找到匹配"):
        stage._match_model("左足", "CT", 1.55, is_broad_tag=True)
    assert stage._match_model("左足", "CT", 3.1, is_broad_tag=True)["model_id"] == 955


@pytest.mark.parametrize("first_broad", [False, True])
def test_same_foot_cache_follows_actual_model_in_both_orders(tmp_path, monkeypatch, first_broad):
    config = load_slice_part_config()
    config["slice_parts"]["左足"]["model_rules"]["CT"][0]["broad_model"] = {"model_id": 12345}
    stage = SegmentationStage({"slice_part_config": config})
    calls = []

    def infer(**kwargs):
        calls.append(int(kwargs["dataset_id"]))
        kwargs["output_path"].write_text(str(kwargs["dataset_id"]))

    monkeypatch.setattr(stage, "_run_nnunet_inference", infer)
    (tmp_path / "source").mkdir()
    for broad in [first_broad, not first_broad] * 2:
        request = Request.from_dict({
            **_request_data(tmp_path), "IsBroadTag": broad, "cache_dir": str(tmp_path / "cache"),
        })
        PreflightValidator(executable_finder=lambda _: "/test", check_model_directories=False).validate(
            request, AppConfig(slice_part_config=config),
        )
        context = ProcessingContext(request)
        context.set_result("preprocessing", {"nifti_path": str(tmp_path / "raw.nii.gz")})
        stage.execute(context)
        result = context.get_result("segmentation")
        expected = 12345 if broad else 955
        assert result["model"]["dataset_id"] == expected
        assert Path(result["seg_path"]) == tmp_path / f"cache/{expected}/segmentation/seg.nii.gz"
        assert Path(result["seg_path"]).read_text(encoding="utf-8") == str(expected)
    assert calls == ([12345, 955] if first_broad else [955, 12345])


@pytest.mark.parametrize("override", [
    {"fold": 1}, {"plans": "OtherPlans"}, {"configuration": "3d_lowres"}, {"input_orientation": "LPS"},
])
def test_shared_broad_model_cannot_mix_different_weights_or_orientations(override):
    config = load_slice_part_config()
    rules = config["slice_parts"]
    # 两个部位共用同号宽泛模型，显式值与全局默认值等价时允许复用。
    rules["左足"]["model_rules"]["CT"][0]["broad_model"] = {"model_id": 12345}
    broad = {"model_id": 12345, "configuration": "3d_fullres", "fold": 0, "plans": "Global"}
    rules["右足"]["model_rules"]["CT"][0]["broad_model"] = broad
    options = {"slice_part_config": config, "_plans": "Global"}
    SegmentationStage(options)
    broad.update(override)
    with pytest.raises(ValueError, match="broad_model.*12345"):
        SegmentationStage(options)


def test_broad_model_cannot_conflict_with_an_existing_default_model():
    config = load_slice_part_config()
    rule = config["slice_parts"]["左足"]["model_rules"]["CT"][0]
    rule["broad_model"] = {"model_id": rule["specific_model"]["model_id"], "fold": "all"}
    with pytest.raises(ValueError, match="broad_model.*955"):
        SegmentationStage({"slice_part_config": config})


@pytest.mark.parametrize("branch", ["specific_model", "broad_model"])
@pytest.mark.parametrize("field,invalid", [
    ("fold", None), ("fold", True), ("fold", -1), ("fold", "other"), ("fold", []),
    ("configuration", None), ("configuration", []), ("configuration", ""), ("configuration", "../x"),
])
def test_reject_invalid_weight_options(branch, field, invalid):
    config = load_slice_part_config()
    rule = config["slice_parts"]["左足"]["model_rules"]["CT"][0]
    rule[branch] = {"model_id": 12345, field: invalid}
    with pytest.raises(ValueError, match=rf"{branch}.*{field}"):
        validate_slice_part_config(config)


def test_pipeline_revalidates_shared_id_on_job_snapshot(tmp_path):
    config = load_slice_part_config()
    pipeline = Pipeline(config=AppConfig(slice_part_config=config))
    # 同一 Pipeline 可先建阶段，再由调用方在下次 run 前调整部位配置。
    assert pipeline.stages[1].name == "segmentation"
    rule = config["slice_parts"]["左足"]["model_rules"]["CT"][0]
    rule["broad_model"] = {"model_id": 955, "fold": "all"}
    request = Request.from_dict({**_request_data(tmp_path), "IsBroadTag": True})
    previous = Path(request.output_dir) / "previous.dcm"
    previous.parent.mkdir()
    previous.write_bytes(b"keep")
    with pytest.raises(ValueError, match="broad_model.*955"):
        pipeline.run(request)
    assert previous.read_bytes() == b"keep"
    report = json.loads((previous.parent / "report.json").read_text(encoding="utf-8"))
    assert not report["Success"] and report["PlaneList"] == [] and "broad_model" in report["Message"]
