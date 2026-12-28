"""腕肘踝与整肢的单侧请求、模型、骨群和出片能力。"""

import pytest

from src.config import capability_entries, load_slice_part_config, validate_slice_part_config
from src.core.capabilities import CapabilityRegistry
from src.models import Request, SlicePartEnum, enums
from src.stages.stage_segmentation import SegmentationStage


_CASES = [
    (prefix + name, model, labels)
    for prefix, side in (("左", "left"), ("右", "right"))
    for name, model, labels in (
        ("腕关节", 958, ("ulna", "radius", "carpal")),
        ("踝关节", 958, ("tibia", "fibula", "tarsal")),
        ("肘关节", 958, (f"humerus_{side}", "ulna", "radius")),
        ("全手", 958, (f"humerus_{side}", "ulna", "radius", "carpal", "metacarpal", "phalanges_hand")),
        ("全腿", 958, (f"femur_{side}", "patella", "tibia", "fibula", "tarsal", "metatarsal", "phalanges_feet")),
    )
]
_PLANES = ("横状位", "冠状位", "矢状位")


@pytest.fixture
def config():
    return load_slice_part_config()


@pytest.mark.parametrize(("part", "model", "labels"), _CASES)
def test_limb_group_request_and_model(config, part, model, labels):
    request = Request.from_dict({
        "dicom_dir": "/dicom", "output_dir": "/output", "SlicePart": part,
        "StudyType": "CT", "ScanThickness": 1.0,
        "plane_configs": [
            {"Plane": "横状位", "SliceType": "MPR", "SliceThickness": 1.0,
             "SliceSpacing": 1.0, "WindowPresets": ["骨窗"]},
            *({"Plane": plane, "SliceType": "VRT", "SliceImageCount": 12, "RenderMode": "骨骼灰度"}
              for plane in _PLANES),
        ],
    })
    assert request.slice_part is SlicePartEnum(part)
    assert request.validate() == (True, None)
    CapabilityRegistry.current(config).validate(request)
    assert enums.LIMB_GROUP_LABELS[part] == labels
    assert part in enums.LIMB_SLICE_PARTS
    assert {
        (study, kind, plane)
        for study, name, kind, plane in capability_entries(config) if name == part
    } == {("CT", "MPR", "横状位"), *(("CT", "VRT", plane) for plane in _PLANES)}
    stage = SegmentationStage({"slice_part_config": config})
    for thickness in (0.1, 2.5, 5.0):
        assert stage._match_model(part, "CT", thickness)["model_id"] == model
    for thickness in (0.099, 5.001):
        with pytest.raises(ValueError, match="未找到匹配"):
            stage._match_model(part, "CT", thickness)


@pytest.mark.parametrize(("part", "model", "labels"), _CASES)
def test_complete_limb_group_region(config, part, model, labels):
    settings = config["slice_parts"][part]
    assert settings["model_rules"] == {
        "CT": [{"scan_thickness_range_mm": {"min": 0.1, "max": 5.0},
                "model_id": model}],
    }
    localization = settings["localization"]
    assert localization["pose"] == {
        "method": "limb_group", "display_frame": "anatomical", "labels": list(labels),
    }
    assert all(config["label_aliases"][label] == label for label in labels)
    region = localization["regions"]["default"]
    assert region["type"] == "whole_range"
    assert region["vrt_center"] == "frame_origin"
    assert region["target_labels"] == list(labels)
    for side, reduction in (("upper", "max"), ("lower", "min")):
        assert region["bounds"][side] == {
            "labels": list(labels), "edge": side, "reduce": reduction, "offset_mm": 0.0,
        }
    assert settings["slice_rules"]["横状位"]["MPR"]["localizer_plane"] == "冠状位"
    for plane in _PLANES:
        assert settings["slice_rules"][plane]["VRT"] == {
            "regions": ["default"],
            "first_view_from": "anterior" if plane == "横状位" else "head",
            "rotation_direction": "right_hand",
            "localizer_entry": "from_positive_axis",
        }


@pytest.mark.parametrize("part", ["腕关节", "双肘关节", "踝关节", "全手", "双全腿", "左全手臂", "右上肢"])
def test_rejects_unsupported_names(part):
    with pytest.raises(ValueError, match=part):
        SlicePartEnum(part)


@pytest.mark.parametrize(("part", "method"), [
    ("左腕关节", "hand_foot"), ("右踝关节", "paired_bone"), ("左肘关节", "knee"),
    ("右全手", "brain"), ("左全腿", "long_bone"), ("肺部", "limb_group"),
    ("左手", "limb_group"), ("右尺桡骨", "limb_group"),
])
def test_rejects_incompatible_pose_method(config, part, method):
    config["slice_parts"][part]["localization"]["pose"]["method"] = method
    with pytest.raises(ValueError, match=part):
        validate_slice_part_config(config)


@pytest.mark.parametrize("group", ["pose", "target_labels", "upper", "lower"])
@pytest.mark.parametrize("change", ["wrong_side", "missing", "reordered"])
def test_rejects_mismatched_limb_group_labels(config, group, change):
    localization = config["slice_parts"]["右全手"]["localization"]
    region = localization["regions"]["default"]
    labels = {
        "pose": localization["pose"]["labels"], "target_labels": region["target_labels"],
        "upper": region["bounds"]["upper"]["labels"], "lower": region["bounds"]["lower"]["labels"],
    }[group]
    if change == "wrong_side":
        labels[0] = "humerus_left"
    elif change == "missing":
        labels.pop()
    else:
        labels.reverse()
    with pytest.raises(ValueError, match="右全手.*目标骨"):
        validate_slice_part_config(config)


@pytest.mark.parametrize(("side", "field", "value"), [
    ("upper", "edge", "lower"), ("lower", "reduce", "max"), ("lower", "offset_mm", 1.0),
])
def test_rejects_incomplete_limb_group_bounds(config, side, field, value):
    region = config["slice_parts"]["左肘关节"]["localization"]["regions"]["default"]
    region["bounds"][side][field] = value
    with pytest.raises(ValueError, match="左肘关节.*完整边界"):
        validate_slice_part_config(config)


def test_rejects_source_display_frame(config):
    config["slice_parts"]["左全腿"]["localization"]["pose"].pop("display_frame")
    with pytest.raises(ValueError, match="左全腿.*anatomical"):
        validate_slice_part_config(config)


def test_rejects_wrong_resolved_elbow_label(config):
    config["slice_parts"]["左肘关节"]["localization"]["pose"]["labels"][0] = "humerus_right"
    with pytest.raises(ValueError, match="左肘关节.*目标骨"):
        validate_slice_part_config(config)


@pytest.mark.parametrize("part", ["左肘关节", "右肘关节"])
def test_elbow_boundaries_require_reduction_for_multiple_labels(config, part):
    region = config["slice_parts"][part]["localization"]["regions"]["default"]
    for bound in region["bounds"].values():
        del bound["reduce"]
    with pytest.raises(ValueError, match=part):
        validate_slice_part_config(config)
