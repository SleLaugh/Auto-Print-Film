"""手足一期请求、骨群配置和切法能力契约。"""

import pytest

from src.config import capability_entries, load_slice_part_config, validate_slice_part_config
from src.core.capabilities import CapabilityRegistry
from src.core.errors import CapabilityError
from src.models import Request, SlicePartEnum
from src.models import enums
from src.stages.stage_segmentation import SegmentationStage


_HAND_LABELS = ("carpal", "metacarpal", "phalanges_hand")
_FOOT_LABELS = ("tarsal", "metatarsal", "phalanges_feet")
_PARTS = [
    ("左手", 943, _HAND_LABELS),
    ("右手", 943, _HAND_LABELS),
    ("左足", 955, _FOOT_LABELS),
    ("右足", 955, _FOOT_LABELS),
]
_PLANES = ("横状位", "冠状位", "矢状位")


@pytest.fixture
def config():
    return load_slice_part_config()


def _request(part, plane_configs, *, study="CT"):
    return Request.from_dict({
        "dicom_dir": "/dicom",
        "output_dir": "/output",
        "SlicePart": part,
        "StudyType": study,
        "ScanThickness": 1.0,
        "plane_configs": plane_configs,
    })


@pytest.mark.parametrize(("part", "model_id", "labels"), _PARTS)
def test_hand_foot_request_and_model(config, part, model_id, labels):
    request = _request(part, [
        {"Plane": "横状位", "SliceType": "MPR", "SliceThickness": 1.0,
         "SliceSpacing": 1.0, "WindowPresets": ["骨窗"]},
        *({"Plane": plane, "SliceType": "VRT", "SliceImageCount": 12, "RenderMode": "骨骼灰度"}
          for plane in _PLANES),
    ])
    assert request.slice_part is SlicePartEnum(part)
    assert request.validate() == (True, None)
    assert Request.from_dict(request.to_dict()).to_dict() == request.to_dict()
    CapabilityRegistry.current(config).validate(request)

    assert enums.HAND_FOOT_LABELS[part] == labels
    assert part in enums.LIMB_SLICE_PARTS
    stage = SegmentationStage({"slice_part_config": config})
    for thickness in (0.1, 2.5, 5.0):
        assert stage._match_model(part, "CT", thickness)["model_id"] == model_id
    for thickness in (0.099, 5.001):
        with pytest.raises(ValueError, match="未找到匹配"):
            stage._match_model(part, "CT", thickness)


@pytest.mark.parametrize(("part", "model_id", "labels"), _PARTS)
def test_hand_foot_labels_and_bounds(config, part, model_id, labels):
    assert all(config["label_aliases"][label] == label for label in labels)
    settings = config["slice_parts"][part]
    localization = settings["localization"]
    assert localization["pose"] == {
        "method": "hand_foot", "display_frame": "anatomical", "labels": list(labels),
    }
    region = localization["regions"]["default"]
    assert region["type"] == "whole_range"
    assert region["target_labels"] == list(labels)
    for side, reduction in (("upper", "max"), ("lower", "min")):
        assert region["bounds"][side] == {
            "labels": list(labels), "edge": side, "reduce": reduction, "offset_mm": 0.0,
        }

    assert settings["slice_rules"]["横状位"]["MPR"]["localizer_plane"] == "冠状位"
    assert {
        (study, kind, plane)
        for study, name, kind, plane in capability_entries(config) if name == part
    } == {("CT", "MPR", "横状位"), *(("CT", "VRT", plane) for plane in _PLANES)}


@pytest.mark.parametrize(("plane", "slice_type", "study"), [
    ("冠状位", "MPR", "CT"), ("矢状位", "MPR", "CT"),
    ("横状位", "CPR", "CT"), ("横状位", "椎间隙", "CT"), ("横状位", "MPR", "MR"),
])
def test_rejects_unsupported_hand_foot_capabilities(config, plane, slice_type, study):
    request = _request("左手", [
        {"Plane": plane, "SliceType": slice_type, "SliceThickness": 1.0,
         "SliceSpacing": 1.0, "WindowPresets": ["骨窗"]},
    ], study=study)
    with pytest.raises(CapabilityError):
        CapabilityRegistry.current(config).validate(request)


@pytest.mark.parametrize("part", ["手", "足", "双手", "双足"])
def test_rejects_parts_without_single_side(part):
    with pytest.raises(ValueError, match=part):
        _request(part, [
            {"Plane": "横状位", "SliceType": "MPR", "SliceThickness": 1.0,
             "SliceSpacing": 1.0, "WindowPresets": ["骨窗"]},
        ])


def test_rejects_hand_foot_pose_on_other_parts(config):
    config["slice_parts"]["肺部"]["localization"]["pose"] = {
        "method": "hand_foot", "display_frame": "anatomical", "labels": list(_HAND_LABELS),
    }
    with pytest.raises(ValueError, match="肺部.*手足"):
        validate_slice_part_config(config)


@pytest.mark.parametrize("field", ["pose", "target_labels", "upper", "lower"])
def test_rejects_missing_required_group(config, field):
    localization = config["slice_parts"]["右足"]["localization"]
    region = localization["regions"]["default"]
    if field == "pose":
        labels = localization["pose"]["labels"]
    elif field == "target_labels":
        labels = region[field]
    else:
        labels = region["bounds"][field]["labels"]
    labels.remove("phalanges_feet")
    with pytest.raises(ValueError, match="右足.*目标骨"):
        validate_slice_part_config(config)


@pytest.mark.parametrize(("side", "field", "value"), [
    ("upper", "edge", "lower"), ("lower", "reduce", "max"), ("lower", "offset_mm", 1.0),
])
def test_rejects_bounds_that_can_crop_hand_foot(config, side, field, value):
    region = config["slice_parts"]["右手"]["localization"]["regions"]["default"]
    region["bounds"][side][field] = value
    with pytest.raises(ValueError, match="右手.*完整边界"):
        validate_slice_part_config(config)


def test_rejects_alias_resolving_to_wrong_model_label(config):
    config["label_aliases"]["phalanges_hand"] = "finger"
    with pytest.raises(ValueError, match="手.*目标骨"):
        validate_slice_part_config(config)
