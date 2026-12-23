import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import match_model_rule
from src.core.context import ProcessingContext
from src.models import Request, SlicePartEnum
from src.stages.stage_segmentation import SegmentationStage


PART_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "config"
    / "slice_part_config.json"
)


def _match_custom_rule(mappings, thickness):
    part = {"enabled": True, "model_rules": {"CT": mappings}}
    return match_model_rule({"slice_parts": {"腰椎": part}}, "腰椎", "CT", thickness)


class SegmentationModelMatchingTest(unittest.TestCase):
    """验证扫描层厚按配置闭区间选择 nnUNet 模型。"""

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(PART_CONFIG_PATH.read_text(encoding="utf-8"))
        cls.config["slice_parts"]["腰椎"]["model_rules"]["CT"][0]["specific_model"].update({
            "model_id": 29222, "configuration": "3d_lowres", "fold": "all",
            "plans": "nnUNetPlans_Lowres3mm",
        })
        cls.stage = SegmentationStage({"slice_part_config": cls.config})

    def test_enabled_ct_parts_use_their_primary_model_across_the_entire_range(self):
        primary = {
            "肋骨": 295, "颅脑": 901, "颈椎": 292, "胸椎": 292, "腰椎": 292, "胸腰椎": 292, "全脊柱": 292,
            "髋骨": 902, "肺部": 903, "左膝关节": 953, "右膝关节": 953,
            "左肱骨": 931, "右肱骨": 931, "左股骨": 936, "右股骨": 936,
            "左尺桡骨": 952, "右尺桡骨": 952, "左胫腓骨": 948, "右胫腓骨": 948,
            "左手": 943, "右手": 943, "左足": 955, "右足": 955,
            "左腕关节": 942, "右腕关节": 942, "左踝关节": 954, "右踝关节": 954,
            "左肘关节": 957, "右肘关节": 957, "左全手": 952, "右全手": 952,
            "左全腿": 956, "右全腿": 956,
            "上腹部": 701, "下腹部": 701, "全腹部": 701,
            "左肩关节带肱骨": 930, "左肩关节不带肱骨": 930, "右肩关节带肱骨": 930, "右肩关节不带肱骨": 930,
        }
        self.assertEqual(set(primary), {
            name for name, part in self.config["slice_parts"].items() if part["enabled"]
        })
        stage = SegmentationStage()
        for part, model_id in primary.items():
            for thickness in (0.1, 1.5, 1.55, 1.6, 3.0, 4.5, 4.55, 4.6, 5.0):
                with self.subTest(part=part, thickness=thickness):
                    model = stage._match_model(part, "CT", thickness)
                    self.assertEqual(model["model_id"], model_id)
                    self.assertEqual(model, stage._match_model(part, "CT", thickness, is_broad_tag=False))
                    self.assertEqual(model, stage._match_model(part, "CT", thickness, is_broad_tag=True))
                    self.assertEqual((model["min_scan_thickness"], model["max_scan_thickness"]), (0.1, 5.0))
            for thickness in (0, 0.09999, 5.00001, 6.0):
                with self.subTest(part=part, thickness=thickness):
                    with self.assertRaisesRegex(ValueError, "未找到匹配"):
                        stage._match_model(part, "CT", thickness)

    def test_custom_lumbar_model_inherits_the_whole_configured_range(self):
        for thickness in (0.1, 3.0, 5.0):
            with self.subTest(thickness=thickness):
                model = self.stage._match_model("腰椎", "CT", thickness)
                self.assertEqual(model["model_id"], 29222)
                self.assertEqual(model["configuration"], "3d_lowres")
                self.assertEqual(model["fold"], "all")
                self.assertEqual(model["plans"], "nnUNetPlans_Lowres3mm")

    def test_config_no_longer_contains_scan_thickness_categories(self):
        for part in self.config["slice_parts"].values():
            for mappings in part["model_rules"].values():
                for mapper in mappings:
                    self.assertNotIn("scan_thickness", mapper)
                    self.assertEqual(set(mapper), {"scan_thickness_range_mm", "specific_model", "broad_model"})
                    self.assertIsNone(mapper["broad_model"])

    def test_custom_model_ranges_preserve_gaps_and_closed_endpoints(self):
        mappings = [
            {"scan_thickness_range_mm": {"min": 0.1, "max": 1.5}, "model_id": 1},
            {"scan_thickness_range_mm": {"min": 1.6, "max": 5.0}, "model_id": 2},
        ]
        for thickness, model_id in ((1.5, 1), (1.6, 2)):
            model = _match_custom_rule(mappings, thickness)
            self.assertEqual(model["model_id"], model_id)
        with self.assertRaisesRegex(ValueError, "未找到匹配"):
            _match_custom_rule(mappings, 1.55)

    def test_overlapping_ranges_fail_instead_of_picking_first(self):
        mappings = [
            {
                "scan_thickness_range_mm": {"min": 0, "max": 2},
                "model_id": 1,
            },
            {
                "scan_thickness_range_mm": {"min": 1, "max": 3},
                "model_id": 2,
            },
        ]

        for thickness in (0.5, 1.5):
            with self.subTest(thickness=thickness):
                with self.assertRaisesRegex(ValueError, "区间重叠"):
                    _match_custom_rule(mappings, thickness)

    def test_removed_category_mapper_is_rejected(self):
        mappings = [{"scan_thickness": "default", "model_id": 292}]

        with self.assertRaisesRegex(ValueError, "scan_thickness_range_mm"):
            _match_custom_rule(mappings, 1.0)

    def test_invalid_request_thickness_is_rejected(self):
        for value in (-1, float("nan"), float("inf"), True, "default"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ScanThickness"):
                    self.stage._normalize_scan_thickness(value)

    def test_existing_segmentation_cache_is_reused_without_running_inference(self):
        """-c/模型ID/segmentation 下已有分割时跳过 nnUNet。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nifti_path = root / "nifti" / "raw_0000.nii.gz"
            nifti_path.parent.mkdir()
            nifti_path.touch()
            cached_path = root / "cache" / "292" / "segmentation" / "seg.nii.gz"
            cached_path.parent.mkdir(parents=True)
            cached_path.touch()
            request = Request(
                dicom_dir=str(root / "dicom"),
                output_dir=str(root / "output"),
                slice_part=SlicePartEnum.颈椎,
                scan_thickness=1.0,
                cache_dir=str(root / "cache"),
            )
            context = ProcessingContext(request)
            context.set_result("preprocessing", {"nifti_path": str(nifti_path)})

            with patch.object(
                self.stage,
                "_run_nnunet_inference",
                side_effect=AssertionError("已有分割时不应再次推理"),
            ):
                self.stage.execute(context)

            result = context.get_result("segmentation")
            self.assertEqual(result["seg_path"], str(cached_path))
            self.assertEqual(request.output_dir, str(root / "output"))

    def test_missing_segmentation_cache_writes_under_model_directory(self):
        """-c 未命中时隔离推理输出，完成后发布到模型缓存目录。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nifti_path = root / "nifti" / "raw_0000.nii.gz"
            nifti_path.parent.mkdir()
            nifti_path.touch()
            request = Request(
                dicom_dir=str(root / "dicom"),
                output_dir=str(root / "output"),
                slice_part=SlicePartEnum.颈椎,
                scan_thickness=1.0,
                cache_dir=str(root / "cache"),
            )
            context = ProcessingContext(request)
            context.set_result("preprocessing", {"nifti_path": str(nifti_path)})

            def write_fake_segmentation(**kwargs):
                kwargs["output_path"].write_bytes(b"complete segmentation")

            with patch.object(
                self.stage,
                "_run_nnunet_inference",
                side_effect=write_fake_segmentation,
            ) as run_inference:
                self.stage.execute(context)

            result = context.get_result("segmentation")
            expected = root / "cache" / "292" / "segmentation" / "seg.nii.gz"
            self.assertEqual(result["seg_path"], str(expected))
            self.assertEqual(expected.read_bytes(), b"complete segmentation")
            temporary_output = run_inference.call_args.kwargs["output_path"]
            self.assertNotEqual(temporary_output, expected)
            self.assertFalse(temporary_output.exists())
            self.assertEqual(
                json.loads((expected.parent / "model.json").read_text()),
                {"model_id": "292"},
            )

    def test_output_directory_remains_the_original_output_root(self):
        """第三阶段输出根目录仍是 -o，不会切换到模型目录。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nifti_path = root / "nifti" / "raw_0000.nii.gz"
            nifti_path.parent.mkdir()
            nifti_path.touch()
            old_file = root / "output" / "report.json"
            old_file.parent.mkdir(parents=True)
            old_file.write_text("old", encoding="utf-8")
            request = Request(
                dicom_dir=str(root / "dicom"),
                output_dir=str(root / "output"),
                slice_part=SlicePartEnum.颈椎,
                scan_thickness=1.0,
                cache_dir=str(root / "cache"),
            )
            context = ProcessingContext(request)
            context.set_result("preprocessing", {"nifti_path": str(nifti_path)})

            with patch.object(
                self.stage,
                "_run_nnunet_inference",
                side_effect=lambda **kwargs: kwargs["output_path"].touch(),
            ):
                self.stage.execute(context)

            self.assertTrue(old_file.exists())
            self.assertEqual(request.output_dir, str(root / "output"))

    def test_without_segmentation_cache_keeps_original_output_behavior(self):
        """未传 -c 时仍将第二阶段结果写入 -o/segmentation。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nifti_path = root / "nifti" / "raw_0000.nii.gz"
            nifti_path.parent.mkdir()
            nifti_path.touch()
            request = Request(
                dicom_dir=str(root / "dicom"),
                output_dir=str(root / "output"),
                slice_part=SlicePartEnum.颈椎,
                scan_thickness=1.0,
            )
            context = ProcessingContext(request)
            context.set_result("preprocessing", {"nifti_path": str(nifti_path)})

            with patch.object(
                self.stage,
                "_run_nnunet_inference",
                side_effect=lambda **kwargs: kwargs["output_path"].touch(),
            ):
                self.stage.execute(context)

            expected = root / "output" / "segmentation" / "seg.nii.gz"
            self.assertEqual(context.get_result("segmentation")["seg_path"], str(expected))


if __name__ == "__main__":
    unittest.main()
