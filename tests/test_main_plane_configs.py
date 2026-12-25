import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from src.config import AppConfig
from src.models import Request
from src.models.enums import PlaneTypeEnum


class MainPlaneConfigsTest(unittest.TestCase):
    """汇总 `MainPlaneConfigsTest` 相关测试场景。"""

    def test_parse_arguments_accepts_thoracolumbar_and_whole_spine(self):
        """胸腰椎和全脊柱可通过正式命令行入口传入。"""

        for slice_part in ("胸腰椎", "全脊柱"):
            with self.subTest(slice_part=slice_part), patch.object(sys, "argv", [
                "main.py", "-i", "/tmp/dicom", "-o", "/tmp/output",
                "--slice_part", slice_part, "--scan_thickness", "1.0",
            ]):
                self.assertEqual(main.parse_arguments().slice_part, slice_part)

    def test_parse_arguments_rejects_removed_spine_name(self):
        """正式部位名称改为胸腰椎后，不保留旧脊柱别名。"""

        with patch.object(sys, "argv", [
            "main.py", "-i", "/tmp/dicom", "-o", "/tmp/output",
            "--slice_part", "脊柱", "--scan_thickness", "1.0",
        ]), patch.object(sys, "stderr"):
            with self.assertRaises(SystemExit) as error:
                main.parse_arguments()

        self.assertEqual(error.exception.code, 2)

    def test_parse_arguments_no_longer_accepts_cut_mode(self):
        """验证 `test_parse_arguments_no_longer_accepts_cut_mode` 场景符合预期。"""

        original_argv = sys.argv
        try:
            sys.argv = [
                "main.py", "-i", "/tmp/dicom", "-o", "/tmp/output",
                "--scan_thickness", "1.0",
                "--cut_mode", "whole_range",
            ]
            with self.assertRaises(SystemExit):
                main.parse_arguments()
        finally:
            sys.argv = original_argv

    def test_parse_plane_configs_json_string(self):
        # CLI 收到的是一整段 JSON 字符串，解析后应得到 PlaneConfig 对象。
        """验证 `test_parse_plane_configs_json_string` 场景符合预期。"""

        configs = main.parse_plane_configs(
            '[{"Plane":"冠状位","SliceThickness":5,"SliceSpacing":10,"WindowPresets":["骨窗","肺窗"]}]'
        )

        self.assertIs(configs[0].plane, PlaneTypeEnum.冠状位)
        self.assertEqual(configs[0].slice_thickness, 5.0)
        self.assertEqual(configs[0].slice_spacing, 10.0)
        self.assertEqual(configs[0].window_presets, [
            "骨窗",
            "肺窗",
        ])

    def test_parse_plane_configs_none_uses_request_default(self):
        # None 表示用户没有传 CLI 参数，此时应交给 Request 使用默认值。
        """验证 `test_parse_plane_configs_none_uses_request_default` 场景符合预期。"""

        self.assertIsNone(main.parse_plane_configs(None))

    def test_cli_accepts_single_sampling_parameter_with_zero_placeholders(self):
        """CLI 传入一个有效采样参数和两个 0 时，可通过请求校验。"""

        for field_name, value in (
            ("SliceThickness", 5),
            ("SliceSpacing", 5),
            ("SliceImageCount", 20),
        ):
            with self.subTest(field_name=field_name):
                payload = {
                    "Plane": "冠状位",
                    "SliceThickness": 0,
                    "SliceSpacing": 0,
                    "SliceImageCount": 0,
                    "WindowPresets": ["骨窗"],
                }
                payload[field_name] = value
                with patch.object(sys, "argv", [
                    "main.py", "-i", "/tmp/dicom", "-o", "/tmp/output",
                    "--scan_thickness", "1.0",
                    "--plane_configs", json.dumps([payload]),
                ]):
                    args = main.parse_arguments()
                configs = main.parse_plane_configs(args.plane_configs)
                request = Request(
                    dicom_dir=args.input,
                    output_dir=args.output,
                    scan_thickness=args.scan_thickness,
                    plane_configs=configs,
                )

                self.assertEqual(request.validate(), (True, None))
                self.assertEqual(configs[0].to_dict()[field_name], value)

    def test_parse_plane_configs_rejects_non_array_json(self):
        # 顶层必须是数组，因为一次请求可以包含多个状位配置。
        """验证 `test_parse_plane_configs_rejects_non_array_json` 场景符合预期。"""

        with self.assertRaisesRegex(ValueError, "plane_configs 必须是 JSON 数组"):
            main.parse_plane_configs('{"Plane":"冠状位"}')

    def test_parse_window_presets_json_array(self):
        """CLI 窗宽窗位参数应解析为可供请求使用的预设实体列表。"""

        presets = main.parse_window_presets_argument(
            '[{"Name":"骨窗1","windowWidth":50,"windowLevel":60}]'
        )

        self.assertEqual(len(presets), 1)
        self.assertEqual(presets[0].name, "骨窗1")
        self.assertEqual(presets[0].window_width, 50)
        self.assertEqual(presets[0].window_center, 60)

    def test_parse_window_presets_rejects_non_array_json(self):
        """窗宽窗位参数顶层必须是 JSON 数组。"""

        with self.assertRaisesRegex(ValueError, "window_presets 必须是 JSON 数组"):
            main.parse_window_presets_argument('{"Name":"骨窗"}')

    def test_parse_arguments_accepts_underscore_protocol(self):
        """CLI 参数统一使用小写下划线命名。"""

        original_argv = sys.argv
        try:
            sys.argv = [
                "main.py",
                "-i",
                "/tmp/dicom",
                "-o",
                "/tmp/output",
                "--slice_part",
                "颈椎",
                "--scan_thickness",
                "1.5",
                "-c",
                "/tmp/cache",
                "--plane_configs",
                '[{"Plane":"冠状位","SliceThickness":5,"SliceSpacing":10,"WindowPresets":["骨窗"]}]',
            ]

            args = main.parse_arguments()

            self.assertEqual(
                args.plane_configs,
                '[{"Plane":"冠状位","SliceThickness":5,"SliceSpacing":10,"WindowPresets":["骨窗"]}]',
            )
            self.assertEqual(args.scan_thickness, 1.5)
            self.assertEqual(args.slice_part, "颈椎")
            self.assertEqual(args.cache_dir, "/tmp/cache")
        finally:
            # 测试结束后恢复 argv，避免污染同进程里的其他测试。
            sys.argv = original_argv

    def test_parse_arguments_rejects_removed_hyphen_aliases(self):
        """CLI 不再同时维护连字符参数别名。"""

        original_argv = sys.argv
        try:
            for removed_name in (
                "--study_part",
                "--slice-part",
                "--study-type",
                "--scan-thickness",
                "--plane-configs",
            ):
                with self.subTest(removed_name=removed_name):
                    sys.argv = [
                        "main.py",
                        "-i", "/tmp/dicom",
                        "-o", "/tmp/output",
                        "--scan_thickness", "1.0",
                        removed_name, "1.0",
                    ]
                    with self.assertRaises(SystemExit):
                        main.parse_arguments()
        finally:
            sys.argv = original_argv

    def test_main_writes_failure_report_when_plane_configs_json_is_invalid(self):
        """请求对象建立前解析失败时也必须返回 report.json。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            argv = [
                "main.py",
                "-i", "/tmp/dicom",
                "-o", temp_dir,
                "--slice_part", "颈椎",
                "--scan_thickness", "1.5",
                "--plane_configs", "not-json",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(main, "load_app_config", return_value=AppConfig()),
                patch.object(main, "configure_logging"),
                patch.object(main, "RunLog"),
                patch.object(main, "ErrorLog"),
            ):
                exit_code = main.main()

            report = json.loads(
                (Path(temp_dir) / "report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 1)
        self.assertFalse(report["Success"])
        self.assertIn("plane_configs 不是合法 JSON", report["Message"])
        self.assertEqual(report["SlicePart"], "颈椎")
        self.assertEqual(report["ScanThickness"], 1.5)
        self.assertEqual(report["PlaneList"], [])

    def test_main_writes_failure_report_when_argparse_rejects_arguments(self):
        """argparse 失败时应从原始参数中恢复输出目录并写失败报告。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            argv = [
                "main.py",
                "-i", "/tmp/dicom",
                "-o", temp_dir,
                "--scan_thickness", "invalid",
            ]
            with patch.object(sys, "argv", argv):
                exit_code = main.main()

            report = json.loads(
                (Path(temp_dir) / "report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 2)
        self.assertFalse(report["Success"])
        self.assertIn("invalid float value", report["Message"])
        self.assertIn("invalid", report["Message"])
        self.assertIsNone(report["ScanThickness"])

    def test_main_writes_failure_report_when_task_is_interrupted(self):
        """请求建立前收到可捕获中断时也必须写入终态报告。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            argv = [
                "main.py",
                "-i", "/tmp/dicom",
                "-o", temp_dir,
                "--slice_part", "颈椎",
                "--scan_thickness", "1.0",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(main, "parse_arguments", side_effect=KeyboardInterrupt),
                patch.object(main, "ErrorLog"),
            ):
                exit_code = main.main()

            report = json.loads(
                (Path(temp_dir) / "report.json").read_text(encoding="utf-8")
            )

        self.assertEqual(exit_code, 130)
        self.assertFalse(report["Success"])
        self.assertEqual(report["Message"], "颈椎：任务被中断")
        self.assertEqual(report["SlicePart"], "颈椎")
        self.assertEqual(report["PlaneList"], [])


if __name__ == "__main__":
    unittest.main()
