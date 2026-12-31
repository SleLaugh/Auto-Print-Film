import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from src.models import Request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "batch_test_plan.sh"


class BatchTestPlanScriptTest(unittest.TestCase):
    def test_help_documents_jobs_option(self):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertIn("--jobs N", result.stdout)

    def test_each_case_log_is_written_beside_report(self):
        script_text = SCRIPT.read_text(encoding="utf-8")

        self.assertIn('log_dir="$output_dir/log"', script_text)
        self.assertIn('log_file="$log_dir/BatchLog.txt"', script_text)
        self.assertNotIn("_batch_logs", script_text)

    def test_jobs_must_be_positive_integer(self):
        result = subprocess.run(
            ["bash", str(SCRIPT), "--jobs", "0", "--dry-run"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--jobs 必须是正整数", result.stderr)

    @staticmethod
    def _dry_run_with_case_directories():
        """只为清单中的输入建空目录，预演应能在没有现场病例的 CI 中验证。"""
        script = SCRIPT.read_text(encoding="utf-8")
        cases = script.split("CASES=(\n", 1)[1].split("\n)", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            for entry in shlex.split(cases):
                (Path(directory) / entry.split("|", 1)[0]).mkdir(exist_ok=True)
            result_root = Path(directory) / "results"
            result = subprocess.run(
                ["bash", str(SCRIPT), "--dry-run"],
                cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
                env={**os.environ, "LC_ALL": "C", "APF_DICOM_ROOT": directory,
                     "APF_RESULT_ROOT": str(result_root), "APF_CACHE_ROOT": str(Path(directory) / "cache")},
            )
            assert not result_root.exists()
            assert str(result_root / "dry-run") in result.stdout
            assert not (Path(directory) / "cache").exists()
            for line in result.stdout.splitlines():
                if line.startswith("命令:"):
                    command = shlex.split(line.removeprefix("命令:"))
                    name = Path(command[command.index("-i") + 1]).name
                    assert command[command.index("-c") + 1] == str(Path(directory) / "cache" / name)
            return result

    def test_batch_rejects_unset_roots_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            for missing in ("APF_DICOM_ROOT", "APF_RESULT_ROOT"):
                env = {**os.environ, "HOME": directory, "APF_DICOM_ROOT": directory,
                       "APF_RESULT_ROOT": str(Path(directory) / "out")}
                env.pop(missing)
                result = subprocess.run(["bash", str(SCRIPT), "--stop-on-failure"], env=env,
                                        capture_output=True, encoding="utf-8")
                self.assertEqual(result.returncode, 2)
                self.assertIn(missing, result.stderr)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_batch_runs_use_separate_personal_output_directories(self):
        """用空病例和替身 main.py 验证实际启动路径，不调用影像流水线。"""
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            project = home / "project"
            script = project / "scripts" / SCRIPT.name
            script.parent.mkdir(parents=True)
            script.write_bytes(SCRIPT.read_bytes())
            python = project / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            (project / "main.py").write_text("print('started')", encoding="utf-8")
            inputs = home / "batch inputs"
            (inputs / "颈1_1mm").mkdir(parents=True)
            env = {**os.environ, "HOME": directory, "APF_DICOM_ROOT": str(inputs),
                   "APF_RESULT_ROOT": str(home / "results"), "APF_CACHE_ROOT": ""}
            for _ in range(2):
                run = subprocess.run(
                    ["bash", str(script), "--stop-on-failure"],
                    cwd=project, capture_output=True, encoding="utf-8", env=env, check=False,
                )
                # 只建首例，第二例缺少输入时停止。
                self.assertEqual(run.returncode, 1)
                self.assertIn("颈2_1mm|颈椎|missing input", run.stderr)
                self.assertNotIn(" -c ", run.stdout)
            outputs = list((home / "results").iterdir())
            self.assertEqual(len(outputs), 2)
            for output in outputs:
                log = output / "颈椎_颈1_1mm/log/BatchLog.txt"
                self.assertEqual(log.read_text(encoding="utf-8").strip(), "started")

    def test_dry_run_requests_all_three_planes(self):
        result = self._dry_run_with_case_directories()

        self.assertEqual(result.returncode, 0)
        self.assertIn("--plane_configs", result.stdout)
        self.assertIn("横状位", result.stdout)
        self.assertIn("矢状位", result.stdout)
        self.assertIn("冠状位", result.stdout)
        self.assertNotIn("line_extent_mode", result.stdout)
        self.assertIn("SliceType", result.stdout)
        self.assertIn("MPR", result.stdout)
        self.assertIn("CPR", result.stdout)
        self.assertIn("椎间隙", result.stdout)
        for line in result.stdout.splitlines():
            if line.startswith("命令:"):
                command = shlex.split(line.removeprefix("命令:"))
                configs = json.loads(command[command.index("--plane_configs") + 1])
                self.assertTrue(all(config["FillPercent"] == 80 for config in configs))
        self.assertNotIn("full_plane", result.stdout)

    def test_cervical_dry_run_keeps_both_axial_configs(self):
        result = self._dry_run_with_case_directories()

        self.assertEqual(result.returncode, 0)
        command_line = next(
            line.removeprefix("命令:")
            for line in result.stdout.splitlines()
            if line.startswith("命令:") and "--slice_part 颈椎" in line
        )
        command = shlex.split(command_line)
        payload = json.loads(command[command.index("--plane_configs") + 1])

        self.assertEqual(
            [
                (
                    config["Plane"],
                    config["SliceType"],
                    config["SliceThickness"],
                    config["SliceSpacing"],
                )
                for config in payload
            ],
            [
                ("横状位", "MPR", 5.0, 5.0),
                ("横状位", "椎间隙", 3.0, 3.0),
                ("矢状位", "MPR", 5.0, 5.0),
                ("冠状位", "CPR", 5.0, 5.0),
            ],
        )

    def test_slice_type_configs_cover_batch_parts_and_planes(self):
        script_text = SCRIPT.read_text(encoding="utf-8")
        start = script_text.index("SLICE_TYPE_CONFIGS=(")
        end = script_text.index("\n)", start)
        entries = [
            line.strip().strip('"')
            for line in script_text[start:end].splitlines()[1:]
            if line.strip()
        ]
        mapping = {}
        for entry in entries:
            slice_part, plane, slice_type, thickness, spacing, fill = entry.split("|")
            self.assertEqual(float(fill), 80)
            mapping.setdefault((slice_part, plane), []).append(
                (slice_type, float(thickness), float(spacing))
            )

        self.assertEqual(
            set(mapping),
            {
                (slice_part, plane)
                for slice_part in ("颈椎", "胸椎", "腰椎", "胸腰椎", "全脊柱", "肺部", "髋骨")
                for plane in ("横状位", "矢状位", "冠状位")
            },
        )
        self.assertEqual(
            mapping[("颈椎", "横状位")],
            [("MPR", 5.0, 5.0), ("椎间隙", 3.0, 3.0)],
        )
        self.assertEqual(mapping[("颈椎", "冠状位")], [("CPR", 5.0, 5.0)])
        self.assertEqual(
            mapping[("腰椎", "横状位")],
            [("MPR", 5.0, 5.0), ("椎间隙", 5.0, 5.0)],
        )
        self.assertEqual(mapping[("腰椎", "冠状位")], [("CPR", 5.0, 5.0)])
        self.assertEqual(mapping[("胸椎", "冠状位")], [("CPR", 5.0, 5.0)])
        for slice_part in ("胸腰椎", "全脊柱"):
            self.assertEqual(mapping[(slice_part, "横状位")], [("MPR", 5.0, 5.0)])
            for plane in ("矢状位", "冠状位"):
                self.assertEqual(
                    mapping[(slice_part, plane)],
                    [("MPR", 5.0, 5.0), ("CPR", 5.0, 5.0)],
                )
        self.assertEqual(mapping[("肺部", "冠状位")], [("MPR", 5.0, 5.0)])
        self.assertEqual(mapping[("髋骨", "冠状位")], [("MPR", 5.0, 5.0)])

    def test_spine_dry_run_keeps_five_configs_and_separate_full_range_cases(self):
        result = self._dry_run_with_case_directories()

        self.assertEqual(result.returncode, 0, result.stderr)
        commands = [
            shlex.split(line.removeprefix("命令:"))
            for line in result.stdout.splitlines()
            if line.startswith("命令:")
        ]
        self.assertEqual(len(commands), 22)
        self.assertEqual(
            Counter(command[command.index("--slice_part") + 1] for command in commands),
            {"颈椎": 3, "胸椎": 3, "腰椎": 6, "胸腰椎": 2, "全脊柱": 2, "肺部": 3, "髋骨": 3},
        )
        spine_commands = [
            command for command in commands
            if command[command.index("--slice_part") + 1] in ("胸腰椎", "全脊柱")
        ]
        self.assertEqual(
            {
                (Path(command[command.index("-i") + 1]).name,
                 Path(command[command.index("-o") + 1]).name)
                for command in spine_commands
            },
            {
                ("颈到盆1_1.5mm", "胸腰椎_颈到盆1_1.5mm"),
                ("颈到盆2_1.5mm", "胸腰椎_颈到盆2_1.5mm"),
                ("颈到盆1_1.5mm", "全脊柱_颈到盆1_1.5mm"),
                ("颈到盆2_1.5mm", "全脊柱_颈到盆2_1.5mm"),
            },
        )
        for command in spine_commands:
            configs = json.loads(command[command.index("--plane_configs") + 1])
            self.assertEqual(
                [(config["Plane"], config["SliceType"]) for config in configs],
                [
                    ("横状位", "MPR"),
                    ("矢状位", "MPR"),
                    ("矢状位", "CPR"),
                    ("冠状位", "MPR"),
                    ("冠状位", "CPR"),
                ],
            )
            self.assertEqual(command[command.index("--scan_thickness") + 1], "1.5")
            self.assertTrue(all(config["FillPercent"] == 80 for config in configs))
        self.assertIn("批量测试完成，共 22 条。", result.stdout)

    def test_optional_fill_percent_is_forwarded_per_config(self):
        definitions = SCRIPT.read_text(encoding="utf-8").split('# 格式: "dicom目录名')[0]
        definitions = definitions.replace('|80"', '"')
        definitions = definitions.replace('"腰椎|横状位|MPR|5|5"', '"腰椎|横状位|MPR|5|5|80"')
        result = subprocess.run(
            ["bash", "-c", definitions + '\nbuild_plane_configs "腰椎"', str(SCRIPT)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        configs = json.loads(result.stdout)
        self.assertEqual(configs[0]["FillPercent"], 80)
        self.assertTrue(all("FillPercent" not in config for config in configs[1:]))

    def test_zero_fill_percent_is_forwarded_without_defaulting_to_eighty(self):
        definitions = SCRIPT.read_text(encoding="utf-8").split('# 格式: "dicom目录名')[0]
        definitions = definitions.replace('|80"', '|0"')
        result = subprocess.run(
            ["bash", "-c", definitions + '\nbuild_plane_configs "腰椎"', str(SCRIPT)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        configs = json.loads(result.stdout)
        self.assertTrue(configs)
        self.assertTrue(all(config["FillPercent"] == 0 for config in configs))

    def test_single_sampling_parameters_are_forwarded_and_accepted(self):
        result = self._build_configs_for_entries([
            "腰椎|横状位|MPR|0|0||20",
            "腰椎|矢状位|MPR|5|0|80|0",
            "腰椎|冠状位|MPR|0|5|80|0",
        ])

        self.assertEqual(result.returncode, 0, result.stderr)
        configs = json.loads(result.stdout)
        self.assertEqual(
            [(config["SliceThickness"], config["SliceSpacing"], config["SliceImageCount"])
             for config in configs],
            [(0.0, 0.0, 20), (5.0, 0.0, 0), (0.0, 5.0, 0)],
        )
        self.assertNotIn("FillPercent", configs[0])
        self.assertEqual([config["FillPercent"] for config in configs[1:]], [80, 80])
        self.assertTrue(all(type(config["SliceImageCount"]) is int for config in configs))
        request = Request.from_dict({
            "dicom_dir": "/tmp/dicom",
            "output_dir": "/tmp/output",
            "ScanThickness": 1.0,
            "plane_configs": configs,
        })
        self.assertEqual(request.validate(), (True, None))

    def test_legacy_rows_and_empty_count_preserve_optional_fields(self):
        result = self._build_configs_for_entries([
            "腰椎|横状位|MPR|5|5",
            "腰椎|矢状位|MPR|5|5|80",
            "腰椎|冠状位|MPR|5|5|0|",
        ])

        self.assertEqual(result.returncode, 0, result.stderr)
        configs = json.loads(result.stdout)
        self.assertTrue(all("SliceImageCount" not in config for config in configs))
        self.assertNotIn("FillPercent", configs[0])
        self.assertEqual(configs[1]["FillPercent"], 80)
        self.assertEqual(configs[2]["FillPercent"], 0)

    def test_invalid_explicit_count_fails_config_generation(self):
        for count in ("-1", "1.5", "0.0", "nan", "true", "invalid"):
            with self.subTest(count=count):
                result = self._build_configs_for_entries([
                    f"腰椎|横状位|MPR|0|0|80|{count}",
                    "腰椎|矢状位|MPR|5|5|80",
                    "腰椎|冠状位|MPR|5|5|80",
                ])

                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SliceImageCount 必须是 0 或大于 0 的整数", result.stderr)
                self.assertEqual(result.stdout, "")

    @staticmethod
    def _build_configs_for_entries(entries):
        definitions = SCRIPT.read_text(encoding="utf-8").split('# 格式: "dicom目录名')[0]
        configured_entries = " ".join(shlex.quote(entry) for entry in entries)
        command = (
            definitions
            + f"\nSLICE_TYPE_CONFIGS=({configured_entries})"
            + '\nbuild_plane_configs "腰椎"'
        )
        return subprocess.run(
            ["bash", "-c", command, str(SCRIPT)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", check=False,
        )

    def test_chinese_plane_parses_under_c_locale_with_utf8_mode(self):
        """精简 Linux 的 C locale 下，显式 UTF-8 模式仍应正确解析中文请求。"""

        payload = json.dumps({
            "Plane": "横状位",
            "SliceThickness": 5,
            "SliceSpacing": 5,
            "WindowPresets": ["骨窗"],
            "FillPercent": 80,
        }, ensure_ascii=False)
        environment = dict(os.environ)
        environment.update({
            "LANG": "C",
            "LC_ALL": "C",
            "PYTHONUTF8": "1",
        })
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json, sys; "
                    "from src.models import PlaneConfig; "
                    "print(PlaneConfig.from_dict(json.loads(sys.argv[1]))"
                    ".plane.value)"
                ),
                payload,
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "横状位")
        self.assertIn(
            "export PYTHONUTF8=1",
            SCRIPT.read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
