"""调试入口与普通命令行共用路径参数，不从个人目录补参。"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import main


ROOT = Path(__file__).resolve().parents[1]


def test_debug_launch_passes_the_three_paths_to_main(monkeypatch, tmp_path):
    launch = json.loads((ROOT / ".vscode/launch.json").read_text(encoding="utf-8"))
    config = launch["configurations"][0]
    assert config["program"] == "${workspaceFolder}/main.py"
    assert config["python"] == "${workspaceFolder}/.venv/bin/python"
    args = config["args"]
    paths = [str(tmp_path / name) for name in ("输入 序列", "输出", "缓存")]
    for flag, path in zip(("-i", "-o", "-c"), paths):
        assert args.count(flag) == 1
        args[args.index(flag) + 1] = path
    monkeypatch.setattr(sys, "argv", ["main.py", *args])
    parsed = main.parse_arguments()
    assert [parsed.input, parsed.output, parsed.cache_dir] == paths


@pytest.mark.parametrize("cache_args", [[], ["-c", ""], ["--cache_dir", "  "]])
def test_no_persistent_cache_without_a_path(monkeypatch, cache_args):
    monkeypatch.setattr(sys, "argv", [
        "main.py", "-i", "series", "-o", "result", "--scan_thickness", "1", *cache_args,
    ])
    assert main.parse_arguments().cache_dir is None


@pytest.mark.parametrize("args", [
    ["-i", "", "-o", "", "-c", ""],
    ["-i", "input"],
    ["-i", "input", "-o", "  ", "-c", "cache"],
    ["-i", "input", "-o", "-c", "cache"],
])
def test_no_output_path_creates_no_files(tmp_path, args):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "main.py"), *args, "--scan_thickness", "1.0"],
        cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)},
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 2
    assert "-o" in result.stderr
    assert "调用堆栈" not in result.stdout
    assert not list(tmp_path.iterdir())


def test_missing_input_reports_only_to_explicit_output(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "main.py"), "-i", "missing", "-o", "out",
         "--scan_thickness", "1.0"],
        cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)},
        capture_output=True, text=True, encoding="utf-8",
    )
    assert result.returncode == 1
    assert "输入目录不存在" in result.stdout
    assert "或不是目录" not in result.stdout
    assert "调用堆栈" not in result.stdout
    assert list(tmp_path.iterdir()) == [tmp_path / "out"]
    report = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert report["Success"] is False and "输入目录不存在" in report["Message"]
