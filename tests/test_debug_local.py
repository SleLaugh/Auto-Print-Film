import json
from pathlib import Path

from scripts.debug_local import new_run_dirs


def test_debug_launch_keeps_input_private_and_uses_the_local_interpreter():
    root = Path(__file__).resolve().parents[1]
    launch = json.loads((root / ".vscode/launch.json").read_text(encoding="utf-8"))
    config = launch["configurations"][0]
    args = config["args"]
    assert config["program"] == "${workspaceFolder}/scripts/debug_local.py"
    assert config["python"] == "${workspaceFolder}/.venv/bin/python"
    assert args[args.index("-i") + 1] == "${userHome}/data/AutoPrintFilm/debug-input"
    assert not {"-o", "-c", "--output", "--cache_dir"}.intersection(args)


def test_debug_output_and_cache_are_private_per_home_and_run(monkeypatch, tmp_path):
    for user in ("alice", "bob"):
        home = tmp_path / user
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        first, second = new_run_dirs(), new_run_dirs()
        assert first[0] != second[0]
        for output, cache in (first, second):
            assert output.is_dir() and cache.is_dir()
            assert output.parent == home / "result/AutoPrintFilm/debug"
            assert cache.parent == home / "cache/AutoPrintFilm/debug"
            assert cache.name == output.name
