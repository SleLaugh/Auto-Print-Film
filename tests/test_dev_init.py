"""开发环境初始化不得依赖测试主机的安装权限、网络或 GPU。"""

from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

import pytest

from scripts import build_portable, check_dev_env, init_env
from src.config import load_app_config

ROOT = Path(__file__).resolve().parents[1]


def test_init_dispatches_without_building(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(build_portable, "SOFTWARE_ADMIN_FILE", tmp_path / "no-marker")
    monkeypatch.setattr(init_env, "init_environment", calls.append)
    assert build_portable.main(["init"]) == 0
    assert calls == [ROOT]


def test_managed_host_non_admin_installs_into_project_venv(tmp_path, monkeypatch):
    marker = tmp_path / "software-admin"
    marker.touch()
    monkeypatch.setattr(build_portable, "SOFTWARE_ADMIN_FILE", marker)
    monkeypatch.setattr(build_portable.os, "geteuid", lambda: marker.stat().st_uid + 1)
    monkeypatch.setattr(build_portable, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("PIP_TARGET", str(tmp_path / "outside"))
    python = tmp_path / ".venv/bin/python"
    prepare = Mock(return_value=python)
    run = Mock()
    monkeypatch.setattr(init_env, "prepare_python", prepare)
    monkeypatch.setattr(subprocess, "run", run)

    assert build_portable.main(["init"]) == 0
    prepare.assert_called_once_with(tmp_path)
    install, check, probe = run.call_args_list
    for call in (install, check, probe):
        assert call.args[0][0] == python
        assert call.kwargs["cwd"] == tmp_path
    assert "--require-virtualenv" in install.args[0]
    assert install.args[0][-2:] == ["-r", "requirements-dev.lock.txt"]
    assert "PIP_TARGET" not in install.kwargs["env"]
    assert check.args[0][-1] == "check"
    assert probe.args[0][-1] == "scripts.check_dev_env"


def test_invalid_explicit_python_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_BIN", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="PYTHON_BIN"):
        init_env.prepare_python(tmp_path)
    assert not (tmp_path / ".venv").exists()


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="锁定的开发环境使用 Python 3.11")
def test_create_then_reuse_without_network_or_base_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHON_BIN", sys.executable)
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    python = init_env.prepare_python(tmp_path)
    assert python == tmp_path / ".venv/bin/python"
    original = (tmp_path / ".venv/pyvenv.cfg").stat().st_mtime_ns
    monkeypatch.setenv("PYTHON_BIN", str(tmp_path / "missing"))
    assert init_env.prepare_python(tmp_path) == python
    assert (tmp_path / ".venv/pyvenv.cfg").stat().st_mtime_ns == original


@pytest.mark.parametrize("kind", ["unknown", "link", "wrong_version"])
def test_existing_environment_is_never_replaced(tmp_path, kind):
    venv = tmp_path / ".venv"
    target = tmp_path / "external" if kind == "link" else venv
    target.mkdir()
    (target / "keep").write_text("original")
    if kind == "link":
        venv.symlink_to(target)
    if kind == "wrong_version":
        (target / "pyvenv.cfg").touch()
        (target / "bin").mkdir()
        python = target / "bin/python"
        python.write_text("#!/bin/sh\nexit 1\n")
        python.chmod(0o755)
    with pytest.raises(ValueError, match=".venv"):
        init_env.prepare_python(tmp_path)
    assert (venv / "keep").read_text(encoding="utf-8") == "original"


def test_missing_python_uses_verified_download(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHON_BIN", raising=False)
    monkeypatch.setattr(init_env, "local_python", lambda: None)
    monkeypatch.setattr(
        build_portable, "build_settings", lambda source: {"python_version": "3.11.17"}
    )

    def reject_archive(cache, settings):
        raise ValueError("Python 归档 SHA256 校验失败")

    monkeypatch.setattr(build_portable, "download_python", reject_archive)
    with pytest.raises(ValueError, match="SHA256"):
        init_env.prepare_python(tmp_path)
    assert not (tmp_path / ".venv").exists()


def test_install_failure_stops_before_checks(monkeypatch, tmp_path):
    python = tmp_path / ".venv/bin/python"
    monkeypatch.setattr(init_env, "prepare_python", lambda source: python)
    monkeypatch.setattr(build_portable, "SOFTWARE_ADMIN_FILE", tmp_path / "no-marker")
    monkeypatch.setattr(build_portable, "PROJECT_ROOT", tmp_path)
    calls = []

    def fail(command, **kwargs):
        calls.append(list(map(str, command)))
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    assert build_portable.main(["init"]) == 1
    assert len(calls) == 1
    assert calls[0][0] == str(python)
    assert "install" in calls[0]
    assert "--require-virtualenv" in calls[0]
    assert "requirements-dev.lock.txt" in calls[0]


def test_lock_matches_declared_dev_dependencies():
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    locked = {}
    for text in (ROOT / "requirements-dev.lock.txt").read_text(encoding="utf-8").splitlines():
        if text and not text.startswith("#"):
            name, version = text.split("==")
            locked[canonicalize_name(name)] = version
    for filename in ("requirements.txt", "requirements-dev.txt"):
        for text in (ROOT / filename).read_text(encoding="utf-8").splitlines():
            if text and not text.startswith(("#", "-r")):
                req = Requirement(text)
                assert locked[canonicalize_name(req.name)] in req.specifier
    assert {"pip", "setuptools", "wheel", "pyodbc", "pluggy", "packaging"} <= locked.keys()
    assert not {"torch", "nnunetv2", "cupy"} & locked.keys()


def test_version_mismatch_fails_before_reporting_success(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text("pytest==0.0.1\n")
    with pytest.raises(ValueError, match="pytest"):
        check_dev_env.check_versions(lock)


def test_external_checks_report_missing_command_and_exact_model(tmp_path, capsys):
    config = load_app_config(
        environ={
            "nnUNet_results": str(tmp_path),
            "nnUNet_python": str(tmp_path / "absent-python"),
        }
    )
    config.slice_part_config["slice_parts"] = {
        "启用": {"enabled": True, "model_rules": {"CT": [{"model_id": 292, "fold": 2}]}},
        "关闭": {"enabled": False, "model_rules": {"CT": [{"model_id": 999}]}},
    }
    (tmp_path / "Dataset29222_other").mkdir()
    check_dev_env.check_inference(config)
    output = capsys.readouterr().out
    assert "absent-python" in output and "模型 292" in output and "模型 999" not in output
    folder = tmp_path / "Dataset292_Liver/nnUNetTrainer__nnUNetPlans__3d_fullres"
    (folder / "fold_2").mkdir(parents=True)
    for name in ("dataset.json", "plans.json"):
        (folder / name).write_text("{}")
    check_dev_env.check_inference(config)
    assert "fold_2/checkpoint_final.pth" in capsys.readouterr().out
    (folder / "fold_2/checkpoint_final.pth").write_bytes(b"weights")
    check_dev_env.check_inference(config)
    assert "模型文件检查通过" in capsys.readouterr().out


def test_missing_inference_packages_are_advisory(monkeypatch, tmp_path, capsys):
    config = load_app_config(
        environ={"nnUNet_python": sys.executable, "nnUNet_results": str(tmp_path)}
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args,
            1,
            "",
            "ModuleNotFoundError: No module named 'torch'\n",
        ),
    )
    check_dev_env.check_inference(config)
    assert "torch" in capsys.readouterr().out


@pytest.mark.parametrize("resume_status", [206, 200])
def test_partial_download_is_completed_before_hash_check(tmp_path, monkeypatch, resume_status):
    from hashlib import sha256

    data = b"verified-python-archive"
    settings = {
        "python_version": "3.11.17",
        "python_url": "https://example.invalid/archive",
        "python_sha256": sha256(data).hexdigest(),
    }
    requests = []

    def download(request, timeout):
        requests.append(request.get_header("Range"))
        partial = len(requests) == 1
        response = BytesIO(data[:5] if partial else data[5:] if resume_status == 206 else data)
        response.status = 200 if partial else resume_status
        response.headers = {"Content-Length": str(len(data))}
        if response.status == 206:
            response.headers["Content-Range"] = f"bytes 5-{len(data) - 1}/{len(data)}"
        return response

    monkeypatch.setattr(build_portable.urllib.request, "urlopen", download)
    assert build_portable.download_python(tmp_path, settings).read_bytes() == data
    assert requests == [None, "bytes=5-"]


def test_timeout_then_interrupted_read_resumes_at_written_offset(monkeypatch):
    partial = BytesIO()
    partial.status = 200
    partial.headers = {"Content-Length": "8"}
    # 异常携带的两个字节还没有写入，续传必须从已写入的 3 字节之后开始。
    partial.read = Mock(side_effect=[b"abc", IncompleteRead(b"de", 3)])
    rest = BytesIO(b"defgh")
    rest.status = 206
    rest.headers = {"Content-Range": "bytes 3-7/8"}
    fetch = Mock(side_effect=[URLError(TimeoutError()), partial, rest])
    monkeypatch.setattr(build_portable.urllib.request, "urlopen", fetch)
    stream = BytesIO()
    build_portable._download_archive("https://example.invalid/archive", stream)
    assert stream.getvalue() == b"abcdefgh"
    assert [call.args[0].get_header("Range") for call in fetch.call_args_list] == [
        None, None, "bytes=3-",
    ]


@pytest.mark.parametrize("permanent", [False, True])
def test_failed_download_limits_retries_and_drops_temporary_file(tmp_path, monkeypatch, permanent):
    url = "https://example.invalid/archive"
    error = HTTPError(url, 404, "Not Found", {}, None) if permanent else IncompleteRead(b"abc")
    fetch = Mock(side_effect=error)
    monkeypatch.setattr(build_portable.urllib.request, "urlopen", fetch)
    settings = {"python_version": "3.11.17", "python_url": url, "python_sha256": "0" * 64}
    with pytest.raises(HTTPError if permanent else OSError):
        build_portable.download_python(tmp_path, settings)
    assert fetch.call_count == (1 if permanent else 3)
    assert not list((tmp_path / "downloads").iterdir())
