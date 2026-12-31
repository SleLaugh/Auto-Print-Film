"""用系统 Python 启动，只在当前工作副本内准备开发环境。"""

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from scripts import build_portable


def _compatible(python, venv=None):
    """检查 3.11 及建环境能力，已有环境还要确认解释器确实属于目标目录。"""
    probe = """
import sys
from pathlib import Path
if sys.version_info[:2] != (3, 11):
    sys.exit(1)
if len(sys.argv) == 1:
    import ensurepip, venv
elif sys.prefix == sys.base_prefix or Path(sys.prefix) != Path(sys.argv[1]):
    sys.exit(1)
"""
    command = [python, "-I", "-B", "-c", probe]
    if venv is not None:
        command.append(venv)
    try:
        result = subprocess.run(command, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def local_python():
    """显式指定优先，受管工作站的 Python 可能不在 PATH 内。"""
    override = os.environ.get("PYTHON_BIN")
    if override:
        if not _compatible(override):
            raise ValueError(
                f"PYTHON_BIN 需要可用的 Python 3.11（含 venv 和 ensurepip）：{override}"
            )
        return override
    for candidate in (
        shutil.which("python3.11"),
        "/opt/apf-python/cpython-3.11-linux-x86_64-gnu/bin/python3.11",
        shutil.which("python3"),
        sys.executable,
    ):
        if candidate and _compatible(candidate):
            return candidate
    return None


def _download_base(source, venv):
    """沿用发布构建的校验和安全解压流程，单独保留虚拟环境依赖的基础解释器。"""
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise ValueError("请先安装 Python 3.11，或通过 PYTHON_BIN 指定其路径")
    settings = build_portable.build_settings(source)
    with tempfile.TemporaryDirectory(dir=source, prefix=".dev-init-") as directory:
        temporary = Path(directory)
        archive = build_portable.download_python(temporary, settings)
        build_portable.extract_python(archive, temporary)
        if not _compatible(temporary / "python/bin/python3"):
            raise ValueError("下载的解释器不满足开发环境要求，请通过 PYTHON_BIN 指定 Python 3.11")
        venv.mkdir()
        (temporary / "python").rename(venv / ".base")
    return venv / ".base/bin/python3"


def prepare_python(source):
    """只新建缺失的 .venv，保留不兼容或来历不明的已有目录。"""
    venv = source / ".venv"
    python = venv / "bin/python"
    if venv.is_symlink():
        raise ValueError("项目 .venv 是符号链接，为避免修改其他环境，已停止安装")
    if venv.exists():
        if not (venv / "pyvenv.cfg").is_file() or not _compatible(python, venv):
            raise ValueError(
                "已有 .venv 不是本项目可用的 Python 3.11 虚拟环境，请先检查或移走该目录"
            )
        print(f"复用开发环境 {venv}", flush=True)
        return python

    base = local_python()
    if base:
        venv.mkdir()
    else:
        base = _download_base(source, venv)
    print(f"使用 {base} 创建 {venv}", flush=True)
    try:
        subprocess.run([base, "-I", "-m", "venv", venv], check=True)
        if not _compatible(python, venv):
            raise ValueError("创建的 .venv 未通过 Python 3.11 环境检查")
    except (OSError, ValueError, subprocess.CalledProcessError):
        # 仅清理由本次调用独占新建且尚未完成的目录，pip 安装失败可以原地重试。
        shutil.rmtree(venv)
        raise
    return python


def init_environment(source):
    """在真实项目路径中安装锁定包，保留 pip 镜像和离线目录设置。"""
    python = prepare_python(source)
    env = os.environ.copy()
    for key in ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER", "PIP_PYTHON"):
        env.pop(key, None)
    pip = [python, "-I", "-m", "pip", "--require-virtualenv", "--disable-pip-version-check"]
    print("按 requirements-dev.lock.txt 安装开发依赖…", flush=True)
    subprocess.run(
        [*pip, "install", "--only-binary=:all:", "--no-deps", "-r", "requirements-dev.lock.txt"],
        cwd=source,
        env=env,
        check=True,
    )
    subprocess.run([*pip, "check"], cwd=source, env=env, check=True)
    subprocess.run(
        [python, "-E", "-s", "-B", "-m", "scripts.check_dev_env"], cwd=source, check=True
    )
