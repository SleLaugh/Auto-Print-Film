"""在开发虚拟环境中核对锁定包，单独报告外部推理环境和模型的可用性。"""

from importlib import import_module, metadata
import os
from pathlib import Path
import platform
import subprocess

from src.config import load_app_config
from src.core.errors import DependencyError
from src.core.nnunet_command import gpu_adapter_path, nnunet_command_prefix, validate_nnunet_command
from src.core.series_reuse import _model_identity
from src.runtime import resolve_application_path


def check_versions(lock):
    """逐项核对已安装版本，允许开发者保留其他工具。"""
    for line in lock.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "未安装"
        if actual != expected:
            raise ValueError(f"{name} 需要 {expected}，实际为 {actual}")


def _models(config):
    """按启用部位的全部层厚区间去重，保留同一编号不同训练配置和 fold。"""
    nn = config.nnunet
    return {
        (
            rule["model_id"],
            rule.get("plans", nn.plans),
            rule.get("configuration", nn.configuration),
            str(rule.get("fold", nn.fold)),
        )
        for part in config.slice_part_config["slice_parts"].values()
        if part["enabled"]
        for rules in part["model_rules"].values()
        for rule in rules
    }


def _check_command(nn, models):
    validate_nnunet_command(
        predict_command=nn.predict_command, python_executable=nn.python_executable
    )
    prefix = nnunet_command_prefix(nn.predict_command, nn.python_executable)
    scheme6_gpu = nn.acceleration_scheme == "scheme6" and any(
        nn.export_resampling_device_by_model.get(str(model[0])) == "gpu" for model in models
    )
    if scheme6_gpu and (not nn.python_executable or Path(prefix[-1]) != gpu_adapter_path()):
        raise ValueError("scheme6 需要配置 nnUNet_python 和 src/inference/nnunet_gpu_export.py")
    if not nn.python_executable:
        print("外部命令路径检查通过，未指定 nnUNet_python，跳过包导入检查。")
        return

    probe = "import nnunetv2, torch\n"
    if scheme6_gpu and os.environ.get("NNUNET_GPU_RESAMPLING", "1") != "0":
        probe += "from src.inference.nnunet_s6_input import _load_cupy\n_load_cupy()\n"
    probe += (
        "if not torch.cuda.is_available(): raise SystemExit('PyTorch 未检测到可用的 CUDA 设备')"
    )
    result = subprocess.run(
        [prefix[0], "-B", "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        reason = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(reason[-1] if reason else f"外部 Python 退出码 {result.returncode}")
    print(f"推理依赖导入和 CUDA 检查通过，解释器为 {prefix[0]}")


def check_inference(config):
    """检查与切图服务相同的配置和文件。缺外部资源不影响开发环境初始化。"""
    if not config.slice_part_config:
        print("提示：未找到切割部位配置，无法核对推理模型。")
        return
    models = _models(config)
    try:
        _check_command(config.nnunet, models)
    except (OSError, ValueError, DependencyError, subprocess.TimeoutExpired) as error:
        print(f"提示：外部推理环境检查未通过，请核对 nnUNet_python 和推理入口。{error}")

    root = resolve_application_path(config.nnunet.results)
    model_ids = "、".join(map(str, sorted({item[0] for item in models})))
    if not root or not Path(root).is_dir():
        print(
            f"提示：nnUNet_results 模型目录不存在或不可访问，当前为 {root or '空'}。所需模型为 {model_ids}。"
        )
        return
    missing = []
    for model_id, plans, configuration, fold in sorted(models):
        try:
            _model_identity(
                config, dict(model_id=model_id, plans=plans, configuration=configuration, fold=fold)
            )
        except (OSError, ValueError) as error:
            missing.append(f"模型 {model_id}（{plans} / {configuration} / fold_{fold}）{error}")
    if missing:
        print(f"提示：请核对 {root} 下的模型文件。")
        for issue in missing:
            print(f"  {issue}")
    else:
        print(f"模型文件检查通过，共 {len(models)} 套（{model_ids}），目录为 {root}")


def main():
    try:
        check_versions(Path("requirements-dev.lock.txt"))
        for module in ("numpy", "scipy", "SimpleITK", "pydicom", "PIL.Image", "pytest"):
            import_module(module)
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(f"开发依赖检查失败：{error}") from error
    print(
        f"开发环境已就绪，Python {platform.python_version()}，解释器为 .venv/bin/python", flush=True
    )
    try:
        check_inference(load_app_config())
    except (OSError, ValueError) as error:
        print(f"提示：推理配置读取失败，请检查 src/config 下的配置。{error}")


if __name__ == "__main__":
    main()
