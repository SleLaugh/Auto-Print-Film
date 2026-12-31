# 开发环境与调试

[项目首页](../../README.md) · Linux 新检出优先用[一键初始化](../../README.md#新机器一键初始化)。下列命令从自己的工作副本根目录执行。

[调试与权限](#vs-code-调试与受管工作站) · [Linux / macOS](#linux--macos-安装依赖) · [Windows](#windows-安装依赖) · [改代码或配置](#修改代码和配置) · [验证清单](#验证变更)

## 环境要求

- 源码开发：Python 3.10 或 3.11、pip；发布程序已自带应用运行时
- 模型切法需要外部 nnUNet 推理环境，GPU 推理所需的 PyTorch / CUDA 在该环境中维护
- 模型切法使用的 nnUNet 模型文件需放在本机可访问的目录，并通过环境变量或配置文件指定

## VS Code 调试与受管工作站

打开个人分支，在 [launch.json](../../.vscode/launch.json) 的“调试 main.py”中填写 `args`。
若在多根工作区选择工作区级调试项，请改对应 `.code-workspace` 里的 `launch.configurations`。
两种入口都用当前分支的解释器直接运行 `main.py`。分支配置以共享的 `肺1_1mm` 为例，
结果和缓存分别写到 `${userHome}/result/肺1/肺1_1mm` 和 `${userHome}/result/cache/肺1/肺1_1mm`。
没有该样例时改用已授权的序列，同时更换输出和缓存路径。工作区级配置独立填写。

| 参数 | 运行前填写 |
| --- | --- |
| `-i` | 可读取的单个 DICOM 序列目录。按实际序列核对部位、侧别和层厚。 |
| `-o` | 本次任务独占的输出目录。要保留上次结果或并行调试时请换目录，预检通过后会清理旧业务结果。 |
| `-c` | 可选的持久缓存目录，放在输出目录外。不同序列必须换目录。留空或省略时，中间文件随本次输出管理。 |

按 F5 前核对 `-i` 和 `-o`。调试器不自动生成路径。缺少输出目录时程序会退出，不写日志或报告。
请勿提交个人路径和病例信息。批量测试另按[批量运行指南](batch.md#输入清单与参数)指定目录。

受管工作站的普通开发者可在个人工作副本中运行 `./dev init`，在 VS Code 选择 `.venv/bin/python`。
如果已有的 `.venv` 是共享环境的符号链接，初始化会停止。请先核对链接，保留共享目标，只移走个人副本中的链接后再初始化。
打包直接运行 `./dev build`，需要重装构建依赖时运行 `./dev build --refresh-runtime`。这两条命令都不依赖开发环境。
详见[受管工作站的安装权限](../production.md#受管工作站的安装权限)。

## Linux / macOS 安装依赖

以下步骤供非受管机器按 `requirements.txt` 安装基础依赖。需要锁定的开发环境时用[一键初始化](../../README.md#新机器一键初始化)。

```bash
bash scripts/install_linux.sh
```

如果不使用安装脚本，也可以手动执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Windows 安装依赖

在 PowerShell 中运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```

如果不使用安装脚本，也可以手动执行：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

如果系统没有 `py` 命令，把 `py -3` 换成 `python`。

## 开发依赖与推理环境

姿态回正使用 `scipy>=1.10,<2`，定位图方向标记和 VRT 角度文字使用 `Pillow>=10.1` 自带的可缩放字体。已有虚拟环境也需重新执行
`python -m pip install -r requirements.txt`；使用发布程序时需重新执行 `dev build`
并更新完整应用包。已有分割缓存可继续复用，原有成片须重新切割才会采用新的方向。

独立转换工具另需安装 `requirements-tools.txt` 中的依赖；
这些工具依赖不随主应用发布。见[转换脚本](../../src/utils/OKT-convert2nii.py)。

`requirements.txt` 只安装本程序的基础影像处理依赖。nnUNet、PyTorch、CUDA 和模型由
现有外部推理环境提供，本程序通过子进程调用。外部命令或外部 Python 路径可在
`src/config/nnuNet_config.json` 中设置；详见 [发布部署手册](../production.md)。
开发和 CI 检查使用 `requirements-dev.txt`，其中额外包含 pytest 和 Ruff。

## 修改代码和配置

- 默认流水线按前处理、分割、空间校正、标签定位、解剖分析、切片规划、图像重建、校验与报告八阶段运行。改阶段输入输出时，从 [Pipeline](../../src/core/pipeline.py) 跟到生产和消费该结果的阶段，同时核对阶段结果契约和测试。
- 调整部位、模型或切法时，统一修改 `src/config/slice_part_config.json`。先定义标签别名，检查模型规则覆盖所需扫描层厚且闭区间无重叠。分别配置回正输入 `localization.pose` 和具名区域 `localization.regions`，再由 `slice_rules` 引用区域。字段和配套校验见[部位配置说明](../../src/config/README.md)。
- 应用依赖与外部推理环境分别维护。nnUNet、PyTorch、CUDA 和模型由外部环境提供。改推理调用时核对 `src/config/nnuNet_config.json` 和外部适配脚本；改发布流程时用 `./dev build` 验证外置配置和随包适配脚本。
- 运行 CLI 或病例回归时，为每个并行任务分配独占的 `-o` 输出目录。预检成功后会清理该目录的旧业务结果。第一、二阶段持久缓存位于 `-c`，共享缓存时保留写锁和等待后复查逻辑。
- 改跨序列复用时，按请求中的同一检查母目录核验影像体素、物理几何和相应缓存的适用条件。命中后仍按当前请求生成最终 DICOM、UID、源影像引用和报告。
- 调整交付时，核对[报告写入](../../src/core/delivery_report.py)、[第八阶段校验](../../src/stages/stage_reporting.py)和相应测试。`report.json` 原子发布，失败报告包含 `Success=false`、错误消息和空 `PlaneList`。改 DICOM 写出时保留 SimpleITK/GDCM 的进程内串行写盘保护和第八阶段对最终文件的校验。
- 文档写到模型 ID、时限或设备时，先用部位和扫描层厚匹配 `slice_part_config.json`，再查命中 ID 在 `nnuNet_config.json` 中的覆盖值。区分仓库配置、内建兜底和现场实测值；完整映射维护在[部位配置说明](../../src/config/README.md#model_rules)。

## 验证变更

源码开发和 CI 使用 Python 3.10 或 3.11。以下命令从项目根目录运行。在项目 `.venv` 中安装 `requirements-dev.txt`，再按改动选择验证。

- 本机测试数据位于 `/data/shared/datasets`，按上肢、下肢、椎、腹部分类，病例目录名称标明部位及侧别等信息。需要真实病例验证时按任务选择并核对对应数据。

- 修改部位配置后，用项目 Python 执行 `python -m json.tool src/config/slice_part_config.json` 和 `python -c "from src.config import load_slice_part_config; load_slice_part_config()"`，分别检查 JSON 语法和业务规则。相关回归可运行 `bash scripts/test.sh tests/test_config_loader.py tests/test_segmentation_model_matching.py`。
- 修改业务行为时补齐对应回归。Linux/macOS 用 `bash scripts/test.sh`，Windows 用 `.\scripts\test.ps1`，均可追加 pytest 文件或用例参数。检查文档与实现的一致性可运行 `bash scripts/test.sh tests/test_documentation_consistency.py`。
- 核对批量病例参数时先设置 `APF_DICOM_ROOT` 和 `APF_RESULT_ROOT`，再用 `bash scripts/batch_test_plan.sh --dry-run` 打印命令。缺少清单中的输入目录时跳过对应命令，并以 1 退出。批量入口从脚本内的 `SLICE_TYPE_CONFIGS` 取值，VS Code 启动配置只作用于相应的调试入口。
- 验证重建优化时，基线和修改版使用相同的原图、分割结果和请求，分别写入独立目录。用 `python -m scripts.compare_results 基准结果目录 待比较结果目录` 比较交付报告，再核对 DICOM 数量、解码像素、位置、方向、间距和层厚。测阶段耗时时关闭 profiler，并保持缓存状态一致。
- 验证外部推理环境时，使用新输出和空缓存，确认本次确实执行了分割。验证方案 6 的 GPU 输入重采样时，在配置的外部解释器中运行指南的 CuPy 三次插值检查，再从本次 nnUNet 日志核对实际后端。`identity` 表示本例无需改变尺寸。
- 复现完整 [CI 检查](../../.github/workflows/ci.yml)时，在已激活的项目环境中依次运行以下命令。修改批量脚本时另运行 `bash -n scripts/batch_test_plan.sh`。

```bash
python -m compileall -q main.py src scripts tests
python -m ruff check dev main.py src tests scripts
python -m pytest -q
```

### 中文日志解码失败

若诊断测试在读取 `DebugLog.txt` 时出现 `UnicodeDecodeError`，先看报错用的编码。[诊断模块](../../src/diagnostics.py)按 UTF-8 写日志，[相关测试](../../tests/test_task_diagnostics.py)中未显式指定编码的 `Path.read_text()` 会受进程区域设置影响。报错指向 `ascii` 时，可在当前命令启用 Python UTF-8 模式复核。

```bash
PYTHONUTF8=1 bash scripts/test.sh tests/test_task_diagnostics.py
```

同样的前缀适用于[无图 SVN 副本的回归命令](../../README.md#示例图检查)。仅对本次进程及其子进程生效，无需修改系统语言或重写已有日志。
