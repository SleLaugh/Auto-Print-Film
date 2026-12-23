# AutoPrintFilm

AutoPrintFilm 从 DICOM 序列生成成片、定位图和交付报告。纯 [ORIGINAL 原图出片](#original-原图出片)直接取片或合层，无需 NIfTI、nnUNet、GPU 或模型文件。

模型切法默认按八个阶段执行。

```text
1 前处理 -> 2 分割 -> 3 空间校正 -> 4 标签定位
-> 5 解剖分析 -> 6 切片规划 -> 7 图像重建 -> 8 校验与报告
```

相同影像序列可选启用跨序列缓存复用，默认关闭。服务仅额外传同一检查的母目录，
Python 内部判断影像与切割配置是否匹配；用法见 [相同序列缓存复用](docs/series-reuse.md)。

## 环境要求

- 源码开发：Python 3.10 或 3.11、pip；发布程序已自带应用运行时
- 模型切法需要外部 nnUNet 推理环境，GPU 推理所需的 PyTorch / CUDA 在该环境中维护
- 模型切法使用的 nnUNet 模型文件需放在本机可访问的目录，并通过环境变量或配置文件指定

## 生产发布

在项目根目录执行 `dev build`，用 PyInstaller onedir 生成带基础依赖的 Linux x86_64
可执行程序发布包：

```bash
dev build
```

直接入口为 `dist/AutoPrintFilm/AutoPrintFilm`，压缩包为
`dist/AutoPrintFilm-linux-x64.tar.gz`。整体移动应用目录，保留 `_internal/` 和符号链接；
生产端无需安装应用 Python 或运行 `main.py`；外部推理所需的适配脚本随包放在
`_internal/nnunet_adapter/`，由已有的 nnUNet Python 环境执行。
JSON 配置外置于产物的 `src/config/`，可直接编辑；每次构建默认同步当前源码的全部
JSON 配置，应用目录和压缩包都会包含。仅在需要沿用上次 `dist` 中的配置修改时使用
`dev build --keep-config`。
nnUNet、PyTorch 和模型继续使用外部环境，通过 `nnuNet_config.json` 配置路径，不打入包。
新机器克隆项目后先运行一次 `./dev install-command`，或直接使用 `./dev build`。
当前 .NET Worker 初始化时校验 `ExecutablePath`。路径为空或文件不存在时初始化失败；配置有效时直接启动该程序。服务调用路径示例为
`/home/peng/03_data/demo/Project/发布/AutoSliceServer/AutoPrintFilm`；移动目录后同步调整
服务配置中的 `ExecutablePath`。只有使用尚未支持该字段的旧 Worker 时，才需先改造并
重新发布 Worker。
解压、Worker 构建和配置步骤见 [发布部署手册](docs/production.md)。当前构建基线为
Ubuntu 22.04 Linux x86_64，其他平台需另行验证兼容性。
下文安装、开发测试与批量运行脚本仅提供于源码仓库。

## Linux / macOS 安装依赖

在一台新电脑上下载项目后，进入项目目录运行：

```bash
git clone <你的仓库地址>
cd AutoPrintFilm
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
git clone <你的仓库地址>
cd AutoPrintFilm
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

姿态回正使用 `scipy>=1.10,<2`，定位图方向标记和 VRT 角度文字使用 `Pillow>=10.1` 自带的可缩放字体。已有虚拟环境也需重新执行
`python -m pip install -r requirements.txt`；使用发布程序时需重新执行 `dev build`
并更新完整应用包。已有分割缓存可继续复用，原有成片须重新切割才会采用新的方向。

独立转换工具另需安装 `requirements-tools.txt` 中的依赖；
这些工具依赖不随主应用发布。见[转换脚本](src/utils/OKT-convert2nii.py)。

## 配置外部 nnUNet

分割阶段通过项目的推理入口调用外部 nnUNet。应用依赖安装不会安装 nnUNet，仍需配置
已有的 nnUNet/PyTorch Python 环境和模型目录。

默认配置文件是：

```text
src/config/nnuNet_config.json
```

本项目使用已有权重推理。下例保留项目适配入口和模型设备映射。请将模型目录和外部 Python 路径换成目标机的实际位置。

```json
{
  "nnUNet_results": "/home/peng/03_data/00_nnUnet/model/nnUNet_results",
  "nnUNet_predict_command": "src/inference/nnunet_gpu_export.py",
  "nnUNet_python": "/home/peng/opt/fsl/bin/python",
  "acceleration_scheme": "scheme6",
  "export_resampling_device_by_model": {
    "292": "gpu",
    "315": "gpu",
    "901": "gpu",
    "902": "gpu",
    "903": "gpu"
  }
}
```

`export_resampling_device_by_model` 的键为模型 ID 字符串，值只能是 `cpu` 或 `gpu`。
当前脊柱模型 `292`、颅脑 `901`、髋骨 `902`、肺部 `903` 均配置为 GPU 重采样；
肋骨 `295`、肩关节 `930`、肱骨 `931`、股骨 `936`、腕关节 `942`、手 `943`、尺桡骨与全手 `952`、胫腓骨 `948`、踝关节 `954`、足 `955`、全腿 `956`、肘关节 `957`、膝关节 `953` 和腹部 `701` 默认使用 CPU 重采样。`315` 仍保留 GPU 配置，但当前切割部位规则
没有使用它。完整层厚对应关系见[模型选择表](src/config/README.md#model_rules)。
若要让某个模型使用 CPU，将对应值改为 `cpu`，例如 `"903": "cpu"`；其他模型也可按
同样方式添加。应用按本次实际选中的正整数模型 ID 精确匹配。
`acceleration_scheme` 选择加速方案，设备映射仍用 `gpu` / `cpu`：

| 方案 | 配置为 `gpu` 的模型使用的处理 |
| --- | --- |
| `scheme2` | 保留现有 GPU 输出重采样，标签判定与写盘沿用原流程 |
| `scheme6` | 增加 GPU 输入 cubic 重采样、跳过推理后不用的临时掩膜重采样，并在 GPU 上合并输出标签 |

配置为 `cpu` 或未列出的模型使用 CPU 重采样；这些设置不改变网络预测设备。
方案 6 保留原来的裁剪、临时掩膜创建和归一化，只在没有真实分割输入、也不是级联模型时
跳过临时掩膜的重采样和最终类型转换。设备配置本身不代表已完成对应模型的病例验证。

`nnUNet_results` 指向包含各个 `Dataset<ID>_<名称>` 的模型根目录，不是单个权重文件。
部署时只需复制所用模型的完整训练产物，不需要原始或预处理后的训练数据。
旧配置中的 `nnUNet_raw`、`nnUNet_preprocessed` 可删除，应用不再读取或检查它们。
`nnUNet_predict_command` 的上述相对路径由程序解析：源码运行时使用项目脚本，发布程序
使用包内 `_internal/nnunet_adapter/nnunet_gpu_export.py`，不依赖服务的当前工作目录。
`nnUNet_python` 必须指向已安装 nnUNet、PyTorch 的外部 Python；迁移机器时调整此路径
和模型根目录，不能填主应用的 Python 或 `AutoPrintFilm` 可执行程序。
这项接入不修改外部 nnUNet 安装文件、模型 `plans.json` 或权重，也不需要重新训练。
旧发布包必须先重新构建并更新完整应用目录；升级后调整外置配置，在下一次任务启动生效。
原来的官方 `nnUNetv2_predict` 命令调用仍受支持，详见[生产部署说明](docs/production.md)。

方案 6 的 GPU 输入重采样需要外部 nnUNet Python 可导入 CuPy。可在该外部环境安装与
CUDA 兼容的 CuPy，也可将独立依赖目录通过 `GPU_INPUT_CUPY_PATH` 传给服务及子进程。
部署时在 `nnUNet_python` 指向的解释器里实际执行 CuPy 三次插值，再用新缓存运行需要 GPU 重采样的病例，核对 nnUNet 日志中的后端。
CuPy 不属于主应用的基础依赖。

推理速度和后台进程数可以通过同一 JSON 的顶层字段调整。以下与当前仓库配置一致：

```json
{
  "disable_tta": true,
  "step_size": 0.7,
  "num_processes_preprocessing": 1,
  "num_processes_segmentation_export": 1,
  "export_resampling_threads": 4
}
```

输出重采样保留现有 float32 插值和类型转换顺序；方案 6 在 GPU 中逐类比较并保留最大
分数的标签，只把最终标签下载到 CPU，再沿用原几何恢复和写盘。输入 cubic 使用 float64
工作精度、与本机原 `skimage.resize` 一致的半像素坐标和范围裁剪，不改成线性插值。
输出工作预算至多按 4 GiB 估算，输入 CuPy 分配器上限为 8 GiB，并受空闲显存限制；
这不是整个推理进程的显存硬上限。方案 6 输入缺少 CuPy、CUDA 不可用或预算不足时明确
报错，不静默替换算法；不支持 GPU 标签合并的输出记录原因并回到原导出流程。

方案 6 已在本机模型 `292`、`901`、`902`、`903` 上完成 40 组配对运行，但分割及最终
DICOM 并非全部一致，不能将其视为逐体素无损或成片完全等价的替换。迁移环境及输出差异
见[方案 6 的验证范围](docs/production.md#scheme6-validation)。

`NNUNET_GPU_RESAMPLING` 环境变量默认为 `1`，表示允许按模型配置选择设备；设为 `0`
可全局强制所有模型使用 CPU 重采样，无须逐项修改映射。
方案 2 日志中 `[GPU resampling]` 的 `backend=cuda_float32` 表示实际使用 GPU；CUDA
不可用或参数不支持时记录回退原因。方案 6 的 `[S6 GPU input resampling]` 记录输入设备，
`[S6 preprocessor]` 记录是否跳过临时掩膜，`[S6 GPU merge]` 记录标签合并及回退情况。
直接调用入口时，显式 `-device cpu/mps` 也会关闭 GPU 重采样。
`export_resampling_threads` 只控制 CPU 路径的类别通道并行，取值为 `1` 至 `4`；
仓库保留 `4`，旧配置未提供时为 `1`。设为 `1` 仅关闭 CPU 通道并行，不会关闭 GPU。
CPU 通道并行仅覆盖官方默认重采样器的多通道线性原尺寸恢复，其余情况使用原函数。
它与 `-nps` 的导出进程数不同，不增加服务的任务并发数；GPU 重采样也不改变 TTA 或
滑窗步长。`num_processes_segmentation_export` 继续为 `1`，并发任务仍需共同考虑主机
内存和 GPU 显存占用。

启用项目入口后，`log/nnunet-*.stdout.log` 会追加带 `[AutoPrintFilm nnUNet]` 前缀的
粗阶段耗时，用于区分恢复原尺寸、标签判定及文件写出，不需要开启全部 DebugLog。
已有分割缓存仍直接复用；切换重采样方式后如需重新生成分割，应使用新的缓存目录，
勿删除生产在途缓存。发布时只需应用包自带的适配脚本，无需复制原方案压缩包或测试材料。

Python 分割阶段会把每次推理的标准输出、标准错误实时保存到任务的
`log/nnunet-*.stdout.log`、`log/nnunet-*.stderr.log`，不依赖 DebugLog 开关。
原始进度不再同步转发到控制台或 DebugLog；监测循环直接读取原始日志检测致命崩溃，
并检查单次推理时限，避免控制台读取阻塞监测。需要实时进度时查看这两个日志文件。
外部 Python 及其 worker 启用 `PYTHONFAULTHANDLER=1`，发现段错误等致命崩溃日志后
中止本次推理；即使没有崩溃日志，也有按模型配置的单次推理超时兜底：

```json
{
  "inference_timeout_seconds": 1800,
  "inference_timeout_seconds_by_model": {"315": 180},
  "inference_max_retries": 1
}
```

时限单位为秒，必须为有限正数；模型覆盖项的键为模型 ID 字符串。仓库仍保留 `315`
单次 180 秒的覆盖项，但当前部位规则不使用该模型。当前肺部模型为 `903`，与其他启用
模型一样使用单次 1800 秒的全局时限；`315` 的覆盖项不会自动应用到 `903`。
Linux 下超时、原生崩溃或后台 worker 异常退出后，只有确认本次推理进程组已清理，
才会用全新的临时目录额外重试一次；`inference_max_retries=0` 可关闭重试。
缺少模型等明确配置错误直接失败，重试仍失败时写入失败报告。计时只覆盖单次外部推理，
不包括缓存锁等待和后续重建。C# 不参与超时或重试判断。
这些改动需要重新构建并更新应用包，之后调整 JSON 无需重新打包。

仓库 JSON 设置 `disable_tta=true` 和 `step_size=0.7`。未通过配置或环境指定这两项时，
程序内建值分别为 `false` 和 `0.5`。启用 `disable_tta` 会关闭镜像增强、减少重复推理。
`step_size` 的有效范围为 `0 < step_size <= 1`；增大步长可以减少
滑窗重叠。`num_processes_preprocessing` 和 `num_processes_segmentation_export`
分别对应 nnUNet 的 `-npp`、`-nps`，默认均为 `1`，只接受正整数，拒绝布尔值和浮点数。
环境变量也可使用同名字段，分别接受 `true`/`false`、数值文本和整数文本；Python 显式配置
既支持这些顶层字段，也支持放在 `nnunet` 段中。
单病例的预处理原本实际已限制为 1 个进程；本次默认主要将导出进程池从 3 减为 1，
以减少主机内存和并发资源占用，不改变模型、TTA 或滑窗步长。
如需继续调整，先依据阶段计时确认滑窗预测
是否为主要耗时，再比较其他步长。
这些调整可能影响分割及自动切割定位，应比较实际病例的耗时和切割结果。
分割缓存仍按模型 ID 复用；测试参数变化时使用新的 `-c` 目录，或清理对应的
`<cache>/<model_id>/segmentation/`，否则会跳过推理。

已有 PyInstaller 发布程序需要先重新执行 `dev build` 并更新完整应用包，才能支持新增的
上述字段。升级后直接修改外置 `src/config/nnuNet_config.json`，下一次任务启动生效，
无需再次打包；模型无需重新训练，外部 nnUNet 环境无需重新安装。

下面是模型根目录配置项的空值示例；当前配置保留本机已有的路径，首次发布也会沿用：

```json
{
  "nnUNet_results": ""
}
```

模型路径为空时，程序沿用系统已有的 `nnUNet_results` 环境变量。外部命令入口由
`nnUNet_predict_command` 指定，未配置时从 PATH 查找 `nnUNetv2_predict`。

Linux / macOS 临时设置示例：

```bash
export nnUNet_results=/data/nnUNet_results
```

Windows PowerShell 临时设置示例：

```powershell
$env:nnUNet_results = "D:/nnUNet/nnUNet_results"
```

也可以把配置文件改成固定路径，例如 Linux：

```json
{
  "nnUNet_results": "/data/nnUNet_results"
}
```

Windows 示例：

```json
{
  "nnUNet_results": "D:/nnUNet/nnUNet_results"
}
```

`nnuNet_config.json` 提供全局推理默认值：

```json
{
  "_configuration": "3d_fullres",
  "_fold": "0",
  "_plans": "nnUNetPlans"
}
```

切割部位相关配置统一维护在 `src/config/slice_part_config.json`。同一切割部位可以在
`slice_parts.<切割部位>.model_rules.<检查类型>` 中按原始扫描层厚选择模型，并按字段
覆盖全局默认值。下面是自定义模型规则示例，模型 ID 和训练计划名称需按实际部署填写：

```json
{
  "model_rules": {
    "CT": [
      {
        "scan_thickness_range_mm": { "min": 0.1, "max": 5.0 },
        "specific_model": {
          "model_id": 123,
          "configuration": "3d_lowres",
          "fold": "all",
          "plans": "nnUNetPlans_Custom"
        },
        "broad_model": null
      }
    ]
  }
}
```

| 模型规则字段 | 省略时继承的全局字段 | nnUNet 参数 |
| --- | --- | --- |
| `configuration` | `_configuration` | `-c` |
| `fold` | `_fold` | `-f` |
| `plans` | `_plans` | `-p` |

专项模型和宽泛模型独立继承全局参数。示例模型 `123` 使用自己的 `3d_lowres / all / nnUNetPlans_Custom`。若只填写 `configuration`，`fold` 和 `plans` 仍继承默认。
全局也未填写时，内建默认分别为 `3d_fullres`、`0`、`nnUNetPlans`。
`plans` 是训练计划名称，方案内容保存在模型目录的 `plans.json`；`fold=all` 加载
单独训练的 `fold_all/checkpoint_final.pth`，不表示自动合并所有数字 fold。
模型训练结果应按以下结构放在 `nnUNet_results` 下：

```text
nnUNet_results/
  Dataset<ID>_<名称>/
    nnUNetTrainer__<plans>__<configuration>/
      dataset.json
      plans.json
      fold_<fold>/checkpoint_final.pth
```

应用只在这个模型根目录中按 `Dataset<ID>_` 匹配编号，向 nnUNet 传完整名称，避免不同长度编号
的数字前缀冲突。完整字段说明见 [切割部位配置](src/config/README.md#model_rules)。
旧发布包需重新构建并更新程序后才支持全局 `_plans` 和模型规则的 `plans`；升级后修改
外置 JSON 在下次任务启动时生效。

该文件同时管理切割部位是否启用、模型规则、回正输入、定位区域、允许的状位与切法、范围扩展以及
定位图状位；
新增或调整切割部位时不再同步修改其他配置文件。`nnuNet_config.json` 只保存推理参数
以及模型根目录、外部推理入口。所有已启用 CT 部位均按输入扫描层厚 `0.1–5.0 mm` 连续闭区间
使用各自主模型：脊柱 `292`、颅脑 `901`、髋骨 `902`、肺部 `903`、肋骨 `295`、左右膝 `953`、肩关节四套 `930`、肱骨 `931`、股骨 `936`、尺桡骨与全手 `952`、胫腓骨 `948`、腕关节 `942`、手 `943`、肘关节 `957`、踝关节 `954`、足 `955`、全腿 `956`、腹部 `701`。
低于 0.1 mm 或高于 5.0 mm 时无匹配模型。腹部模型固定 `3d_fullres`、`fold=0`，
`input_orientation=RAS` 按该模型训练约定重排临时推理输入，再将分割恢复到原 CT 网格；
此无插值步骤与解剖回正不同，原 CT 和其他模型输入不变，旧缓存须通过方向标记检查。
该区间是路由准入范围，不代表已验证模型在所有层厚下的分割质量。外部厚度未命中
任何区间或同时命中重叠区间时，分割阶段会明确失败，不会自动选择临近模型。

`localization.pose` 独立配置回正方法和参考标签；`localization.regions` 定义切割区域，
`slice_rules` 按状位与切法引用区域。普通 MPR 的 `whole_range` 使用 `target_labels`
和 `bounds.upper/lower`，边界按“各标签 `edge` → `reduce` → `offset_mm`”计算；CPR 使用
独立的 `spine_range` 首尾标签，椎间隙仍使用 `interspace`。区域确定后再应用六方向外扩，
六个 `face_extension_mm` 字段仍必须显式填写，不外扩填 `0`。
本次直接调整现有格式，`schema_version` 保持 `1`；旧 `whole_range.start_label/end_label`
配置不再接受，部署时程序与配置须一起更新。现已在此框架上接入模型 701 的上腹部、下腹部、全腹部，
左右膝关节另已接入 953 的选侧、回正和清理。腹部区域的 `transverse_source=body` 使用选定头脚范围内的 CT 体表
确定左右、前后覆盖；省略该字段仍使用原有 `labels` 行为。
配置迁移、阶段交接及扩展边界见[回正与区域配置分离设计](docs/superpowers/architecture/2026-11-18-回正与区域配置分离设计.md)；
此前八部位迁移的图像对比和性能数据见[框架迁移验证记录](docs/superpowers/archive/reviews/2026-11-18-回正与区域框架迁移验证记录.md)；
新增腹部规则见[腹部接入设计](docs/superpowers/architecture/2026-11-18-上下腹部接入设计.md)。

统一切割部位配置在应用启动时严格校验。未知字段、重叠模型区间、未在 `label_aliases`
中定义的定位标签、未被切法引用的区域、错误的区域类型、非法范围扩展及非法定位图状位
都会直接阻止任务启动，不能依赖程序静默忽略配置拼写错误。

## 运行

先激活虚拟环境。

Linux / macOS：

```bash
source .venv/bin/activate
python main.py -i /path/to/dicom_dir -o /path/to/output_dir --slice_part 腰椎 --study_type CT --scan_thickness 3.0
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python main.py -i D:\data\dicom_dir -o D:\data\output_dir --slice_part 腰椎 --study_type CT --scan_thickness 3.0
```

`--is_broad_tag true|false` 可选，表示本次命中的医院 Tag 对照是否宽泛。所有模型部位共用此参数，服务端无需维护模型 ID。纯 ORIGINAL 跳过选模。

- `FOOT → 足部 → 左足` 省略该参数或传 `false`，沿用左足当前模型 955。
- `EXTR → 足部 → 左足` 传 `true`，在左足命中的层厚区间内优先使用 [`broad_model`](src/config/README.md#model_rules)。该项省略或为 `null` 时使用 `specific_model`。两种入口都只出左足。
- 当前未配置四肢宽泛权重，两种入口均选 955。若宽泛配置有误、推理时缺少权重或推理失败，任务报错，不自动改用专项模型。

可以通过 `-c`（cache）指定持久化缓存根目录。第一阶段写入并复用 `-c/nifti/`，第二阶段
按模型 ID 写入并复用 `-c/<model_id>/segmentation/`。例如颈椎 CT 选中模型 `292` 时，
分割结果位于 `<cache>/292/segmentation/`；第三阶段及之后的所有产物（包括报告、调试/测试
文件和日志）仍按原逻辑写入 `-o/`：

```text
<output>/
└── ...                    # 第三阶段及之后的本次输出

<cache>/
├── nifti/                 # 第一阶段缓存，可复用
└── 292/
    └── segmentation/      # 第二阶段缓存，可复用
```

同一原始序列的多个任务可共用一个 `-c`，同时写入各自不同的 `-o`。第一阶段缓存未命中时
由一个进程转换，其他进程等待并复查；已完成缓存只读复用。第二阶段按“缓存目录＋模型 ID”
单写：同模型首次推理只运行一次，等待者随后复用结果；不同模型使用独立锁，可分别推理。
第三至八阶段在各任务输出目录内并行执行。缓存锁文件和活动临时目录不要手动删除。

C# Worker 在同序列没有正式缓存时只启动一个任务，其余任务保持待处理，不占并发名额。
调度时发现正式原始 NIfTI 及至少一个模型的分割缓存已生成，就可并发派发其他部位，
无需等待首任务完成重建或退出。重切时已有正式缓存也可直接并发。
首任务退出后仍无正式缓存时，由一个待处理任务接替。其他序列仍可并发。同一临界区内检查全局
`MaxConcurrentCount`、规范化输出目录及序列占用，并启动登记进程；同一输出目录始终独占。
缓存检查忽略临时目录，存在模型标记时要求与模型目录匹配；不同模型仍各自生成分割缓存。
并发数不会自动根据 GPU 显存调整。
直接使用 CLI 时也须保证各任务的 `-o` 不重叠。推理时限和重试仍由 Python 负责，C# 不增加超时判断。

示例：

```bash
python main.py -i /path/to/dicom_dir -o /path/to/output_dir \
  -c /path/to/cache --slice_part 颈椎 \
  --study_type CT --scan_thickness 1.0
```

### ORIGINAL 原图出片

纯 `ORIGINAL` 直接读取单帧灰阶 DICOM 序列，跳过 NIfTI、模型和部位定位。所有部位共用源图方向与视野，`Plane` 填原片对应状位。三项采样参数全为 0 或省略时逐张输出。只传层厚时按同样的中心间距合层。原图 `FillPercent` 取 0 至 100，50 表示以原图中心放大 1.5 倍，100 为 2 倍。混合请求中的其他切法仍执行原流程。详见[原图出片](docs/superpowers/architecture/2026-12-21-ORIGINAL原图出片设计.md)。

```json
[{"Plane":"横状位","SliceType":"ORIGINAL","SliceThickness":2,"FillPercent":50,"WindowPresets":["原图窗"]}]
```

### 窗宽窗位

ORIGINAL、MPR、CPR、椎间隙选择“原图窗”，或使用宽和位均为 0 的具名预设时，正式片和定位图统一按原片翻页顺序读取本次 DICOM 的首对有效窗值。保留原窗名，缺少有效值则报错。VRT 不使用窗位。

如需为本次任务覆盖窗宽窗位，可传入 `--window_presets` JSON 数组。列表中按
`Name` 匹配 `plane_configs` 使用的窗位名称；未覆盖的名称继续从
`src/config/window_presets.json` 查找。列表可以包含本次 `plane_configs` 未使用的
额外项；如果引用的名称在两个位置都找不到，任务失败并生成 `report.json`：

```bash
python main.py -i /path/to/dicom_dir -o /path/to/output_dir --scan_thickness 3.0 \
  --window_presets '[{"Name":"骨窗","windowWidth":50,"windowLevel":60}]'
```

模型切法可识别的 `--slice_part` 值如下。纯 ORIGINAL 接受额外的非空部位和检查类型名称。

```text
肋骨, 颅脑, 颈椎, 胸椎, 腰椎, 胸腰椎, 全脊柱, 左肩关节带肱骨, 左肩关节不带肱骨, 右肩关节带肱骨, 右肩关节不带肱骨, 左膝关节, 右膝关节, 左肱骨, 右肱骨, 左股骨, 右股骨, 左尺桡骨, 右尺桡骨, 左胫腓骨, 右胫腓骨, 左手, 右手, 左足, 右足, 左腕关节, 右腕关节, 左肘关节, 右肘关节, 左踝关节, 右踝关节, 左全腿, 右全腿, 左全手, 右全手, 肺部, 骶骨, 髋骨, 上腹部, 下腹部, 全腹部
```

当前已启用：肋骨、颅脑、颈椎、胸椎、腰椎、胸腰椎、全脊柱、左右肩关节的带肱骨和不带肱骨四套、左右膝关节、左右肱骨、左右股骨、左右尺桡骨、左右胫腓骨、左右手、左右足、左右腕关节、左右肘关节、左右踝关节、左右全腿、左右全手、肺部、髋骨、上腹部、下腹部、全腹部；
骶骨在模型切法下保留协议值但由预检拒绝。

查看命令帮助：

```bash
python main.py -h
```

## 批量测试计划

仓库提供了固定病例清单脚本，用于批量执行本机测试影像。脚本读取：

```text
/home/peng/03_data/demo/Image/dicom
```

结果输出到：

```text
/home/peng/03_data/demo/Image/result
```

批量脚本会显式向 `main.py` 传入 `--plane_configs`，每个病例都会请求
`横状位`、`矢状位`、`冠状位` 三个状位，并为每个状位输出骨窗、肺窗、
纵隔窗和软组织窗。直接调用 `main.py` 且不传 `--plane_configs` 时，
程序按默认配置只输出横状位。

脚本内 `SLICE_TYPE_CONFIGS` 每项格式为：

```text
切割部位|状位|切割方式|层厚(mm)|层间距(mm)[|FillPercent[|SliceImageCount]]
```

原有五列、六列配置继续可用，第七列为可选数量。只指定 20 张可写
`腰椎|横状位|MPR|0|0|80|20`；不设置取景比例则写 `腰椎|横状位|MPR|0|0||20`，
第六列保留空占位。数量省略、留空或为 `0` 均按未配置处理，非零值必须是正整数。
层厚、层间距用 `0` 表示未配置，三项至少有一项非零。脚本不读取 `.vscode/launch.json`，
完整配置约定见[批量执行与配置透传设计](docs/superpowers/architecture/2026-10-08-批量执行与配置透传设计.md)。

先用预演检查病例目录和部位映射。脚本只对已存在的输入目录打印命令，不启动切片；有病例目录缺失时退出码为 1。

```bash
bash scripts/batch_test_plan.sh --dry-run
```

默认串行执行，每次只跑一个病例：

```bash
bash scripts/batch_test_plan.sh
```

需要异步并发时，用 `--jobs N` 控制最多同时运行的病例数：

```bash
bash scripts/batch_test_plan.sh --jobs 2
```

也可以使用简写：

```bash
bash scripts/batch_test_plan.sh -j 2
```

遇到第一条失败就停止继续启动后续病例：

```bash
bash scripts/batch_test_plan.sh --jobs 2 --stop-on-failure
```

并发任务的单例日志写入各病例输出目录下与 `report.json` 同级的 `log/`：

```text
/home/peng/03_data/demo/Image/result/<病例输出目录>/log
```

程序自身的 `RunLog`、`DebugLog`、`ErrorLog` 也统一保存在该目录中，原有日志正文、
分类和写入规则保持不变。每个病例直接使用固定文件名，不再按日期和小时增加子目录：

```text
log/RunLog.txt
log/DebugLog.txt
log/ErrorLog.txt
log/BatchLog.txt
```

默认 `error_log_file_enabled=true`，推理失败时 `log/ErrorLog.txt` 记录实际命令和
stdout/stderr 各自末尾最多 64 KiB，其余日志开关保持原值；显式关闭错误日志时仍遵守该配置。
完整原始输出实时保存在 `log/nnunet-*.stdout.log` 和 `log/nnunet-*.stderr.log`，
每次尝试使用独立文件名，失败与重试日志均保留，不依赖上述日志开关。
报告摘要优先保留 stdout/stderr 中的具体异常。仅有 `Background workers died`
不能判断为内存不足，也可能是后台进程自身的 Python 异常；应收集本次尝试的两份原始推理日志，
再结合系统的内存终止记录排查。将上述两个进程数设为 1 可减少并发资源占用，不能保证
解决所有后台进程退出。

对比两次批量执行的交付报告（会忽略不同结果目录造成的绝对路径差异）：

```bash
python -m scripts.compare_results \
  /home/peng/03_data/demo/Image/result/基准病例 \
  /home/peng/03_data/demo/Image/result/待比较病例
```

报告一致时退出码为 `0`；发现状态、部位、层厚、状位或切片数量差异时，输出差异路径并以
退出码 `1` 结束。

单 GPU 环境建议先从 `--jobs 2` 试起；如果 nnUNet 显存不足或出现 OOM，
降回 `--jobs 1`。

命中分割缓存后，空间校正、定位和重建仍会执行 CPU 运算。源码 CLI 和发布程序在
加载影像库前，默认将每次 ITK 滤镜运算的线程数限制为 `min(4, CPU 亲和性允许的逻辑 CPU 数)`，
OMP、OpenBLAS、MKL、NumExpr 默认各为 1；已有的对应环境变量会保留。
窗位线程池默认上限为 2。需要调整时，在启动任务前设置：

```bash
AUTOPRINTFILM_NATIVE_THREADS=4 AUTOPRINTFILM_WINDOW_WORKERS=1 \
  bash scripts/batch_test_plan.sh --jobs 3
```

`AUTOPRINTFILM_NATIVE_THREADS` 调整未显式配置的 ITK 线程数；例如已经设置
`ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS` 时，仍以该原生环境变量为准。
`AUTOPRINTFILM_WINDOW_WORKERS` 调整窗位线程池上限；Python 显式构造
`ReconstructionStage` 时的 `max_window_workers` 优先。两项应用环境变量均须为正整数。
这些限制分别控制 ITK 运算和窗位任务，并非整个进程的总线程硬上限；窗位任务内仍可能
调用 ITK，主线程及库的辅助线程也会计入系统线程数。限制不能代替外部任务并发数和
内存限制，也不改变分割缓存。非法应用线程配置会终止任务，并在指定的 `-o` 下尽力写入
失败 `report.json`。无法读取 CPU 亲和性的平台使用系统逻辑 CPU 数计算默认值。
子进程会继承这些环境变量，因此未命中缓存时，外部 nnUNet 的 OMP/BLAS 等线程默认值
也会受影响，除非其启动器自行覆盖；nnUNet 的 `-npp`、`-nps` 进程数仍由原配置控制。
普通 `import main` 不修改调用方的线程环境；嵌入式调用应在加载 NumPy/SimpleITK 前
显式调用 `src.runtime.bootstrap_native_threads()`，或由宿主设置原生线程变量。

仓库日志配置默认开启 `run_log_file_enabled`，关闭 `debug_log_file_enabled`：普通运行状态
保存到 `log/RunLog.txt`，按需开启排障明细后写入 `log/DebugLog.txt`；发布环境仍以外置开关为准。
`DebugLog` 的 `[资源]` 行记录每个阶段开始、完成或失败时的进程资源快照。Linux 下包含
PID、当前 RSS、进程整个运行期间的峰值 RSS、线程数、系统可用内存和已用 swap，
内存单位为 MiB。Linux 可读 `/proc/thread-self/stat` 时，还记录调用线程的
`native_tid` 和最近运行的 `cpu`；这是采样点信息，不表示整个步骤固定在该 CPU 执行。
第三阶段另外记录带 `step=` 的读取分割、椎体序列核实、逐标签主体提取、
标签索引、目标 bbox、镜像候选估计，以及原图/分割旋转与写盘的开始、完成或失败。
第五阶段记录逐椎体主体、四棱柱、姿态及端面分析；第七阶段记录计划及切片采样、
CPR 掩膜、取景、定位图与窗位写出，并附计划、切片或窗位标识。
完成行包含耗时；读取分割后记录图像尺寸、像素类型和实际 ITK 线程数。这些信息通过
DebugLog 保存，需开启 `debug_log_file_enabled`，不需要开启调试影像。快照不是阶段内部的持续采样，不能仅凭
缺少 OOM 日志或一次低内存读数排除系统问题。已有发布包需重新构建后才包含这些改动。
关闭 DebugLog 明细时，新增步骤日志跳过资源采样和计时。需要具体 Python 调用行时，
可独立设置 `logger_config.json` 的 `stack_dump_interval_seconds=60`，每分钟把本进程
各 Python 线程的栈追加到 `log/DebugLog.txt`；默认 `0` 关闭，非零时至少 10 秒。
无需同时开启全部 DebugLog 明细。该功能只打印、不终止任务，正常退出会取消定时记录；
原生段错误/abort 也尽力写入同一文件。启动标记含运行标识、PID、boot ID、时间和环境，
便于同目录重试及外部采样对齐；定时栈可能与普通日志交错。
应用不因这些诊断日志强制同步磁盘。需要常态观察主机时，可运行[独立采集器](docs/host-diagnostics.md)，
将 CPU、内存、进程和显卡采样放在业务进程外。
日志写出不等于故障瞬间已持久化到磁盘，内核 panic 或掉电仍可能丢失末尾内容；
Python 调用栈也不能显示原生库内部完整栈或替代内核转储。
桌面和服务一起卡住时，还应保留系统 journal 与 `/var/lib/systemd/pstore/` 中的内核转储，
详见[系统卡死排查](docs/production.md#系统卡死时保留内核证据)。

### 当前能力范围

每项 `plane_configs` 可选传入 `"FillPercent": 80`，合法范围为 `0 <= FillPercent <= 100`。
MPR、CPR 和椎间隙省略该字段、传 null 或 0 时保留整组目标中心与基础像素间距。VRT 的各档取景见下文[整圈取景](#vrt-整圈取景)。肺/髋普通 MPR 必要时
扩大共同矩阵保护完整源切面。负数、布尔值、字符串和非有限值无效，旧 `line_extent_mode` 已移除。
占比的参照物是输出图像，不是屏幕或查看器缩放百分比，100也不表示原始倍率。

肺部、髋骨的三个普通MPR状位统一使用所选原标签整组包络中心，整组固定面内中心、
倍率与矩阵；末层小标签与空目标层也沿用，不选择肺参考层、不逐层追随髋部目标。
共同目标尺寸为整组标签物理投影包络加每侧 `5 mm`，正数占比不再以完整人体限制放大。
100完整容纳所选标签与余量，框外皮肤、肋骨、腹部、大腿或骶尾结构允许越框。

这六条MPR规则统一配置：

```json
{"basis":"selected_region","margin_mm":5.0,"canvas":"original"}
```

`centering`省略即`group`。`canvas=original`保留第六阶段原画框的Rows、Columns与基础
像素纵横比，按该画框的物理宽高比等比适配部位，不再按目标包络把输出画布收紧成窄条。
第六阶段在原图尺寸可用时已用完整源CT中心角点投影建立基础画框；这里保留的是该画框比例，
中心仍为部位整组包络中点，不复制原CT中心，也不以完整源范围限制放大。

设目标尺寸为T、基础矩阵为N、基础间距为s，正数占比q=FillPercent/100：
共同缩放因子为 `f=max(T/(N*s))/q`，实际间距为`s*f`，物理视野为`N*s*f`。
100的实际视野是在原画框比例内完整容纳T的矩形，不能把两轴视野都写成T/q。
70、50保持同一组中心与矩阵，宽高分别同时扩为100的1/0.7、2倍，向四周扩展；
80同样为1.25倍。所有层直接从完整原CT采样更大范围，不缩小预裁图或补黑框。

整组共同倍率保留各层真实尺寸，肺底少量肺组织不单独放大，髋部横状位也不逐层跳位。
冠状位等小截面或原画框比例与部位比例不同时仍可有空气，100不承诺零空气或任意胶片格满铺。
不拉伸解剖、不裁所选部位；视野外的外围组织可随占比降低重新显示，扫描外缺失组织不能恢复。

配置对象不是请求字段。可选`centering`仍接受`group`、`reference_slice`、`slice_target`；
可选`canvas`接受`target`、`original`，省略为旧`target`紧致画布。参考层/逐层目标中心及
紧致画布仅保留显式兼容方式，不属于这六条默认规则。0/null/省略、颅脑、颈椎、胸椎、
腰椎、胸腰椎、全脊柱、CPR及椎间隙不使用这项肺/髋策略。无策略旧肺/髋计划仍可走人体保护/skin_edge兼容路径。

上腹部、下腹部、全腹部使用所选区域在头脚范围内的 CT 体表覆盖，取景配置为
`{"basis":"selected_region","margin_mm":0.0,"centering":"group","canvas":"target"}`。
正数占比以解析后的完整区域作为共同目标，采用整组中心和目标画布，不因肝肾、髋骨在某层
截面较小而缩窄腹部视野。0/null/省略保持基础间距与已解析区域；原 CT 中未识别出体表的
源层以该层源视野补足左右、前后范围，并记录回退。与躯干连接的手臂保守保留。

其余既有部位正数普通 MPR 仍以原整组投影范围结合厚层内原目标与有界显示上下文确定共同倍率，
逐层按联合 bbox 居中；切割范围仍由 `source_labels` 决定。脊柱上下文从本次模型标签表读取
同类椎体，限制在原目标患者 LPS 头脚物理外缘内，不混入无关器官或未显式选中的 `sacrum`；
0/null/省略不应用这一正数上下文。颅脑仍保留原有脑区及有界 skull 取景，各占比均生效。

椎间隙保持同一部位、同一项状位配置共用裁空前矩阵与物理比例。共同矩阵取末组之前
各组基础矩阵的逐轴中位数，单组用自身；共同尺寸覆盖原投影与逐层联合范围。
可靠时沿面内 LR 对齐对称面，预先容纳新中心到两侧边界的最大距离；证据不足时用 bbox 中心。
0/null/省略仍统一矩阵并保留基础间距。CPR沿原曲面展开有界上下文与目标，厚层掩膜并集
决定共同倍率、当前展开掩膜决定中心；空层回退组中心，路径、offset和厚层采样不变。
真实解剖大小差异保留，不把大小不同的椎体强行拉成一样大。

椎间隙的 `face_extension_mm.left_mm/right_mm/front_mm/back_mm` 在上述共同倍率确定后
扩大最终面内画布，分别保留患者左右、前后的配置余量；斜切时按患者方向投影到实际
row/col 轴，不延长法向层组。各侧按当前间距向外取整为像素，同配置所有间隙使用各侧
最大余量共用画布，PixelSpacing 和倍率保持不变。单侧余量会使图像中心在面内平移，
原采样网格完整嵌入扩展后的画布。正数、0、null 或省略 FillPercent 均支持；四项全 0
或旧计划缺少面内余量快照时，保持原取景行为。超出源 CT 的完整无支持行仍按下述规则裁去。

两轴像素间距始终使用同一倍率，不拉伸解剖。肺/髋正数普通MPR保留原共同矩阵和画框比例，
不做逐张上下 ROI。零占比（0、null 或省略）的普通 MPR 若原本共用面内网格，按全组有效行并集取同一对上下边界。逐层居中、异网格和椎间隙保留逐张裁边。所有窗位使用相同的 HU 像素和几何。
已保留画布的模式及 CPR、定位图、VRT 沿用原路径。详见[共同画框裁边与旧逻辑恢复方法](docs/superpowers/modules/reconstruction/2026-10-08-整组居中与FillPercent取景设计.md#平面成片上下无源支持行裁剪)。

`plane_stack`厚层平均只纳入有效源采样：轴对齐按有效重叠厚度、斜切按有效子平面数归一。
真实空气参与，越界填充值不参与；零支持仍为 `-1024 HU`，不补全扫描外组织。
它不能消除斜切首末层图内完全超出原 CT 的局部黑区；完整横截面需要另行调整范围或方向。

`framing.selected_region`记录`basis`、`margin_mm`、`centering=group`、`canvas=original`及原标签未加余量边界。
肺/髋全部普通MPR的`center_source=group_selected_region`，包含小标签与空目标层；没有默认参考层字段。`framing_target_size_mm` 为共同标签覆盖尺寸加余量，
`slice_target_size_mm` 仅记录当前厚层尺寸；当前正数肺/髋策略不产生 `source_preservation`、
`skin_edge` 或自动身体支持字段。0/null/省略的肺/髋保源诊断仍为 `complete_source_slab`。
DICOM写出真实中心、矩阵、间距与方向；其他模式的逐层居中或上下裁空可引起面内位移，
读取方应尊重逐张几何。CPR是展开图，不能承诺恢复原解剖三维体或与原 CT 精确三维联动。

FillPercent只影响正式切片，Localizer保留固定参考点、方向和首末像素的物理范围。粗显示轴
在绘线前仅对二维背景做线性细化，再在新显示网格上重画约一像素宽的抗锯齿线：轴间距
大于最细显示轴的两倍或大于2mm时，目标间距为最细显示轴间距与1mm的较小值。
这不增加解剖细节，也不重采样整个三维体。MPR白线由第六阶段真实
无限平面求交，仅裁到底图边界或曲面显示网格，不用正式成片视野裁线；切换占比不改变
定位图矩阵、取样、参考点或交线端点与长度。CPR定位线仍投影实际offset中心曲线。

正式切片按未取整的重建HU与实际窗宽窗位映射uint16灰度，各窗共用HU与几何。
GDCM写盘后设置 `RescaleSlope=窗宽/65535`、`RescaleIntercept=窗位-窗宽/2`、
`RescaleType=HU`、`VOILUTFunction=LINEAR_EXACT`；请求覆盖值同时决定像素和窗位标签。
这是出片用派生显示CT，窗内有量化、窗外已截断，定量应读取原始CT。
`Localizer.dcm`是窗化背景加定位线的合成显示数据，`RescaleType=US`，不能用于定量HU测量。
查看器应固定相同实际窗位比较；fit设置和胶片格比例仍可产生屏幕留白，后端不保证任意格子四边铺满。

详细公式、字段和兼容工具见[整组取景设计](docs/superpowers/modules/reconstruction/2026-10-08-整组居中与FillPercent取景设计.md)。
批量脚本默认显式传入80%，不读取 `launch.json`；第六项填0或省略可关闭缩放。
旧输出需要重新切割才会更新；不新增正式成片PNG，调试定位图PNG保留。

当前正式注册 CT 的横状位、矢状位和冠状位重建能力：

- 肋骨、颈椎、胸椎、腰椎、胸腰椎、全脊柱、肺部、颅脑、髋骨、上腹部、下腹部、全腹部三状位均支持基础 `MPR`；
- 每项 `plane_configs` 通过 `SliceType` 显式选择 `MPR`、`CPR`、`椎间隙`、`VRT` 或 `ORIGINAL`，
  未传时默认 `MPR`，系统不再按部位和状位自动改变切法；
- 颈椎、腰椎横状位额外支持 `椎间隙`；当前颈椎配置只生成 `C2_C3` 至
  `C6_C7`，不生成包含环椎 C1 的 `C1_C2`；
- 颈椎、胸椎、腰椎、胸腰椎、全脊柱的冠状位、矢状位额外支持 `CPR`；
- 不支持的部位、状位和 `SliceType` 组合会在清理输出目录前由预检拒绝。

[肋骨三状位](docs/superpowers/architecture/2026-12-23-肋骨横状位设计.md)使用 `--slice_part 肋骨`，可单独或组合请求三状位 MPR。正式片只保留双侧肋骨。每例横状位统一斜切，冠状位和矢状位沿胸廓基础方向排层。定位图显示肋骨投影与实际切线。下例参数用于病例对照，层厚与间距可按请求调整。

```json
[
  {"Plane":"横状位","SliceType":"MPR","SliceThickness":5,"SliceSpacing":5,"FillPercent":90,"WindowPresets":["骨窗"]},
  {"Plane":"冠状位","SliceType":"MPR","SliceThickness":5,"SliceSpacing":5,"FillPercent":90,"WindowPresets":["骨窗"]},
  {"Plane":"矢状位","SliceType":"MPR","SliceThickness":5,"SliceSpacing":5,"FillPercent":90,"WindowPresets":["骨窗"]}
]
```

肩关节示例可传 `--slice_part 左肩关节不带肱骨`。四套共用模型 930，同侧两版仅在 VRT 投射时改变肱骨的可见性。[肩关节出片设计](docs/superpowers/architecture/2026-12-09-肩关节分侧与肱骨显示设计.md)

大臂、大腿、小臂和小腿分别用肱骨、股骨、尺桡骨和胫腓骨的名称，加左或右作为请求部位，例如 `--slice_part 右尺桡骨`。四者均支持横状位 MPR 和横、冠、矢三个旋转方向的骨骼灰度 VRT，可在同一个请求中组合。横切覆盖本侧可见骨段，定位面通过骨干中心。双骨模型用同侧两根骨定向。单侧图像缺少可独立核验的侧标时，调用方须给出正确侧别。

手足分别传 `--slice_part 左手`、`右手`、`左足` 或 `右足`。手从腕向指尖排层，足从脚尖向脚后跟排层。支持横状位 MPR、冠状定位图和三状位骨骼灰度 VRT。单侧扫描按请求侧，双侧同扫分别请求。模型未标出的末节可能不在出片范围内。[手足分侧、朝向与覆盖](docs/superpowers/architecture/2026-12-08-四肢横状位与VRT设计.md#手足一期)

腕关节、肘关节、踝关节、全腿和全手也按左、右分别请求，例如 `--slice_part 左腕关节`。支持横状位 MPR 和三状位骨骼灰度 VRT。“全手”指从肱骨到指尖的整条上肢，全腿从股骨到足趾。腕踝保留腕骨或跗骨及约 50 mm 的邻近双骨。肘关节按模型可见的肘周骨取景，使用患者坐标近似定向。关键骨群缺失或无法可靠配对时，本次请求停止。详见[范围和病例限制](docs/superpowers/architecture/2026-12-08-四肢横状位与VRT设计.md#腕肘踝全腿和全手一期)。

膝关节 CT 试点使用 `--slice_part 左膝关节` 或 `右膝关节`，两个部位共用 953 模型。为已有部位启用 VRT 或注册新部位的步骤见[配置接入说明](src/config/README.md#给部位启用-vrt)。

VRT 暂定 14 种渲染方式，名称、服务端选型值、请求枚举和示例文件主名统一使用中文，各部位共用。当前可执行「骨骼灰度」，其余方式可查看示例并记录选型。请求只接受清单中的中文枚举值，报告和输出目录使用同名中文。[渲染方式与示例图](docs/superpowers/modules/viewer/VRT渲染方案/README.md) · [Web 清单](docs/superpowers/modules/viewer/VRT渲染方案/catalog.json)

左右膝的横状位骨窗可从对应目录的任一数字 DICOM 打开整组。在 ITK-SNAP 默认体位中，轴面上方是膝前，髌骨在前；左膝腓骨在胫骨的画面右侧，右膝在左侧。两侧各用独立的标准体位坐标，序列名称标明左膝或右膝。新增四肢遵循[标准体位交付规则](docs/superpowers/architecture/2026-12-08-四肢横状位与VRT设计.md#所有四肢默认以本侧标准解剖体位交付)。

同目录的 MPR 定位图按本侧标准冠状面取样。单膝和双膝均以本侧关节为画面中心，必要时沿头足方向对称补行，以显示首末切层。两侧均为头（H）在上、足（F）在下、患者右（R）在画面左侧、患者左（L）在画面右侧。对照两侧时看序列名称的左膝或右膝，或 DICOM 的 Laterality。本侧目标居中目前只用于四肢。所有部位的定位图在各窗标出实际四向。脊柱与躯干沿用各自的定位图画框和参考层。短边不足 12 像素时在序列名中读取四向，出片总览在图外标注。详见[定位图状位、居中与方向](docs/superpowers/modules/dicom/2026-10-08-定位图状位配置与取景隔离设计.md#各部位定位图的居中与方向约定)。

#### VRT 整圈取景

在 VRT 项传入 `"FillPercent": 80`，表示希望可见目标的最大投影尺寸占画幅的 80%。同一组视角将可见骨段的上下中点放在画面中央，整圈使用同一倍率，每侧保留至少 5 mm。省略、null 或 0 也上下居中，默认尽量保留基础视野；正数档按实际占比调整采样间距。定位图以解剖关节为中心，各档共用同一视野和投射深度。见[全局定位图占比规则](docs/superpowers/modules/dicom/2026-10-08-定位图状位配置与取景隔离设计.md#与正式切片及-fillpercent-隔离)。报告中的 `CenterLPS` 为解剖中心，`ViewCenterLPS` 为正式图及旋转预览的画面中心。正数档可在报告的区域中对照 `FillPercent`、`ActualFillPercent`、正式视野 `FieldMM` 和定位图视野 `LocalizerFieldMM`。详见[整圈取景设计](docs/superpowers/modules/reconstruction/2026-10-08-整组居中与FillPercent取景设计.md#vrt-整圈显示百分比2026-12-09)。

**在 ITK-SNAP 中查看 VRT 切割结果**

每次使用支持多帧预览的版本成功生成 VRT，每组都会自动输出 `预览/VRT.dcm`。在 ITK-SNAP 中点击 **Open Image**，选择这个文件，在显示完整投影的窗口滚动鼠标即可切换角度。例如，冠状位骨骼灰度的文件位于 `冠状位/骨骼灰度/预览/VRT.dcm`。程序对接可从 `report.json` 中该组的 `PreviewPath` 读取完整路径。

查看旋转方向和文字时打开同组的 `Localizer.png`，它保留配置的观察端。需要读取定位图投影几何时打开 `Localizer.dcm`。ITK-SNAP 默认轴位按足端观察，头端进入的 VRT 定位图在这个窗格中可能连同文字一起水平翻转。底图是沿该组旋转轴看的骨骼 VRT。圆内箭头从各角度指向关节中心，圆外弧箭头指示翻到下一张时的转向。例如横状位 12 张时，0° 在图上方，从患者前方看；沿弧箭头翻到第 2 张是左前方 30°，第 4 张是左侧 90°。

四边的大字母标明本侧回正后的解剖方向：A/P 为前/后，H/F 为头/足，L/R 为患者左/右。当前左右膝采用下列配置。定位图从各状位的解剖旋转轴正侧进入；横状位从大腿朝小腿看，正式旋转片仍保持大腿在上、小腿在下。

| 标准体位下的旋转状位 | 定位底图视线 | 第 1 张正式 VRT（0°） |
| --- | --- | --- |
| 横状位 | H→F，从头侧向足侧看 | A→P，从前向后看 |
| 冠状位 | P→A，从后向前看 | H→F，从头侧向足侧看 |
| 矢状位 | L→R，从患者左侧向右侧看 | H→F，从头侧向足侧看 |

如果 ITK-SNAP 3.8 在选择 `views` 系列后显示 `std::bad_alloc`，请改选上述多帧文件。`1.dcm`、`2.dcm` 等各保存一个旋转视角，`Localizer.dcm` 是定位图。3.8 版尝试按患者切片位置排列这组单帧投影时可能报错。旧结果若缺少预览文件，可用支持预览的版本重新生成 VRT，并指定新的输出目录以保留旧结果。

左膝调试示例使用 1 mm 源序列，传入 `--slice_part 左膝关节 --scan_thickness 1.0`，并将下列数组作为 `--plane_configs`。横状位骨窗 MPR 的输出层厚、层间距均为 3 mm，张数传 0 表示按覆盖范围计算。冠状位骨骼灰度 VRT 输出 12 张旋转图。

```json
[
  {"Plane":"横状位","SliceType":"MPR","SliceThickness":3,"SliceSpacing":3,"SliceImageCount":0,"WindowPresets":["骨窗"]},
  {"Plane":"冠状位","SliceType":"VRT","RenderMode":"骨骼灰度","SliceImageCount":12}
]
```

本例的冠状位 VRT 从头侧观察，绕回正后的后向轴每次转 30°。左右膝也支持横状位和矢状位 VRT，分别绕头向轴和左向轴旋转。三个状位共用同侧膝关节解剖标志点。定位图单列。两组输出共用同侧清理后的 CT 和解剖坐标。详见[膝关节试点设计](docs/superpowers/architecture/2026-12-08-四肢横状位与VRT设计.md)。

原独立切割部位 `脊柱` 更名为 `胸腰椎`：`SlicePart=胸腰椎` 使用 `C7`–`S1`
整体范围，包含 C7、T1–T12、L1–L5、S1，共 19 个椎体。新增 `SlicePart=全脊柱`
使用 `C2`–`S1` 整体范围，包含 C2–C7、T1–T12、L1–L5、S1，共 24 个椎体。
两者使用相同模型、切割步骤和重建算法，均支持三状位 MPR 与冠状位、矢状位 CPR，
不配置椎间隙；MPR 的 `default` 与 CPR 的 `cpr_range` 独立定义，当前标签覆盖一致，CPR 不排除椎体。
调用方应使用新的部位名称；颈椎、胸椎和腰椎各自的配置范围保持不变。

腹部的协议名称为 `上腹部`、`下腹部`、`全腹部`，仅支持 CT 三状位 MPR：

| 部位 | 头侧上界 | 脚侧下界 |
| --- | --- | --- |
| 上腹部 | 肝脏上界 | 左右髋骨上界中较高者 |
| 下腹部 | 左右肾上界中较高者，再向头侧延伸 `30 mm` | 左右股骨上界中较高者 |
| 全腹部 | 肝脏上界 | 左右股骨上界中较高者 |

全腹部沿用上腹部的肝上界和下腹部的股骨上界，目标标签为肝、双髋和双股骨，
不依赖双肾或肾上方 `30 mm` 偏移。边界在双髋回正得到的方向中计算；这是复用既有
髋部方向估计，不承诺通用临床标准定位。
模型 701 的股骨标签包含股骨头，但没有独立股骨头标签，当前以股骨上端近似股骨头上界；
肾上方固定 `30 mm` 是范围定义，不能据此宣称已验证实际肾上腺覆盖。必需标签缺失或
上下边界反转时失败。六方向外扩初始均为 `0`；横、冠状位使用矢状定位图，矢状位使用冠状定位图。
CT 普通 MPR 在第七阶段采样前尝试去床板。可在 [slice_part_config.json](src/config/slice_part_config.json) 的对应部位将 `remove_table` 设为 `false`，单独关闭体素清理。上腹部、下腹部、全腹部、肺部、髋骨、胸椎、腰椎、胸腰椎和全脊柱默认开启。开关不改变切层、画幅或定位图。详见[体素去床板设计](docs/superpowers/modules/reconstruction/2026-12-11-体素去床板设计.md)。

腹部取景尝试排除后方薄床翼。正式片只清理多层位置稳定、与人体可区分的床板，贴身或不确定时允许残留。原 CT 和定位底图保留。详见[腹部接入设计](docs/superpowers/architecture/2026-11-18-上下腹部接入设计.md#腹部去床板与保留条件)。

当前启用部位的整切 MPR 使用第五阶段的解剖坐标；颈椎横状位另用专属坐标。颅脑、髋骨和可靠双侧肺
使用左右镜像对称面，颈椎、胸椎、腰椎、胸腰椎、全脊柱汇聚可靠逐椎体左右方向。颅脑在左右轴确定后，
默认从完整 `brain` 的物理体素在 AP/SI 平面内估计形态主轴，只绕左右轴调整前后倾角，
三个状位共同使用更新后的坐标；这是脑形态斜切，不代表听眦线或 AC-PC 对齐。
倾角逐病例计算，不设绝对角度上下限；是否采用由脑区完整性、形态稳定性和方向一致性判断。
证据不足时保留原 AP 投影并记录回退原因。除颈椎横状位外，脊柱、肺部、髋骨的普通整切 MPR
保留输入前后倾角，不额外抬头、低头：
AP 取输入 AP 基准在 LR 正交平面内的投影，SI 由 LR 与 AP 叉积构造，
不通过首尾质心连线把脊柱整体摆竖直。
肺本体镜像仅因形态质量不足被拒绝时，可使用本次模型明确提供的 `pleural effusion`
标签补充胸膜腔轮廓，再执行相同的镜像与双侧质量检查；不纳入心包或未知标签，
不放宽门槛，切割中心和范围仍由原肺主体决定。缺少辅助标签或证据仍不足时继续回退。
质量不足时记录警告并保留患者参考三轴。回正采用刚性采样，不强行镜像或变形组织，
也不保证左右解剖完全对称。详见[统一姿态设计](docs/superpowers/modules/reconstruction/2026-10-16-统一解剖姿态与三状位回正设计.md)。

姿态参考由 `patient_reference_axes` 统一消除存储轴的正负歧义，头侧按患者 LPS
`+Z` 确定；冠状、矢状成片头侧向上，不随单个存储轴反向而倒置。该参考只校正
方向符号，保留已有斜扫描角度；体素到物理点的换算仍使用原始 `direction`、
`origin` 和 `spacing`。头脚符号校准本身不改变俯仰；颅脑形态斜切是第五阶段另行进行的方向估计。
所有正式矢状位 MPR、CPR 的阅读方向一致：左到右为患者前到后，上到下为头到脚；
脊柱图像中椎体在左、后方棘突在右。CPR 的显示方向不改变曲面堆叠位置和切片顺序。

颅脑的方向与三状位基础范围都由 `brain` 决定，骨标签不会延长层组或增加面部、下颌切片。
横状位 MPR 当前通过 `face_extension_mm` 默认向头侧补 `10 mm`、下侧不补，改善脑区边界
与骨性颅顶之间的覆盖差；冠状位、矢状位没有这项默认余量。这是工程余量，不保证
所有病例均完整包含颅顶，也不能补出源扫描缺失的组织。
第五阶段从本次分割对应的 `dataset.json` 解析 `skull` 的实际 ID 并检查分割中是否有骨体素。第六阶段把横状位头侧取景余量写入计划。第七阶段按最终头脚轴筛选取景用骨体素：下界取脑区下界，上界对横状位计入计划余量，仅纳入物理支撑与该范围有正重叠的部分。缺少可用骨标签时
仅用脑区取景并告警；脑区接触源图像边界时报告截断风险，不补出扫描外组织。
定位图 CT 背景仍可能显示脸和下颌，定位线按实际切面绘制，不能缩短线条伪装切片范围。
Localizer 保留固定参考点、方向和首末像素物理范围；粗网格按通用定位图规则细化，
不随 FillPercent 缩放、裁切或移动。MPR 白线
按第六阶段真实平面横穿底图，仅裁到底图边界，长度不随正式切片取景变化。
定位线表示切面位置与方向，不表示正式切片的有限视野。
开启调试文件后，可在
`metadata/localization_result.json` 的 `anatomical_geometry_diagnostics.pitch` 查看采用状态、
角度和回退原因，并结合 `slice_plans.json`、`Localizer.dcm` 复核真实切面。
原有 `--slice_part 颅脑` 和状位参数可直接使用，无需新增配置；已有分割缓存可复用，
成片需重新切割。方法、门槛与限制见[颅脑形态斜切设计](docs/superpowers/modules/reconstruction/2026-10-20-颅脑形态斜切设计.md)。

镜像拟合还检查左右方向是否唯一：涉及 LR 的近重根子空间、圆柱类目标缺少角向
信息、许可角度内存在等价对称面时会拒绝姿态更新。仅 AP/SI 特征值相近而 LR
独立时，不因此拒绝可靠左右方向。

颈椎、腰椎椎间隙使用相邻椎体可靠的局部左右方向处理侧倾，同时保留各间隙的
斜切位置；质量不足时明确回退。切片仍按上位椎体到下位椎体排列；排列方向不决定
画面上下。像素采样与 DICOM 方向、位置标签使用同一套实际坐标。

MPR、CPR、椎间隙的每个 `plane_configs` 配置可传 `SliceThickness`（层厚）、`SliceSpacing`（层间距）
和 `SliceImageCount`（数量），分别记为 `t`、`s`、`c`。`t` 是单张图沿法向覆盖的毫米厚度，
`s` 是相邻中心面沿堆叠方向的毫米距离，`c` 是每个实际切割区域的张数。
三项至少传入其中一项。第六阶段取得当前
部位在该状位上的有效范围后计算缺少的参数。总范围统一按
`层厚 + (数量 - 1) × 层间距` 计算，首张和末张影像的厚层外缘对应总范围边界。
三项中的任意一项传入 `0`、`null` 时与省略该字段含义相同；三项均为 `0` 或均未配置时，
请求校验失败。负数不表示未配置，仍属于非法输入，数量必须是正整数。

- 只传数量时，严格输出该数量的切片，层厚和层间距都取 `有效范围 ÷ 数量`；
- 只传层厚时，层间距取同样的值，再计算能够覆盖有效范围的最少数量；
- 只传层间距时，层厚取同样的值，再计算能够覆盖有效范围的最少数量；
- 只传层厚和层间距时，系统计算能够覆盖有效范围的最少数量；
- 只传层厚和数量时，系统计算层间距；
- 只传层间距和数量时，系统计算层厚；
- 三项全部传入且总范围大于有效范围时，首尾各外扩差值的一半；
- 三项全部传入且总范围小于有效范围时，保持数量不变，层厚和层间距都调整为
  `有效范围 ÷ 数量`。

例如有效范围为 100 mm 时，`(层厚, 层间距, 数量)` 传入 `(0, 0, 20)`、
`(5, 0, 0)` 或 `(0, 5, 0)`，实际采样参数均为 `(5 mm, 5 mm, 20)`。
只传层厚或层间距而有效范围不能被该值整除时，数量向上取整，超出部分仍在首尾均等外扩。
只传 `c=1` 时生成一张，`t=s=有效范围`。只传数量而有效范围为 0，或均分后厚度不大于
`0.001 mm` 时，明确报错；只传层厚或间距而范围不超过该厚度时，仍可用一张覆盖。
原双参数、三参数规则及范围容差保持不变，完整公式与边界见
[切片区间完整覆盖设计（2026-11-18 更新）](docs/superpowers/modules/slicing/2026-07-20-切片区间完整覆盖设计.md)。

普通 MPR 的 `face_extension_mm` 六面扩展先计入有效范围，再执行上述计算。椎间隙仅将
`top_mm`、`bottom_mm` 按既有规则计入层组范围，前后左右四项用于最终成片面内扩展，
不改变法向层组范围。椎间隙对每个有效间隙使用同一份配置，例如数量为 20、识别出 5 个有效间隙时，会生成
5 个重建区域、共 100 张物理切片；某个间隙缺失时只跳过该区域，不把它的数量分配
给其他间隙。
同一请求允许存在多份相同状位但采样参数不同的配置。所有配置按请求顺序获得全局
唯一的 `配置01`、`配置02` 等 `ConfigId`。重复状位按出现顺序使用 `横状位`、
`横状位1`、`横状位2` 这样的唯一输出名称，直接隔离各自目录；`report.json` 中各项
`Plane` 仍返回基础医学状位 `横状位`，具体目录由 `RegionList.Path` 返回。

`report.json` 是每次任务的固定完成标记，顶层返回布尔值 `Success`、文本 `Message`、
`SlicePart`、`StudyType`、数值类型的 `ScanThickness` 和 `PlaneList`。成功时
`Success=true`，返回实际生成的切片结果；全部请求区间有效时 `Message` 为空，
部分脊柱椎间区间因标签或几何不足被跳过时，`Message` 说明跳过的区间及原因。如果只请求椎间隙且所有区间都被跳过，当前也可能返回 `Success=true`，所有窗位的 `RegionList` 均为空。详见[交付报告的空计划边界](docs/superpowers/architecture/2026-10-08-交付报告与响应契约设计.md#交付-reportjson)。
参数解析、预检或任一处理阶段失败
时仍会原子写入该文件，`Success=false`、`Message` 为错误信息、`PlaneList` 为空。
每个成功状位配置保留调用方原始传入的 `SliceThickness`、`SliceSpacing`、
`SliceImageCount`，包括用来表示未配置的 `0`。实际输出按目录顺序组织为
`WindowPresetList -> RegionList`；VRT 区域返回相机中心、方向、视野、角度序列、定位图路径及多帧预览路径。普通切片区域使用唯一的 `Region`，并返回实际层厚、
实际层间距、实际数量和路径。普通 MPR/CPR 的区域标识为 `default`，椎间隙统一使用
`C2_C3`、`L1_L2` 等下划线标识。
`ActualSliceThickness`、`ActualSliceSpacing` 以数值类型保留两位小数；请求值、内部
采样计算、调试记录及 DICOM 参数保留原精度。

上述保证覆盖 Python 能捕获的参数、预检、处理异常和主动中断。`kill -9`、原生库崩溃、
OOM 强制终止或整机掉电可能导致报告缺失。进程退出后，当前 Worker 将无报告的“正在切割”任务恢复为“未切割”，
已存在但无法解析的报告则记为切割失败。当前实现与磁盘兜底报告的设计要求有差异，见[交付报告设计](docs/superpowers/architecture/2026-10-08-交付报告与响应契约设计.md#worker-如何处理报告)。
正式 DICOM 在临时文件中完成层厚、层间距校正后再原子发布，并统一使用
`ISO_IR 192` UTF-8 字符集，保证中文患者及检查信息可被标准读取器正确解码。

### 配置切片范围扩展和定位图状位

个别部位需要在分割边界之外额外保留影像时，可以在
`src/config/slice_part_config.json` 的 `slice_rules.<状位>.<切法>.face_extension_mm`
中配置。六个字段均按患者方向解释，单位为毫米：

```json
"横状位": {
  "MPR": {
    "regions": ["default"],
    "face_extension_mm": {
      "top_mm": 3.0, "bottom_mm": 3.0,
      "front_mm": 0.0, "back_mm": 0.0,
      "left_mm": 0.0, "right_mm": 0.0
    },
    "localizer_plane": "冠状位"
  }
}
```

六个方向字段必须显式配置，使用 `0` 表示不扩展。普通 MPR 的配置距离先加入目标有效范围，
之后再根据层厚、层间距和数量计算最终总范围。椎间隙的上下两项沿用层组范围扩展，
前后左右四项只扩大最终成片面内视野，不改变切面角度、法向范围、层厚、间距或数量。
方向始终按患者解释，斜切时不一定对应查看器画面的单一边缘。

例如需要椎间隙左右各多显示 `10 mm`、前后各多显示 `5 mm`，可修改对应部位
`slice_rules.横状位.椎间隙` 中的既有配置：

```json
"face_extension_mm": {
  "top_mm": 0.0, "bottom_mm": 0.0,
  "front_mm": 5.0, "back_mm": 5.0,
  "left_mm": 10.0, "right_mm": 10.0
}
```

四项可分别调整，无需新增开关，也无需调小 FillPercent。此示例不修改默认配置。
余量在 FillPercent 取景后按当前像素间距向外取整，同配置各间隙采用逐侧最大投影余量，
保持相同裁空前画布与倍率；单侧扩展只使中心在切面内平移。余量不能恢复源扫描外组织，
前后扩展产生的完整无源支持行仍会被裁去，最终 Rows 因此可能逐层不同。

该能力不限制具体部位、切割方式或状位，可以在对应切法规则中按需设置。当前默认
为肺部和髋骨的横状位上下各扩展 `3mm`；颅脑横状位 MPR 为 `top_mm=10.0`、
`bottom_mm=0.0`，沿患者头侧补 `10mm`，下侧不补。颅脑冠、矢状位不加这项余量；
这些是当前配置，不是程序中的允许列表。
覆盖应看首末厚层的外缘；Localizer 的定位线表示切片中心面，首线距离覆盖边界
通常仍有半层厚，不能仅凭中心线位置判断漏切。`10mm` 是当前工程余量，不保证所有
病例颅顶完整，也不补全源扫描截断。

`localizer_plane` 为当前重建状位和切法指定定位图的参考显示状位，支持 `横状位`、
`矢状位`、`冠状位`，且不能与当前重建状位相同。MPR、椎间隙和 CPR 的规则都必须显式
配置并统一读取该字段。
当前肺部横状位使用冠状位定位图；其余默认值也都在
`slice_part_config.json` 中显式声明，不再由 planner 按部位写死。

第五阶段从整肺分割 Mask 中保留一至两个肺主体并排除远端小块。两个连通主体只是
必要条件：先通过镜像质量检查，再确认两主体分居候选对称面两侧、沿 LR 充分分离，
且反射后的近邻主要跨主体对应，才采用左右姿态。单侧、连为一体、同侧碎块或上述
证据不足时警告并保留患者语义参考方向。中心和三轴覆盖范围始终来自保留的完整
主体，第六阶段在该范围之外继续应用配置的首尾余量。

脊柱回正、MPR 区域和 CPR 区间分别配置。`pose.labels` 与 MPR 的 `target_labels`
显式列出各自标签；MPR 上下界默认对全部目标取最高上界、最低下界，保持原有并集覆盖。
当前默认覆盖为颈椎 `C1 → T1`、胸椎 `C7 → L1`、腰椎 `T12 → S1`、胸腰椎 `C7 → S1`、全脊柱 `C2 → S1`；
CPR 独立的 `spine_range` 仍按首尾展开中间椎体，颈椎 CPR 排除 C1 后使用 C2–T1。
颈椎仅横状位 MPR 通过 `face_extension_mm` 在底侧另向外扩 `5 mm`，顶侧不扩；
胸腰椎和全脊柱通过 `face_extension_mm` 在三种 MPR 状位上下各增加 `50 mm`，
冠、矢状位 CPR 则沿首末脊柱段作直线端点延长，不把该余量错误地加到 CPR 的
前后/左右 offset。所有余量超出源 CT 时仍按原采样规则返回无源支持区域。
显式请求胸椎 CPR 时 C7、T1–T12、L1
均进入过滤标注和所请求状位的 CPR。整体范围扩展不新增椎间隙，颈椎仍为 `C2_C3`
至 `C6_C7` 五组，腰椎仍为 `L1_L2` 至 `L5_S1` 五组。`pose.fit_excluded_labels`
只控制回正拟合排除，`spine_cpr.excluded_labels` 只控制 CPR 标签选用；主体几何按回正、
CPR 和椎间隙的实际需求保留。当前颈椎两项均排除 C1，且间隙从 C2_C3 开始，
C1 不用于拟合或 CPR，但仍保留在回正端点角色、全量定位和普通 MPR 覆盖范围。

S1 在运行时按本次实际 `label_targets` 解析，优先 `vertebrae_S1`，模型只提供
`sacrum` 时回退到它；不改写标准范围配置。整体坐标端点、诊断、椎间主体配对和
`L5_S1` 计划的 `source_labels` 使用实际标签名，没有这两种标签时沿用缺标签校验。

颈椎、胸椎、腰椎、胸腰椎、全脊柱第五阶段用可靠逐椎体 LR 法向与输入 AP 投影构造 `global_frame`，
普通整切 MPR 默认保留输入前后倾角。在此全局坐标中，首尾质心仅用于范围有效性检查和诊断，
不再决定全局 SI；没有可靠 LR 时保留患者参考三轴并警告，`applied` 反映实际姿态变化。
颈椎横状位 MPR 是例外：第五阶段另建 `local_frames["axial_mpr"]`，以配置首尾全量标签质心连线（端点来自 `pose.roles.start/end`）
确定 SI 法向，将 LR 正交投影后以 SI×LR 构造 AP，完整配置标签重新投影 bounds。
第六阶段仅颈椎横状位 MPR 使用该坐标，切面垂直整体颈椎长轴，整组平行，不逐椎体改变角度。
整体范围仍为 C1–T1（包含 C1–C7），终点侧 `5 mm` 余量不变；胸腰椎和全脊柱的
头脚方向上下各 `50 mm` 余量不改变椎体端点；其余状位、部位仍用全局坐标。
局部椎间隙仍依真实相向端面及相邻 LR 确定斜切，CPR 的曲线几何不受该规则替换。
各脊柱部位冠状位与矢状位均按 `SliceType` 选择切法：省略或传入 `MPR` 时生成普通
直线 `plane_stack`；显式传入 `CPR` 时使用过滤标注/四棱柱质心生成 `curved_stack`。
冠状位 CPR 沿前后方向偏移、横向覆盖左右，使用矢状位定位图；矢状位 CPR 沿左右方向
偏移、横向覆盖前后，使用冠状位定位图。两者分别读取各自状位的 CPR 范围扩展规则。
冠状位 CPR 只展开 AP–SI 矢状投影，保留 LR–SI 的左右侧弯，避免完整三维展开
拉直侧弯及平行输运扭转横向。内部 `curve_projection_axis` 使用第五阶段
`anatomical_geometry.global_frame` 的 LR，`offset_axis` 成对使用同一坐标系的 AP；
缺少解剖几何时成对回退患者 LR/AP。本次只修正冠状位，矢状位沿用现有逻辑。
采样路径的 LR 坐标固定为整组参考值，横向
保持该 LR 方向。矢状位 CPR 仍投影到固定患者 AP 参考面，展开 LR–SI 左右侧弯，
保留 AP–SI 前后生理曲度。两者纵向均使用各自投影弧长，不承诺每个结构的原图
头脚毫米位置完全不变。真实三维 `curve_points` 保留为解剖轨迹及定位背景来源；
采样、offset 覆盖、基础横向 FOV 与定位线均使用对应投影曲线，FOV 按固定横向
参考两侧的最远标签外缘确定，防止偏心裁边。缺少 `curve_projection_axis` 的旧计划
保持原三维展开行为，需要重新规划、重建才能应用修复。
CPR 首尾端点只在反弧时回正，并沿当前方向延伸到原始首末标签的实际出口。
平滑后再用终端原始标签外缘兜底；两状位均按各自投影切向计算所需覆盖距离，并
换算回真实三维切线延伸量，保证投影端点不漏裁。缺少原始标签时不按 bbox 补长。

各脊柱部位矢状位 MPR、CPR 使用冠状定位背景时，先在原始 x/z 显示网格按脊柱
前后深度 y(z) 逐行采样，再按通用定位图规则对粗显示轴做二维线性细化，保留物理路径映射。
这改善单层背景无法同时穿过弯曲椎体的问题；不使用 MIP。
CPR 深度来自真实计划曲线，MPR 来自第五阶段有效四棱柱/主体质心，几何不足时保留
原单层背景。MPR 定位线直接按第六阶段计划的真实平面与该曲面求交，仅裁到底图
显示网格边界；不使用正式成片的取景矩形。切换 FillPercent 不改变定位图背景的矩阵、
像素间距、参考点、取样或定位线长度；有效交线按真实方向横穿底图。CPR 定位线投影实际
采样的 offset 中心曲线。此优化只影响定位图；正式切片的范围、采样、偏移、层厚、间距和数量不变。
曲面定位图的 DICOM 会标明派生曲面采样；空间标签仅描述显示参考网格，不能将其
当作普通原始冠状平面做精确三维联动。其余定位背景及腰椎横位椎间隙共享参考层保持原规则。

髋骨整切使用左右独立分割：第五阶段分别保留 `hip_left`、`hip_right` 的最大连通
主体，以双侧主体边界的镜像对称面确定左右轴；顶部外侧两点 AB 仅保留诊断用途。
三个状位都使用同一解剖坐标，各方向覆盖边界重新投影完整主体确定，不以拟合采样点
或 AB 代替完整范围。左右重叠、严重单侧缺损或镜像证据不足时警告并保留输入方向。
三个状位的 `Localizer.dcm` 定位图均选取经过髋骨整体中心的原始层，其中横状位和矢状位
使用冠状定位背景，冠状位使用矢状定位背景。

未传 `--plane_configs` 时默认请求横状位骨窗 MPR；需要矢状位、冠状位或专用
`SliceType` 时应显式传入 `--plane_configs`。模型切法对 MR 和骶骨仍在预检时拒绝，纯 ORIGINAL 不受此限制。

颅脑、髋骨、肺部、上腹部、下腹部和全腹部在第三阶段不再做整卷 XY 回正，方向由第五阶段确定后在第七阶段
采样时应用，避免重复旋转。脊柱第三阶段使用可靠逐椎体镜像角汇聚生成 XY 候选；
候选提升后，定位和解剖分析均在新的统一工作空间重新计算。

腰椎横状位区间切优先从第五阶段四棱柱矢状四边形中选择相向端边，并在两条端边共同
切向覆盖区间内取得代表性边界点对；代表点连线作为每段斜横切法向，平面内覆盖仍使用
相邻全量 label bbox 的并集。这样既避免最近点落到角点形成锐角，也避免
横突、棘突等附件使全量 bbox 重叠而跳过 `L1_L2` 至 `L5_S1` 区间，并保持切线在真实
椎体间隙而不是整幅图像中心；输出平面会围绕该位置对称扩展，仍完整覆盖原选定范围。
S1 使用独立的左右支撑筛选，并在主体上缘局部补回一层与上缘相接的连通体素，不再套用
普通腰椎主体裁剪。四边形缺少时回退 faces/bbox；如果
回退路径中的 bbox 仍重叠，对应区间会跳过并写入 `slice_plans.json` 的 `warnings`。
若相邻主体体素量相差超过四倍、四棱柱前后范围无交集，且候选法向偏离输入头脚轴
超过 60°，则将其识别为小残块侧壁形成的伪间隙，直接跳过，不再用同一坏标签的
bbox 或质心补造切面。其他有效间隙继续输出，跳过原因写入交付报告的 `Message`；
这不恢复原分割中缺失的椎体主体。
腰椎矢状位整切及其他整切流程不受该回退限制影响。

颈、胸、腰椎及整段脊柱共用第五阶段的主体与四棱柱提取。普通椎体按中央连续 LR
宽度枚举候选，以 AP 深度、体量和 SI 连续支撑筛选主体，避免提前按原始连通块大小
删掉主体、后方分叉撑大宽度阈值或前方薄突起抢占主体。四边形外扩失败时，使用完整
凸包的最小面积包围矩形并保留原始边界；S1 继续使用独立的骶骨规则。
AP/LR 形态比例按物理尺寸比较，主体选择不应因同一结构的非等距采样而换到后方附件。
普通椎体还会在原有裁剪结束后校验连续占据密度：首末跨度很大、实际占据和连续
支撑都很少的外缘薄片不再当作全高主体。正常短缺口保留，空层不填充；密度验证
必须保留可信核心，也不会放宽原裁剪。这一步使用分割占据情况，不依赖 HU 恒定。

若上述主体裁剪明显漏掉原标签内的稳定三维核心，会按物理尺度的中央 LR 占据支撑
有限恢复主体；C2 齿突和 S1 仍走各自规则。恢复体及其相邻端面使用原标签多个 LR
切面的连续边界共识确定方向，覆盖四棱柱仍用于包围。端面不能来自恢复窗口裁出的
平面；还会对候选边界内外多个物理距离窗验证相对 CT 密度下降，排除落在骨内的
错误平台，不设固定 HU 门槛。端面证据不足时保留四边形回退；其他正常椎间配对
继续沿用原规划。这段通用恢复仅在需要端面证据时延迟读取 CT。

含椎间隙的请求另执行局部主体与端板核验：主体明显后置且支撑不足时，检查原标签内
是否存在更可信的前方实体；四棱柱误选侧壁或与原标签边界冲突时，独立核验两侧自然
端板及 CT 密度下降。只有双端板相向且形成正间隙，才将替换保存到按组隔离的
`interspace_validated_annotations`，不改共享主体、全量定位或普通 MPR/CPR 输入。
正常路径不额外加载 CT，深入核验按需复用同一工作 CT；证据不足保留原规划。
修正一组仍可能改变同配置其他间隙的共享取景。完整边界和诊断字段见
[椎间隙局部核验设计](docs/superpowers/modules/cutting/2026-11-13-椎间隙局部主体与端板核验设计.md)。

腰椎若出现单个前方薄帽标签、其上下主体只相隔一个正常椎体步长，并且 CT 证实
只有一个椎间盘谷，第三阶段可按可靠 S1/L5/L4 锚点修正必要的前方主体编号。
原始缓存不改写，派生分割保存到输出 `nifti/seg_spine_sequence_corrected.nii.gz`，
后续定位、覆盖范围、CPR 和椎间切统一读取它。真实缺体、独立薄椎体、上方证据不足
或存在多个 CT 谷时不重编号；正常序列提前返回，不额外读取 CT。
可靠三维主体先固定编号，剩余边缘按三维物理距离关联，避免侧倾时的矢状投影重叠
导致椎体串号。薄帽必须与相邻椎体的前方主体有真实三维接触、归属明确，并完整处于
受限前体走廊内，才能整块归并；没有可信薄帽时整次编号修正回退，保留原分割。

当前椎体主体标注仍属于基于分割形态和支撑阈值的工程启发式。在椎体倾斜明显、
退变、骨赘、附件连接复杂或原始分割缺损的病例上，主体上缘/下缘仍可能出现少量欠分
或过分，并进一步传递到四棱柱边界和椎间切线位置。现阶段“相向端边代表点确定位置、
代表点连线确定法向”的总体方向已经可用，但主体标注稳定性仍需通过更多病例继续优化，
不应把当前输出视为已经完成临床级泛化验证。

第七阶段对每个切片计划先完成全部 MPR HU 图像采样，再按窗位使用线程池处理整套图像。
不同窗位不会重复执行 MPR，默认最多同时运行 2 个窗位线程；第七阶段会等待所有窗位
任务完成。窗位计算可能调用原生库，2 个 worker 不代表整个进程只有 2 个线程。
全部窗位写出完成后再进入报告阶段。正式切片按窗位分别生成灰度并写入实际显示标签，SimpleITK/GDCM 原生写盘使用
进程内互斥锁串行执行，避免多线程写 DICOM 触发内存竞态。正式切片写出后会校正
DICOM 的 `SliceThickness` 和 `SpacingBetweenSlices`，确保查看器读取到的层厚、
层间距与第六阶段计划一致。

### 输出目录安全

请求和环境预检通过后，程序会清理 `-o/` 中旧的业务结果，默认从第三阶段起重新计算。启用跨序列复用且完整命中时，会恢复校正、定位、解剖和规划结果，用缓存的 HU 重新生成当前请求的 DICOM 并校验报告。
同一输出目录不可同时执行多个任务；C# Worker 按规范化后的输出路径互斥，CLI 调用方
须自行保证目录独占。同序列正式缓存就绪后，Worker 可并发派发不同输出目录的任务。共享缓存写锁和正式缓存判定见[缓存设计](docs/superpowers/architecture/2026-10-08-预处理与分割缓存设计.md)。
`-c/nifti/` 和 `-c/<model_id>/segmentation/` 属于持久化阶段缓存，不会被 `-o` 清理。
`report.json` 和 `log/` 写入 `-o/`。`debug_file_enabled=true` 时，程序会在 `-o/` 写入 `manifest.json` 和适用的调试影像、定位及规划元数据、`Localizer.png`。第一阶段的 `metadata/dicom_metadata.json` 随原始体数据写入 `-c/`，未指定缓存时才写入 `-o/`。
成功时，`debug_file_enabled` 或 `pipeline.keep_intermediate_on_success` 开启即保留已登记的输出中间目录；失败时按 `pipeline.keep_intermediate_on_failure` 保留。`debug_log_file_enabled` 控制 `log/DebugLog.txt` 的普通明细和容量诊断。低频调用栈由独立的
`stack_dump_interval_seconds` 控制，也写入同一文件。`-c` 下的第一、二阶段缓存不会因输出清理删除。
metadata 中的调试 NIfTI 只保留第五阶段
生成的标签、椎体主体和椎体四棱柱三张掩膜，写出时会在 DebugLog 中逐文件记录完整
路径和生成耗时；第六阶段只写 `slice_plans.json`，不再生成规划 NIfTI。

Pipeline 会在 `RunLog` 中为每个阶段输出“当前序号/总阶段数、稳定阶段名、开始/完成状态
和耗时”；各阶段的输入路径、几何诊断和性能明细继续写入 `DebugLog`。
阶段失败时同时记录稳定标识、中文职责、异常类型、错误原因和调用堆栈，并逐项标明因
fail-fast 被跳过的后续阶段。默认主链中的
稳定阶段名依次为 `preprocessing`、`segmentation`、`spatial_correction`、`localization`、
`anatomical_analysis`、`planning`、`reconstruction`、`reporting`。
只要 `run_log_file_enabled=true`，`ErrorLog` 也会同步写入 `RunLog`，即使 DebugLog 和
独立 ErrorLog 文件均关闭，运行日志仍会保留失败原因。
命令行任务在可写日志时统一以最终状态和总耗时收尾，成功、失败及可捕获中断均覆盖；
总耗时从入口开始计到错误记录及诊断清理结束，使用单调时钟，不受系统时间调整影响。
已能从参数取得输出目录时，会先绑定本次 `log/`，使参数或配置错误也能写入当前任务日志。

## 配置优先级

对模型根目录等 nnUNet 设置，程序依次采用显式 Python 参数、对应环境变量、配置文件和内建默认值。例如，Worker 进程继承的非空 `nnUNet_results` 会覆盖 JSON 中的路径。

日志和流水线设置按字段读取显式配置和文件配置。跨序列复用开关还支持 `AUTOPRINTFILM_SERIES_REUSE_ENABLED`，优先级在显式配置与文件配置之间。

程序启动后会先检查请求能力、输入目录、输出目录关系、nnUNet 命令和模型目录；
预检失败不会清理旧业务结果；入口仍会尽力写入失败 `report.json`，因此可能创建输出目录。

## 运行测试

在 VS Code 中用 `dev` 送测、用 `test` 验收并发布到 GitHub。同步按钮的含义、版本核对、失败回退和换机配置见[本地单分支送测与发布指南](docs/local-git-workflow.md)。

Linux / macOS：

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
bash scripts/test.sh
```

Windows PowerShell：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\scripts\test.ps1
```

测试脚本固定使用项目 `.venv`，统一运行 `pytest`，同时收集业务、外部命令与可执行发布的
回归测试。可在脚本后传入 pytest 参数，例如 `bash scripts/test.sh tests/test_frozen_runtime.py`。

## 外部 nnUNet 推理环境

`requirements.txt` 只安装本程序的基础影像处理依赖。nnUNet、PyTorch、CUDA 和模型由
现有外部推理环境提供，本程序通过子进程调用。外部命令或外部 Python 路径可在
`src/config/nnuNet_config.json` 中设置；详见 [发布部署手册](docs/production.md)。
开发和 CI 检查使用 `requirements-dev.txt`，其中额外包含 pytest 和 Ruff。
