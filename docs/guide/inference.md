# nnUNet 外部推理配置

[项目首页](../../README.md) · [选模规则](../../src/config/README.md#model_rules) · [生产环境](../production.md#推理入口和运行环境) · [推理超时](#日志超时和重试)

先根据部位、检查类型、层厚查模型，再查设备和时限覆盖。配置中的旧模型条目和历史实测不等于当前任务会使用该模型。

[配置示例](#推理入口和配置示例) · [设备](#模型设备与外部依赖) · [加速与并发](#加速方案与进程数) · [环境变量](#模型路径和环境变量) · [按部位覆盖](#按部位选模与覆盖参数) · [优先级](#配置优先级)

## 推理入口和配置示例

分割阶段通过项目的推理入口调用外部 nnUNet。应用依赖安装不会安装 nnUNet，仍需配置
已有的 nnUNet/PyTorch Python 环境和模型目录。

默认配置文件是：

```text
src/config/nnuNet_config.json
```

本项目使用已有权重推理。下例保留项目适配入口和模型设备映射。请将模型目录和外部 Python 路径换成目标机的实际位置。

```json
{
  "nnUNet_results": "/data/shared/models",
  "nnUNet_predict_command": "src/inference/nnunet_gpu_export.py",
  "nnUNet_python": "/opt/nnunet/venv/bin/python",
  "acceleration_scheme": "scheme6",
  "export_resampling_device_by_model": {
    "292": "gpu",
    "295": "gpu",
    "315": "gpu",
    "701": "gpu",
    "901": "gpu",
    "902": "gpu",
    "903": "gpu",
    "930": "gpu",
    "931": "gpu",
    "936": "gpu",
    "942": "gpu",
    "943": "gpu",
    "948": "gpu",
    "952": "gpu",
    "953": "gpu",
    "954": "gpu",
    "955": "gpu",
    "956": "gpu",
    "957": "gpu",
    "958": "gpu",
    "959": "gpu"
  }
}
```

## 模型设备与外部依赖

`export_resampling_device_by_model` 的键为模型 ID 字符串，值只能是 `cpu` 或 `gpu`。
当前已启用部位使用的模型 `292`、`295`、`701`、`901`、`903`、`959` 均配置为 GPU 重采样。仅保留设备配置的旧模型（如 `902`、`958`）不会参与选模。完整层厚对应关系见[模型选择表](../../src/config/README.md#model_rules)。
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
原来的官方 `nnUNetv2_predict` 命令调用仍受支持，详见[生产部署说明](../production.md)。

方案 6 的 GPU 输入重采样需要外部 nnUNet Python 可导入 CuPy。可在该外部环境安装与
CUDA 兼容的 CuPy，也可将独立依赖目录通过 `GPU_INPUT_CUPY_PATH` 传给服务及子进程。
部署时在 `nnUNet_python` 指向的解释器里实际执行 CuPy 三次插值，再用新缓存运行需要 GPU 重采样的病例，核对 nnUNet 日志中的后端。
CuPy 不属于主应用的基础依赖。

## 加速方案与进程数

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
见[方案 6 的验证范围](../production.md#scheme6-validation)。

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

## 日志、超时和重试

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

## 预测步长与兼容边界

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

## 模型路径和环境变量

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

## 按部位选模与覆盖参数

切割部位相关配置统一维护在 `src/config/slice_part_config.json`。同一切割部位可以在
`slice_parts.<切割部位>.model_rules.<检查类型>` 中按原始扫描层厚选择模型，并按字段
覆盖全局默认值。下面是自定义模型规则示例，模型 ID 和训练计划名称需按实际部署填写：

```json
{
  "model_rules": {
    "CT": [
      {
        "scan_thickness_range_mm": { "min": 0.1, "max": 5.0 },
        "model_id": 123,
        "configuration": "3d_lowres",
        "fold": "all",
        "plans": "nnUNetPlans_Custom"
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

规则中的模型参数独立继承全局默认值。示例模型 `123` 使用自己的 `3d_lowres / all / nnUNetPlans_Custom`。若只填写 `configuration`，`fold` 和 `plans` 仍继承默认。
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
的数字前缀冲突。完整字段说明见 [切割部位配置](../../src/config/README.md#model_rules)。
旧发布包需重新构建并更新程序后才支持全局 `_plans` 和模型规则的 `plans`；升级后修改
外置 JSON 在下次任务启动时生效。

## 区域与切法配置校验

该文件同时管理切割部位是否启用、模型规则、回正输入、定位区域、允许的状位与切法、范围扩展以及
定位图状位；
新增或调整切割部位时不再同步修改其他配置文件。`nnuNet_config.json` 只保存推理参数
以及模型根目录、外部推理入口。所有已启用 CT 部位均按输入扫描层厚 `0.1–5.0 mm` 连续闭区间
选取唯一模型。脊柱用 `292`，肋骨用 `295`，腹部用 `701`，颅脑用 `901`，肺部用 `903`。28 个分侧四肢部位和双侧髋骨共用 `959`，髋骨仅按 `hip_left`、`hip_right` 回正和取景。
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
左右膝关节按同侧股骨和胫骨配对、回正和清理。腹部区域的 `transverse_source=body` 使用选定头脚范围内的 CT 体表
确定左右、前后覆盖；省略该字段仍使用原有 `labels` 行为。
配置迁移、阶段交接及扩展边界见[回正与区域配置分离设计](../superpowers/architecture/2026-11-18-回正与区域配置分离设计.md)；
此前八部位迁移的图像对比和性能数据见[框架迁移验证记录](../superpowers/archive/reviews/2026-11-18-回正与区域框架迁移验证记录.md)；
新增腹部规则见[腹部接入设计](../superpowers/architecture/2026-11-18-上下腹部接入设计.md)。

统一切割部位配置在应用启动时严格校验。未知字段、重叠模型区间、未在 `label_aliases`
中定义的定位标签、未被切法引用的区域、错误的区域类型、非法范围扩展及非法定位图状位
都会直接阻止任务启动，不能依赖程序静默忽略配置拼写错误。

## 配置优先级

对模型根目录等 nnUNet 设置，程序依次采用显式 Python 参数、对应环境变量、配置文件和内建默认值。例如，Worker 进程继承的非空 `nnUNet_results` 会覆盖 JSON 中的路径。

日志和流水线设置按字段读取显式配置和文件配置。跨序列复用开关还支持 `AUTOPRINTFILM_SERIES_REUSE_ENABLED`，优先级在显式配置与文件配置之间。
