# 单次运行与交付报告

[项目首页](../../README.md) · [可用部位](#部位名称和可用范围) · [切法](planes.md) · [窗宽窗位](#窗宽窗位) · [批量运行](batch.md) · [报告](#任务完成与失败)

先准备独占的输出目录。预检成功后会清理其中已有的业务结果。下面的部位和层厚只供示例，请换成实际输入。

[命令行](#命令行) · [缓存与并发](#共享阶段缓存) · [原图出片](#original-原图出片) · [输出清理](#输出目录安全) · [日志](#阶段耗时与日志)

## 命令行

先激活虚拟环境，按实际情况替换示例路径。`-i` 和 `-o` 必填，缺少输出路径时不会写任务日志或报告。
未指定 `-c` 或其值为空时，不创建独立的持久缓存，第一、二阶段中间文件由本次 `-o` 管理。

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

纯 ORIGINAL 请求跳过模型选择，其他请求按切割部位、检查类型和扫描层厚匹配唯一模型。

未传 `--plane_configs` 时默认请求横状位骨窗 MPR；需要矢状位、冠状位或专用
`SliceType` 时应显式传入 `--plane_configs`。模型切法对 MR 和骶骨仍在预检时拒绝，纯 ORIGINAL 不受此限制。

## 共享阶段缓存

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

## ORIGINAL 原图出片

纯 `ORIGINAL` 直接读取单帧灰阶 DICOM 序列，跳过 NIfTI、模型和部位定位。所有部位共用源图方向与视野，`Plane` 填原片对应状位。三项采样参数全为 0 或省略时逐张输出。只传层厚时按同样的中心间距合层。原图 `FillPercent` 取 0 至 100，50 表示以原图中心放大 1.5 倍，100 为 2 倍。混合请求中的其他切法仍执行原流程。详见[原图出片](../superpowers/architecture/2026-12-21-ORIGINAL原图出片设计.md)。

```json
[{"Plane":"横状位","SliceType":"ORIGINAL","SliceThickness":2,"FillPercent":50,"WindowPresets":["原图窗"]}]
```

## 窗宽窗位

ORIGINAL、MPR、CPR、椎间隙选择“原图窗”，或使用宽和位均为 0 的具名预设时，正式片和定位图统一按原片翻页顺序读取本次 DICOM 的首对有效窗值。保留原窗名，缺少有效值则报错。VRT 不使用窗位。

如需为本次任务覆盖窗宽窗位，可传入 `--window_presets` JSON 数组。列表中按
`Name` 匹配 `plane_configs` 使用的窗位名称；未覆盖的名称继续从
`src/config/window_presets.json` 查找。列表可以包含本次 `plane_configs` 未使用的
额外项；如果引用的名称在两个位置都找不到，任务失败并生成 `report.json`：

```bash
python main.py -i /path/to/dicom_dir -o /path/to/output_dir --scan_thickness 3.0 \
  --window_presets '[{"Name":"骨窗","windowWidth":50,"windowLevel":60}]'
```

## 部位名称和可用范围

模型切法可识别的 `--slice_part` 值如下。纯 ORIGINAL 接受额外的非空部位和检查类型名称。

```text
肋骨, 颅脑, 颈椎, 胸椎, 腰椎, 胸腰椎, 全脊柱, 左肩关节带肱骨, 左肩关节不带肱骨, 右肩关节带肱骨, 右肩关节不带肱骨, 左膝关节, 右膝关节, 左肱骨, 右肱骨, 左股骨, 右股骨, 左尺桡骨, 右尺桡骨, 左胫腓骨, 右胫腓骨, 左手, 右手, 左足, 右足, 左腕关节, 右腕关节, 左肘关节, 右肘关节, 左踝关节, 右踝关节, 左全腿, 右全腿, 左全手, 右全手, 肺部, 骶骨, 髋骨, 上腹部, 下腹部, 全腹部
```

骶骨仅保留协议值，模型切法会被预检拒绝。实际启用的部位和切法按[能力矩阵](../../src/config/README.md#当前能力矩阵)核对。

查看命令帮助：

```bash
python main.py -h
```

## 任务完成与失败

`report.json` 是每次任务的固定完成标记，顶层返回布尔值 `Success`、文本 `Message`、
`SlicePart`、`StudyType`、数值类型的 `ScanThickness` 和 `PlaneList`。成功时
`Success=true`，返回实际生成的切片结果；全部请求区间有效时 `Message` 为空，
部分脊柱椎间区间因标签或几何不足被跳过时，`Message` 说明跳过的区间及原因。如果只请求椎间隙且所有区间都被跳过，当前也可能返回 `Success=true`，所有窗位的 `RegionList` 均为空。详见[交付报告的空计划边界](../superpowers/architecture/2026-10-08-交付报告与响应契约设计.md#交付-reportjson)。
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
已存在但无法解析的报告则记为切割失败。当前实现与磁盘兜底报告的设计要求有差异，见[交付报告设计](../superpowers/architecture/2026-10-08-交付报告与响应契约设计.md#worker-如何处理报告)。
正式 DICOM 在临时文件中完成层厚、层间距校正后再原子发布，并统一使用
`ISO_IR 192` UTF-8 字符集，保证中文患者及检查信息可被标准读取器正确解码。

## 输出目录安全

请求和环境预检通过后，程序会清理 `-o/` 中旧的业务结果，默认从第三阶段起重新计算。启用跨序列复用且完整命中时，会恢复校正、定位、解剖和规划结果，用缓存的 HU 重新生成当前请求的 DICOM 并校验报告。
同一输出目录不可同时执行多个任务；C# Worker 按规范化后的输出路径互斥，CLI 调用方
须自行保证目录独占。同序列正式缓存就绪后，Worker 可并发派发不同输出目录的任务。共享缓存写锁和正式缓存判定见[缓存设计](../superpowers/architecture/2026-10-08-预处理与分割缓存设计.md)。
`-c/nifti/` 和 `-c/<model_id>/segmentation/` 属于持久化阶段缓存，不会被 `-o` 清理。
`report.json` 和 `log/` 写入 `-o/`。`debug_file_enabled=true` 时，程序会在 `-o/` 写入 `manifest.json` 和适用的调试影像、定位及规划元数据、`Localizer.png`。第一阶段的 `metadata/dicom_metadata.json` 随原始体数据写入 `-c/`，未指定缓存时才写入 `-o/`。
成功时，`debug_file_enabled` 或 `pipeline.keep_intermediate_on_success` 开启即保留已登记的输出中间目录；失败时按 `pipeline.keep_intermediate_on_failure` 保留。`debug_log_file_enabled` 控制 `log/DebugLog.txt` 的普通明细和容量诊断。低频调用栈由独立的
`stack_dump_interval_seconds` 控制，也写入同一文件。`-c` 下的第一、二阶段缓存不会因输出清理删除。
metadata 中的调试 NIfTI 只保留第五阶段
生成的标签、椎体主体和椎体四棱柱三张掩膜，写出时会在 DebugLog 中逐文件记录完整
路径和生成耗时；第六阶段只写 `slice_plans.json`，不再生成规划 NIfTI。

程序启动后会先检查请求能力、输入目录、输出目录关系、nnUNet 命令和模型目录；
预检失败不会清理旧业务结果；入口仍会尽力写入失败 `report.json`，因此可能创建输出目录。

## 阶段耗时与日志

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
