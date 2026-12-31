# 批量测试与日志排查

[项目首页](../../README.md) · [单次请求](runtime.md) · [批处理设计](../superpowers/architecture/2026-10-08-批量执行与配置透传设计.md) · [容量诊断](../host-diagnostics.md)

入口是 [batch_test_plan.sh](../../scripts/batch_test_plan.sh)。以下命令均从分支根目录执行。

[预演](#预演与并发运行) · [任务失败](#定位失败和推理日志) · [结果对比](#对比交付报告) · [线程预算](#并发与线程预算) · [资源日志](#阶段日志和资源诊断)

## 输入清单与参数

先把下面的示例替换成自己的目录，在运行脚本的同一终端中设置。输入、结果根目录缺一项就会提示并退出，退出码为 2。

```bash
export APF_DICOM_ROOT="/path/to/series"
export APF_RESULT_ROOT="/path/to/results"
# 可选。如需跨批次复用同一序列的缓存，再设置这一项。
export APF_CACHE_ROOT="/path/to/cache"
```

脚本将 `$APF_DICOM_ROOT/<清单目录名>` 传给 `-i`，每次正式执行在 `$APF_RESULT_ROOT` 下新建独占批次，
用各病例的子目录作为 `-o`。只有设置了 `APF_CACHE_ROOT` 才会把 `$APF_CACHE_ROOT/<清单目录名>` 传给 `-c`。
同名输入换成其他序列时必须更换缓存根。无需持久缓存时执行 `unset APF_CACHE_ROOT`。
预演显示 `dry-run` 占位目录，不创建结果。缺少输入时对应任务跳过，脚本最终返回 1。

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
完整配置约定见[批量执行与配置透传设计](../superpowers/architecture/2026-10-08-批量执行与配置透传设计.md)。

## 预演与并发运行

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

## 定位失败和推理日志

并发任务的单例日志写入各病例输出目录下与 `report.json` 同级的 `log/`：

```text
$APF_RESULT_ROOT/<批次>/<病例输出目录>/log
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

## 对比交付报告

对比两次批量执行的交付报告（会忽略不同结果目录造成的绝对路径差异）：

```bash
python -m scripts.compare_results \
  "$APF_RESULT_ROOT/基准批次/病例" \
  "$APF_RESULT_ROOT/待比较批次/病例"
```

报告一致时退出码为 `0`；发现状态、部位、层厚、状位或切片数量差异时，输出差异路径并以
退出码 `1` 结束。

## 并发与线程预算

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

## 阶段日志和资源诊断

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
应用不因这些诊断日志强制同步磁盘。需要常态观察主机时，可运行[独立采集器](../host-diagnostics.md)，
将 CPU、内存、进程和显卡采样放在业务进程外。
日志写出不等于故障瞬间已持久化到磁盘，内核 panic 或掉电仍可能丢失末尾内容；
Python 调用栈也不能显示原生库内部完整栈或替代内核转储。
桌面和服务一起卡住时，还应保留系统 journal 与 `/var/lib/systemd/pstore/` 中的内核转储，
详见[系统卡死排查](../production.md#系统卡死时保留内核证据)。
