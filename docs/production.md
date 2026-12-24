# AutoPrintFilm 发布部署手册

肺部、髋骨三状位普通 MPR 默认按所选标签取景，每侧余量 `5 mm`。
肺部、髋骨全部普通MPR状位统一使用原标签整组包络中心，整组固定中心、倍率与矩阵。
保留第六阶段原CT投影画框及物理宽高比，100容纳所选标签+余量；70、50同心向四周扩展视野。
0/null/省略、其他既有部位、CPR、椎间隙与定位图保留原规则。详见[整组取景设计](superpowers/modules/reconstruction/2026-10-08-整组居中与FillPercent取景设计.md)。
新增上腹部、下腹部、全腹部使用模型 701、双髋回正及所选头脚范围内的体表覆盖，采用 `canvas=target`
的整组取景；范围定义和使用限制见[腹部接入设计](superpowers/architecture/2026-11-18-上下腹部接入设计.md)。

## 1. 构建可执行程序

在项目根目录推荐执行 `./build.sh`：

```bash
./build.sh
```

`build.sh` 会调用同目录的 `./dev build`，可以使用相同的构建参数，例如
`./build.sh --keep-config`。原来的 `dev build` 仍然可用，直接调用脚本时使用
`./dev build` 即可。

新克隆的源码无需注册命令即可运行 `./build.sh` 或 `./dev build`。要使用裸命令
`dev build`，先注册一次：

```bash
./dev install-command
```

命令安装到当前用户的 `~/.local/bin/dev`，不覆盖其他已有的 `dev`；该目录须在 PATH 中。

构建工具在项目 `.build-cache/` 中准备固定 Python 和基础依赖，用 PyInstaller **onedir** 打包成可执行程序，验证后输出到 `dist/`。首次需要联网，后续复用缓存。生产端直接运行程序，不需要安装应用 Python 或创建 venv。

nnUNet、PyTorch、CUDA 和模型继续使用现有外部环境，不打入应用包，也不由 `dev build` 安装或修改。构建不修改服务数据库、生产目录、外部推理环境或病例数据。

## 2. 发布产物

```text
项目根目录/dist/
├── AutoPrintFilm/
│   ├── AutoPrintFilm               # 直接运行的 Linux 可执行程序
│   ├── _internal/                 # 程序依赖库，必须一同保留
│   │   └── nnunet_adapter/       # 外部推理适配脚本
│   ├── src/
│   │   └── config/                # 外置 JSON，可直接编辑
│   │       ├── nnuNet_config.json
│   │       ├── slice_part_config.json
│   │       ├── window_presets.json
│   │       └── logger_config.json
│   ├── PORTABLE.json              # 打包方式和构建平台信息
│   ├── RELEASE.json               # 发布文件校验记录
│   ├── requirements.lock.txt      # 实际构建依赖版本
│   └── docs/production.md
├── AutoPrintFilm-linux-x64.tar.gz
└── AutoPrintFilm-linux-x64.tar.gz.sha256
```

应用代码已打入程序，不再交付 `main.py`、`src/` 下的应用 `.py` 文件或独立 `python/` 目录。
`_internal/nnunet_adapter/` 保留 `nnunet_export.py`、`nnunet_gpu_export.py`、
`nnunet_gpu_resampling.py` 及方案 6 的 `nnunet_s6_input.py`、`nnunet_s6_preprocess.py`、
`nnunet_s6_merge.py`、`nnunet_s6_adapter.py`，供已有的外部 nnUNet Python 环境执行。开发 `.venv`、模型、
病例数据及原 GPU 方案的测试材料均不在包中。

当前目标为 **Linux x86_64，构建基线 Ubuntu 22.04**。其他 Linux 机器需验证系统库和 ABI 兼容性；这不是 Windows/macOS 包，也不承诺仅满足某个 glibc 最低版本就能运行全部影像处理库。

应用目录可整体移动，须保留可执行程序、`_internal/`、配置和相对符号链接。不要只复制可执行文件；复制目录用 `cp -a`，或使用本工具生成的 tar 包。[PyInstaller onedir 的符号链接要求](https://pyinstaller.org/en/stable/common-issues-and-pitfalls.html#requirements-imposed-by-symbolic-links-in-frozen-application)

## 3. 解压到生产目录

将 `.tar.gz` 和 `.sha256` 一起复制到服务器，在它们所在目录执行：

```bash
sha256sum -c AutoPrintFilm-linux-x64.tar.gz.sha256
```

以下是一处已有部署的路径示例。请按目标机的位置设置程序和外置配置路径。

```text
程序：/home/peng/03_data/demo/Project/发布/AutoSliceServer/AutoPrintFilm
配置：/home/peng/03_data/demo/Project/发布/AutoSliceServer/src/config/*.json
```

应用目录的位置可自行选择。以下使用 `/home/peng/03_data/production/AutoPrintFilm` 演示
首次部署，不要求将已经可用的服务移到该目录。确认校验输出 `OK` 后执行：

```bash
test ! -e /home/peng/03_data/production/AutoPrintFilm && \
mkdir -p /home/peng/03_data/production && \
tar -xzf AutoPrintFilm-linux-x64.tar.gz -C /home/peng/03_data/production && \
/home/peng/03_data/production/AutoPrintFilm/AutoPrintFilm --help
```

最后一条只查看帮助，不检查外部模型或运行病例。服务账号须能读取、执行完整程序目录，访问外部推理环境、模型和输入，并写入任务缓存、输出及日志。

已有生产版本时先备份程序与外置配置，等待在途任务结束后再替换整个目录；不要直接解压覆盖运行中的版本。升级时以新包的 `src/config/*.json` 为基础，合并生产所需的模型路径、推理命令等本机设置，核对后再运行。整份覆盖成旧配置会丢失新版部位名称、切割范围等更新。

## 4. 更新 Worker 并保存服务配置

当前 Worker 从 `appsettings.json` 读取 `SliceServer.RelativePath`，相对 Worker 工作目录拼出可执行文件路径 `ExecutablePath`，初始化时检查文件存在。保留同一节的其他配置。若程序在工作目录下的 `AutoSliceServer` 子目录内，对应配置如下。

```json
{
  "SliceServer": {
    "RelativePath": "AutoSliceServer/AutoPrintFilm"
  }
}
```

在具备 **.NET 6 SDK** 和项目引用
依赖的构建机器中，进入服务端源码根目录执行：

```bash
dotnet --list-sdks
test ! -e dist/SliceDicomService && \
dotnet publish \
  Apps/ElincloudSliceServer.SliceDicomService/ElincloudSliceServer.SliceDicomService.csproj \
  -c Release -r linux-x64 --self-contained false \
  -o dist/SliceDicomService
```

按实际 Worker 的安装位置发布产物，保留旧二进制供回退。Worker 源码及构建、发布流程由服务端项目单独维护。

Worker 从 `DicomSliceConfig.DicomSlice` 读取切割规则和并发配置，按医院代码从 `DicomSlicePresetConfig.DicomSlicePreset` 读取窗位 `WindowPresets` 和部位映射 `BodyPartMappings`。修改前备份完整对象，保留其他字段。

### 宽泛 Tag 升级顺序

2026-12-23 已提交下列版本。数据库升级和任务联调仅在隔离环境验证，未发布到现场。

1. 更新 AutoPrintFilm 程序和部位配置（Git `93fc210`），确认 `--help` 列出 `--is_broad_tag`。新版 Worker 会显式传入 `true` 或 `false`，旧版 Python 程序无法解析该参数。
2. 使用数据库项目 SVN `r25197` 中的升级脚本。在已经完成 `FilmSliceRecord` 更名的每个医院业务库执行 `20261223_01 FilmSliceRecord 增加IsBroadTag.sql`。在 `ElinCloudBasic` 执行 `20261223_02 Proc_CreateHospitalDB 更新.sql`，用于以后新建医院库。两个脚本都在 `ElincloudScript/Sql Server/2026/12月/`。
3. 更新 Web 和切割 Worker（SVN `r25198`）、PC 客户端（SVN `r25199`）后，再到本院“部位映射配置”逐条勾选。PC 从 `r25201` 起将“是否宽泛 Tag”更名为“是否宽泛部位”。旧客户端保存窗位时也会重写映射，可能丢失该标记。旧配置和升级前已存在的任务默认使用专项模型。

验收时用同一检查部位的两条对照，分别勾选和取消勾选，核对[新任务的标记和命令行](superpowers/architecture/2026-12-23-四肢统一分割与部位筛选设计.md#服务端任务如何保留宽泛标记)。再核对 Python 实际选中的模型。宽泛配置留空时，两条路径应使用同一专项模型。

同期服务端 SVN `r25200` 补充了 [CT 默认切割规则](#ct-默认切割规则)，不改变宽泛标记。Git `77ef9ba` 收录了本次跨项目接入说明和验证记录。

服务端从 `r25203` 起在部位映射为空时补入的默认对照中新增 `LUNG → 肺`，并将 `EXTREMITY` 从“骨盆”改为“四肢”。这些默认对照均未勾选宽泛部位。已有非空对照不会自动更新，升级时按医院实际配置核对。

### 多检查部位升级顺序

先更新数据库（SVN `r25204`），再更新服务端（`r25205`）和 PC 客户端（`r25206`）。升级脚本位于数据库项目 `ElincloudScript/Sql Server/2026/12月/`。

多选功能启用前，核对医院的 Tag 对照、旧方案和旧模板是否曾把半角竖线当作名称的一部分。下面的只读查询仅用于首次启用多选之前，启用之后正常多选记录也会包含分隔符。预设配置中的 `BodyPartMappings` 需按医院分别核对。若单个旧名称含半角竖线，先确认原名和关联配置再处理，不能直接当作多个部位启用。全角竖线仍属于名称。

```sql
SELECT HospitalID, ID, Name, StudyPartName FROM dbo.SlicePlanConfig
WHERE CHARINDEX('|', StudyPartName COLLATE Latin1_General_100_BIN2) > 0;
SELECT HospitalID, ID, Name, StudyPartName FROM dbo.LayoutTemplate
WHERE CHARINDEX('|', StudyPartName COLLATE Latin1_General_100_BIN2) > 0;
```

1. 在每个医院业务库依次执行 `20261223_03 SlicePlanConfig 扩展检查部位.sql` 和 `20261223_04 LayoutTemplate 扩展检查部位.sql`。脚本调用已有的 `dbo.ModifyColumnAndDescription`，将两列 `StudyPartName` 扩为 `VARCHAR(MAX)`，保留非空约束和空字符串默认值。旧单值无需回填。
2. 在 `ElinCloudBasic` 执行 `20261223_05 Proc_CreateHospitalDB 更新.sql`。该版本包含当天 `_02` 的宽泛标记，后续新建医院库使用新列宽。切割任务仍只记录实际命中的单个检查部位。
3. 更新服务端 Web、切割 Worker 和 PC 客户端后，再保存多选方案。同步更新胶片工作站，核对多部位模板名称旁的适用部位及切换取图。旧版 Worker 按整个字符串比较，会漏掉多值方案。此项功能不改变 Python 入参。

核对[方案及模板的适用范围](superpowers/architecture/2026-07-08-状位配置请求设计.md#跨检查部位共用切割方案和模板)。例如把同一条颈椎方案用于“椎”和“颈椎”，分别从两个入口建任务，核对相同的方案 ID、相同的模板 ID 及各自序列的成片。

升级保留原有方案、模板和历史结果。两套配置的 ID 不同，即使参数相同也不会自动合并。需要共用时先核对输出参数和格子绑定，选定保留的方案与模板。有同名冲突时先给旧副本改名。检查待派发和执行中任务的 `SliceConfigIDs`。任务创建后不会自动改绑到新的共用方案。停用旧方案前应等待相关任务完成，包括报告回收和结果入库。

同一医院库如果有多个 Web 进程提供配置写入，避免同时修改关联方案和模板。配置保存的并发保护仅覆盖同一进程。

用升级前已经完成的序列验证打印列表、默认模板和格子内容。历史结果仍按原方案 ID 关联，保留结果记录不保证它原先的模板仍在当前部位的候选列表内。调整部位前后分别核对旧序列，避免仅用新建任务验收。

### CT 默认切割规则

服务端的 [CT 默认切割规则](superpowers/architecture/2026-07-08-状位配置请求设计.md#服务端默认切割规则)包含四肢横状位 VRT、MPR（56 条）、上腹部、下腹部、全腹部三状位 MPR（9 条）及肋骨三状位 MPR（3 条），区域均为 `Default`。

`CommonBL.GetDicomSliceConfigInfo()` 按配置记录和规则列表的状态处理。

| 数据库状态 | 读取结果 |
| --- | --- |
| 没有 `DicomSliceConfig` 记录 | 直接返回新配置对象，规则列表为空，不调用 `Initialize()`。 |
| 有记录，反序列化后的 `SliceRuleConfigInfos` 为 `null` 或空列表 | `Initialize()` 在内存中填入默认规则，读取本身不写回数据库。 |
| 有记录且规则列表非空 | 保留现有规则，更新程序不会自动追加新组合。 |

现场启用肋骨时，检查 CT、`肋骨`、横状位／冠状位／矢状位、`MPR` 的三个组合及 `Default` 区域。若缺少组合，保留已有配置并补齐缺项。自动出片还需核对本院部位映射、已启用的切片方案、窗位与输出参数。

### 腹部部位映射

腹部请求名必须为 `上腹部`、`下腹部`、`全腹部`，不使用 `上腹`、`下腹`、`全腹`。

还需在医院的预设配置 `BodyPartMappings` 中将实际 DICOM `BodyPartExamined` 值映射为
业务 `StudyPartName`。当前默认映射没有 `ABDOMEN`。在腹部切片方案中选中映射后的完整检查部位，
确认 CT 类型和扫描层厚符合该方案，再把 `SlicePartName` 配为
`上腹部`、`下腹部` 或 `全腹部`。全腹部范围为肝脏上界至双股骨较高上界（股骨头上界近似），
不包含下腹部的肾上方 `30 mm` 规则。例如来源值为 `ABDOMEN`、医院名称为 `腹部` 时，映射项为：

```json
{"SeriesStudyPartTag":"ABDOMEN","StudyPartName":"腹部"}
```

这只是向原映射数组追加的一项示例，不是可覆盖整份预设的配置。医院使用其他来源值时
按真实值配置；无映射或无匹配方案会记录“不切割”，不会因为 Python 新增能力自动派发。

保存后重新读取完整配置，确认新路径正确、原有规则仍在，再让实际 Worker 重启加载。若使用 systemd，替换为已确认的真实服务名：

```bash
WORKER_UNIT='<实际Worker服务名.service>'
test "$WORKER_UNIT" != '<实际Worker服务名.service>'
sudo systemctl restart "$WORKER_UNIT"
systemctl is-active "$WORKER_UNIT"
```

其他服务管理方式使用相应的重启命令。实际服务任务应启动上述 `AutoPrintFilm` 程序，参数与输出 `report.json` 协议保持原样。

Worker 在全局有空闲名额、输出目录未被占用时，检查同序列是否已有进程在运行。
该序列没有在途进程时直接启动一个任务。只有同序列已有进程在运行时，才检查序列缓存。
正式 `nifti/raw_0000.nii.gz` 与至少一个数字模型目录下的 `segmentation/seg.nii.gz` 均存在，
且已有 `model.json` 时模型 ID 与目录匹配，即可放行剩余任务；兼容无标记的历史分割。
无需等待首任务完成重建、发布报告或退出。已有正式缓存的重切也可直接并发。
缓存未就绪时，其余任务保持“未切割”，不占并发名额。当前任务退出后仍无缓存时仅允许一个任务接替。
Worker 每轮调度结束后等待 10 秒。后续任务在调度发现缓存就绪且有名额时启动。
每个任务必须使用不同输出目录。序列按规范化的序列级缓存路径区分，避免不同检查混用状态。
全局 `MaxConcurrentCount`、输出目录互斥及同序列并发条件在同一临界区内检查，
并与启动、进程登记一起执行。启动时先恢复各医院的在途进程，再派发新任务；
任务完成检查按任务自身 PID 和输出目录判断，不因同序列的其他任务仍在运行而延后完成。

同序列任务继续共用序列级 `cache_dir`。Python 第一阶段缺失缓存时跨进程单写，等待者
复查并复用；第二阶段按缓存目录和模型 ID 单写，同模型只推理一次，其他任务等待后复用，
不同模型推理可独立进行。完整缓存只读复用，第三至八阶段在各任务输出目录并行执行。
保留 `.locks` 文件和活动工作目录的租约保护，不要在任务运行时清理缓存。
并发数仍需按实际资源配置，不自动根据 GPU 显存调整；C# 不增加任务超时，Python 推理保护继续生效。
临时工作目录不算正式缓存。其他模型缺少缓存时仍会执行推理，已启动并等待同模型写锁的进程占用全局名额。
这项调度变更只需重新编译并更新 Worker；Python 应用无需因本次变更重新打包。

## 5. 修改外置配置

直接编辑程序目录中的 `src/config/*.json`，下一次启动程序读取，**无需重新打包**。配置从可执行文件所在目录定位，Worker 的工作目录不同也不影响配置位置。[PyInstaller 运行路径说明](https://pyinstaller.org/en/stable/runtime-information.html)

- `nnuNet_config.json`：外部推理入口、模型根目录及推理参数。
- `slice_part_config.json`：部位、扫描层厚和切割规则。
- `window_presets.json`：窗宽窗位。
- `logger_config.json`：日志与调试设置。

2026-11-18 的配置迁移将回正输入放在 `localization.pose`，普通 MPR 的具名
`whole_range` 改为 `target_labels` 与 `bounds.upper/lower`，CPR 使用独立 `spine_range`。
`schema_version` 仍为 `1`，旧 `whole_range.start_label/end_label` 会被拒绝；须以新包
配置为基础合并生产设置，不能因版本号相同直接保留旧配置。使用 `dev build --keep-config`
前也须完成此迁移。六方向外扩继续全部显式填写；回正与 CPR 排除项分别配置。
迁移和字段含义见[回正与区域配置分离设计](superpowers/architecture/2026-11-18-回正与区域配置分离设计.md)。

新增腹部还需要程序支持 `whole_range.transverse_source`：省略为 `labels`，
`body` 仅在已求解上下界内使用 CT 体表确定左右、前后范围；识别不足的源层回退原视野并告警。
上腹部、下腹部、全腹部配置采用 `body`，其余旧部位省略该字段。应一并更新程序及外置配置，
不能只把新 JSON 放入不识别该字段的旧包。

三维回正涉及应用代码和 SciPy 本地计算依赖。源码环境执行
`python -m pip install -r requirements.txt`；已有发布程序须重新 `dev build` 并更新完整包。
分割缓存仍可复用，旧切片不会自动改变，需要重新执行切割。除颈椎横状位外，脊柱、肺部、髋骨的普通
整切 MPR 以可靠 LR 法向和输入 AP 投影构造三轴，保留输入前后倾角，不额外抬头、低头。
肺/髋正数普通MPR以所选标签覆盖范围加每侧5mm放大，不再以完整皮肤或肩臂限制倍率。
肺/髋三状位统一以原标签整组包络中心取景，所有层及占比保持固定中心与矩阵。
canvas=original保留第六阶段原CT投影画框及物理宽高比，等比适配标签加余量；
100容纳所选部位，70、50宽高同时向四周扩至1/0.7、2倍视野，80为1.25倍，
直接从完整原CT采样，目标框外的皮肤、肋骨或骶尾结构允许越框，不预裁原数据。
组内保持共同倍率和画布，末端小截面不单独拉满；不补全扫描外组织。
肺/髋0/null/省略仍保完整源切面、基础间距、scale=1和整组中心，必要时扩大共同矩阵，
不做上下ROI。上述肺/髋保源规则适用于默认完整区域；显式限定区域按计划边界约束取景。
其余既有部位、CPR和椎间隙保留原规则。新配置与程序一起更新；在新区域结构中省略
`framing_policy` 仍会使用相应的既有取景分支，生产设置应以新包配置为基础合并。
颅脑默认再按完整脑区在 AP/SI 平面内的形态主轴估计俯仰，只绕 LR 更新三状位共用
坐标；质量不足保留原 AP 投影并警告。它不是听眦线或 AC-PC 对齐，不新增模型或参数。
颅脑方向与三状位基础范围只用 `brain`；当前颅脑横状位 MPR 用既有 `face_extension_mm`
默认向头侧补 `10 mm`、下侧不补，冠、矢状位不加这项余量。同次明确的 `skull` 仅在
脑区最终头脚轴物理支撑范围内辅助取景；横状位取景上界同步增加计划头侧余量，下界
仍为脑区，不把远处面部、下颌加入层组。`10 mm` 为工程余量，不保证所有病例颅顶完整。
覆盖检查以首末厚层外缘为准，定位线是中心面，不能仅凭第一条线判断漏切。没有可用骨标签
时仅用脑区取景并告警，脑区接边时报告截断风险，不补全扫描外组织。定位图背景可见
脸或下颌，定位线仍须反映真实切面。Localizer 保留固定参考点、方向及首末像素物理范围，
粗显示轴按[通用定位图规则](superpowers/modules/dicom/2026-10-08-定位图状位配置与取景隔离设计.md)
在绘线前做二维线性细化，不随 FillPercent 缩放、裁切或移动。
MPR 交线仅裁到底图边界，长度不随正式切片取景变化，
不表示成片的有限视野。开启调试文件后可在
`metadata/localization_result.json` 的 `anatomical_geometry_diagnostics.pitch` 复核角度与回退原因。
详见[颅脑形态斜切设计](superpowers/modules/reconstruction/2026-10-20-颅脑形态斜切设计.md)。
脊柱 `global_frame` 中，首尾质心仅用于范围有效性检查和诊断，不再决定全局 SI；无可靠 LR 时保持
患者参考三轴并告警，`applied` 反映实际姿态变化。局部椎间隙仍依真实端面及相邻
LR 斜切，CPR 曲线规则不变。回正只改变采样方向，不强制镜像真实结构。
颈椎横状位 MPR 是例外：第五阶段另建 `local_frames["axial_mpr"]`，以配置首尾全量标签质心连线
确定 SI 法向，将 LR 正交投影后以 SI×LR 构造 AP，完整配置标签重新投影 bounds。
第六阶段仅颈椎横状位 MPR 使用它，切面垂直整体颈椎长轴，整组平行，不逐椎体改变角度。
颈椎整体范围仍为 C1–T1（包含 C1–C7），终点侧 `5 mm` 余量不变；胸腰椎与全脊柱在三种 MPR
和两种 CPR 中均按配置把上下高度各延长 `50 mm`，CPR 只沿脊柱首尾直线延伸，不改变横向偏移；其余状位、部位按原规则。
当前胸腰椎范围为 C7–S1（19 个椎体），全脊柱范围为 C2–S1（C2–C7、T1–T12、
L1–L5、S1，共 24 个椎体）；三状位 MPR 与两状位 CPR 分别配置，当前默认覆盖相同椎体段。
存储轴反向由 `patient_reference_axes` 统一按患者语义取符号，SI 朝 LPS `+Z`，
整切冠状、矢状成片头侧向上；不改变原始物理坐标换算或已有斜扫描角度。
头脚符号校准本身不改变俯仰，颅脑形态俯仰由第五阶段另行估计。
镜像质量检查包含 LR 方向唯一性：涉及 LR 的近重根、圆柱角向信息不足或搜索范围内
等价对称面会拒绝更新，单纯 AP/SI 等谱不否决独立 LR。肺部还须在镜像质量通过后
验证两主体分居对称面两侧、沿 LR 分离且反射跨主体匹配，不能只凭连通域数量。
肺本体仅因镜像形态质量不足而回退时，按当前模型 `dataset.json` 的明确语义标签
`pleural effusion` 补充胸膜腔姿态轮廓，再使用同一质量与双侧门槛；不硬编码标签 ID，
不纳入心包标签，不改变原肺切割范围。原肺方向已可靠、方向歧义或其他拒绝原因不重试。
S1 使用实际 `label_targets`，优先 `vertebrae_S1`、只提供 `sacrum` 时回退；标准配置
不变，坐标端点、诊断及 `L5_S1` 的主体配对和输出计划均使用实际标签名。
详细方法见[统一姿态说明](superpowers/modules/reconstruction/2026-10-16-统一解剖姿态与三状位回正设计.md)。

推理部署配置 `nnUNet_results` 模型根目录、项目推理入口和外部 Python，不需要原始或预处理后的
训练数据。旧配置中的 `nnUNet_raw`、`nnUNet_preprocessed` 可删除，应用不再读取或检查。
当前仓库的 GPU 重采样入口与按模型选择设备的配置如下（部署时合并到原 JSON，保留其他字段）：

```json
{
  "nnUNet_results": "/home/peng/03_data/00_nnUnet/model/nnUNet_results",
  "nnUNet_predict_command": "src/inference/nnunet_gpu_export.py",
  "nnUNet_python": "/home/peng/opt/fsl/bin/python",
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
    "957": "gpu"
  }
}
```

这会使用已有 FSL 环境的 Python 执行项目入口，再调用该环境中的 nnUNet。
上述相对脚本路径在源码运行时按应用根目录解析，在发布程序中映射到
`_internal/nnunet_adapter/nnunet_gpu_export.py`，不受 Worker 当前工作目录影响。
`nnUNet_python` 必须指向已安装 nnUNet、PyTorch 的外部 Python，不能指向本包的
`AutoPrintFilm` 可执行程序或仅装有应用依赖的 Python。迁移机器时调整外部 Python
和模型根目录；模型根目录也可由同名环境变量提供。
本次源码改造使用的配置文件为
`/home/peng/03_data/demo/code/AutoPrintFilm/src/config/nnuNet_config.json`。
第 3 节所列发布服务目录不是本次源码修改目标；部署时须重新构建并更新该目录的程序和配置。
旧发布包必须先重新 `dev build` 并更新完整应用目录，确认包含上述适配脚本后再使用
此配置；仅修改旧包的 JSON 不会增加 GPU 能力。升级后修改路径配置在下一次任务
启动生效，无需再次打包或修改 Worker。不需要把方案压缩包、基准脚本或测试报告放进发布目录。

`acceleration_scheme` 接受 `scheme2` 或 `scheme6`，模型设备仍由
`export_resampling_device_by_model` 中的 `gpu` / `cpu` 选择。`scheme2` 保留项目原有的
GPU 输出重采样；`scheme6` 在 GPU 模型上增加输入 cubic 重采样、跳过不用的临时掩膜
重采样和类型转换、GPU 输出标签合并。网络、权重、裁剪、归一化以及最终文件格式不变。
真实分割输入或级联模型不走临时掩膜跳过步骤。

方案 6 的 GPU 输入重采样需要目标机的外部 nnUNet Python 能执行 CuPy 三次插值。按目标机的 CUDA 版本准备依赖，并在 `nnUNet_python` 指向的解释器中验证。使用独立依赖目录时，通过服务环境变量 `GPU_INPUT_CUPY_PATH` 传给推理子进程。以下路径取自一次对照试验：

```bash
export GPU_INPUT_CUPY_PATH=/home/peng/03_data/demo/Image/scheme6_compare_10000740_10000755/deps
export CUDA_PATH=/usr/local/cuda-12.8
```

独立目录是可选方式，本机正式运行不依赖上述 Image 目录；迁移机器时使用目标机器
实际的 CuPy 目录和 CUDA Toolkit。
CuPy 不打入主应用 Python，`dev build` 不负责安装它。没有修改已安装 nnUNet 的文件、
`plans.json` 或模型权重；应用运行时通过自己的适配层选择处理函数。

**骨骼灰度 VRT 的 GPU 环境**

第七阶段使用 `nnUNet_python` 指向的外部解释器读取工作 CT，在可用的 NVIDIA GPU 上生成整组旋转图。该环境需要 SimpleITK、NumPy、匹配 CUDA 的 CuPy 和可加载的 NVRTC，支持通过 `GPU_INPUT_CUPY_PATH` 提供 CuPy。便携包在 `_internal/nnunet_adapter/` 内附带 `vrt_gpu_worker.py` 与 `vrt_bone.cu`。服务端继续选择「骨骼灰度」。成功日志列出实际显卡、张数和矩阵。第七阶段遇到 GPU 执行失败时记录原因并在 CPU 上重新渲染整组；定位图仍在 CPU 生成，多帧预览取自正式片。分割的 `acceleration_scheme` 和模型设备映射独立生效。

VRT 子进程启动后，每写完一个视角就重置 60 秒的等待时限。若连续 60 秒没有新增完整视角且进程仍在运行，日志会给出已完成帧数和计划总数。程序终止本组 GPU 进程树，按原计划从第一帧用 CPU 渲染，然后继续处理后续出片。GPU 初始化及末帧完成后的退出等待也受此保护。

<a id="scheme6-validation"></a>

**方案 6 的验证范围与输出差异**

2026-11-12 在本机 Linux、RTX 5090、nnUNet 2.6.0、PyTorch
`2.9.0.dev20250805+cu128`、CuPy 13.6.0 环境中，对模型 `292`（腰椎 12 组）、
`901`（颅脑 2 组）、`902`（髋骨 4 组）、`903`（肺部 22 组）分别新跑方案 2 和方案 6。
40 组共 80 次运行成功，使用独立缓存和相同的 `fold=0`、`step_size=0.7`、关闭 TTA 参数。
输入重采样实现对应本机 nnUNet 所调用的 `skimage.resize` 语义；不同 nnUNet、数值库
版本或自定义预处理器不能仅凭同名函数视为兼容，迁移后需重新验证。

本轮总耗时减少 17.27%，分割阶段减少 37.57%。进程树内存采样峰值的逐任务均值从
7.05 降至 5.19 GiB，最大任务显存采样峰值从 3.25 升至 3.91 GiB。各方案每任务仅跑
一次，这些结果不能作为其他模型、机器或并发负载的性能保证；`315` 未参加本轮验证。

40 组分割的物理几何一致，但 34 组存在标签差异，合计 1,417 个体素；最低前景 Dice
为 0.9999028843。最终 DICOM 只有 13 组在所比较的几何、窗参数和存储像素上完全一致
（忽略 UID 和生成时间），另 27 组存在差异，其中 1,841/3,369 个文件矩阵尺寸不同。
分割高度重合不代表成片完全等价，也不构成准确率提高的证据。需要保留方案 2 行为时将
`acceleration_scheme` 改回 `scheme2`，同时为实际重新推理使用新的缓存和输出目录；
普通本地分割缓存仍可能按模型 ID 命中，单改配置不会强制重跑。

2026-12-24 基础配置将当前已启用部位使用的 18 个模型 ID 全部设为 `gpu`，并保留未被
当前部位规则引用的 `315` 的 GPU 配置。用真实肋骨 295 病例做独立缓存回归，CPU 版本总耗时
59.13 秒，GPU 版本总耗时 26.55 秒，GPU 输入重采样和 GPU 标签合并均成功，报告校验通过。
同一病例的输出报告、DICOM 文件名和数量一致，分割掩膜差异为 111 个体素。GPU 方案的成片
像素和几何浮点值不保证逐字节一致，其他新增 GPU 模型仍需按目标机器和真实病例单独复核。

逐例结果及资源原始采样保存在本机
`/home/peng/03_data/demo/Image/scheme6_compare_10000740_10000755/`，
汇总为其中的 `comparison_report.txt` 和 `comparison_summary.json`；这些材料不随应用发布。

如需使用原来的官方预测入口，仍可配置为：

```json
{
  "nnUNet_predict_command": "nnUNetv2_predict",
  "nnUNet_python": "/home/peng/opt/fsl/bin/python",
  "acceleration_scheme": "scheme2"
}
```

方案 6 的 GPU 模型要求项目入口，改用官方命令时应同时切回 `scheme2`，否则配置校验报错。
此时不启用 GPU 重采样，`export_resampling_threads` 大于 `1` 时仍使用已有 CPU 通道并行。
也可仅把 `nnUNet_predict_command` 设为官方可执行文件的绝对路径，并删除 `nnUNet_python`，
使用该入口自带的解释器路径；两个字段均未配置时沿用 PATH 中的 `nnUNetv2_predict`。
服务的 PATH 可能与开发终端不同，应按实际服务环境配置。自定义命令不会被任意替换，
仅确认的官方入口或项目内置入口会使用项目适配层。

`nnuNet_config.json` 提供全局模型默认值：

```json
{
  "_configuration": "3d_fullres",
  "_fold": "0",
  "_plans": "nnUNetPlans"
}
```

`slice_part_config.json` 的每条层厚规则把原有模型参数放入 `specific_model`，`broad_model` 初始为 `null`。仅当本次宽泛标记为真且有对应宽泛模型时才切换。旧版平铺参数由新程序按专项读取，使用新结构前须先更新程序。两个模型各自覆盖全局默认值。
`configuration` 覆盖 `_configuration`，`fold` 覆盖 `_fold`，`plans` 覆盖 `_plans`。
省略某个字段就继承对应默认值；模型对象中只填写 `model_id` 时，三个字段全部继承。
自定义字段须与该模型的训练结果一致；`fold: "all"` 需要实际存在
`fold_all/checkpoint_final.pth`，不表示自动合并所有数字 fold。
部署新模型时只复制所用模型的完整训练产物，包含模型说明、训练计划和对应权重，
并保留以下结构；无需复制训练用原始数据或预处理数据：

```text
nnUNet_results/Dataset<ID>_<名称>/nnUNetTrainer__<plans>__<configuration>/
  dataset.json
  plans.json
  fold_<fold>/checkpoint_final.pth
```

`nnUNet_results` 指向上述根目录，不指向数据集子目录或单个权重文件。
`plans` 选择训练计划名称并传为 `-p`，须与训练结果目录匹配。应用只在该根目录中按 `Dataset<ID>_`
精确匹配数据集并传完整名称，避免不同长度编号的前缀冲突。
旧发布包需更新包含上述配置支持的程序，随后修改外置 JSON 即可在下次任务生效。
配置示例与字段优先级见 [切割部位配置](../src/config/README.md#model_rules)。

模型 701 的上腹部、下腹部、全腹部规则显式使用 `configuration=3d_fullres`、`fold=0`、
`input_orientation=RAS`，当前全局
`_plans=nnUNetPlans`，对应已部署目录：

```text
nnUNet_results/Dataset701_AbdomenPelvis7/nnUNetTrainer__nnUNetPlans__3d_fullres/
  dataset.json
  plans.json
  fold_0/checkpoint_final.pth
```

此部署副本的 `plans.json` 内部 `plans_name` 为 `nnUNetPlans24GB`，但推理 `-p` 用于
查找训练结果目录，应与上面的目录名称匹配。不要仅凭内部名称修改全局 `_plans` 或
重写模型内容；若另行部署不同目录命名，应按真实目录为 701 单独配置 `plans`。
三个腹部部位共享同一模型的缓存；仍需各自独立输出目录和完整必需结构。

701 训练输入采用 RAS 数组存储约定、未使用镜像增强，其 `NibabelIO` 不自动统一数组方向。
当前程序按模型规则将临时推理输入以轴置换/翻转整理为 RAS，无插值，不修改原 CT 缓存；
预测标签恢复到原 CT 物理网格后再发布。该约定与解剖回正不同，不调整模型权重或全局其他
模型。分割缓存只有方向标记匹配才可复用；历史无标记或不匹配的 701 缓存需重新推理，
升级时不能把旧结果当作已按 RAS 输入生成的分割，也不要为绕过校验手工补方向标记。
程序与包含 `input_orientation` 的配置需一起更新，旧程序不支持这个字段。

`nnuNet_config.json` 还支持以下顶层推理速度及后台进程参数。当前仓库配置如下，
接入 GPU 重采样保留已有的 `disable_tta=true`、`step_size=0.7`：

```json
{
  "disable_tta": true,
  "step_size": 0.7,
  "num_processes_preprocessing": 1,
  "num_processes_segmentation_export": 1,
  "export_resampling_threads": 4
}
```

- `disable_tta`：JSON 使用布尔值，未配置时默认 `false`；当前为 `true`，关闭镜像增强、减少重复推理。
- `step_size`：JSON 使用数值，范围为 `0 < step_size <= 1`，未配置时默认 `0.5`；当前为 `0.7`，增大后减少滑窗重叠。
- `num_processes_preprocessing` / `num_processes_segmentation_export`：分别传为 `-npp` / `-nps`，
  默认均为 `1`；只接受正整数，布尔值、浮点数和带小数点的文本均不合法。
- `export_resampling_threads`：CPU 重采样路径中单个导出进程内的类别通道并行数，
  接受整数 `1` 至 `4`。仓库配置为 `4`，未提供字段的旧配置为 `1`；设为 `1` 仅关闭
  CPU 通道并行，不会关闭 GPU 重采样，也不改变服务任务并发、TTA 或滑窗步长。

环境变量也可使用同名字段，分别接受 `true`/`false`、数值文本和整数文本，优先于 JSON。
Python 显式配置支持顶层字段和 `nnunet` 嵌套段，优先于环境变量。
单病例的预处理原本实际已限制为 1 个进程；本次默认主要将导出进程池从 3 减为 1，
以减少主机内存和并发资源占用，不改变模型、TTA 或滑窗步长。

`export_resampling_device_by_model` 是模型 ID 到重采样设备的映射，键为正整数模型 ID
的字符串，值严格为 `cpu` 或 `gpu`；未列出的模型默认 CPU。当前配置为已启用部位使用的
模型 `292`、`295`、`701`、`901`、`902`、`903`、`930`、`931`、`936`、`942`、`943`、`948`、`952`、`953`、`954`、`955`、`956`、`957` 请求 GPU，`315` 继续保留 GPU 配置但没有启用的部位规则引用。
应用按本次实际传给 `-d` 的模型 ID 精确匹配，不依赖 `plans.json` 中的数据集名称。
方案 2 中此字段控制导出重采样；方案 6 中同时控制输入重采样与 GPU 标签合并。
它不切换神经网络推理设备，也不会启用模型，实际选择仍由
`slice_part_config.json` 中已启用部位的 `model_rules` 决定。当前 CT 规则为：

| 模型 ID | 使用部位 | 扫描层厚（mm） | 重采样设备配置 |
| --- | --- | --- | --- |
| 292 | 颈椎、胸椎、腰椎、胸腰椎、全脊柱 | 0.1–5.0 | `gpu` |
| 901 | 颅脑 | 0.1–5.0 | `gpu` |
| 902 | 髋骨 | 0.1–5.0 | `gpu` |
| 903 | 肺部 | 0.1–5.0 | `gpu` |
| 930 | 左右肩关节，各分带肱骨和不带肱骨 | 0.1–5.0 | `gpu` |
| 931 | 左、右肱骨 | 0.1–5.0 | `gpu` |
| 936 | 左、右股骨 | 0.1–5.0 | `gpu` |
| 943 | 左、右手 | 0.1–5.0 | `gpu` |
| 942 | 左、右腕关节 | 0.1–5.0 | `gpu` |
| 955 | 左、右足 | 0.1–5.0 | `gpu` |
| 954 | 左、右踝关节 | 0.1–5.0 | `gpu` |
| 956 | 左、右全腿 | 0.1–5.0 | `gpu` |
| 957 | 左、右肘关节 | 0.1–5.0 | `gpu` |
| 952 | 左、右尺桡骨及左、右全手 | 0.1–5.0 | `gpu` |
| 948 | 左、右胫腓骨 | 0.1–5.0 | `gpu` |
| 953 | 左膝关节、右膝关节 | 0.1–5.0 | `gpu` |
| 701 | 上腹部、下腹部、全腹部 | 0.1–5.0 | `gpu` |

部署四类长骨时，按启用部位安装 `Dataset931_HumerusCT`、`Dataset936_FemurCT`、`Dataset952_WholeArmEnhancedCT` 和 `Dataset948_LowerLegPseudoCT`。同一部位的左右请求共用权重。小臂使用全上肢 952 的尺、桡骨及同次腕肘标志，不调用 944。旧环境若曾以 952 部署其他任务，应核对模型目录、标签表与历史缓存归属，不能复用旧模型的同号分割。

手、足分别安装 `Dataset943_HandPseudoCT` 和 `Dataset955_FootEnhancedCT`。腕、肘、踝和全腿分别安装 `Dataset942_WristPseudoCT`、`Dataset957_ElbowSingleLabelCT`、`Dataset954_AnkleEnhancedCT` 和 `Dataset956_WholeLegEnhancedCT`。全手与尺桡骨共用 `Dataset952_WholeArmEnhancedCT`。每个请求只用一个模型。默认推理配置为 `3d_fullres`、`fold_0`，超时 1800 秒，允许重试一次。重采样设备和网络推理设备分别配置。

部署左右膝时，在 `nnUNet_results` 下安装完整的 `Dataset953_KneeEnhancedCT`，并使用随包的 `slice_part_config.json`。左右膝共用这份权重。

升级已有部署时同步更新外置 `slice_part_config.json`。分割缓存按模型编号隔离。切换到 953 后，首次处理只有 947 缓存的膝关节序列会重新分割，后续同序列的左右膝请求可共用该次 953 分割。旧模型 297、298 的缓存也按各自编号隔离。

表中的 `0.1–5.0 mm` 是配置的路由准入范围，不代表已完成所有层厚的模型质量验证；
肾上方固定 `30 mm` 也不能单独证明实际肾上腺覆盖，仍须检查扫描与分割结果。
骶骨当前禁用。模型 `315` 虽保留 GPU 配置，但当前没有启用的部位规则使用它。GPU 配置表示请求设备，实际是否使用 GPU 需查看本次
推理日志。方案包中的 Dataset291 基准不能直接作为这些模型或整个切割流程的性能结论；
部署效果应以本机实际病例的分割、切片结果和耗时对比为准。

输出重采样保留已有 float32 插值与类型转换顺序。方案 2 将通道分数返回 CPU 再生成标签；
方案 6 在 GPU 中逐类比较，分数相同时保留原顺序中先出现的类别，仅下载最终标签，
再用原几何恢复和写盘过程。输入 cubic 采用 float64 工作精度，与本机原 `skimage.resize`
一致的半像素坐标（`grid_mode=True`）、边缘处理和范围裁剪；独立轴最近邻使用 float64
坐标。保留原临时掩膜的创建、裁剪与归一化用途，仅跳过推理后不用的重采样和类型转换。
输出工作预算按空闲显存的 65%、至多 4 GiB 估算，输入 CuPy 分配器上限为 8 GiB，
且不超过当时空闲显存的 70%；这不是整个推理进程的显存硬上限，其他进程和模型仍占显存。
方案 6 输入缺少 CuPy、CUDA 不可用或预算不足时明确报错，不悄悄切换到 CPU 或线性插值；
GPU 标签合并不支持的情况会记录原因并返回原导出流程。

环境变量 `NNUNET_GPU_RESAMPLING` 默认为 `1`，允许按上述模型映射选择设备；需要全局
关闭时，在启动应用的服务或终端环境设为 `0`，下一次推理的所有模型都使用 CPU 重采样。
直接单独运行该入口时默认 CPU，只有显式设置 `AUTOPRINTFILM_NNUNET_RESAMPLING_DEVICE=gpu`
才请求 GPU；正常通过应用运行时由上述模型映射负责选择。CPU 路径仍使用
`export_resampling_threads`，仅对官方默认重采样器的多通道线性原尺寸恢复做通道并行，
其余路径保留原函数。不要为接入 GPU 把此字段改成 `1`；当前的 `4` 用于 CPU 路径。
每次推理的 `nnunet-*.stdout.log` 会保存 `[AutoPrintFilm nnUNet]` 粗阶段耗时，
便于区分重采样、标签判定和写出。方案 2 的 `[GPU resampling]` 中 `backend=cuda_float32` 表示
实际使用 GPU，`reference_fallback` 表示回退 CPU 并由 `fallback_reason` 说明原因；
`configured_resampler` 表示走原配置的重采样（当前默认 CPU），`identity` 表示无需重采样。
复用已有分割时不会产生新的推理日志，需查看最初生成该分割时的日志。
方案 6 的 `[S6 GPU input resampling]` 中 `backend=cupyx_cuda_cubic_skimage` 表示输入
实际使用 GPU，`[S6 preprocessor]` 记录临时掩膜是否跳过；`[S6 GPU merge]` 中
`backend=s6_gpu_resample_dtype_quantized_merge` 表示实际在 GPU 合并标签，
`original_export_fallback` 则表示回到原导出流程并由 `fallback_reason` 说明原因。
方案 2 在 CUDA 不可用时回到 CPU 适配器；直接调用入口
并传入 `-device cpu/mps` 时关闭 GPU 重采样。此配置不是增加 `-nps`；单病例的一个导出任务
不会因为增大进程池而自动拆成多个通道任务。

`num_processes_segmentation_export` 继续保留 `1`；生产并发需按主机内存和 GPU 显存
共同配置。已有分割缓存仍复用，切换 CPU/GPU 后如需重新生成分割，应使用新的缓存目录，
不要清理在途缓存。

当前已设置 `disable_tta=true`、`step_size=0.7`。如需比较不同滑窗步长，可在独立缓存中
对照测试 `step_size=0.5` 或 `0.75`。
这些设置可能影响分割及自动切割定位，需要比较实际病例的耗时和切割结果。
分割缓存仍按模型 ID 复用，不区分这些参数；测试时使用新的 `-c` 目录，或清理对应的
`<cache>/<model_id>/segmentation/`，否则会复用旧分割、跳过推理。

首次加入上述字段的支持涉及应用代码变更，已有 PyInstaller 发布程序须重新执行
`dev build`，按第 3 节更新完整应用目录。升级后只改外置 JSON，下一次任务启动生效，
无需再次打包；模型无需重新训练，外部 nnUNet 环境无需重新安装，当前 Worker 无需改造。

Python 分割阶段的保护参数也放在 `nnuNet_config.json` 中，C# 不增加超时或重试判断：

```json
{
  "inference_timeout_seconds": 1800,
  "inference_timeout_seconds_by_model": {"315": 180},
  "inference_max_retries": 1
}
```

两个时限字段的单位均为秒，数值必须有限且大于 0；按模型覆盖项的键必须是无前导零的
正整数 ID 字符串。仓库保留模型 `315` 单次 180 秒的覆盖项，但当前部位规则未使用该模型；
当前肺部模型 `903` 及其他已启用模型均使用全局单次 1800 秒。若需单独限制肺部耗时，
应为 `903` 添加覆盖项。计时不包括缓存锁等待或后续重建。环境变量支持同名参数，
模型时限映射使用 JSON 对象文本；映射整体覆盖，`{}` 可清空模型覆盖项。
`inference_max_retries` 只允许 `0` 或 `1`，表示失败后的额外重试次数。

外部 Python 及其 spawn worker 继承 `PYTHONFAULTHANDLER=1`、`PYTHONUNBUFFERED=1`。
发现段错误等致命崩溃日志后立即中止本次推理，未输出崩溃信息时由单次时限兜底。
Linux 下会先终止本次推理进程组，必要时强制结束，并确认没有活动成员后才重试。
重试使用新临时目录；旧进程清理未确认、模型缺失或其他明确配置错误均不自动重试。
重试仍失败时生成失败 `report.json`，每次尝试的日志均保留。
Windows 源码运行保留正常推理和有时限的 `taskkill /T /F` 清理尝试；由于未使用
Windows Job Object 验证孤儿进程树，清理结果不会标记为已确认，因此不自动重试。

原始 stdout/stderr 实时写入任务的 `log/nnunet-*.stdout.log` 和
`log/nnunet-*.stderr.log`，不依赖 DebugLog 或调试影像开关；开始、结束和重试写入
RunLog。原始进度不再同步转发到控制台或 DebugLog，监测循环从原始日志检测致命崩溃并
检查单次时限，避免控制台读取阻塞监测；需要实时进度时可查看对应日志文件。
新增保护需要重新构建并更新完整应用包，之后改外置 JSON 无需重新打包。

遇到 `Background workers died` 时，先查看本次任务输出目录的 `log/ErrorLog.txt`：
其中记录实际命令和 stdout/stderr 各自末尾最多 64 KiB，报告摘要会优先显示更具体的异常。
排障时同时收集本次尝试对应的两份原始推理日志，完整早期异常可能不在 ErrorLog 的末尾摘要中。该提示本身
不能证明主机内存不足，后台进程也可能因 Python 异常退出；没有具体异常时再结合系统的
内存终止记录排查。两个进程数设为 1 只能减少并发资源占用，不能保证解决所有失败。
仓库默认 `logger_config.json` 开启 `error_log_file_enabled` 和 `run_log_file_enabled`，关闭 `debug_log_file_enabled`；
升级时保留的旧配置或显式配置仍优先，若旧配置关闭错误日志，须设为 `true` 后重跑以收集详情。

多个 Worker 任务同时运行时，应用默认限制每次 ITK 滤镜运算线程数为
`min(4, CPU 亲和性允许的逻辑 CPU 数)`；不支持亲和性查询的平台使用系统逻辑 CPU 数。
OMP/BLAS/NumExpr 默认各为 1，窗位线程池默认上限为 2；已有原生线程环境变量优先。
可在 Worker 的启动环境中设置 `AUTOPRINTFILM_NATIVE_THREADS=4` 和
`AUTOPRINTFILM_WINDOW_WORKERS=1`，由子进程继承。两项均须为正整数；前者只设置
未显式配置的 ITK 线程数。服务端最大同时任务数仍由 Worker 自己控制。
分割缓存命中后仍会进行校正和重建，因此这些上限也适用于缓存任务。
这些是 ITK 运算和窗位任务的上限，并非进程总线程硬上限；窗位任务仍可能调用 ITK，
原生库也可能有辅助线程。环境变量会传给子进程，未命中缓存时外部 nnUNet 的
OMP/BLAS 等线程默认值也会继承，除非其启动器自行覆盖；`-npp`、`-nps` 配置保持独立。
非法应用线程配置仍会在指定的输出目录下尽力生成失败 `report.json`。
阶段资源快照写入 `DebugLog` 的 `[资源]` 行；需要外置 `logger_config.json` 中的
`debug_log_file_enabled=true` 才启用，仓库默认关闭此项。Linux 下记录 RSS、进程累计峰值 RSS、
线程数、系统可用内存和 swap，内存单位 MiB。Linux 可读取 `/proc/thread-self/stat` 时，
`native_tid` 标识调用线程、`cpu` 是它最近运行的 CPU；线程可在步骤内部迁移，
这些字段不能当成 CPU 亲和性限制或故障核心的直接证明。
除阶段边界外，第三阶段记录带 `step=` 的
子步骤：读取分割、椎体序列核实及逐标签主体提取、标签索引、目标 bbox、镜像候选估计、
原图/分割旋转与写盘。第五阶段细分逐椎体主体、四棱柱、姿态与端面分析；
第七阶段细分计划及切片采样、CPR 掩膜、取景、定位图与窗位输出，包含计划、切片或窗位标识。
每步记录开始、完成或失败及耗时；读图后记录尺寸、像素类型和
实际 ITK 线程数。这些诊断统一保存在 DebugLog，不需要开启调试影像。
这部分涉及应用代码，已有程序须重新构建并更新完整应用包后生效。

关闭 DebugLog 明细时，新增步骤日志跳过资源采样和计时。低频栈采样使用独立开关，
在外置 `logger_config.json` 设置 `stack_dump_interval_seconds=60` 即每分钟采集一次；
默认 `0` 关闭，非零值须为至少 10 秒的有限数值，不必开启所有 DebugLog 明细。
CLI 为每次运行追加唯一运行标识、PID、boot ID、UTC/monotonic 时间和环境，
随后记录各 Python 线程的文件、函数和调用行，原生段错误/abort 也尽力记录。
这些记录统一追加到 `log/DebugLog.txt`，可能与普通日志交错。正常退出取消定时记录并
恢复标准错误处理；诊断不可用不会阻止任务。不因采集超时终止业务，也不强制同步磁盘。
生产常态资源监测可使用[独立主机采集器](host-diagnostics.md)，不要求开启应用 DebugLog。
普通文件日志逐条 flush，文件在应用内部重试时追加且保留；flush 仍不保证
内核崩溃或掉电时所有末尾数据都已写入磁盘。堆栈文件不能替代完整内核转储。
下次异常重启后，先复制相应病例的整个 `log/` 目录及 pstore 原始文件，再继续重试；
外部清理程序仍可能删除日志，应用内的保留规则不能约束服务端清理。

在 Linux 下，外部推理子进程会恢复 PyInstaller 启动前的动态库搜索路径；父进程仍使用自己的打包库。[PyInstaller 外部程序调用说明](https://pyinstaller.org/en/stable/common-issues-and-pitfalls.html#launching-external-programs-from-the-frozen-application)

每次 `dev build` 默认把当前源码 `src/config/*.json` 同步到发布目录和压缩包，包括
`nnuNet_config.json`、`slice_part_config.json`、`window_presets.json`、`logger_config.json`。
上次 `dist/AutoPrintFilm/src/config/` 的 JSON 会被当前源码配置替换，确保部位名称、
切割范围等更新随程序发布；独立生产目录的配置不会被构建命令修改。
若本次明确需要沿用上次 `dist` 中的 JSON 修改：

```bash
dev build --keep-config
```

此选项会优先保留旧包同名 JSON，仅新增文件采用源码配置。旧命令
`dev build --reset-config` 仍可用，与默认 `dev build` 行为一致。

## 6. 缓存与构建验证

构建用 Python 的固定下载地址与 SHA256 在 `build-config.json`，基础依赖在 `requirements.txt`，构建工具在 `requirements-build.txt`，约束在 `constraints-build.txt`。这些只管理项目构建缓存，不管理外部 nnUNet/PyTorch 环境。

依赖组合变化后下次构建使用新的缓存；主动重新准备当前组合可执行：

```bash
dev build --refresh-runtime
```

构建失败保留上次完整产物，只清理本次临时构建文件。工具仅替换自身生成的应用目录及对应压缩包/校验文件，不清空整个 `dist`。构建过程中不要同时编辑产物配置或启动另一个构建。

发布前验证包括：

- 移动到不同目录后，从其他工作目录运行可执行程序 `--help`。
- NumPy 运算、SciPy 镜像面拟合（最近邻树及优化器）、SimpleITK 合成 NIfTI 写入/读取，以及 pydicom 合成 DICOM 写入/读取、像素和中文信息。
- 外置配置路径正确，修改外置日志配置后新启动的程序读取修改值，验证结束恢复原配置。
- 确认包内不含 torch、nnunetv2 或应用源码入口。

验证不使用患者数据，不检查外部模型，不运行 nnUNet 推理。构建日志位于 `.build-cache/last-build.log`。

### 系统卡死时保留内核证据

桌面和 Web 请求一起卡住时，除了病例日志，还要保存系统日志。TCP 端口可连接只说明
连接当时被接受，不能确认应用仍能完成请求。重启后先查看事故所在 boot：

```bash
journalctl --list-boots
journalctl -b -1 -k --no-pager
sudo ls -l /var/lib/systemd/pstore
```

`-1` 指上一次启动；多次重启后应改用 `--list-boots` 中对应的 boot ID。
有些内核崩溃来不及写入 journal，只留在 pstore。`systemd-pstore` 归档的
`/var/lib/systemd/pstore/<编号>/dmesg.txt` 可能需要本机 sudo 才能读取；保留原始文件供复核。
转储若明确包含 `Kernel panic`、`Fatal exception in interrupt`，说明发生了内核层故障。
应结合完整堆栈检查内核版本、驱动及硬件/固件稳定性，不能仅因当时正在切割或某驱动
出现在已加载模块列表中，就认定对应应用算法或驱动是根因。
不要用反复运行曾导致卡死的完整病例代替取证；应用步骤日志也不能替代内核转储。
