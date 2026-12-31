# AutoPrintFilm 切图服务

从 DICOM 序列生成成片、定位图和 `report.json`。纯 `ORIGINAL` 按原片取片或合层，跳过模型、NIfTI 和 GPU。模型切法依次执行前处理、分割、空间校正、标签定位、解剖分析、切片规划、图像重建、校验与报告。

**开发与排错**　[按任务找设计、代码和测试](docs/superpowers/README.md) · [协作约定](AGENTS.md) · [SVN 流程图](#svn-协作)

**生产环境**　便携包请直接看随包的[发布部署手册](docs/production.md)。下列源码、技能和专题链接在开发工作副本中使用。

| 我要做什么 | 直接打开 |
| --- | --- |
| 准备环境、运行调试、构建程序 | [初始化和打包](#初始化和打包示例) · [手动安装与调试](docs/guide/development.md) |
| 调一次切图，核对原图窗、缓存和报告 | [运行示例](#运行) · [参数与报告](docs/guide/runtime.md) · [跨序列复用](docs/series-reuse.md) |
| 改模型、设备、时限或重试 | [推理环境](docs/guide/inference.md) · [选模规则](src/config/README.md#model_rules) |
| 查部位、切法、VRT 方向或层数 | [部位与切法](docs/guide/planes.md) · [配置字段](src/config/README.md) |
| 排查位置、角度、裁边或缩放 | [姿态和覆盖](docs/guide/anatomy.md) · [取景与占比](docs/guide/framing.md) |
| 跑批量回归、比较结果、看日志 | [批量测试](docs/guide/batch.md) · [主机诊断](docs/host-diagnostics.md) · [自动化测试](#运行测试) |

## 本机开发入口

**日常只改自己的个人分支，下面用 `sle` 举例。** [看四份代码的流程图和口令示例](#svn-协作)。在本人检出的 SVN 工作副本根目录执行下列命令。

### 项目技能

在 Codex 中打开本人检出的分支根目录，和 `AGENTS.md` 同级的 [.agents/skills](.agents/skills) 随源码提供项目技能。直接说中文名称即可。遇到同名个人技能时，按项目内的说明执行。

- 日常工作可以用[代码审阅](.agents/skills/review-current-changes/SKILL.md)、[整理对话](.agents/skills/consolidate-chat/SKILL.md)和[出片总览](.agents/skills/autoprint-localizer-preview/SKILL.md)。
- 版本协作用[提交代码](.agents/skills/code-commit/SKILL.md)、[送测](.agents/skills/send-to-test/SKILL.md)、[同步主干](.agents/skills/sync-trunk/SKILL.md)和[正式发布](.agents/skills/publish-release/SKILL.md)。各自的来源、目标和操作范围见[流程图与示例](#svn-协作)。技能随项目分发，仓库权限仍由 SVN 和 Git 管理。
- 负责人要一次走完以上四步，直接说[回环处理](.agents/skills/release-loop/SKILL.md)。AI 默认按改动范围和风险选测，核对同版成片验收，发布成功后把定版主干合回发起分支。验收缺项时保留进度，补齐后说“继续回环处理”。

**提交代码**会先做代码审阅。能安全修复的就修复、验证、再审，直到没有遗留问题才整理对话。最终差异有变化还要复审。若有冲突、必要验证未通过或仍需确认的行为，保留现场并说明原因，不提交。单独说“代码审阅”只做审阅和约定范围内的完善。

### 初始化和打包示例

在 Linux x86_64 上，`./dev init` 和 `./dev build` 都在**切图服务的分支根目录**执行。
这个目录里能同时看到 `dev`、`main.py` 和 `build.sh`。下面以个人分支 `sle` 为例，
请把 `sle` 换成自己的分支目录名。如果检出到了其他位置，把 `cd` 后的路径换成本机的实际检出目录。

**首次开发或依赖更新后**，运行以下命令创建或更新该分支的 `.venv`。[受管工作站](docs/production.md#受管工作站的安装权限)的普通开发者也可以在自己的工作副本中直接初始化和打包，无需 `sudo`。

```bash
cd ~/code/AI切图/切图服务/branches/sle && ./dev init
```

**需要打包当前分支时**，运行以下命令构建并查看发布文件。打包使用独立的构建环境，可以直接执行，无需先运行 `./dev init`。

```bash
cd ~/code/AI切图/切图服务/branches/sle && ./dev build && ls -lh dist/
```

打包成功后，当前分支下的 `dist/AutoPrintFilm/` 是应用目录，`dist/AutoPrintFilm-linux-x64.tar.gz` 是发布压缩包。
原有的 `./build.sh` 与 `./dev build` 等效，任选一个即可。更多选项见[生产发布](#生产发布)。

### 新机器一键初始化

按[初始化和打包示例](#初始化和打包示例)运行 `./dev init`。
`dev` 是由 `/usr/bin/python3` 启动的 Python 脚本，无需激活环境或注册命令。首次安装通常需要联网。
初始化会查找可创建虚拟环境的 Python 3.11，找不到时按 [构建配置](build-config.json) 下载并校验
独立解释器，存入 `.venv/.base`。新建时也可以通过 `PYTHON_BIN=/完整路径/python3.11 ./dev init` 指定解释器。

- 按 [开发依赖锁定清单](requirements-dev.lock.txt) 安装本机 Python 3.11.18 环境中的 15 个精确版本，包括 pytest 和 Ruff。Python 补丁版本可以不同。安装后执行 `pip check`、版本比对和核心模块导入检查。VS Code 选择 `.venv/bin/python` 即可。
- 拉取新版本后可再次执行相同命令，同步锁定包并保留其他已装包。已有 `.venv` 版本不兼容或目录异常时会停止，请先检查并备份。使用其他 Python 版本开发时可继续采用[常规安装](docs/guide/development.md#linux--macos-安装依赖)。
- 外部推理检查会读取实际生效的 [nnUNet 配置](src/config/nnuNet_config.json)，核对命令、依赖、CUDA 和已启用部位的模型文件。缺失时显示提示，仍可进行普通开发或纯原图出片。AI 切图需[单独配置外部环境](docs/guide/inference.md)，本命令不安装驱动、推理包或权重。

按 F5 前在[调试配置](.vscode/launch.json)中核对 `-i` 输入目录和 `-o` 独占输出目录。需要持久缓存时再填 `-c`。工作区级调试项与分支配置分别填写，详见[调试说明](docs/guide/development.md#vs-code-调试与受管工作站)。

## 生产发布

`./dev build` 生成 Linux x86_64 的 PyInstaller onedir 便携包，基线为 Ubuntu 22.04。请移动完整应用目录并保留 `_internal/` 和符号链接。入口是 `dist/AutoPrintFilm/AutoPrintFilm`，生产机无需安装应用 Python。nnUNet、PyTorch、CUDA 和模型由外部环境提供。

每次构建默认同步源码 JSON。沿用上次打包配置前先核对格式，按需使用 `./dev build --keep-config`。Worker 根据工作目录与 `SliceServer.RelativePath` 计算 `ExecutablePath`，移动程序后核对[相对路径](docs/production.md#4-更新-worker-并保存服务配置)。构建、环境权限、外置配置迁移和部署验收见[发布部署手册](docs/production.md)。打包不会提交 SVN 或推送 Git。

## 运行

从本分支根目录执行。以下为腰椎 CT 示例，按真实部位、检查类型和扫描层厚换参。**每个并行任务独占一个 `-o` 目录，预检通过后会清理其中的旧业务结果。**

```bash
.venv/bin/python main.py -i /path/to/dicom_dir -o /path/to/output_dir \
  --slice_part 腰椎 --study_type CT --scan_thickness 3.0
```

便携包将 `.venv/bin/python main.py` 换成实际可执行文件。`-c` 可指定持久缓存。用 `--plane_configs` 指定切法与状位，纯原图请求见 [ORIGINAL 示例](docs/guide/runtime.md#original-原图出片)。任务结束先看输出根目录 `report.json` 的 `Success`、`Message` 和 `PlaneList`，再核对实际成片。失败报告保留错误信息和空列表。

## 运行测试

`branches/test` 是验收分支，`tests` 是自动化测试目录。同一条规则按不同部位、侧别和参数分别计为用例。日常开发在个人分支跑相关回归。送测后用 `test` 自己的环境验证指定修订，不能用 `sle` 的调试结果代替。

自动化测试检查程序是否符合预期，实际成片验收要对照原图检查方向、侧别、覆盖和排版。发布时可复用同一验收快照在相同条件下的有效结果，跳过的用例需单独核对。若送测组合发生变化，重新验收。

Linux / macOS 使用项目解释器，已执行 `./dev init` 时跳过安装。无图 SVN 工作副本按[示例图检查](#示例图检查)运行。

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

## 示例图检查

SVN 不分发病例配图和整组 VRT 选型图。清单中的 `exampleImage` 指向原环境的外部资料。测试代码与基线相同，其中 `tests/test_knee_vrt.py::test_vrt_catalog_matches_enum_preflight_and_example_files` 需要完整的 18 张示例图，在保有同版素材的授权环境单独运行。无图的工作副本可用下面的命令运行其余测试。命令启用 UTF-8，避免[读取中文日志时按 ASCII 解码](docs/guide/development.md#中文日志解码失败)。

```bash
PYTHONUTF8=1 bash scripts/test.sh --deselect=tests/test_knee_vrt.py::test_vrt_catalog_matches_enum_preflight_and_example_files
```

## SVN 协作

### 为什么有四份代码

个人分支负责开发，`test` 用于共同验收，`trunk` 保存稳定版，独立的 Git `release` 用于发布。团队约定以 `trunk` 为准，合并方向只决定哪一边接收改动。谁能提交由服务器权限决定。

![个人分支 sle 选修订送到 test，验收通过后进入 trunk，再从 trunk 发布到 Git release。同步主干的方向是 trunk 到个人分支。](docs/svn-workflow.svg)

| 你说 | 哪份代码会变 | 做完停在哪里 |
| --- | --- | --- |
| **提交代码** | 自己的个人分支，如 `branches/sle` | 按[项目技能](#项目技能)完成审阅、修复、复审和整理，最终核对通过后提交 SVN，拿到修订号。 |
| **送测** | 个人分支 → `branches/test` | 负责人选定已提交的修订，AI 合并、提交验收版并测试。发现问题回个人分支修复。 |
| **正式发布** | 已验收的 `test` → `trunk` → `release` | 同一修订通过两项验收后，负责人明确要求发布，AI 定版并同步到 Git，提交后推送 `origin/main`。不部署服务器。 |
| **同步主干** | `trunk` → 自己的个人分支 | 合入主干的新改动，验证后提交个人分支。主干和其他人的分支保持原样。 |
| **回环处理** | 个人分支 → `test` → `trunk` → Git `origin/main`，再从 `trunk` 合回原分支 | 核实远端推送和原分支合并记录。各步沿用单独执行时的审阅、验收和冲突处理要求。 |

只说“合入主干”就停在 `trunk`，之后“正式发布”复用这次定版。完整的[口令执行规则](AGENTS.md#协作口令)说明了如何选修订、处理冲突和核对发布结果。

### 合并后在哪里提交

**先选接收改动的目录。** 送测选 `test`，定版选 `trunk`，同步主干选自己的分支。合并只改本地。核对差异、解决冲突并验证后，在接收目录把改动和合并记录一起提交。

- **更新**只取当前分支的新提交。本人刚提交的验收副本若干净且与指定快照一致，可以直接验证。下一次合并前若工作副本混有多个修订，先保护本地改动，再更新到统一修订。
- **发布后需要再提交到 `test` 吗？** 验收结论写进主干提交说明。若主干仅多了合并记录，`test` 无需回同步。只有主干另有独立改动时才需核对是否补回。
- **合错了怎么办？** 未提交时保护原有改动，只撤销本次合并。已提交时先核对后续修改，再反向合并目标分支上的误提交修订，验证内容和合并记录后提交，保留原历史。

### 同步主干时怎么选

SVN 修订号是全库共用的。判断是否已同步，要看分支日志、实际差异和 `svn:mergeinfo`。在自己的分支说“同步主干”，AI 逐个核对稳定修订。手动操作见[用 RabbitVCS 同步到指定版本](#用-rabbitvcs-同步到指定版本)。

| 个人分支的情况 | 处理方式 |
| --- | --- |
| 改动和合并记录都已具备 | 无需操作。 |
| 已包含该修订的全部改动，只缺合并记录 | 核实文件内容、增删移动和有效属性后，才用“仅记录合并”。它不会补入缺失的代码。 |
| 还缺部分或全部改动 | 正常预演、合并，保留个人分支的其他功能。不能对整个修订只做记录。 |

例如，主干同时包含你改的膝关节和同事改的肋骨。你已拥有膝关节改动，仍需合入肋骨改动。下次送测只选新的功能提交，跳过纯同步修订。

**树冲突**可能来自重复新增同名文件，或再次删除已移走的文件。逐项核对路径、内容、属性和移动去向。只对确认结果正确的路径保留当前文件状态并标记为已解决。若双方改法有分歧，保留现场请相关开发者决定，避免整目录覆盖。

### 用 RabbitVCS 同步到指定版本

确认个人工作副本干净且已更新，右键个人分支根目录 →「SVN 版本管理」→「合并」→「合并一个范围的版本」。核对「工作副本」是自己的分支，「要合并自 URL」填本项目的 `trunk` 地址。点「显示日志」核对尚未合入的修订，再填「版本范围」。

| 想合入的内容 | 版本范围示例 |
| --- | --- |
| 只取某一次提交的改动 | `108` 只取该次差异，不会自动补齐之前的提交。 |
| 从首个缺少的修订一直合到目标版本 | `101-108` 包含两端和期间的主干改动。先核对区间内的改动都需要。 |
| 仅选指定的几次提交 | `101,104,108` 用英文逗号分隔，注意包含所需的前置修订。 |

例如，早期修订新增目录，后续修订修改其中的文件，只选后者可能提示路径缺失。先点「测试合并」，核对预演结果后再应用。需要实际取回文件时不要勾选「仅记录合并」。

### tags 存什么

需要留档时可以说“正式发布 v1.0.0，并打标签”。从指定的主干定版修订创建 `tags/v1.0.0`，按约定只读保留。以后主干继续变化，仍能按版本名找回当时的 SVN 源码。标签不参与日常开发和同步，也不包含安装包、模型或测试影像。

### 分支和发布基线

新成员从 `trunk` 创建个人分支，检出到独立空目录。不要在 Git 工作区里叠加检出 SVN。SVN 初始 `trunk@25304` 对应 Git `main` 的 `de64c6e2c89d4567a5334267c163da19571ca45e`，旧提交历史保留在 Git。每次发布记录验收和主干修订号，按差异同步，保留 Git 独有的配图和文档差异。

## 成片核对

### 脊柱方向

除颈椎横状位外，脊柱普通整切 MPR 保留输入前后倾角，不额外抬头、低头。`global_frame` 由可靠逐椎体 LR 与输入 AP 投影建立。首尾质心仅用于范围有效性检查和诊断，不再决定全局 SI。LR 不可靠时保留患者参考三轴并警告，`applied` 表示实际姿态变化。

颈椎横状位 MPR 是例外。第五阶段用配置首尾全量标签质心连线建立 `local_frames["axial_mpr"]` 的 SI 法向，LR 正交投影后由 SI×LR 构造 AP，完整配置标签重新投影 bounds。第六阶段仅颈椎横状位 MPR 使用该坐标，垂直整体颈椎长轴，整组平行，不逐椎体改变角度。范围 C1–T1（包含 C1–C7），终点侧 `5 mm` 余量不变。其余状位、部位不套用这个例外，局部椎间隙和 CPR 仍按各自几何规划。

### 肺和髋骨的取景

肺、髋骨的普通 MPR 采用 `{"basis":"selected_region","margin_mm":5.0,"canvas":"original"}`。`centering` 默认 `group`，`reference_slice`、`slice_target` 为显式兼容方式。正占比保留原画框物理宽高比，同心向四周扩展并从完整原 CT 采样。70 为 100 的 1/0.7 倍视野，80 为 1.25 倍。100 不承诺零空气。0/null/省略沿用零占比规则。详见[取景说明](docs/guide/framing.md#肺和髋骨的原画框)。
