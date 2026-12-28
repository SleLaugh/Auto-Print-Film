# AutoPrintFilm 项目协作约定

日常开发、文档审阅和验证以 Python 影像流水线、配置、脚本及测试为主。C# 服务端源码由服务端项目单独维护。当任务确实涉及外部调用参数或报告兼容性时，按需查阅接口契约和服务端项目。

## 每次对话的开发目录和分支

- 开发或修复前先确认仓库和分支。工作区有并列的 `dev/` 和 `test/` 时，一律进入 `dev/` 开发仓库。用 `git rev-parse --show-toplevel`、`git status --short --branch` 和 `git branch -a` 核对位置、未提交改动及分支。
- 在开发仓库中优先使用名为 `dev` 的分支。如果仅项目远端有同名分支，检出跟踪它的本地 `dev` 再开发。没有 `dev` 且只有一个本地分支时，直接使用该分支。本机当前是 `dev/` 仓库的 `main`，`origin/codex/dev` 与 `origin/dev` 是不同分支。
- `test` 分支和 `test/` 验收仓库均禁止直接开发。若没有 `dev` 且有多个本地分支，或唯一分支是 `test`，先确认开发目标。切换分支时保留已有工作区改动。
- 每次 Git 提交都必须由用户明确要求。用户未要求提交时，开发、文档修改或验证完成后均保留未提交状态。技能或实施计划中列出的提交步骤也遵守此规则。
- 日常修改、暂存和提交都在开发仓库完成。本机从 `dev/` 执行默认 `git push` 会更新 `test/`。仅在用户要求送测、验收或发布时，按[本地送测与发布指南](docs/local-git-workflow.md)执行对应步骤。

## 每次接到需求时

- 所有部位的设计、开发、测试和审阅都以原图正常、调用方正确传参为前提。调用方负责参数与实际检查相符。原图或传参问题包括扫描缺失或截断、缺层、层距不均、原图方向与传入标签不一致，以及部位或左右侧别传错等。
- 发现原图或传参问题时，只做区分输入问题和程序问题所需的最少核对。主动向用户逐项列出问题、受影响的病例或序列及对成片的具体影响，区分已观察到的现象和可能的风险。尽量用现有原片或成片配图，标出问题位置。没有合适的图时先用文字说明。
- 说明后直接继续主任务，不等待用户决定。除非用户后续明确要求，不主动修改，不为此反复试跑、深入排查、增加专项测试或纠错逻辑，不将输入问题列为程序缺陷、待修项或验收阻塞。
- 审阅成片时，对照同一序列的原图、原始模型分割和最终成片，判断问题最早出现在哪一步。确认是原图问题（如扫描截断）或模型分割问题（如漏标、错标）时，在审阅结果中单列，写明病例或序列、判断依据及成片影响，由用户另行决定是否处理。归因证据不足时标为待核实。主任务照常继续。
- 同一病例可以同时有上游和后处理问题。例如，模型漏掉左腕，后处理又将右腕作为左腕交付，应单列模型漏标，并修复错侧交付。后处理裁掉已标结构或写错侧标时，同样修复对应的取景或交付逻辑。后处理修复与验证沿用原图和现有模型输出。
- 保留既有接口校验。原图和传参正确时，程序自身引入的漏切、方向错误、选错侧、混入对侧或写错标签仍按程序问题处理。
- 查找业务规则时，从[设计文档总索引](docs/superpowers/README.md)进入，先读对应目录的 README，再按它的阅读顺序打开与任务直接相关的 1～3 份设计。跨阶段、请求或报告问题查[架构索引](docs/superpowers/architecture/README.md)。单模块问题按下表定位。
- 确认当前行为时，依次核对运行时代码与实际配置、直接验证该行为的自动测试、当前设计、尚未完成的计划。追溯旧行为或迁移原因时再查[归档索引](docs/superpowers/archive/README.md)。归档计划里的复选框只记录当时的工作。
- 每次新对话或收到后续需求，都主动按上述入口读取与任务相关的当前文档，沿用其中已确认的要求，无需用户重述。实施前如发现差异，简要指出依据、原要求、本次新增或调整的内容及影响。意图明确就继续；只有冲突会影响结果且无法据现有信息判断时，才询问具体取舍。
- 本轮确认的长期业务要求或变更，同轮写回对应的当前设计，必要时更新目录索引。长期协作约定写入本文件，便于后续对话读取。
- 用户说“整理对话”时，使用 `consolidate-chat` 技能逐项核对整段对话。把最终决定、纠正、约束和延期事项补到对应现行文档，并从本页的阅读入口回查，确保删除聊天后仍能找到依据及恢复待办的条件。
- 用户说“代码审阅”时，使用 `review-current-changes` 对照基线检查当前改动。直接完成经核实与旧行为等价的代码完善，补齐已确认规则的现行文档。对影响旧调用或证据不足的差异，列明触发条件、旧表现、当前表现和待决定的问题，留待后续判断。
- 用户说“代码提交”时，使用 `code-commit` 按“代码审阅、整理对话、提交”的顺序处理。代码审阅仍有缺陷、行为变化、兼容性风险、验证失败、证据不足或待决定事项时，停止后续步骤，只按 `review-current-changes` 的正常逻辑交付审阅结果，不整理对话、不暂存、不提交。审阅通过后整理对话新增代码改动或行为变化时，再次审阅并沿用同一提交门槛。只有用户明确要求时才执行 `git commit`，不自动 `git push`。
- 审阅发现能用图说明的问题时，尽量在该条发现下直接展示对比图。用相同输入并排展示改前与改后结果，或在同一底图叠加预期与实际位置，标出差异。影像优先用真实病例，保持切层、窗位和比例可比，合成复现须注明。适合用数字或日志说明的问题给出对应证据。

| 修改内容 | 优先阅读 |
| --- | --- |
| 空间校正、标签定位、解剖几何 | [定位模块](docs/superpowers/modules/localization/README.md) |
| 四肢试点、VRT 相机和渲染方案 | [四肢与 VRT 设计](docs/superpowers/architecture/2026-12-08-四肢横状位与VRT设计.md)、[渲染枚举与现场示例](docs/superpowers/modules/viewer/VRT渲染方案/README.md) |
| 切法选择、椎间隙 | [切割模块](docs/superpowers/modules/cutting/README.md) |
| 层厚、层间距、数量、范围覆盖 | [切片模块](docs/superpowers/modules/slicing/README.md) |
| MPR/CPR 规划、采样和取景 | [重建模块](docs/superpowers/modules/reconstruction/README.md) |
| DICOM 写盘、命名、定位图 | [DICOM 模块](docs/superpowers/modules/dicom/README.md) |
| 窗宽窗位、像素显示 | [显示模块](docs/superpowers/modules/viewer/README.md) |
| 启动参数、批量脚本、输出目录 | [项目 README](README.md) |
| 跨序列缓存复用、部署、容量诊断 | [缓存复用](docs/series-reuse.md)、[生产部署](docs/production.md)、[主机诊断](docs/host-diagnostics.md) |
| Ubuntu 24.04 现场装机、GPU 排障或发布验收 | [外部推理环境指南](docs/01_nnUNet_推理环境部署指南.docx)、[便携包部署指南](docs/02_AutoPrintFilm_便携式发布包部署指南.docx)。安装版本和路径对应指南所述现场，所需模型按目标版本的部位配置核对。 |

## 用 Superpowers 记录设计和实施计划

- 每次开始新需求或开发任务，主动使用 Superpowers 的 `brainstorming`，先按上表读当前设计，再核对新需求与既有规则的差异。编码前将已明确的目标、行为变化和验收条件写入对应中文设计。小改动直接更新原文；新主题按[文档落位规则](docs/superpowers/README.md#新文档落位规则)建档。
- 设计明确后，用 `writing-plans` 记录实施步骤、涉及文件和验证方式。多步开发的计划写入 `docs/superpowers/plans/`，已有同一需求的计划就接着更新。单步改动在对应设计里记录改动与验证即可。
- 实施结束时按实际代码、配置和验证结果更新当前设计，按下文规则归档已完成的独立计划。用户已经确认的要求直接沿用；有影响结果且尚未解决的取舍才请用户决定。
- 使用技能时遵守本项目的开发目录、分支、送测和文档落位约定。新对话中若技能暂未加载，仍按本节完成读文档、写设计和记录验证。

## 修改代码和配置

- 默认流水线按前处理、分割、空间校正、标签定位、解剖分析、切片规划、图像重建、校验与报告八阶段运行。改阶段输入输出时，从 [Pipeline](src/core/pipeline.py) 跟到生产和消费该结果的阶段，同时核对阶段结果契约和测试。
- 调整部位、模型或切法时，统一修改 `src/config/slice_part_config.json`。先定义标签别名，检查模型规则覆盖所需扫描层厚且闭区间无重叠。分别配置回正输入 `localization.pose` 和具名区域 `localization.regions`，再由 `slice_rules` 引用区域。字段和配套校验见[部位配置说明](src/config/README.md)。
- 应用依赖与外部推理环境分别维护。nnUNet、PyTorch、CUDA 和模型由外部环境提供。改推理调用时核对 `src/config/nnuNet_config.json` 和外部适配脚本；改发布流程时用 `./dev build` 验证外置配置和随包适配脚本。
- 运行 CLI 或病例回归时，为每个并行任务分配独占的 `-o` 输出目录。预检成功后会清理该目录的旧业务结果。第一、二阶段持久缓存位于 `-c`，共享缓存时保留写锁和等待后复查逻辑。
- 改跨序列复用时，按请求中的同一检查母目录核验影像体素、物理几何和相应缓存的适用条件。命中后仍按当前请求生成最终 DICOM、UID、源影像引用和报告。
- 调整交付时，核对[报告写入](src/core/delivery_report.py)、[第八阶段校验](src/stages/stage_reporting.py)和相应测试。`report.json` 原子发布，失败报告包含 `Success=false`、错误消息和空 `PlaneList`。改 DICOM 写出时保留 SimpleITK/GDCM 的进程内串行写盘保护和第八阶段对最终文件的校验。
- 文档写到模型 ID、时限或设备时，先用部位和扫描层厚匹配 `slice_part_config.json`，再查命中 ID 在 `nnuNet_config.json` 中的覆盖值。区分仓库配置、内建兜底和现场实测值；完整映射维护在[部位配置说明](src/config/README.md#model_rules)。

## 验证变更

源码开发和 CI 使用 Python 3.10 或 3.11。以下命令从项目根目录运行。在项目 `.venv` 中安装 `requirements-dev.txt`，再按改动选择验证。

- 本机测试数据位于 `/data/Project_Data/测试数据`，按上肢、下肢、椎、腹部分类，病例目录名称标明部位及侧别等信息。需要真实病例验证时按任务选择并核对对应数据。

- 修改部位配置后，用项目 Python 执行 `python -m json.tool src/config/slice_part_config.json` 和 `python -c "from src.config import load_slice_part_config; load_slice_part_config()"`，分别检查 JSON 语法和业务规则。相关回归可运行 `bash scripts/test.sh tests/test_config_loader.py tests/test_segmentation_model_matching.py`。
- 修改业务行为时补齐对应回归。Linux/macOS 用 `bash scripts/test.sh`，Windows 用 `.\scripts\test.ps1`，均可追加 pytest 文件或用例参数。检查文档与实现的一致性可运行 `bash scripts/test.sh tests/test_documentation_consistency.py`。
- 核对批量病例参数时先用 `bash scripts/batch_test_plan.sh --dry-run` 打印命令。预演要求脚本清单中的输入目录存在；缺目录会跳过对应命令，并以 1 退出。批量入口从脚本内的 `SLICE_TYPE_CONFIGS` 取值，VS Code 启动配置只作用于相应的调试入口。
- 验证重建优化时，基线和修改版使用相同的原图、分割结果和请求，分别写入独立目录。用 `python -m scripts.compare_results 基准结果目录 待比较结果目录` 比较交付报告，再核对 DICOM 数量、解码像素、位置、方向、间距和层厚。测阶段耗时时关闭 profiler，并保持缓存状态一致。
- 验证外部推理环境时，使用新输出和空缓存，确认本次确实执行了分割。验证方案 6 的 GPU 输入重采样时，在配置的外部解释器中运行指南的 CuPy 三次插值检查，再从本次 nnUNet 日志核对实际后端。`identity` 表示本例无需改变尺寸。
- 复现完整 [CI 检查](.github/workflows/ci.yml)时，在已激活的项目环境中依次运行以下命令。修改批量脚本时另运行 `bash -n scripts/batch_test_plan.sh`。

```bash
python -m compileall -q main.py src scripts tests
python -m ruff check dev main.py src tests scripts
python -m pytest -q
```

## 注释和文档维护

- 向用户解释医学体位、切面和相机方向时，按程序员读者组织内容。先说是否需要改，再用日常语言解释骨标志，尽量给每个涉及空间关系的问题配一张有方向标注的示意图或病例图。说明漏切、方向错误或未出片时，优先配图标出问题位置和修复前后差异，并注明是真实病例还是合成复现。

- 新增或修改的文档正文使用中文，技术名词、标识符、路径、命令和 DICOM tag 保持原样。重要方法要交代职责、输入、输出和边界条件。医学语义、方向向量与物理坐标、层厚与层间距、标签映射、异常保护和阶段交接用中文注释说明。
- 请求字段、阶段输入输出、缓存、配置或可观察结果有变化时，同轮更新对应的当前设计和目录 README，并逐项核对代码、测试与文档。索引只写阅读顺序和规则摘要。
- 在 `docs/superpowers/` 下，跨阶段设计放 `architecture/`，模块设计放相应的 `modules/<模块>/`，图片随设计存放。设计用 `YYYY-MM-DD-中文主题设计.md`，计划用 `YYYY-MM-DD-中文主题.md`。
- 当前计划放 `plans/`，完成后在同一轮工作中移入 `archive/plans/`。一次性审阅放 `archive/reviews/`，被替代的设计放 `archive/specs_old/` 并在文件顶部链接替代设计。`specs/` 仅保留旧路径索引。
