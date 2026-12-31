# 按问题找设计、代码和测试

[项目首页](../../README.md) · [协作口令](../../AGENTS.md#协作口令) · [修改与验证](../guide/development.md#修改代码和配置) · [跨阶段设计](architecture/README.md)

先选一行，再读相关的 1～3 份设计。只查命令或字段时，直接用[操作指南](../../README.md)或[配置说明](../../src/config/README.md)。确认行为先核对运行代码和实际配置，再看直接测试与现行设计。计划表示待办，归档仅用于追溯。

| 问题 | 设计或指南 | 直接核对 | 回归用例 |
| --- | --- | --- | --- |
| 开发环境、调试路径或构建 | [初始化](architecture/2026-12-31-开发环境初始化设计.md) · [调试](../guide/development.md#vs-code-调试与受管工作站) · [部署](../production.md) | [开发入口](../../dev) · [调试配置](../../.vscode/launch.json) · [构建](../../scripts/build_portable.py) | [初始化](../../tests/test_dev_init.py) · [调试路径](../../tests/test_debug_local.py) · [构建](../../tests/test_portable_build.py) |
| 参数传错、默认值、切法不支持 | [请求与配置](architecture/README.md#请求与配置) | [CLI](../../main.py) · [配置加载](../../src/config/loader.py) | [状位参数](../../tests/test_main_plane_configs.py) |
| 某部位、某层厚匹配哪个模型 | [模型规则](../../src/config/README.md#model_rules) · [外部推理](../guide/inference.md) | [部位配置](../../src/config/slice_part_config.json) · [分割](../../src/stages/stage_segmentation.py) | [层厚边界](../../tests/test_segmentation_model_matching.py) |
| 阶段顺序、缓存、错误和报告 | [流水线与交付](architecture/README.md#流水线与交付) · [跨序列复用](../series-reuse.md) | [流水线](../../src/core/pipeline.py) · [报告](../../src/core/delivery_report.py) | [阶段契约](../../tests/test_stage_result_contracts.py) |
| 部位接入、分侧、肋骨、手足、肩或腹部 | [部位与模式](architecture/README.md#部位与模式) · [切法速查](../guide/planes.md) | [能力判断](../../src/core/capabilities.py) | [配置加载](../../tests/test_config_loader.py) |
| 方向不对、标签缺失、回正、四棱柱 | [定位](modules/localization/README.md) · [解剖姿态](../guide/anatomy.md) | [解剖分析](../../src/stages/stage_anatomical_analysis.py) | [定位几何](../../tests/test_stage345_localization_geometry.py) |
| `SliceType`、直线整切、椎间隙选择 | [切割](modules/cutting/README.md) | [切片规划](../../src/stages/stage_planning.py) | [规划](../../tests/test_stage6_slice_planning.py) |
| 层厚、间距、数量、漏覆盖、六面外扩 | [切片](modules/slicing/README.md) | [采样](../../src/planning/sampling.py) | [采样计算](../../tests/test_sampling_resolution.py) |
| MPR、CPR、裁边、放大、去床板 | [重建](modules/reconstruction/README.md) · [取景](../guide/framing.md) | [重建执行](../../src/stages/stage_reconstruction.py) | [重建](../../tests/test_stage7_reconstruction.py) |
| DICOM 文件、定位图方向、最终校验 | [DICOM](modules/dicom/README.md) | [写盘](../../src/reconstruction/dicom.py) · [校验](../../src/stages/stage_reporting.py) | [定位图方向](../../tests/test_localizer_orientation.py) |
| 窗宽窗位、灰度、VRT 视角和渲染 | [显示](modules/viewer/README.md) · [渲染样片](modules/viewer/VRT渲染方案/README.md) | [窗化](../../src/reconstruction/windowing.py) · [VRT](../../src/reconstruction/vrt.py) | [窗位](../../tests/test_dicom_window_contract.py) · [VRT](../../tests/test_knee_vrt.py) |
| 批量运行、超时、资源问题 | [批量与日志](../guide/batch.md) · [主机诊断](../host-diagnostics.md) | [回归入口](../../scripts/batch_test_plan.sh) | [批量脚本](../../tests/test_batch_test_plan_script.py) |

## 新文档落位规则

- **操作** 放 `docs/guide/` 对应专题。安装和生产交付步骤保留在随包的[部署手册](../production.md)。配置字段与映射维护在[部位配置说明](../../src/config/README.md)。
- **设计** 先更新现有中文主题。跨阶段放 `architecture/`，单模块按上表放 `modules/<模块>/`，文件名 `YYYY-MM-DD-中文主题设计.md`，图片随文。索引保留问题、边界与链接，细节归专题。只在行为变化时更新相关规则，避免在多个索引追加同一段说明。
- **计划** 按 `YYYY-MM-DD-中文主题.md` 放[当前计划](plans/README.md)。完成后同轮移入 `archive/plans/`。分期交付时将已完成部分归档，活动页保留目标、接续条件和未完成步骤。
- **历史** 一次性审阅放 `archive/reviews/`，被替代设计放 `archive/specs_old/`。计划和旧设计顶部注明历史属性及现行入口，补[替代索引](archive/2026-10-08-历史文档替代索引.md)。[归档入口](archive/README.md)记录旧流程，[旧规范目录](specs/README.md)只做指引。
- **复核** 从本页沿链接确认能找到正文、实现与回归，按[一致性审阅](architecture/2026-07-29-文档与代码一致性审阅设计.md)检查。关键方法、术语和注释约定见[项目约定](../../AGENTS.md#设计实施和验证)。
