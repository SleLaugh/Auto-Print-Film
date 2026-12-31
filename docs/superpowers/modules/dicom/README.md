# DICOM 与定位图

[任务索引](../../README.md) · [写盘](../../../../src/reconstruction/dicom.py) · [校验](../../../../src/stages/stage_reporting.py) · [定位图隔离回归](../../../../tests/test_localizer_fill_independence.py)

正式片、定位图、VRT 多帧预览分别核对。查窗化与定量限制看[显示](../viewer/README.md)，查返回字段看[交付报告](../../architecture/2026-10-08-交付报告与响应契约设计.md)。

| 任务 | 先读文件 |
| --- | --- |
| 数字命名、定位图、第八阶段计数 | [DICOM数字命名与定位图](2026-07-14-DICOM数字命名与定位图设计.md) |
| 定位图背景状位配置、参考点与取景隔离 | [定位图状位配置与取景隔离设计](2026-10-08-定位图状位配置与取景隔离设计.md) |
| 取景后的 PixelSpacing、方向和 CPR 限制 | [整组取景设计](../reconstruction/2026-10-08-整组居中与FillPercent取景设计.md) |
| GDCM 并发写盘保护 | [GDCM写盘串行保护](../../architecture/2026-07-20-GDCM写盘串行保护设计.md) |

## 核对交付

- 正式片按数字文件名计数，排除 `Localizer.dcm` 和 `预览/VRT.dcm`。多帧预览可从报告 `PreviewPath` 定位。核对[检查总览](../../../../.agents/skills/autoprint-localizer-preview/SKILL.md)时区分正式片数与预览帧数。
- 定位图保持参考画框。`localizer_plane` 不得与重建状位相同，`FillPercent` 只影响正式片。定位线表示真实平面交线，裁到底图边界。正式片空间标签按实际原点、矩阵、方向和间距写入。
- [四肢](../../architecture/2026-12-08-四肢横状位与VRT设计.md)按本侧目标居中，脊柱与躯干保留既有参考。[肋骨](../../architecture/2026-12-23-肋骨横状位设计.md)采样完整 CT。[ORIGINAL](../../architecture/2026-12-21-ORIGINAL原图出片设计.md)沿用源图方向、模态与侧别。
- 第八阶段是最终输出硬门禁。校验文件、数量、UID、层厚、间距和跨窗几何。硬错误抛出 `OUTPUT_VALIDATION_ERROR`，失败报告含 `Success=false`、错误消息和空 `PlaneList`。
