# 窗位、灰度与 VRT

[任务索引](../../README.md) · [窗化](../../../../src/reconstruction/windowing.py) · [VRT](../../../../src/reconstruction/vrt.py) · [窗位回归](../../../../tests/test_dicom_window_contract.py)

如果几何正确但画面不同，先固定相同输入、实际窗宽窗位和显示比例。文件名、定位图方向和交付校验看 [DICOM](../dicom/README.md)。

| 任务 | 先读文件 |
| --- | --- |
| VRT 渲染方式选型、Web 枚举与图片 | [中文方案目录及可执行状态](VRT渲染方案/README.md) |
| 请求级覆盖、窗化成片、定位图显示、查看器黑边/亮度差异 | [请求级窗位与 DICOM 显示设计](2026-10-08-请求级窗位与固定灰度显示设计.md) |
| 默认窗位表的 JSON 格式 | [窗宽窗位预设配置](2026-07-15-窗宽窗位预设配置设计.md) |
| 旋转轴、第一帧、翻页方向与 GPU 回退 | [VRT 视角和定位图](../../architecture/2026-12-08-四肢横状位与VRT设计.md#vrt-定位图与旋转方向) · [GPU 渲染](../../architecture/2026-12-08-四肢横状位与VRT设计.md#骨骼灰度-gpu-加速) |

## 当前有效规则

- [原图窗](2026-10-08-请求级窗位与固定灰度显示设计.md#原图窗)适用于 ORIGINAL、MPR、CPR 和椎间隙。窗名为“原图窗”或宽、位双零时取当前序列窗值，保留请求名。

- 每项状位配置按名称选择窗位，请求级 `window_presets` 可覆盖默认值或定义新名称。
- 查找优先级为本次覆盖表、默认 JSON；请求覆盖不改写默认配置。
- 正式切片直接按实际窗宽窗位把重建 HU 映射为 uint16 灰度，不先取整 HU；
  GDCM 写盘后补入实际窗宽窗位、`LINEAR_EXACT` 及对应 Rescale 标签，保持显示一致。
  窗外数值已截断，定量数据应读取原始 CT 序列。
- `Localizer.dcm` 保留窗化背景与定位线，使用 Rescale 标签配合实际窗宽窗位显示；
  它是 `RescaleType=US` 的合成显示数据，不能用于定量 HU 测量。调试 PNG 显示不变。
- 比较取景前后时应固定实际窗宽窗位。旧输出需重新切割才能更新像素和窗位标签。
- 第六阶段不生成 NIfTI 调试总览，切片位置检查使用 `Localizer.dcm`、
  `Localizer.png` 或 `metadata/slice_plans.json`。
- 调试模式下 metadata 目录只保留标签、椎体主体和椎体四棱柱三种 NIfTI 掩膜。
