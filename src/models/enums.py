"""
枚举定义模块
定义系统中使用的所有枚举类型
"""

from enum import Enum


class SlicePartEnum(Enum):
    """切割部位枚举。"""
    肋骨 = "肋骨"
    颅脑 = "颅脑"
    颈椎 = "颈椎"
    胸椎 = "胸椎"
    腰椎 = "腰椎"
    胸腰椎 = "胸腰椎"
    全脊柱 = "全脊柱"
    左肩关节带肱骨 = "左肩关节带肱骨"
    左肩关节不带肱骨 = "左肩关节不带肱骨"
    右肩关节带肱骨 = "右肩关节带肱骨"
    右肩关节不带肱骨 = "右肩关节不带肱骨"
    左肱骨 = "左肱骨"
    右肱骨 = "右肱骨"
    左股骨 = "左股骨"
    右股骨 = "右股骨"
    左尺桡骨 = "左尺桡骨"
    右尺桡骨 = "右尺桡骨"
    左胫腓骨 = "左胫腓骨"
    右胫腓骨 = "右胫腓骨"
    左手 = "左手"
    右手 = "右手"
    左足 = "左足"
    右足 = "右足"
    左腕关节 = "左腕关节"
    右腕关节 = "右腕关节"
    左踝关节 = "左踝关节"
    右踝关节 = "右踝关节"
    左肘关节 = "左肘关节"
    右肘关节 = "右肘关节"
    左全手 = "左全手"
    右全手 = "右全手"
    左全腿 = "左全腿"
    右全腿 = "右全腿"
    左膝关节 = "左膝关节"
    右膝关节 = "右膝关节"
    肺部 = "肺部"
    骶骨 = "骶骨"
    髋骨 = "髋骨"
    上腹部 = "上腹部"
    下腹部 = "下腹部"
    全腹部 = "全腹部"


# 已接入的四肢切割部位。左右前缀或启用标准解剖显示本身都不能决定定位图居中。
SHOULDER_SLICE_PARTS = frozenset({
    SlicePartEnum.左肩关节带肱骨.value,
    SlicePartEnum.左肩关节不带肱骨.value,
    SlicePartEnum.右肩关节带肱骨.value,
    SlicePartEnum.右肩关节不带肱骨.value,
})
# 单骨协议固定解剖名称和侧别，实际标签编号由各自模型的 dataset.json 提供。
LONG_BONE_LABELS = {
    SlicePartEnum.左肱骨.value: "humerus_left", SlicePartEnum.右肱骨.value: "humerus_right",
    SlicePartEnum.左股骨.value: "femur_left", SlicePartEnum.右股骨.value: "femur_right",
}
LONG_BONE_SLICE_PARTS = frozenset(LONG_BONE_LABELS)
# 两骨协议采用同一组无侧别标签，不能把模型 ID 或标签编号当成左右侧。
PAIRED_BONE_LABELS = {
    SlicePartEnum.左尺桡骨.value: ("ulna", "radius"), SlicePartEnum.右尺桡骨.value: ("ulna", "radius"),
    SlicePartEnum.左胫腓骨.value: ("tibia", "fibula"), SlicePartEnum.右胫腓骨.value: ("tibia", "fibula"),
}
# 手足标签按近端、中段、末端排列。同一部位的左右请求共用无侧别标签。
HAND_FOOT_LABELS = {
    SlicePartEnum.左手.value: ("carpal", "metacarpal", "phalanges_hand"),
    SlicePartEnum.右手.value: ("carpal", "metacarpal", "phalanges_hand"),
    SlicePartEnum.左足.value: ("tarsal", "metatarsal", "phalanges_feet"),
    SlicePartEnum.右足.value: ("tarsal", "metatarsal", "phalanges_feet"),
}
# 关节按模型骨群定位。统一模型的肘关节使用同侧肱骨与无侧别尺桡骨，腕踝保留末端骨群。整肢以带侧别的肱骨或股骨为近端锚点，末端保留指趾骨。
LIMB_GROUP_LABELS = {
    SlicePartEnum.左腕关节.value: ("ulna", "radius", "carpal"),
    SlicePartEnum.右腕关节.value: ("ulna", "radius", "carpal"),
    SlicePartEnum.左踝关节.value: ("tibia", "fibula", "tarsal"),
    SlicePartEnum.右踝关节.value: ("tibia", "fibula", "tarsal"),
    SlicePartEnum.左肘关节.value: ("humerus_left", "ulna", "radius"),
    SlicePartEnum.右肘关节.value: ("humerus_right", "ulna", "radius"),
    SlicePartEnum.左全手.value: ("humerus_left", "ulna", "radius", "carpal", "metacarpal", "phalanges_hand"),
    SlicePartEnum.右全手.value: ("humerus_right", "ulna", "radius", "carpal", "metacarpal", "phalanges_hand"),
    SlicePartEnum.左全腿.value: (
        "femur_left", "patella", "tibia", "fibula", "tarsal", "metatarsal", "phalanges_feet",
    ),
    SlicePartEnum.右全腿.value: (
        "femur_right", "patella", "tibia", "fibula", "tarsal", "metatarsal", "phalanges_feet",
    ),
}
SHAFT_SLICE_PARTS = LONG_BONE_SLICE_PARTS | frozenset(PAIRED_BONE_LABELS)
LIMB_SLICE_PARTS = (
    SHOULDER_SLICE_PARTS | SHAFT_SLICE_PARTS | frozenset(HAND_FOOT_LABELS)
    | frozenset(LIMB_GROUP_LABELS)
    | {SlicePartEnum.左膝关节.value, SlicePartEnum.右膝关节.value}
)


class StudyTypeEnum(Enum):
    """检查类型枚举"""
    CT = "CT"
    MR = "MR"


class SliceType(Enum):
    """外部请求可选择的切片方式。"""

    MPR = "MPR"
    CPR = "CPR"
    椎间隙 = "椎间隙"
    VRT = "VRT"
    ORIGINAL = "ORIGINAL"


class VRTRenderMode(Enum):
    """跨部位共用的显示方式；中文名称同时用于协议、报告和示例文件。"""

    骨骼灰度 = "骨骼灰度"
    骨骼半透明 = "骨骼半透明"
    高密度骨强调 = "高密度骨强调"
    骨与软组织叠加 = "骨与软组织叠加"
    体表轮廓 = "体表轮廓"
    多结构分色 = "多结构分色"
    剖切体渲染 = "剖切体渲染"
    最大密度投影 = "最大密度投影"
    平均密度投影 = "平均密度投影"
    最小密度投影 = "最小密度投影"
    阈值表面显示 = "阈值表面显示"
    电影级体渲染 = "电影级体渲染"
    去骨血管显示 = "去骨血管显示"
    尿酸盐着色 = "尿酸盐着色"

    @classmethod
    def require_available(cls, value):
        """预检与内部计划共用执行门禁，避免待实现方式误用骨骼渲染器。"""
        if value is None:
            raise ValueError("VRT 缺少 RenderMode")
        mode = cls(value)
        if mode is not cls.骨骼灰度:
            raise ValueError(f"VRT 渲染方式「{mode.value}」尚未实现")
        return mode


class PlaneTypeEnum(Enum):
    """重建平面类型枚举"""
    # 横状位、矢状位、冠状位会直接对应后续输出目录和 MPR 采样方向。
    横状位 = "横状位"
    矢状位 = "矢状位"
    冠状位 = "冠状位"


class ProcessingStatusEnum(Enum):
    """处理状态枚举"""
    待处理 = "pending"
    处理中 = "running"
    成功 = "success"
    失败 = "failed"
